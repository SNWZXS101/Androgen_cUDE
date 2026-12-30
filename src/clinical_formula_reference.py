"""Compare population source curves, concentration trajectories and binned observations."""

from pathlib import Path
import json, sys
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/phase_onoff"
sys.path.insert(0, str(O))
from population_rate import population_rate

c = pd.read_csv(O / "population_phase_curves.csv")
transfer = pd.read_csv(O / "population_mean_A_transfer.csv")
rows = []
metrics = []
rounded = []
for phase in ["ON", "OFF"]:
    d = c[c.phase == phase].sort_values("elapsed_day")
    t = d.elapsed_day.to_numpy()
    ref = json.loads((O / "clinical_reference" / f"{phase.lower()}_simple_exp.json").read_text())[
        "params"
    ]
    L, B, tau = ref

    def rfun(s):
        return (
            L + B * np.exp(-np.asarray(s) / tau)
            if phase == "ON"
            else L + B * (1 - np.exp(-np.asarray(s) / tau))
        )

    sym = population_rate(phase, t)
    reference = rfun(t)
    sol = solve_ivp(
        lambda s, y: [float(rfun(s)) - 0.064 * y[0]],
        (0, 180),
        [d.A_mean.iloc[0]],
        t_eval=t,
        rtol=1e-10,
        atol=1e-12,
    )
    a = transfer[transfer.phase == phase].sort_values("elapsed_day")
    assert np.allclose(a.elapsed_day, t)
    rows.extend(
        dict(
            phase=phase,
            elapsed_day=t[i],
            neural_rho=d["mean"].iloc[i],
            symbolic_rho=sym[i],
            reference_rho=reference[i],
            neural_A=d.A_mean.iloc[i],
            symbolic_A=a.A_symbolic.iloc[i],
            reference_A=sol.y[0, i],
        )
        for i in range(len(t))
    )
    for name, y, n in [("symbolic", sym, 3 if phase == "ON" else 4), ("simple_exp", reference, 3)]:
        err = y - d["mean"].to_numpy()
        cut = 7 if phase == "ON" else 60

        def rms(lo, hi):
            m = (t >= lo) & (t <= hi)
            return float(np.sqrt(np.trapezoid(err[m] ** 2, t[m]) / (hi - lo)))

        metrics.append(
            dict(
                phase=phase,
                method=name,
                n_effective_coefficients=n,
                time_rmse=rms(0, 180),
                weighted_rmse=np.sqrt((rms(0, cut) ** 2 + rms(cut, 180) ** 2) / 2),
                max_abs=np.max(abs(err)),
                first_week_rmse=rms(0, 7),
                last_30d_mean_bias=np.trapezoid(err[t >= 150], t[t >= 150]) / 30,
                initial_error=err[0],
            )
        )
    x = t / 180
    for digits in (4, 5):

        def sig(v):
            return float(f"{v:.{digits}g}")

        if phase == "ON":
            aa, bb, cc = map(sig, [0.707360020327672, 10.8320950596492, 819.023313962762])
            approx = (
                aa
                * np.exp(bb * x * (2 * x + np.exp(x)) * np.exp(-np.exp(x)))
                / (cc * x + np.exp(x))
            )
        else:
            aa, bb, cc, dd = map(
                sig, [0.229879013235385, 2.75170509994837, 38.8065242029652, 0.30330487424903]
            )
            approx = (x + aa) * np.exp(-bb * np.exp(-cc * x) - dd * np.exp(x))
        rounded.append(
            dict(
                phase=phase,
                significant_digits=digits,
                max_abs_delta=np.max(abs(approx - sym)),
                rmse_delta=np.sqrt(np.trapezoid((approx - sym) ** 2, t) / 180),
            )
        )
pd.DataFrame(rows).to_csv(O / "clinical_formula_curves.csv", index=False)
pd.DataFrame(metrics).to_csv(O / "clinical_formula_metrics.csv", index=False)
pd.DataFrame(rounded).to_csv(O / "clinical_formula_rounding.csv", index=False)
events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
events = events[(events.used_for_model == 1) & events.androgen.notna()]
inc = pd.read_csv(O / "population_phase_inclusion.csv")
inc = inc[inc.eligible_180]
raw = []
for v in inc.itertuples():
    # A real next switch excludes its boundary; a right-censored last visit is
    # observed in the same phase and must remain eligible (including day 180).
    in_window = (events.time < v.end_time) | (
        (bool(v.right_censored)) & (events.time == v.end_time)
    )
    e = events[
        (events.patient_id == v.patient_id)
        & (events.time >= v.start_time)
        & in_window
        & (events.time <= v.start_time + 180)
    ].copy()
    e["s"] = e.time - v.start_time
    for r in e.itertuples():
        raw.append(
            dict(
                phase=v.phase,
                patient_id=v.patient_id,
                window_id=v.window_id,
                cycle_id=v.cycle_id,
                elapsed_day=r.s,
                bin_index=min(int(r.s // 30), 5),
                androgen=r.androgen,
            )
        )
raw = pd.DataFrame(raw)
raw.to_csv(O / "clinical_observed_points.csv", index=False)
wm = raw.groupby(
    ["phase", "patient_id", "window_id", "cycle_id", "bin_index"], as_index=False
).androgen.median()
wm.to_csv(O / "clinical_observed_window_bins.csv", index=False)
pm = wm.groupby(["phase", "patient_id", "bin_index"], as_index=False).androgen.mean()
out = []
for (ph, k), d in pm.groupby(["phase", "bin_index"]):
    v = d.androgen.to_numpy()
    win = wm[(wm.phase == ph) & (wm.bin_index == k)]
    out.append(
        dict(
            phase=ph,
            bin_start=k * 30,
            bin_end=(k + 1) * 30,
            mean=v.mean(),
            median=np.median(v),
            q25=np.quantile(v, 0.25),
            q75=np.quantile(v, 0.75),
            n_patients=len(v),
            n_windows=len(win),
            measured_at_or_above_7_5=int(np.sum(v >= 7.5)),
            denominator_note="patients with observations in bin; not an ever-recovered fraction",
        )
    )
pd.DataFrame(out).to_csv(O / "clinical_observed_bins.csv", index=False)
print(pd.DataFrame(metrics).to_string(index=False))
print(pd.DataFrame(rounded).to_string(index=False))
print("observed bins", len(out))
