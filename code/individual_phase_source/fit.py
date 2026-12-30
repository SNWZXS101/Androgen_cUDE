"""Endpoint-normalised source approximations in individual treatment windows."""

import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/individual_phase_source"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "results/phase_onoff"))
from population_rate import population_rate

phase = ROOT / "results/phase_onoff"
manifest = pd.read_csv(phase / "phase_episode_manifest.csv")
pairs = pd.read_csv(phase / "phase_pair_changes.csv")
rate = pd.read_csv(phase / "phase_rate_long.csv")
ids = set(pairs.first_window) | set(pairs.second_window)
on = manifest[(manifest.phase == "ON") & (manifest.eligible_180 == True)].window_id
assert len(ids) == 82 and len(on) == 117 and len(pairs) == 41
rate = rate[rate.window_id.isin(ids | set(on)) & (rate.elapsed_day <= 180)].copy()
groups = {}
for w, g in rate.groupby("window_id", sort=True):
    g = g.sort_values("elapsed_day").drop_duplicates("elapsed_day")
    t = g.elapsed_day.to_numpy()
    y = g.rho.to_numpy()
    a = g.original_A.to_numpy()
    assert t[0] == 0 and t[-1] == 180 and np.all(np.diff(t) > 0)
    weights = (
        np.r_[np.diff(t)[0] / 2, (np.diff(t)[:-1] + np.diff(t)[1:]) / 2, np.diff(t)[-1] / 2] / 180
    )
    groups[w] = dict(
        patient_id=int(g.patient_id.iloc[0]), phase=g.phase.iloc[0], t=t, y=y, a=a, w=weights
    )


def shape(kind, ph, t, tau, p=1.0):
    if kind == "C":
        z = population_rate(ph, t)
        return (z - z[0]) / (z[-1] - z[0])
    u = (t / tau) ** p
    return -np.expm1(-u) / (-np.expm1(-((180 / tau) ** p)))


def coef(h, y, w):
    # Exact weighted box-constrained two-column least squares, including edges.
    X = np.array([1 - h, h]).T
    Xw = X * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    b = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    opts = []
    if np.all((b >= 0) & (b <= 6)):
        opts.append(b)
    for k in (0, 1):
        j = 1 - k
        for c in (0.0, 6.0):
            v = np.zeros(2)
            v[k] = c
            v[j] = np.clip(
                np.sum(w * X[:, j] * (y - c * X[:, k])) / np.sum(w * X[:, j] ** 2), 0, 6
            )
            opts.append(v)
    return min(opts, key=lambda v: np.sum(w * (X @ v - y) ** 2))


def fit_shared(kind, ph, gg):
    counts = pd.Series([g["patient_id"] for g in gg]).value_counts().to_dict()

    def objective(v):
        tau = np.exp(v[0])
        p = np.exp(v[1]) if kind == "B" else 1.0
        out = []
        for g in gg:
            h = shape(kind, ph, g["t"], tau, p)
            b = coef(h, g["y"], g["w"])
            pred = b[0] + (b[1] - b[0]) * h
            out.extend((pred - g["y"]) * np.sqrt(g["w"] / counts[g["patient_id"]]))
        return np.array(out)

    v = [np.log(30)] + ([0.0] if kind == "B" else [])
    lower = [np.log(0.5)] + ([np.log(0.3)] if kind == "B" else [])
    upper = [np.log(2000)] + ([np.log(3.0)] if kind == "B" else [])
    res = least_squares(objective, v, bounds=(lower, upper), max_nfev=100, ftol=1e-7)
    return np.exp(res.x[0]), np.exp(res.x[1]) if kind == "B" else 1.0, bool(res.success)


shared = {}
fits = []
curves = {}
for ph in ("ON", "OFF"):
    gg = [v for v in groups.values() if v["phase"] == ph]
    for kind in ("A", "B"):
        tau, p, success = fit_shared(kind, ph, gg)
        shared[f"{ph}_{kind}"] = {"tau": tau, "p": p, "success": success}
        print("shared", ph, kind, tau, p, flush=True)
    for kind, n in [("A", 2), ("B", 2), ("C", 2), ("A", 3), ("B", 3)]:
        name = f"{kind}{n}"
        tau, p = (
            (shared[f"{ph}_{kind}"]["tau"], shared[f"{ph}_{kind}"]["p"])
            if kind != "C"
            else (None, 1.0)
        )
        for wid, g in groups.items():
            if g["phase"] != ph:
                continue
            t, y, w = g["t"], g["y"], g["w"]
            fail = False
            if n == 3:

                def fun(logtau):
                    hh = shape(kind, ph, t, np.exp(logtau), p)
                    bb = coef(hh, y, w)
                    return np.sum(w * (bb[0] + (bb[1] - bb[0]) * hh - y) ** 2)

                opt = minimize_scalar(
                    fun,
                    bounds=(np.log(0.5), np.log(2000)),
                    method="bounded",
                    options={"xatol": 1e-5},
                )
                tt = np.exp(opt.x)
                fail = not opt.success
            else:
                tt = tau
            h = shape(kind, ph, t, tt, p)
            b = coef(h, y, w)
            pred = b[0] + (b[1] - b[0]) * h
            # Exact exponential-convolution on each interval for linearly interpolated forcing.
            ap = np.empty(len(t))
            ap[0] = g["a"][0]
            lam = 0.064
            for j, dt in enumerate(np.diff(t)):
                e = np.exp(-lam * dt)
                slope = (pred[j + 1] - pred[j]) / dt
                ap[j + 1] = (
                    e * ap[j] + pred[j] * (1 - e) / lam + slope * (dt / lam - (1 - e) / lam**2)
                )
            rm = np.sqrt(np.sum(w * (pred - y) ** 2))
            arm = np.sqrt(np.sum(w * (ap - g["a"]) ** 2))
            late = t >= 150
            late_bias = np.trapezoid(pred[late] - y[late], t[late]) / 30
            fits.append(
                dict(
                    patient_id=g["patient_id"],
                    episode_id=wid,
                    phase=ph,
                    candidate=name,
                    r0=b[0],
                    r180=b[1],
                    tau=tt,
                    p=p,
                    rmse=rm,
                    A_rmse=arm,
                    initial_bias=pred[0] - y[0],
                    late_bias=late_bias,
                    increment_bias=late_bias - (pred[0] - y[0]),
                    negative=bool(np.min(pred) < -1e-12),
                    above_six=bool(np.max(pred) > 6 + 1e-12),
                    endpoint_boundary=bool(np.any((b < 1e-6) | (b > 5.999999))),
                    time_boundary=bool(n == 3 and (tt < 0.505 or tt > 1990)),
                    failed=fail,
                )
            )
            curves[(ph, name, wid)] = (pred, ap)
    print("done", ph, flush=True)
df = pd.DataFrame(fits)
df.to_csv(OUT / "all_candidate_episode_fits.csv", index=False)
summary = []
for (ph, name), g in df.groupby(["phase", "candidate"]):
    # Patient-level statistic is the mean of that patient's episode RMSEs.
    pat = g.groupby("patient_id")[["rmse", "A_rmse"]].mean()
    r = pat.rmse
    summary.append(
        dict(
            phase=ph,
            candidate=name,
            kind={
                "A": "preset single exponential",
                "B": "preset stretched exponential",
                "C": "existing symbolic shape",
            }[name[0]],
            formula={
                "A": "r0+(r180-r0)*(1-exp(-t/tau))/(1-exp(-180/tau))",
                "B": "r0+(r180-r0)*(1-exp(-(t/tau)^p))/(1-exp(-(180/tau)^p))",
                "C": "r0+(r180-r0)*(R(t)-R(0))/(R(180)-R(0))",
            }[name[0]],
            window_parameters=int(name[1]),
            shared_parameters={"A2": 1, "B2": 2, "C2": 0, "A3": 0, "B3": 1}[name],
            windows=len(g),
            patients=len(pat),
            rmse_median=r.median(),
            rmse_q1=r.quantile(0.25),
            rmse_q3=r.quantile(0.75),
            rmse_p90=r.quantile(0.9),
            A_rmse_median=pat.A_rmse.median(),
            A_rmse_p90=pat.A_rmse.quantile(0.9),
            initial_bias_median=g.initial_bias.median(),
            late_bias_median=g.late_bias.median(),
            increment_bias_median=g.increment_bias.median(),
            negative_windows=int(g.negative.sum()),
            above_six_windows=int(g.above_six.sum()),
            failed_windows=int(g.failed.sum()),
            time_boundary_windows=int(g.time_boundary.sum()),
        )
    )
summ = pd.DataFrame(summary)
summ.to_csv(OUT / "candidate_summary.csv", index=False)
# Descriptive parsimony rule (not a formal preregistration): choose A2 unless B2 or C2 achieves >=20% reduction in
# patient-median AND p90 source RMSE with no failed/negative windows. Three-coefficient
# variant may replace selected 2 coefficient only if it improves patient median and p90
# by >=25% and A median by >=10%, with <=10% time boundary windows and no failures.
chosen = {}
for ph in ("ON", "OFF"):
    s = summ[summ.phase == ph].set_index("candidate")
    base = s.loc["A2"]
    opts = []
    for n in ("B2", "C2"):
        x = s.loc[n]
        if (
            x.failed_windows == 0
            and x.negative_windows == 0
            and x.rmse_median <= 0.8 * base.rmse_median
            and x.rmse_p90 <= 0.8 * base.rmse_p90
        ):
            opts.append(n)
    pick = min(opts, key=lambda n: s.loc[n].rmse_median) if opts else "A2"
    base = s.loc[pick]
    options = []
    for n in ("A3", "B3"):
        x = s.loc[n]
        if (
            x.failed_windows == 0
            and x.negative_windows == 0
            and x.time_boundary_windows <= 0.1 * x.windows
            and x.rmse_median <= 0.75 * base.rmse_median
            and x.rmse_p90 <= 0.75 * base.rmse_p90
            and x.A_rmse_median <= 0.9 * base.A_rmse_median
        ):
            options.append(n)
    if options:
        pick = min(options, key=lambda n: s.loc[n].rmse_median)
    chosen[ph] = pick
print("selected", chosen, flush=True)
selected = df[df.apply(lambda r: r.candidate == chosen[r.phase], axis=1)].copy()
selected.to_csv(OUT / "episode_coefficients.csv", index=False)
allrows = []
for wid, g in groups.items():
    pred, ap = curves[(g["phase"], chosen[g["phase"]], wid)]
    allrows.append(
        pd.DataFrame(
            dict(
                patient_id=g["patient_id"],
                episode_id=wid,
                phase=g["phase"],
                t=g["t"],
                rho_neural=g["y"],
                rho_approx=pred,
                A_neural=g["a"],
                A_approx=ap,
            )
        )
    )
pd.concat(allrows, ignore_index=True).to_csv(OUT / "individual_source_curves.csv", index=False)
(OUT / "fit_metadata.json").write_text(
    json.dumps(
        {
            "chosen": chosen,
            "shared": shared,
            "selection_rule": "A2 unless B2 or C2 has >=20% improvement in patient median and p90 source RMSE, no failed or negative windows; A3/B3 only if >=25% improvement in median and p90 source and >=10% in median A, <=10% time boundary and no failures.",
            "patient_equal": "mean window RMSE within patient; pooled shared fit weights equal patients and windows within patient",
            "bounds": "r0,r180 [0,6]; tau [0.5,2000] day; p [0.3,3]; C may leave endpoint range, never clipped",
            "input_hashes": {
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [
                    phase / "phase_rate_long.csv",
                    phase / "phase_episode_manifest.csv",
                    phase / "phase_pair_changes.csv",
                    phase / "population_rate.py",
                ]
            },
        },
        indent=2,
    ),
    encoding="utf8",
)
