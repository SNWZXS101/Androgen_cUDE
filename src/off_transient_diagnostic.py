"""Descriptive recorded-OFF transient diagnostics, using the fixed neural model."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/phase_onoff"
data = pd.read_csv(O / "phase_rate_long.csv")
data = data[data.phase == "OFF"]
episodes = pd.read_csv(O / "phase_episode_manifest.csv")
events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
events = events[(events.used_for_model == 1) & events.androgen.notna()]
rows = []
for wid, c in data.groupby("window_id", sort=False):
    c = c.sort_values("elapsed_day")
    r = c.iloc[0]
    end = min(float(r.duration_days), 180)
    t = np.arange(0, int(end) + 1, dtype=float)
    y = np.interp(t, c.elapsed_day, c.rho)
    a = np.interp(t, c.elapsed_day, c.original_A)
    amp = float(np.max(np.abs(y - y[0])))
    peaks, _ = find_peaks(y)
    peaks = peaks[(t[peaks] <= 50)]
    minima, _ = find_peaks(-y)
    viable = []
    for peak in peaks:
        v = np.flatnonzero((t >= max(7, t[peak] + 7)) & (t <= min(90, end)))
        if len(v):
            local = v[np.isin(v, minima)]
            confirmed = bool(len(local))
            valley = int(local[np.argmin(y[local])]) if confirmed else int(v[np.argmin(y[v])])
            viable.append((confirmed, float(y[peak] - y[valley]), int(peak), valley))
    if viable:
        confirmed, drop, ip, iv = max(viable)
        pk = t[ip]
        vl = t[iv]
        span = vl - pk
        obs = events[events.patient_id == r.patient_id].time.to_numpy(float)
        all_nearest = float(np.min(abs(obs - (r.absolute_time + pk)))) if len(obs) else np.nan
        endtime = r.absolute_time + r.duration_days
        obs = obs[
            (obs >= r.absolute_time) & ((obs <= endtime) if r.right_censored else (obs < endtime))
        ]
        nearest = float(np.min(abs(obs - (r.absolute_time + pk)))) if len(obs) else np.nan
        late = y[t >= 150].mean() if end >= 180 else np.nan
        late_end = y[-1] if end >= 90 else np.nan
        observed_A_peak = float(np.max(a[max(0, ip - 7) : min(len(a), ip + 8)]))
        increment_A = float(a[min(len(a) - 1, ip + 7)] - a[ip])
        ode_dA = float(y[ip] - 0.064 * a[ip])
    else:
        confirmed = False
        drop = 0.0
        pk = vl = span = nearest = all_nearest = late = late_end = increment_A = ode_dA = np.nan
    informative = end >= 90

    def klass(th, days):
        return bool(
            informative and viable and confirmed and drop >= max(th, 0.1 * amp) and span >= days
        )

    rows.append(
        dict(
            patient_id=int(r.patient_id),
            window_id=wid,
            cycle_id=int(r.cycle_id),
            duration_days=end,
            eligible_180=bool(r.eligible_180),
            informative_90=informative,
            early_local_peak=bool(len(peaks)),
            valley_confirmed=confirmed,
            peak_day=pk,
            valley_day=vl,
            peak_valley_drop=drop,
            peak_valley_duration=span,
            dynamic_amplitude=amp,
            threshold=max(0.05, 0.1 * amp),
            transient=klass(0.05, 7),
            sensitivity_loose=klass(0.04, 7),
            sensitivity_strict=klass(0.06, 10),
            overshoot_late=(bool(y[ip] > late) if viable and end >= 180 else np.nan),
            late_mean=late,
            late_change_90_180=float(y[180] - y[90]) if end >= 180 else np.nan,
            rebound_after_valley=(
                bool(np.max(y[90:181]) > y[iv] + max(0.05, 0.1 * amp))
                if viable and confirmed and end >= 180
                else np.nan
            ),
            nearest_A_observation_days=nearest,
            nearest_A_any_phase_days=all_nearest,
            peak_near_obs_30=(bool(nearest <= 30) if np.isfinite(nearest) else np.nan),
            A_at_peak=float(a[ip]) if viable else np.nan,
            A_next7_change=increment_A,
            A_derivative_at_source_peak=ode_dA,
            rho_peak=float(y[ip]) if viable else np.nan,
        )
    )
f = pd.DataFrame(rows)
missing = episodes[
    (episodes.phase == "OFF")
    & (~episodes.left_switch_unknown)
    & (~episodes.window_id.isin(f.window_id))
]
for r in missing.itertuples():
    f = pd.concat(
        [
            f,
            pd.DataFrame(
                [
                    dict(
                        patient_id=r.patient_id,
                        window_id=r.window_id,
                        cycle_id=r.cycle_id,
                        duration_days=r.duration_days,
                        eligible_180=False,
                        informative_90=False,
                        early_local_peak=False,
                        transient=False,
                        sensitivity_loose=False,
                        sensitivity_strict=False,
                        nearest_A_observation_days=np.nan,
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
f = f.merge(
    episodes[["window_id", "right_censored", "start_date", "end_date"]],
    on="window_id",
    how="left",
    validate="one_to_one",
)
f["classification"] = np.where(
    ~f.informative_90,
    "insufficient_90_day_coverage",
    np.where(
        f.transient,
        "prominent_transient",
        np.where(
            f.early_local_peak & (~f.valley_confirmed.fillna(False)),
            "valley_unresolved_by_day_90",
            "no_prominent_transient",
        ),
    ),
)
f.to_csv(O / "off_early_transient_windows.csv", index=False)
eligible = f[f.eligible_180]
positive = eligible[eligible.transient]
counts = (
    eligible.groupby(["patient_id", "classification"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        columns=["prominent_transient", "no_prominent_transient", "valley_unresolved_by_day_90"],
        fill_value=0,
    )
)
counts["mixed_windows"] = (counts.prominent_transient > 0) & (counts.no_prominent_transient > 0)
counts["confirmed_and_unresolved"] = (counts.prominent_transient > 0) & (
    counts.valley_unresolved_by_day_90 > 0
)
counts.to_csv(O / "off_transient_patient_repetition.csv")
mixed = int(counts.mixed_windows.sum())
unresolved_patient = int(counts.confirmed_and_unresolved.sum())
pat = pd.read_csv(O / "patient_phase_mean_curves.csv")
pat = pat[(pat.phase == "OFF") & (pat.elapsed_day <= 50)]
wide = pat.pivot(index="elapsed_day", columns="patient_id", values="rho")
mean = wide.mean(axis=1)
influences = []
for pid in wide.columns:
    delta = wide.drop(columns=pid).mean(axis=1) - mean
    i = int(np.argmax(abs(delta.to_numpy())))
    influences.append(
        dict(
            patient_id=pid,
            max_abs_loo=float(abs(delta.iloc[i])),
            day=float(delta.index[i]),
            signed_difference=float(delta.iloc[i]),
        )
    )
pd.DataFrame(influences).sort_values("max_abs_loo", ascending=False).to_csv(
    O / "off_early_patient_influence.csv", index=False
)
# Group contributions use the original fixed window and patient weights; they
# add to the full mean even when a patient has windows in both groups.
qualified = episodes[(episodes.phase == "OFF") & episodes.eligible_180]
nw = qualified.groupby("patient_id").size().to_dict()
N = len(nw)
selected = data[data.eligible_180 & (data.elapsed_day <= 50)].copy()
classmap = eligible.set_index("window_id").classification.to_dict()
selected["classification"] = selected.window_id.map(classmap)
selected["weight"] = selected.patient_id.map(lambda p: 1 / (N * nw[p]))
selected["weighted_rho"] = selected.rho * selected.weight
parts = (
    selected.groupby(["elapsed_day", "classification"])
    .weighted_rho.sum()
    .unstack(fill_value=0)
    .reindex(
        columns=["prominent_transient", "no_prominent_transient", "valley_unresolved_by_day_90"],
        fill_value=0,
    )
    .rename(
        columns={
            "prominent_transient": "transient_contribution",
            "no_prominent_transient": "no_transient_contribution",
            "valley_unresolved_by_day_90": "unresolved_contribution",
        }
    )
    .reset_index()
)
parts["other_contribution"] = parts.no_transient_contribution + parts.unresolved_contribution
parts["reconstructed_mean"] = (
    parts.transient_contribution + parts.no_transient_contribution + parts.unresolved_contribution
)
parts.to_csv(O / "off_early_group_weighted_contributions.csv", index=False)
ck = torch.load(ROOT / "models/sixstate/pre_refinement.pt", map_location="cpu", weights_only=False)
ids = list(map(int, ck["patient_ids"]))
w = ck["network"]
rawz = ck["condition"].detach().numpy()
rawb = ck["bias"].detach().numpy()
z = 2 * np.tanh(rawz - rawz.mean(0))
b = 3 * np.tanh(rawb - rawb.mean())
drv = []
examples = list(
    eligible[eligible.early_local_peak]
    .sort_values("peak_valley_drop", ascending=False)
    .head(3)
    .window_id
)
for wid in examples:
    c = data[data.window_id == wid].sort_values("elapsed_day")
    pid = int(c.patient_id.iloc[0])
    i = ids.index(pid)
    for r in c[c.elapsed_day <= 100].itertuples():
        x = torch.tensor([r.D, r.E, r.Cbar], dtype=torch.float64, requires_grad=True)
        h = torch.tanh(w["l1.weight"] @ x + w["l1.bias"])
        h = torch.tanh(w["l2.weight"] @ h + w["l2.bias"])
        o = w["l3.weight"] @ h + w["l3.bias"]
        ell = o[0] + b[i] + (o[1:] * torch.tensor(z[i])).sum()
        grad = torch.autograd.grad(ell, x)[0].detach().numpy()
        rho = float((6 * torch.sigmoid(ell)).detach())
        fac = rho * (1 - rho / 6)
        terms = fac * grad * np.array([-r.D / 30, -r.E / 90, 365 * r.D / (r.C + 365) ** 2])

        def eval_offset(dt):
            D = r.D * np.exp(-dt / 30)
            E = r.E * np.exp(-dt / 90)
            C = r.C + 30 * r.D * (-np.expm1(-dt / 30))
            xx = torch.tensor([D, E, C / (C + 365)], dtype=torch.float64)
            hh = torch.tanh(w["l1.weight"] @ xx + w["l1.bias"])
            hh = torch.tanh(w["l2.weight"] @ hh + w["l2.bias"])
            oo = w["l3.weight"] @ hh + w["l3.bias"]
            return float(6 * torch.sigmoid(oo[0] + b[i] + (oo[1:] * torch.tensor(z[i])).sum()))

        fd = (eval_offset(0.001) - eval_offset(-0.001)) / 0.002
        drv.append(
            dict(
                patient_id=pid,
                window_id=wid,
                elapsed_day=r.elapsed_day,
                rho=rho,
                A=r.original_A,
                A_derivative=rho - 0.064 * r.original_A,
                term_D=terms[0],
                term_E=terms[1],
                term_Cbar=terms[2],
                rho_derivative=sum(terms),
                direct_finite_difference=fd,
                derivative_abs_difference=abs(sum(terms) - fd),
            )
        )
d = pd.DataFrame(drv)
if len(d):
    for _, g in d.groupby("window_id"):
        ii = g.index
        d.loc[ii, "finite_difference"] = np.gradient(g.rho, g.elapsed_day)
    d.to_csv(O / "off_network_derivative_components.csv", index=False)
summary = {
    "total_known_off": len(f),
    "eligible_180_windows": len(eligible),
    "eligible_180_patients": int(eligible.patient_id.nunique()),
    "local_peak_eligible": int(eligible.early_local_peak.sum()),
    "transient_eligible": len(positive),
    "transient_patients": int(positive.patient_id.nunique()),
    "transient_loose": int(eligible.sensitivity_loose.sum()),
    "transient_strict": int(eligible.sensitivity_strict.sum()),
    "mixed_patients": mixed,
    "confirmed_and_unresolved_patients": unresolved_patient,
    "transient_peak_within_30day_observation": int(positive.peak_near_obs_30.sum()),
    "transient_overshoot_late": int(positive.overshoot_late.sum()),
    "transient_rebound": int(positive.rebound_after_valley.sum()),
    "examples_autodiff": examples,
    "examples_selection": "largest peak-to-low drops, including windows with an unconfirmed valley, not exclusively confirmed transients",
    "rule": "local peak <=50d followed by confirmed local valley <=90d, separation >=7d and drop >=max(0.05, 10% of window amplitude); diagnostic, not physiological",
    "peak_observation_support": "nearest observed serum androgen in same OFF relative to peak, within 30d",
    "group_decision": "no group-specific symbolic regression unless independent observational support and reproducible classification are established",
}
(O / "off_transient_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
print(json.dumps(summary, indent=2))
baseline = pd.read_csv(O / "population_phase_curves.csv")
check = parts.merge(baseline[baseline.phase == "OFF"], on="elapsed_day")
derr = float(d.derivative_abs_difference.max()) if len(d) else np.nan
recon = float(abs(check.reconstructed_mean - check["mean"]).max())
dist = eligible.classification.value_counts().to_dict()
alldist = f.classification.value_counts().to_dict()
