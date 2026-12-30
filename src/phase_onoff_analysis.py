"""Source dynamics aligned to recorded switches in treatment status."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar, minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase_onoff"
OUT.mkdir(parents=True, exist_ok=True)
T = 180.0
FLAT = 0.02
CK = ROOT / "models" / "sixstate" / "pre_refinement.pt"
EVENTS = ROOT / "results" / "sixstate_audit" / "canonical_events.csv"
ck = torch.load(CK, map_location="cpu", weights_only=False)
assert ck["epoch"] == 2000, ck["epoch"]
ids = list(map(int, ck["patient_ids"]))
assert len(ids) == 66
state = ck["network"]
W = [
    state[x].detach().cpu().numpy()
    for x in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
]
rawz = ck["condition"].detach().cpu().numpy()
rawb = ck["bias"].detach().cpu().numpy()
z = 2 * np.tanh(rawz - rawz.mean(axis=0))
b = 3 * np.tanh(rawb - rawb.mean())


def rate(d, e, c, i):
    v = np.column_stack((d, e, c / (c + 365)))
    w1, b1, w2, b2, w3, b3 = W
    f = np.tanh(np.tanh(v @ w1.T + b1) @ w2.T + b2) @ w3.T + b3
    return 6 * expit(f[:, 0] + b[i] + f[:, 1:] @ z[i])


ev = pd.read_csv(EVENTS)
ev = ev[ev.used_for_model == 1].copy()
ev["date"] = pd.to_datetime(ev["date"])
assert set(ev.patient_id.unique()) == set(ids)
rows = []
curves = []
features = []
checks = []
for i, pid in enumerate(ids):
    e = ev[ev.patient_id == pid].sort_values("time").reset_index(drop=True)
    tr = pd.read_csv(
        ROOT / "results" / "primary_trajectories" / f"patient_{pid:03d}.csv"
    ).sort_values("time")
    tt = tr.time.to_numpy(float)
    sw = np.r_[0, np.flatnonzero(np.diff(e.u.to_numpy()) != 0) + 1]
    for n, k in enumerate(sw):
        start = float(e.time.iloc[k])
        end = float(e.time.iloc[sw[n + 1]]) if n + 1 < len(sw) else float(e.time.iloc[-1])
        duration = end - start
        known = n > 0
        censored = n == len(sw) - 1
        phase = "ON" if int(e.u.iloc[k]) else "OFF"
        wid = f"{pid:03d}_{n:02d}_{phase}"
        match = np.flatnonzero(np.isclose(tt, start, atol=1e-9, rtol=0))
        assert len(match) == 1, (pid, start, len(match))
        row = tr.iloc[match[0]]
        d0, e0, c0 = [float(row[x]) for x in ("D", "E", "C")]
        cycle = int(e.cycle.iloc[k])
        eligible = known and duration >= T
        rows.append(
            dict(
                patient_id=pid,
                window_id=wid,
                cycle_id=cycle,
                episode_index=n,
                phase=phase,
                start_date=e.date.iloc[k].strftime("%Y-%m-%d"),
                start_time=start,
                end_time=end,
                end_date=(e.date.iloc[sw[n + 1]] if not censored else e.date.iloc[-1]).strftime(
                    "%Y-%m-%d"
                ),
                duration_days=duration,
                left_switch_unknown=not known,
                right_censored=censored,
                eligible_180=eligible,
                reason=(
                    "initial_switch_unknown"
                    if not known
                    else ("shorter_than_180" if duration < T else "eligible")
                ),
            )
        )
        if not known or duration <= 0:
            continue
        s = np.unique(
            np.r_[[0, 0.25, 0.5, 1, 2, 4, 7], np.arange(0, min(duration, T) + 1), min(duration, T)]
        )
        s = s[s <= min(duration, T)]
        u = int(phase == "ON")
        td = 1.0 if u else 30.0
        D = u + (d0 - u) * np.exp(-s / td)
        E = u + (e0 - u) * np.exp(-s / 90)
        C = c0 + u * s + (d0 - u) * td * (-np.expm1(-s / td))
        rr = rate(D, E, C, i)
        a = np.interp(start + s, tt, tr.A)
        obs = e[
            (e.time >= start) & (e.time <= min(start + T, end)) & e.androgen.notna()
        ].time.to_numpy(float)
        nearest = (
            np.min(abs((start + s)[:, None] - obs[None, :]), axis=1)
            if len(obs)
            else np.full(len(s), np.nan)
        )
        for j in range(len(s)):
            curves.append(
                dict(
                    patient_id=pid,
                    window_id=wid,
                    cycle_id=cycle,
                    phase=phase,
                    elapsed_day=s[j],
                    absolute_time=start + s[j],
                    D=D[j],
                    E=E[j],
                    C=C[j],
                    Cbar=C[j] / (C[j] + 365),
                    rho=rr[j],
                    original_A=a[j],
                    right_censored=censored,
                    duration_days=duration,
                    eligible_180=eligible,
                    nearest_A_obs_days=nearest[j],
                    observational_support="within_30d_A"
                    if nearest[j] <= 30
                    else ("outside_30d_A" if len(obs) else "no_A_observation"),
                )
            )
        exact = np.isin(start + s, tt)
        old = np.interp(start + s[exact], tt, tr.rho)
        checks.append(
            dict(
                patient_id=pid,
                window_id=wid,
                start_rho_difference=float(rr[0] - row.rho),
                matched_grid_max_abs_difference=float(np.max(abs(rr[exact] - old))),
            )
        )
        if not eligible:
            continue
        R = np.interp(np.arange(181), s, rr)
        amp = float(np.max(abs(rr - rr[0])))
        endchange = float(R[-1] - R[0])
        last = float(R[-1] - R[150])
        dif = np.diff(R)
        tol = max(amp * 1e-4, 1e-9)
        hasup = np.any(dif > tol)
        hasdown = np.any(dif < -tol)
        # A stable late-30-day window is a finite-window descriptive criterion,
        # not evidence that an asymptotic plateau has been identified.
        late_stable = bool(amp > FLAT and abs(last) <= 0.05 * amp)
        half = (
            np.flatnonzero((R - R[0]) * np.sign(endchange) >= 0.5 * abs(endchange))
            if amp > FLAT and abs(endchange) > 0.1 * amp and not (hasup and hasdown)
            else []
        )
        features.append(
            dict(
                patient_id=pid,
                window_id=wid,
                cycle_id=cycle,
                phase=phase,
                start_date=e.date.iloc[k].strftime("%Y-%m-%d"),
                right_censored=censored,
                duration_days=duration,
                rho_start=R[0],
                rho_mean_0_30=np.trapezoid(R[:31], dx=1) / 30,
                rho_mean_150_180=np.trapezoid(R[150:], dx=1) / 30,
                rho_180=R[-1],
                rho_min=float(rr.min()),
                rho_max=float(rr.max()),
                max_day=float(s[np.argmax(rr)]),
                amplitude=amp,
                change_0_30=R[30] - R[0],
                change_150_180=last,
                change_0_180=endchange,
                flat=amp <= FLAT,
                nonmonotonic=bool(hasup and hasdown),
                late_stable=late_stable,
                half_time=float(half[0]) if len(half) else np.nan,
                A_obs_count=len(obs),
                max_A_obs_gap=float(np.max(np.diff(obs))) if len(obs) > 1 else np.nan,
            )
        )

manifest = pd.DataFrame(rows)
long = pd.DataFrame(curves)
feat = pd.DataFrame(features)
qc = pd.DataFrame(checks)
assert qc.start_rho_difference.abs().max() < 1e-8, qc.start_rho_difference.abs().max()
manifest.to_csv(OUT / "phase_episode_manifest.csv", index=False)
long.to_csv(OUT / "phase_rate_long.csv", index=False)
feat.to_csv(OUT / "phase_features.csv", index=False)
qc.to_csv(OUT / "phase_switch_check.csv", index=False)
# Neural endpoints are fixed. Each patient has equal weight in the phase-specific time scale.
fitrows = []
per = []
transfer = []
figurefits = []
for phase in ("ON", "OFF"):
    f = feat[feat.phase == phase].copy()
    sub = long[(long.phase == phase) & long.eligible_180]
    groups = []
    for r in f.itertuples():
        c = sub[sub.window_id == r.window_id]
        t = c.elapsed_day.to_numpy(float)
        y = c.rho.to_numpy(float)
        groups.append((r, t, y))
    counts = f.groupby("patient_id").size().to_dict()
    weights = np.array([1 / counts[g[0].patient_id] for g in groups])
    weights /= weights.sum()

    def pred(y, t, family, tau, p=1.0):
        v = (
            t / 180
            if family == "linear"
            else -np.expm1(-((t / tau) ** p)) / (-np.expm1(-((180 / tau) ** p)))
        )
        return y[0] + (y[-1] - y[0]) * v

    def objective(logtau):
        return sum(
            w * np.trapezoid((pred(y, t, "exponential", np.exp(logtau)) - y) ** 2, t) / 180
            for w, (r, t, y) in zip(weights, groups)
        )

    opt = minimize_scalar(
        objective, bounds=(np.log(0.5), np.log(2000)), method="bounded", options={"xatol": 1e-10}
    )
    tau = float(np.exp(opt.x))

    def objective_power(x):
        ta, pp = np.exp(x)
        return sum(
            w * np.trapezoid((pred(y, t, "power_exponential", ta, pp) - y) ** 2, t) / 180
            for w, (r, t, y) in zip(weights, groups)
        )

    # A third shared-shape family is warranted by observed within-window
    # changes of direction / delayed response; not an open search.
    powerfit = minimize(
        objective_power,
        [np.log(tau), 0.0],
        method="L-BFGS-B",
        bounds=[(np.log(0.5), np.log(2000)), (np.log(0.25), np.log(4.0))],
        options={"maxiter": 300, "ftol": 1e-12},
    )
    power_tau, power_p = np.exp(powerfit.x)
    for family in ("linear", "exponential", "power_exponential"):
        fit_tau = power_tau if family == "power_exponential" else tau
        fit_p = power_p if family == "power_exponential" else 1.0
        records = []
        for r, t, y in groups:
            yh = pred(y, t, family, fit_tau, fit_p)
            err = yh - y
            rmse = np.sqrt(np.trapezoid(err**2, t) / 180)
            normalized = rmse / r.amplitude if not r.flat else np.nan
            # Fixed filter A' = rho - 0.064 A, same starting A. A is checked
            # via exact piecewise-linear-source convolution to avoid a new fit.
            c = sub[sub.window_id == r.window_id]
            a0 = float(c.original_A.iloc[0])
            lam = 0.064
            decay = np.exp(-lam)
            aa = a0
            ah = a0
            diffs = []
            for j in range(len(t) - 1):
                dt = t[j + 1] - t[j]
                decay = np.exp(-lam * dt)
                k0 = -np.expm1(-lam * dt) / lam
                k1 = 1 / lam - k0 / (lam * dt)
                aa = aa * decay + y[j] * k0 + (y[j + 1] - y[j]) * k1
                ah = ah * decay + yh[j] * k0 + (yh[j + 1] - yh[j]) * k1
                diffs.append(ah - aa)
            late = t >= 150
            records.append(
                dict(
                    patient_id=r.patient_id,
                    window_id=r.window_id,
                    cycle_id=r.cycle_id,
                    phase=phase,
                    family=family,
                    mae=float(np.trapezoid(abs(err), t) / 180),
                    rmse=float(rmse),
                    normalized_rmse=normalized,
                    max_bias=float(yh.max() - y.max()),
                    late_mean_bias=float(np.trapezoid(err[late], t[late]) / 30),
                    internal_rmse=float(rmse),
                )
            )
            transfer.append(
                dict(
                    patient_id=r.patient_id,
                    window_id=r.window_id,
                    phase=phase,
                    family=family,
                    A_difference_day180=diffs[-1],
                    A_difference_rmse=float(
                        np.sqrt(np.trapezoid(np.r_[0.0, diffs] ** 2, t) / 180)
                    ),
                )
            )
        table = pd.DataFrame(records)
        patient = table.groupby("patient_id")[
            ["mae", "rmse", "normalized_rmse", "internal_rmse"]
        ].median()
        nrm = patient.normalized_rmse.dropna()
        med = float(nrm.median()) if len(nrm) else np.nan
        p90 = float(nrm.quantile(0.9)) if len(nrm) else np.nan
        # Prespecified conservative display criterion, not physiological proof.
        boundary = bool(
            family != "linear"
            and (
                fit_tau < 0.505
                or fit_tau > 1999
                or (family == "power_exponential" and (fit_p < 0.251 or fit_p > 3.99))
            )
        )
        accepted = bool(len(nrm) >= 5 and med <= 0.15 and p90 <= 0.30 and not boundary)
        fitrows.append(
            dict(
                phase=phase,
                family=family,
                formula="rho0+(rho180-rho0)*s/180"
                if family == "linear"
                else "rho0+(rho180-rho0)*(1-exp(-(s/tau)^p))/(1-exp(-(180/tau)^p))",
                tau_days=fit_tau if family != "linear" else np.nan,
                p=fit_p if family != "linear" else np.nan,
                at_tau_bound=boundary,
                shared_estimated_parameters={
                    "linear": 0,
                    "exponential": 1,
                    "power_exponential": 2,
                }[family],
                per_window_estimated_parameters=0,
                extracted_endpoints_per_window=2,
                windows=len(f),
                patients=len(patient),
                patient_normalized_rmse_median=med,
                patient_normalized_rmse_p90=p90,
                patient_rmse_median=patient.rmse.median(),
                patient_mae_median=patient.mae.median(),
                passes_display_criterion=accepted,
                optimizer_success=bool(powerfit.success)
                if family == "power_exponential"
                else (bool(opt.success) if family == "exponential" else True),
                initialization=(
                    "tau from scalar solution; p=1"
                    if family == "power_exponential"
                    else "bounded scalar search"
                    if family == "exponential"
                    else "not applicable"
                ),
                optimizer=(
                    "L-BFGS-B in log coordinates; 0.5<=tau<=2000 days, 0.25<=p<=4"
                    if family == "power_exponential"
                    else "bounded scalar minimization; 0.5<=tau<=2000 days"
                    if family == "exponential"
                    else "none"
                ),
            )
        )
        per.extend(records)
        if accepted:
            for t in range(181):
                figurefits.append(
                    dict(
                        phase=phase,
                        elapsed_day=t,
                        family=family,
                        fit_normalized=(
                            t / 180
                            if family == "linear"
                            else -np.expm1(-((t / fit_tau) ** fit_p))
                            / (-np.expm1(-((180 / fit_tau) ** fit_p)))
                        ),
                    )
                )
pd.DataFrame(fitrows).to_csv(OUT / "phase_candidate_fits.csv", index=False)
pd.DataFrame(per).to_csv(OUT / "phase_candidate_episode_errors.csv", index=False)
pd.DataFrame(transfer).to_csv(OUT / "phase_A_transfer_check.csv", index=False)
pd.DataFrame(figurefits, columns=["phase", "elapsed_day", "family", "fit_normalized"]).to_csv(
    OUT / "figure_phase_fit.csv", index=False
)
# Figure uses earliest eligible episode per patient and phase.
earliest = feat.sort_values(["patient_id", "phase", "start_date"]).drop_duplicates(
    ["patient_id", "phase"]
)
ids_win = set(earliest.window_id)
fig = (
    long[long.window_id.isin(ids_win)]
    .copy()
    .merge(
        feat[["window_id", "rho_start", "amplitude", "flat"]],
        on="window_id",
        validate="many_to_one",
    )
)
fig["normalized"] = np.where(fig.flat, np.nan, (fig.rho - fig.rho_start) / fig.amplitude)
assert fig.normalized.dropna().abs().max() <= 1 + 1e-10, (
    "normalization grid differs from amplitude grid"
)
fig[
    [
        "patient_id",
        "window_id",
        "cycle_id",
        "phase",
        "elapsed_day",
        "rho",
        "normalized",
        "right_censored",
        "duration_days",
    ]
].to_csv(OUT / "figure_phase_long.csv", index=False)
fpatient = (
    feat.groupby(["patient_id", "phase"])
    .agg(
        n_windows=("window_id", "size"),
        median_amplitude=("amplitude", "median"),
        median_start=("rho_start", "median"),
        median_late=("rho_mean_150_180", "median"),
        n_flat=("flat", "sum"),
        n_nonmonotonic=("nonmonotonic", "sum"),
    )
    .reset_index()
)
fpatient.to_csv(OUT / "phase_patient_summary.csv", index=False)
# Episode indices follow the chronological order of recorded OFF transitions.
pairs = []
for pid, g in (
    manifest[(manifest.phase == "OFF") & ~manifest.left_switch_unknown]
    .sort_values("start_time")
    .groupby("patient_id")
):
    if len(g) < 2:
        continue
    a, c = g.iloc[:2].itertuples(index=False)
    fa = feat[feat.window_id == a.window_id]
    fb = feat[feat.window_id == c.window_id]
    if len(fa) and len(fb):
        x, y = fa.iloc[0], fb.iloc[0]
        pairs.append(
            dict(
                patient_id=pid,
                first_window=a.window_id,
                second_window=c.window_id,
                first_cycle=a.cycle_id,
                second_cycle=c.cycle_id,
                first_amplitude=x.amplitude,
                second_amplitude=y.amplitude,
                delta_amplitude=y.amplitude - x.amplitude,
                first_early=x.change_0_30,
                second_early=y.change_0_30,
                first_late=x.rho_mean_150_180,
                second_late=y.rho_mean_150_180,
                delta_late=y.rho_mean_150_180 - x.rho_mean_150_180,
            )
        )
pd.DataFrame(pairs).to_csv(OUT / "phase_pair_changes.csv", index=False)
summary = {
    "checkpoint": str(CK.relative_to(ROOT)),
    "checkpoint_sha256": hashlib.sha256(CK.read_bytes()).hexdigest(),
    "epoch": int(ck["epoch"]),
    "conditions_centered_on_all_66": True,
    "trajectory_network_start_max_abs_difference": float(qc.start_rho_difference.abs().max()),
    "phase_episode_counts": manifest.groupby("phase").size().to_dict(),
    "left_unknown_counts": manifest.groupby("phase").left_switch_unknown.sum().to_dict(),
    "right_censored_counts": manifest.groupby("phase").right_censored.sum().to_dict(),
    "eligible_windows": feat.groupby("phase").size().to_dict(),
    "eligible_patients": feat.groupby("phase").patient_id.nunique().to_dict(),
    "flat_windows": feat.groupby("phase").flat.sum().to_dict(),
    "nonmonotonic_windows": feat.groupby("phase").nonmonotonic.sum().to_dict(),
    "late_stable_windows_not_asymptotic": feat.groupby("phase").late_stable.sum().to_dict(),
    "paired_actual_first_second_OFF": len(pairs),
    "flat_threshold": FLAT,
    "display_criterion": "patient median normalized RMSE <= 0.15 and patient 90th percentile <= 0.30; exclude near-flat episodes; >=5 patients; fitted tau must not hit optimizer boundary",
    "candidates": "fixed endpoint linear, exponential, and stretched exponential; one shared tau per phase, plus one p for stretched form; endpoint values extracted",
    "weighting": "equal patient, equal episodes within patient, trapezoidal time integration on sub-daily and daily grid; endpoint source values extracted, not optimized",
    "left_and_right_censoring": "first episode start unknown excluded; recorded switch with at least 180 days eligible even when right-censored after 180 days",
    "actual_obs_support": "distance to nearest serum A in given phase (not independent direct rho observations)",
}
(OUT / "phase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
inputs = [CK, ROOT / "models" / "sixstate" / "epoch_2000.pt", EVENTS] + [
    ROOT / "results" / "primary_trajectories" / f"patient_{p:03d}.csv" for p in ids
]
pd.DataFrame(
    [
        {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in inputs
    ]
).to_csv(OUT / "source_hashes.csv", index=False)
print(json.dumps(summary, indent=2))
print(pd.DataFrame(fitrows).to_string(index=False))
