"""Generate 66-patient outputs from one independently reintegrated checkpoint."""

import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from src import six66 as s

ROOT = Path(__file__).resolve().parents[1]


def windows(f):
    t = f.time.to_numpy(float)
    u = f.u.to_numpy(int)
    y = f.psa.to_numpy(float)
    changes = np.flatnonzero(u[1:] != u[:-1]) + 1
    out = []
    for k in changes:
        if u[k] != 0:
            continue
        ons = changes[(changes > k) & (u[changes] == 1)]
        if not len(ons):
            continue
        on = ons[0]
        future = changes[(changes > on) & (u[changes] == 0)]
        end = min(t[on] + 60, t[future[0]] - 1e-6 if len(future) else t[-1])
        ix = np.flatnonzero((t >= t[k]) & (t <= end) & np.isfinite(y))
        if len(ix) < 3:
            continue
        peaks = [
            j
            for j in range(1, len(ix) - 1)
            if y[ix[j]] >= y[ix[j - 1]] and y[ix[j]] > y[ix[j + 1]] and y[ix[j]] > y[ix[0]]
        ]
        if peaks:
            out.append(
                {
                    "off_start": t[k],
                    "next_on": t[on],
                    "window_end": end,
                    "ix": ix,
                    "peak": ix[max(peaks, key=lambda j: y[ix[j]])],
                }
            )
    return out


def metric(obs, pred, offset):
    ok = np.isfinite(obs)
    y = obs[ok]
    p = pred[ok]
    diff = p - y
    den = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": len(y),
        "MAE": float(np.mean(abs(diff))),
        "logMAE": float(np.mean(abs(np.log(p + offset) - np.log(y + offset)))),
        "RMSE": float(np.sqrt(np.mean(diff**2))),
        "R2": float(1 - np.sum(diff**2) / den) if den > 0 else np.nan,
    }


def run():
    ck = torch.load(ROOT / "models/sixstate/final.pt", map_location="cpu", weights_only=False)
    if ck["updates_completed"] != 2000 or len(ck["patient_ids"]) != 66:
        raise RuntimeError("No fully trained 66-person checkpoint")
    if ck.get("refinement_applied"):
        raise ValueError("Unexpected subject-level refinement in cohort model")
    final_gradient = s.gradcheck(ck)
    s.parameter_gradients(ck)
    (ROOT / "results/sixstate_trajectories").mkdir(exist_ok=True)
    q = s.snapshot(ck, 1.0, True)
    q.to_csv(ROOT / "results/training_vs_high_precision.csv", index=False)
    q2 = s.snapshot(ck, 0.5, False)
    q2.to_csv(ROOT / "results/halfday_vs_high_precision.csv", index=False)
    events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    params = pd.read_csv(ROOT / "results/fitted_parameters.csv").set_index("patient_id")
    zz = params[["z1", "z2", "z3", "z4"]].to_numpy()
    params["near_z_boundary_count"] = (abs(zz) > 1.9).sum(axis=1)
    params["near_bias_boundary"] = abs(params.bias) > 2.85
    mf = np.log(params.mu_m / 0.002) / np.log(0.5 / 0.002)
    sf = np.log((params.S / params.P0) / 0.05) / np.log(20 / 0.05)
    params["near_mu_boundary"] = (mf < 0.02) | (mf > 0.98)
    params["near_S_boundary"] = (sf < 0.02) | (sf > 0.98)
    params.reset_index().to_csv(ROOT / "results/fitted_parameters.csv", index=False)
    (ROOT / "results/shared_parameters.json").write_text(
        json.dumps(
            {
                "tau_q": float(params.tau_q.iloc[0]),
                "alpha": float(params.alpha.iloc[0]),
                "fixed_constants": s.CFG,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    metrics = []
    points = []
    offs = []
    rho = []
    rsummary = []
    sample = []
    state = ck["network"]
    weights = tuple(
        state[k].detach().numpy()
        for k in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
    )
    for pid in s.IDS:
        f = events[events.patient_id == pid].sort_values("time").reset_index(drop=True)
        solpath = ROOT / "results/sixstate_trajectories" / f"patient_{pid:03d}.csv"
        sol = pd.read_csv(solpath)
        times = f.time.to_numpy(float)
        changes = times[np.flatnonzero(f.u.to_numpy()[1:] != f.u.to_numpy()[:-1]) + 1]
        around = np.unique(np.r_[changes - 1e-6, changes + 1e-6])
        around = around[(around > 0) & (around < times[-1])]
        if len(around):
            extras = pd.DataFrame(
                {
                    "time": around,
                    "u": f.u.to_numpy()[np.searchsorted(times, around, side="right") - 1],
                }
            )
            aug = (
                pd.concat([f, extras], ignore_index=True)
                .sort_values("time")
                .reset_index(drop=True)
            )
            par = params.loc[pid]
            arg = {
                "mu": par.mu_m,
                "S": par.S,
                "tau": par.tau_q,
                "alpha": par.alpha,
                "bias": par.bias,
                "z": par[["z1", "z2", "z3", "z4"]].to_numpy(float),
            }
            edges = s.solve(aug, arg, weights, False)
            edges = edges[edges.time.isin(around)]
            sol = (
                pd.concat([sol, edges], ignore_index=True)
                .drop_duplicates("time")
                .sort_values("time")
                .reset_index(drop=True)
            )
        v = sol.set_index("time").loc[times]
        a = f.androgen.to_numpy(float)
        p = f.psa.to_numpy(float)
        aa = v.A.to_numpy()
        pp = v.P.to_numpy()
        ma = metric(a, aa, 0.3)
        mp = metric(p, pp, 0.1)
        lo = np.isfinite(p) & (p < 2)
        g0 = 2 * float(f.androgen.iloc[0]) / (10 + float(f.androgen.iloc[0]))
        sol["H"] = 0.15 + 0.85 * sol.G / (sol.G + g0)
        sol["PSA_background_target"] = sol.background_PSA_rate / 0.25
        sol["PSA_state_target"] = sol.state_PSA_rate / 0.25
        sol["PSA_total_target"] = sol.PSA_background_target + sol.PSA_state_target
        sol["date"] = (
            pd.to_datetime(f.date.iloc[0]) + pd.to_timedelta(sol.time, unit="D")
        ).dt.strftime("%Y-%m-%d")
        sol.insert(0, "patient_id", pid)
        sol.to_csv(solpath, index=False)
        wins = windows(f)
        early = []
        for j, w in enumerate(wins):
            ix = w["ix"]
            pk = w["peak"]
            imax = ix[np.argmax(pp[ix])]
            qoff = sol[(sol.time >= w["off_start"]) & (sol.time < w["next_on"])]
            late = np.flatnonzero(
                (times >= w["off_start"] + 0.5 * (w["next_on"] - w["off_start"]))
                & (times < w["next_on"])
                & np.isfinite(a)
            )
            av = np.flatnonzero(
                (times >= w["off_start"]) & (times < w["next_on"]) & np.isfinite(a)
            )
            startstate = sol.set_index("time").loc[w["off_start"]]
            endstate = sol.set_index("time").loc[w["next_on"]]
            rise = min(30.0, w["next_on"] - w["off_start"])
            rho30 = float(np.interp(w["off_start"] + rise, sol.time, sol.rho))
            e = {
                "patient_id": pid,
                "window": j + 1,
                "off_start": w["off_start"],
                "next_on": w["next_on"],
                "window_end": w["window_end"],
                "off_start_date": str(
                    (pd.Timestamp(f.date.iloc[0]) + pd.Timedelta(days=w["off_start"])).date()
                ),
                "off_end_date": str(
                    (pd.Timestamp(f.date.iloc[0]) + pd.Timedelta(days=w["next_on"])).date()
                ),
                "observed_peak_date": f.date.iloc[pk],
                "observed_peak": float(p[pk]),
                "model_on_observed_peak_date": float(pp[pk]),
                "peak_ratio": float(pp[pk] / p[pk]),
                "peak_date_error_days": float(times[imax] - times[pk]),
                "PSA_observation_count": len(ix),
                "A_observation_count": len(av),
                "observed_A_change": float(a[av[-1]] - a[av[0]]) if len(av) >= 2 else np.nan,
                "late_A_count": len(late),
                "late_A_MAE": float(np.mean(abs(aa[late] - a[late])))
                if len(late) >= 2
                else np.nan,
                "rho_mean_sampled": float(qoff.rho.mean()),
                "rho_max": float(qoff.rho.max()),
                "rho_initial_30day_slope": float((rho30 - startstate.rho) / rise)
                if rise > 0
                else np.nan,
                "A_off_start": float(startstate.A),
                "A_off_end": float(endstate.A),
                "A_model_recovery": float(endstate.A - startstate.A),
                "q_off_start": float(startstate.q),
                "q_off_end": float(endstate.q),
                "X_off_start": float(startstate.X),
                "X_off_end": float(endstate.X),
                "G_off_start": float(startstate.G),
                "G_off_end": float(endstate.G),
                "Cbar_off_start": float(startstate.C_bar),
                "Cbar_off_end": float(endstate.C_bar),
            }
            offs.append(e)
            early.append(e)
        metrics.append(
            {
                "patient_id": pid,
                **{f"A_{k}": v for k, v in ma.items()},
                **{f"PSA_{k}": v for k, v in mp.items()},
                "low_PSA_MAE": float(np.mean(abs(pp[lo] - p[lo]))) if lo.any() else np.nan,
                "low_PSA_logMAE": float(np.mean(abs(np.log(pp[lo] + 0.1) - np.log(p[lo] + 0.1))))
                if lo.any()
                else np.nan,
                "off_windows": len(wins),
                "early_peak_ratio_median": float(np.median([e["peak_ratio"] for e in early[:2]]))
                if early
                else np.nan,
            }
        )
        for typ, y, pred in [("androgen", a, aa), ("PSA", p, pp)]:
            for i in np.flatnonzero(np.isfinite(y)):
                points.append(
                    {
                        "patient_id": pid,
                        "date": f.date.iloc[i],
                        "time": times[i],
                        "analyte": typ,
                        "observed": y[i],
                        "simulated": pred[i],
                        "measurement_floor": np.nan,
                        "u": f.u.iloc[i],
                        "cycle_index": f.cycle.iloc[i],
                        "source_file": f.source_file.iloc[i],
                        "source_rowid": f.source_rows.iloc[i],
                        "model_version": "sixstate_66_v1",
                    }
                )
        sol["cycle_index"] = f.cycle.to_numpy()[
            np.maximum(0, np.searchsorted(times, sol.time.to_numpy(float), side="right") - 1)
        ]
        sol.to_csv(solpath, index=False)
        rho.append(
            sol[
                [
                    "patient_id",
                    "date",
                    "time",
                    "u",
                    "cycle_index",
                    "D",
                    "E",
                    "C_bar",
                    "rho",
                    "rho_shared",
                    "delta_rho",
                ]
            ]
        )
        sample.append(
            sol[
                ["patient_id", "time", "u", "D", "E", "C_bar", "f0", "f1", "f2", "f3", "f4", "rho"]
            ]
        )
        summary = {
            "patient_id": pid,
            "rho_min": float(sol.rho.min()),
            "rho_max": float(sol.rho.max()),
            "rho_q25": float(sol.rho.quantile(0.25)),
            "rho_median": float(sol.rho.median()),
            "rho_q75": float(sol.rho.quantile(0.75)),
            "rho_range": float(sol.rho.max() - sol.rho.min()),
            "delta_rho_rms_sampled": float(np.sqrt(np.mean(sol.delta_rho.to_numpy() ** 2))),
            "delta_rho_range": float(sol.delta_rho.max() - sol.delta_rho.min()),
        }
        for u, name in [(1, "ON"), (0, "OFF")]:
            x = sol[sol.u == u].rho
            summary[f"rho_{name}_mean_sampled"] = float(x.mean()) if len(x) else np.nan
            summary[f"rho_{name}_n"] = len(x)
            dt = np.diff(sol.time.to_numpy(float))
            rhov = sol.rho.to_numpy(float)
            mask = sol.u.to_numpy()[:-1] == u
            duration = float(dt[mask].sum())
            summary[f"rho_{name}_mean_timeweighted"] = (
                float(np.sum(dt[mask] * (rhov[:-1][mask] + rhov[1:][mask]) / 2) / duration)
                if duration > 0
                else np.nan
            )
            summary[f"{name}_days"] = duration
        rsummary.append(summary)
    met = pd.DataFrame(metrics)
    ob = pd.DataFrame(points)
    off = pd.DataFrame(offs)
    rs = pd.DataFrame(rsummary)
    episode = off.groupby("patient_id", as_index=False).agg(
        off_window_count=("window", "count"),
        mean_initial_rho_slope=("rho_initial_30day_slope", "mean"),
        mean_observed_A_change=("observed_A_change", "mean"),
    )
    rs = rs.merge(episode, on="patient_id", how="left")
    met.to_csv(ROOT / "results/patient_fit_metrics.csv", index=False)
    ob.to_csv(ROOT / "results/observation_fit_long.csv", index=False)
    off.to_csv(ROOT / "results/off_window_metrics.csv", index=False)
    rs.to_csv(ROOT / "results/patient_level_rho_summary.csv", index=False)
    rt = pd.concat(rho, ignore_index=True)
    rt.to_csv(ROOT / "results/rho_timecourse.csv", index=False)
    pd.concat(sample).to_csv(ROOT / "results/shared_function_samples.csv", index=False)
    params[["z1", "z2", "z3", "z4", "bias", "mu_m", "S"]].describe().T.to_csv(
        ROOT / "results/patient_condition_summary.csv"
    )
    for typ in ["androgen", "PSA"]:
        ob[ob.analyte == typ].to_csv(
            ROOT / "results" / f"fig5_source_observed_{typ}.csv", index=False
        )
    met.to_csv(ROOT / "results/fig5_source_patient_errors.csv", index=False)
    rs.to_csv(ROOT / "results/fig5_source_ON_OFF.csv", index=False)
    off.to_csv(ROOT / "results/fig5_source_off_windows.csv", index=False)
    rec = (
        off.dropna(subset=["observed_A_change"])
        .groupby("patient_id", as_index=False)
        .agg(
            observed_A_change=("observed_A_change", "mean"),
            rho_mean=("rho_mean_sampled", "mean"),
            windows=("window", "count"),
        )
    )
    rec.to_csv(ROOT / "results/fig5_source_recovery.csv", index=False)
    if len(rec) >= 3 and rec.rho_mean.nunique() > 1:
        slope, intercept = np.polyfit(rec.rho_mean, rec.observed_A_change, 1)
        line = np.linspace(rec.rho_mean.min(), rec.rho_mean.max(), 100)
        den = np.sum((rec.observed_A_change - rec.observed_A_change.mean()) ** 2)
        r2 = (
            float(
                1 - np.sum((rec.observed_A_change - (slope * rec.rho_mean + intercept)) ** 2) / den
            )
            if den > 0
            else np.nan
        )
        pd.DataFrame(
            {
                "rho_mean": line,
                "regression_y": slope * line + intercept,
                "slope": slope,
                "intercept": intercept,
                "descriptive_R2": r2,
                "patient_count": len(rec),
            }
        ).to_csv(ROOT / "results/fig5_source_regression.csv", index=False)
    else:
        pd.DataFrame(
            columns=[
                "rho_mean",
                "regression_y",
                "slope",
                "intercept",
                "descriptive_R2",
                "patient_count",
            ]
        ).to_csv(ROOT / "results/fig5_source_regression.csv", index=False)
    cohort = pd.read_csv(ROOT / "results/cohort_manifest.csv")
    counts = off.groupby("patient_id").size()
    cohort["confirmed_OFF_windows"] = cohort.patient_id.map(counts).fillna(0).astype(int)
    cohort["OFF_window_status"] = np.where(
        ~cohort.included,
        "not included",
        np.where(
            cohort.confirmed_OFF_windows > 0,
            "confirmed",
            "no window meets documented peak and observation rules",
        ),
    )
    cohort.to_csv(ROOT / "results/cohort_manifest.csv", index=False)
    summary = {
        "patients": len(met),
        "updates": ck["updates_completed"],
        "selected_epoch": ck["selected_epoch"],
        "A_MAE_median": float(met.A_MAE.median()),
        "A_logMAE_median": float(met.A_logMAE.median()),
        "PSA_MAE_median": float(met.PSA_MAE.median()),
        "PSA_logMAE_median": float(met.PSA_logMAE.median()),
        "rho_ON_patient_median": float(rs.rho_ON_mean_timeweighted.median()),
        "rho_OFF_patient_median": float(rs.rho_OFF_mean_timeweighted.median()),
        "rho_lower_fraction_samples": float((rt.rho < 0.06).mean()),
        "rho_upper_fraction_samples": float((rt.rho > 5.94).mean()),
        "condition_min": float(zz.min()),
        "condition_max": float(zz.max()),
        "near_z_components": int((abs(zz) > 1.9).sum()),
        "near_S_patients": int(params.near_S_boundary.sum()),
        "max_training_vs_adaptive_A": float(q.A_log_difference.max()),
        "max_training_vs_adaptive_P": float(q.P_log_difference.max()),
        "final_PSA_gradient_abs_error": max(x["abs_error"] for x in final_gradient),
        "off_windows": len(off),
    }
    (ROOT / "results/sixstate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary
