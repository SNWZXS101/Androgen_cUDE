"""DOP853 evaluation of the recalibrated models."""

import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import six66 as s
from train_full import LinearSource, integrate_var, integrate_androgen

OUT = ROOT / "results/robustness_and_benchmarks"


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {
        "n": int(len(x)),
        "median": float(np.median(x)) if len(x) else None,
        "q1": float(np.quantile(x, 0.25)) if len(x) else None,
        "q3": float(np.quantile(x, 0.75)) if len(x) else None,
        "max": float(np.max(x)) if len(x) else None,
        "negative": int((x < 0).sum()),
        "positive": int((x > 0).sum()),
        "zero": int((x == 0).sum()),
    }


def evaluate(checkpoint, label=None):
    started = time.monotonic()
    checkpoint = Path(checkpoint).resolve()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    model = cfg.get("model", "joint")
    lam = float(cfg.get("lambda_A", 0.064))
    seed = cfg.get("seed", s.CFG["seed"])
    if ck.get("patient_ids", cfg.get("patients", s.IDS)) != s.IDS:
        raise ValueError("checkpoint patient ordering mismatch")
    name = label or checkpoint.stem.removesuffix("_best")
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    frames, b, net, z, bi, m, scale, tau, alpha = s.setup()
    if model == "linear":
        net = LinearSource()
    net.load_state_dict(ck["network"])
    for value, key in (
        (z, "condition"),
        (bi, "bias"),
        (m, "mu"),
        (scale, "scale"),
        (tau, "tau"),
        (alpha, "alpha"),
    ):
        value.data.copy_(ck[key])
    zz, bb, mm, SS, tt, aa = [v.detach().numpy() for v in s.phys(b, z, bi, m, scale, tau, alpha)]
    pd.DataFrame(
        [
            {
                "patient_id": pid,
                "bias": float(bb[i]),
                **{f"z{k + 1}": float(zz[i, k]) for k in range(4)},
                "mu": float(mm[i]) if model != "aonly" else np.nan,
                "S": float(SS[i]) if model != "aonly" else np.nan,
                "tau_q": float(tt) if model != "aonly" else np.nan,
                "alpha": float(aa) if model != "aonly" else np.nan,
            }
            for i, pid in enumerate(s.IDS)
        ]
    ).to_csv(target / "patient_parameters.csv", index=False)
    # Boundary proximity is a numerical diagnostic, not biological identifiability.
    sigmoid = lambda x: torch.sigmoid(x).detach().numpy()
    mu_pos = sigmoid(m)
    scale_pos = sigmoid(scale)
    tau_pos = float(sigmoid(tau))
    alpha_pos = float(sigmoid(alpha))
    diagnostics = []
    for i, pid in enumerate(s.IDS):
        diagnostics.append(
            {
                "patient_id": pid,
                "z_components_near_bound_1pct": int((np.abs(zz[i]) >= 1.98).sum())
                if model != "linear"
                else 0,
                "bias_near_bound_1pct": bool(abs(bb[i]) >= 2.97),
                "mu_near_lower_1pct": bool(mu_pos[i] <= 0.01) if model != "aonly" else np.nan,
                "mu_near_upper_1pct": bool(mu_pos[i] >= 0.99) if model != "aonly" else np.nan,
                "S_ratio_near_lower_1pct": bool(scale_pos[i] <= 0.01)
                if model != "aonly"
                else np.nan,
                "S_ratio_near_upper_1pct": bool(scale_pos[i] >= 0.99)
                if model != "aonly"
                else np.nan,
            }
        )
    pd.DataFrame(diagnostics).to_csv(target / "parameter_boundary_diagnostics.csv", index=False)
    weights = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}

    def rate(pid_idx, D, E, C):
        arr = np.stack(np.broadcast_arrays(D, E, C / (C + 365)), axis=-1)
        if model == "linear":
            h = weights["coeff"][0] + arr @ weights["coeff"][1:] + bb[pid_idx]
        else:
            F = np.tanh(arr @ weights["l1.weight"].T + weights["l1.bias"])
            F = np.tanh(F @ weights["l2.weight"].T + weights["l2.bias"])
            F = F @ weights["l3.weight"].T + weights["l3.bias"]
            h = F[..., 0] + bb[pid_idx] + F[..., 1:] @ zz[pid_idx]
        return 6 * expit(h)

    def hist(t, start, u, d0, e0, c0):
        dt = t - start
        td = 1.0 if u else 30.0
        return (
            u + (d0 - u) * np.exp(-dt / td),
            u + (e0 - u) * np.exp(-dt / 90.0),
            c0 + u * dt + (d0 - u) * td * (-np.expm1(-dt / td)),
        )

    def solve_patient(i, frame):
        times = frame.time.to_numpy(float)
        us = frame.u.to_numpy(int)
        a0 = float(frame.androgen.iloc[0])
        p0 = float(frame.psa.iloc[0])
        g0 = 2 * a0 / (10 + a0)
        d = e = float(us[0])
        c = 0.0
        y = np.array([a0] if model == "aonly" else [a0, a0 / 2, 1.0, p0])
        switch = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]
        requested = np.unique(np.r_[times, np.arange(0, times[-1] + 1.0)])
        requested = requested[requested <= times[-1]]
        rows = []
        for si, k in enumerate(switch):
            start = times[k]
            end = times[switch[si + 1]] if si + 1 < len(switch) else times[-1]
            u = int(us[k])
            d0, e0, c0 = d, e, c

            def rhs(t, y):
                D, E, C = hist(t, start, u, d0, e0, c0)
                rho = float(rate(i, D, E, C))
                A = y[0]
                if model == "aonly":
                    return [rho - lam * A]
                q, X, P = y[1:]
                G = s.numpy_growth(A, q, 10 * (1 - aa * C / (C + 365)))
                H = 0.15 + 0.85 * G / (G + g0)
                return [
                    rho - lam * A,
                    (A / 2 - q) / tt,
                    (mm[i] * G - 0.0039 - 0.013 * X) * X,
                    0.25 * (SS[i] * (0.05 * A / a0 + 0.95 * X * H / 0.575) - P),
                ]

            selected = requested[
                (requested >= start)
                & ((requested < end) if si + 1 < len(switch) else (requested <= end))
            ]
            grid = np.unique(np.r_[start, selected, end])
            if end > start:
                sol = solve_ivp(
                    rhs, (start, end), y, t_eval=grid, method="DOP853", rtol=1e-9, atol=1e-11
                )
                if not sol.success or not np.isfinite(sol.y).all() or sol.y.min() < -1e-7:
                    raise RuntimeError(f"patient {s.IDS[i]} DOP853 failed: {sol.message}")
                vals = sol.y.T
                y = vals[-1]
                d, e, c = hist(end, start, u, d0, e0, c0)
            else:
                vals = np.array([y])
            for tm in selected:
                a = vals[np.searchsorted(grid, tm)]
                D, E, C = hist(tm, start, u, d0, e0, c0)
                rows.append(
                    [
                        tm,
                        u,
                        D,
                        E,
                        C,
                        C / (C + 365),
                        a[0],
                        np.nan if model == "aonly" else a[1],
                        np.nan if model == "aonly" else a[2],
                        np.nan if model == "aonly" else a[3],
                        float(rate(i, D, E, C)),
                    ]
                )
        return pd.DataFrame(
            rows, columns=["time", "u", "D", "E", "C", "Cbar", "A", "q", "X", "P", "rho"]
        )

    # Training-mesh comparison at recorded times, with exactly this checkpoint.
    with torch.no_grad():
        v = torch.stack([b["D"], b["E"], b["barC"]], -1)
        z1, bi1, m1, S1, t1, al1 = s.phys(b, z, bi, m, scale, tau, alpha)
        R, _, _ = net(v, z1, bi1)
        if model == "aonly":
            trainA = integrate_androgen(b["t"], R, b["a0"], lam)
            trainP = None
        else:
            trainA, trainP = integrate_var(
                b["t"], R, b["barC"], b["a0"], b["p0"], m1, S1, t1, al1, lam
            )
    trajectories = {}
    metrics = []
    obs = []
    phases = []
    incl = pd.read_csv(ROOT / "results/phase_onoff/population_phase_inclusion.csv")
    incl = incl[incl.eligible_180]
    for i, pid in enumerate(s.IDS):
        frame = frames[i]
        tr = solve_patient(i, frame)
        trajectories[pid] = tr
        tr.assign(patient_id=pid).to_csv(target / f"patient_{pid:03d}_trajectory.csv", index=False)
        at = tr.set_index("time").loc[frame.time.to_numpy(float)]
        idx = np.searchsorted(b["grids"][i]["t"], frame.time.to_numpy(float))
        record = {
            "patient_id": pid,
            "model": model,
            "lambda_A": lam,
            "seed": seed,
            "rho_min": float(tr.rho.min()),
            "rho_max": float(tr.rho.max()),
            "rho_lower_fraction": float((tr.rho < 0.006).mean()),
            "rho_upper_fraction": float((tr.rho > 5.994).mean()),
        }
        for c, col, pred, off, train in [
            ("A", "androgen", "A", 0.3, trainA),
            ("PSA", "psa", "P", 0.1, trainP),
        ]:
            valid = frame[col].notna().to_numpy()
            y = frame[col].to_numpy(float)[valid]
            yh = at[pred].to_numpy(float)[valid]
            if c == "PSA" and model == "aonly":
                record.update(
                    PSA_n=0, PSA_MAE=np.nan, PSA_logMAE=np.nan, PSA_mesh_log_difference=np.nan
                )
                continue
            record.update(
                {
                    c + "_n": len(y),
                    c + "_MAE": float(np.mean(abs(yh - y))),
                    c + "_logMAE": float(np.mean(abs(np.log(yh + off) - np.log(y + off)))),
                    c + "_mesh_log_difference": float(
                        np.mean(abs(np.log(train[i, idx].numpy()[valid] + off) - np.log(yh + off)))
                    ),
                }
            )
            obs.extend(
                [
                    {
                        "patient_id": pid,
                        "date": frame.date.iloc[j],
                        "time": float(frame.time.iloc[j]),
                        "channel": c,
                        "observed": float(frame[col].iloc[j]),
                        "predicted": float(at[pred].iloc[j]),
                    }
                    for j in np.flatnonzero(valid)
                ]
            )
        for u, phase in [(1, "ON"), (0, "OFF")]:
            tvals = tr.time.to_numpy()
            rr = tr.rho.to_numpy()
            dur = np.diff(tvals)
            mask = tr.u.to_numpy()[:-1] == u
            record["rho_" + phase + "_mean_timeweighted"] = (
                float(np.sum((rr[:-1] + rr[1:]) * 0.5 * dur * mask) / np.sum(dur * mask))
                if np.sum(dur * mask) > 0
                else np.nan
            )
        metrics.append(record)
        for e in incl[incl.patient_id == pid].itertuples():
            days = np.arange(181)
            curve = np.interp(e.start_time + days, tr.time, tr.rho)
            phases.extend(
                [
                    {
                        "patient_id": pid,
                        "window_id": e.window_id,
                        "phase": e.phase,
                        "elapsed_day": int(day),
                        "rho": float(r),
                    }
                    for day, r in zip(days, curve)
                ]
            )
    pd.DataFrame(metrics).to_csv(target / "patient_metrics.csv", index=False)
    pd.DataFrame(obs).to_csv(target / "observation_predictions.csv", index=False)
    ph = pd.DataFrame(phases)
    ph.groupby(["phase", "patient_id", "elapsed_day"]).rho.mean().reset_index().to_csv(
        target / "patient_phase_curves.csv", index=False
    )
    ph.groupby(["phase", "patient_id", "elapsed_day"]).rho.mean().groupby(
        ["phase", "elapsed_day"]
    ).agg(
        ["mean", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75), "count"]
    ).reset_index().to_csv(target / "population_phase_curves.csv", index=False)
    pairs = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv")
    paired = []
    scenarios = []
    scensupport = []
    for x in pairs.itertuples():
        i = s.IDS.index(x.patient_id)
        tr = trajectories[x.patient_id]
        ts = np.arange(181.0)
        r1 = np.interp(x.off1_start + ts, tr.time, tr.rho)
        r2 = np.interp(x.off2_start + ts, tr.time, tr.rho)
        q = tr.set_index("time")
        first = q.loc[x.off1_start]
        second = q.loc[x.off2_start]
        D0, E0, A0 = float(first.D), float(first.E), float(first.A)
        tree = cKDTree(tr[["D", "E", "Cbar"]].to_numpy())
        outs = []
        dist = []
        for C0 in (float(first.C), float(second.C)):
            D = D0 * np.exp(-ts / 30)
            E = E0 * np.exp(-ts / 90)
            C = C0 + D0 * 30 * (-np.expm1(-ts / 30))
            rr = rate(i, D, E, C)
            dist.append(tree.query(np.column_stack((D, E, C / (C + 365))))[0])

            def rhs(t, y):
                d = D0 * np.exp(-t / 30)
                e = E0 * np.exp(-t / 90)
                c = C0 + D0 * 30 * (-np.expm1(-t / 30))
                return [float(rate(i, d, e, c)) - lam * y[0]]

            sol = solve_ivp(
                rhs, (0, 180), [A0], t_eval=ts, method="DOP853", rtol=1e-10, atol=1e-12
            )
            if not sol.success:
                raise RuntimeError("history DOP853 failed")
            outs.append((rr, sol.y[0]))
        supported = (
            max(np.quantile(d, 0.95) for d in dist) <= 0.10
            and max(np.max(d) for d in dist) <= 0.20
        )
        paired.append(
            {
                "patient_id": x.patient_id,
                "R1_180": np.trapezoid(r1, ts) / 180,
                "R2_180": np.trapezoid(r2, ts) / 180,
                "delta_R": np.trapezoid(r2 - r1, ts) / 180,
                "delta_A_obs": x.delta_A_obs,
                "paired_A_available": x.paired_A_available,
            }
        )
        scensupport.append(
            {
                "patient_id": x.patient_id,
                "supported": supported,
                "q95_nearest_distance": max(np.quantile(d, 0.95) for d in dist),
                "max_nearest_distance": max(np.max(d) for d in dist),
            }
        )
        for scenario, (rr, A) in enumerate(outs, 1):
            scenarios.extend(
                [
                    {
                        "patient_id": x.patient_id,
                        "scenario": scenario,
                        "day": int(d),
                        "rho": float(r),
                        "A": float(a),
                        "supported": supported,
                    }
                    for d, r, a in zip(ts, rr, A)
                ]
            )
    pair = pd.DataFrame(paired)
    pair.to_csv(target / "matched_off_pairs.csv", index=False)
    pd.DataFrame(scenarios).to_csv(target / "history_scenario_trajectories.csv", index=False)
    pd.DataFrame(scensupport).to_csv(target / "history_scenario_support.csv", index=False)
    scen = pd.DataFrame(scenarios)
    end = scen[scen.day == 180].pivot(index="patient_id", columns="scenario", values=["A", "rho"])
    delta_A = end["A"][2] - end["A"][1]
    delta_rho = end["rho"][2] - end["rho"][1]
    sub = pair[pair.paired_A_available & pair.delta_A_obs.notna()]
    slope = (
        np.polyfit(sub.delta_R, sub.delta_A_obs, 1)
        if len(sub) > 1 and sub.delta_R.nunique() > 1
        else [np.nan, np.nan]
    )
    r2 = 1 - np.sum((sub.delta_A_obs - np.polyval(slope, sub.delta_R)) ** 2) / np.sum(
        (sub.delta_A_obs - sub.delta_A_obs.mean()) ** 2
    )
    tab = pd.DataFrame(metrics)
    history_path = OUT / (checkpoint.stem.removesuffix("_best") + "_history.csv")
    trend = None
    if history_path.is_file():
        h = pd.read_csv(history_path)
        w = h[h.epoch >= 1900]
        if len(w) > 1:
            trend = {
                "start_epoch": int(w.epoch.iloc[0]),
                "end_epoch": int(w.epoch.iloc[-1]),
                "start_loss": float(w.loss_total.iloc[0]),
                "end_loss": float(w.loss_total.iloc[-1]),
                "loss_change": float(w.loss_total.iloc[-1] - w.loss_total.iloc[0]),
            }
    boundary = pd.DataFrame(diagnostics)
    boundary_summary = {
        c: int(boundary[c].sum()) if boundary[c].notna().any() else None
        for c in boundary.columns
        if c != "patient_id"
    }
    boundary_summary.update(
        tau_q=float(tt) if model != "aonly" else None,
        alpha=float(aa) if model != "aonly" else None,
        tau_near_bound_1pct=bool(tau_pos <= 0.01 or tau_pos >= 0.99) if model != "aonly" else None,
        alpha_near_bound_1pct=bool(alpha_pos <= 0.01 or alpha_pos >= 0.99)
        if model != "aonly"
        else None,
        rho_lower_fraction_patient_median=float(tab.rho_lower_fraction.median()),
        rho_upper_fraction_patient_median=float(tab.rho_upper_fraction.median()),
        rho_lower_fraction_patient_max=float(tab.rho_lower_fraction.max()),
        rho_upper_fraction_patient_max=float(tab.rho_upper_fraction.max()),
    )
    summary = {
        "model": model,
        "lambda_A": lam,
        "seed": seed,
        "selected_epoch": ck.get("selected_epoch", ck.get("epoch")),
        "checkpoint_sha256": hashfile(checkpoint),
        "training_selected_loss": ck.get("best_loss"),
        "training_elapsed_seconds": ck.get("elapsed_seconds"),
        "last_100_update_loss_trend": trend,
        "boundary_diagnostics": boundary_summary,
        "shared_network_parameter_count": sum(v.size for v in weights.values()),
        "patient_metrics": {
            key: stats(tab[key])
            for key in [
                "A_MAE",
                "A_logMAE",
                "PSA_MAE",
                "PSA_logMAE",
                "A_mesh_log_difference",
                "PSA_mesh_log_difference",
            ]
        },
        "delta_R_41": stats(pair.delta_R),
        "observed_subset_n": len(sub),
        "delta_R_delta_A_direction_same": int(
            (np.sign(sub.delta_R) == np.sign(sub.delta_A_obs)).sum()
        ),
        "observed_r2": float(r2),
        "history_delta_A_180_all41": stats(delta_A),
        "history_delta_rho_180_all41": stats(delta_rho),
        "history_supported_count": sum(x["supported"] for x in scensupport),
        "elapsed_seconds": time.monotonic() - started,
    }
    (target / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf8",
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--label")
    a = p.parse_args()
    print(
        json.dumps(
            evaluate(a.checkpoint, a.label),
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        )
    )
