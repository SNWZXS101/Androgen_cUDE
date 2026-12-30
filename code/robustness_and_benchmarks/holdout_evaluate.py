"""Evaluate the held-out observations with DOP853."""

from pathlib import Path
import sys, argparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from scipy.integrate import solve_ivp
from scipy.special import expit
import holdout

s = holdout.s
OUT = holdout.OUT


def neural_a_solve(frame, p, weights):
    times = frame.time.to_numpy(float)
    us = frame.u.to_numpy(int)
    d = e = float(us[0])
    c = 0.0
    A = float(frame.androgen.iloc[0])
    switch = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]
    out = []
    w1, b1, w2, b2, w3, b3 = weights
    for i, k in enumerate(switch):
        start = times[k]
        end = times[switch[i + 1]] if i + 1 < len(switch) else times[-1]
        u = int(us[k])
        d0 = d
        e0 = e
        c0 = c
        td = 1.0 if u else 30.0

        def histories(t):
            dt = t - start
            return (
                u + (d0 - u) * np.exp(-dt / td),
                u + (e0 - u) * np.exp(-dt / 90),
                c0 + u * dt + (d0 - u) * td * (-np.expm1(-dt / td)),
            )

        def rate(t):
            D, E, C = histories(t)
            f = w3 @ np.tanh(w2 @ np.tanh(w1 @ np.array([D, E, C / (C + 365)]) + b1) + b2) + b3
            return 6 * expit(f[0] + p["bias"] + np.dot(p["z"], f[1:]))

        selected = times[
            (times >= start) & ((times < end) if i + 1 < len(switch) else (times <= end))
        ]
        te = np.unique(np.r_[start, selected, end])
        if end > start:
            sol = solve_ivp(
                lambda t, y: [rate(t) - 0.064 * y[0]],
                (start, end),
                [A],
                t_eval=te,
                method="DOP853",
                rtol=1e-9,
                atol=1e-11,
            )
            if not sol.success or not np.isfinite(sol.y).all() or sol.y.min() < -1e-7:
                raise RuntimeError("A-only DOP853 failed: " + sol.message)
            vals = sol.y[0]
            A = vals[-1]
            d, e, c = histories(end)
        else:
            vals = np.array([A])
        for tt in selected:
            out.append([tt, vals[np.searchsorted(te, tt)], np.nan, rate(tt)])
    return pd.DataFrame(out, columns=["time", "A", "P", "rho"])


def linear_solve(frame, p, beta):
    times = frame.time.to_numpy(float)
    us = frame.u.to_numpy(int)
    a0 = float(frame.androgen.iloc[0])
    p0 = float(frame.psa.iloc[0])
    g0 = 2 * a0 / (10 + a0)
    d = e = float(us[0])
    c = 0.0
    y = np.array([a0, a0 / 2, 1.0, p0])
    switch = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]
    out = []
    for i, k in enumerate(switch):
        start = times[k]
        end = times[switch[i + 1]] if i + 1 < len(switch) else times[-1]
        u = int(us[k])
        d0 = d
        e0 = e
        c0 = c
        td = 1.0 if u else 30.0

        def histories(t):
            dt = t - start
            return (
                u + (d0 - u) * np.exp(-dt / td),
                u + (e0 - u) * np.exp(-dt / 90),
                c0 + u * dt + (d0 - u) * td * (-np.expm1(-dt / td)),
            )

        def rhs(t, y):
            A, q, X, P = y
            D, E, C = histories(t)
            cb = C / (C + 365)
            K = 10 * (1 - p["alpha"] * cb)
            G = s.numpy_growth(A, q, K)
            H = 0.15 + 0.85 * G / (G + g0)
            rho = 6 * expit(beta[0] + np.dot(beta[1:], [D, E, cb]) + p["bias"])
            return [
                rho - 0.064 * A,
                (A / 2 - q) / p["tau"],
                (p["mu"] * G - 0.0039 - 0.013 * X) * X,
                0.25 * (p["S"] * (0.05 * A / a0 + 0.95 * X * H / 0.575) - P),
            ]

        selected = times[
            (times >= start) & ((times < end) if i + 1 < len(switch) else (times <= end))
        ]
        te = np.unique(np.r_[start, selected, end])
        if end > start:
            sol = solve_ivp(
                rhs, (start, end), y, t_eval=te, method="DOP853", rtol=1e-9, atol=1e-11
            )
            if not sol.success or not np.isfinite(sol.y).all() or sol.y.min() < -1e-7:
                raise RuntimeError("DOP853 failed: " + sol.message)
            vals = sol.y.T
            y = vals[-1]
            d, e, c = histories(end)
        else:
            vals = np.array([y])
        for tt in selected:
            A, q, X, P = vals[np.searchsorted(te, tt)]
            D, E, C = histories(tt)
            rho = 6 * expit(beta[0] + np.dot(beta[1:], [D, E, C / (C + 365)]) + p["bias"])
            out.append([tt, A, P, rho])
    return pd.DataFrame(out, columns=["time", "A", "P", "rho"])


def run(kind):
    path = OUT / f"heldout_{kind}_final.pt"
    if not path.is_file():
        raise FileNotFoundError("Training incomplete: " + str(path))
    frames, b, n, z, bi, m, sc, tau, alpha = s.setup()
    cut = holdout.cuts(frames)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cut.to_csv(OUT / "heldout_split_manifest.csv", index=False)
    events = pd.concat(frames, ignore_index=True).merge(
        cut[["patient_id", "cut_day", "rule"]], on="patient_id", validate="many_to_one"
    )
    events["partition"] = np.select(
        [
            events.time <= events.cut_day,
            events.rule.eq("matched_second_off") & (events.time <= events.cut_day + 180),
        ],
        ["train", "heldout"],
        default="unused_future",
    )
    events[
        ["patient_id", "date", "time", "cut_day", "rule", "partition", "u", "androgen", "psa"]
    ].to_csv(OUT / "heldout_observation_split.csv", index=False)
    if kind == "simple":
        n = holdout.LinearRate()
    n.load_state_dict(ck["network"])
    for v, k in [
        (z, "condition"),
        (bi, "bias"),
        (m, "mu"),
        (sc, "scale"),
        (tau, "tau"),
        (alpha, "alpha"),
    ]:
        v.data.copy_(ck[k])
    zz, bb, mu, S, tt, al = [v.detach().numpy() for v in s.phys(b, z, bi, m, sc, tau, alpha)]
    params = []
    for i, pid in enumerate(s.IDS):
        row = {
            "patient_id": pid,
            "model": kind,
            "bias": float(bb[i]),
            "mu": float(mu[i]) if kind != "a_only" else np.nan,
            "S": float(S[i]) if kind != "a_only" else np.nan,
            "tau_q": float(tt) if kind != "a_only" else np.nan,
            "alpha": float(al) if kind != "a_only" else np.nan,
        }
        row.update(
            {f"z{k + 1}": float(zz[i, k]) if kind != "simple" else np.nan for k in range(4)}
        )
        params.append(row)
    pd.DataFrame(params).to_csv(OUT / f"heldout_{kind}_patient_parameters.csv", index=False)
    with torch.no_grad():
        if kind == "a_only":
            A = holdout.loss_A_only(b, n, z, bi)
            P = None
        else:
            A, _, _, P, *_ = s.calc(b, n, z, bi, m, sc, tau, alpha)
    state = n.state_dict()
    weights = (
        tuple(
            state[k].detach().numpy()
            for k in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
        )
        if kind != "simple"
        else None
    )
    rows = []
    checks = []
    for i, (pid, frame, g) in enumerate(zip(s.IDS, frames, b["grids"])):
        p = dict(
            mu=float(mu[i]),
            S=float(S[i]),
            tau=float(tt),
            alpha=float(al),
            bias=float(bb[i]),
            z=zz[i],
        )
        df = (
            linear_solve(frame, p, state["beta"].numpy())
            if kind == "simple"
            else (
                neural_a_solve(frame, p, weights)
                if kind == "a_only"
                else s.solve(frame, p, weights, False)
            )
        )
        sim = df.set_index("time").loc[frame.time.to_numpy(float)]
        ix = np.searchsorted(g["t"], frame.time.to_numpy(float))
        eA = np.abs(np.log(A[i, ix].numpy() + 0.3) - np.log(sim.A.to_numpy() + 0.3))
        eP = (
            None
            if P is None
            else np.abs(np.log(P[i, ix].numpy() + 0.1) - np.log(sim.P.to_numpy() + 0.1))
        )
        checks.append(
            {
                "patient_id": pid,
                "A_log_mean_abs_mesh_error": float(eA.mean()),
                "P_log_mean_abs_mesh_error": float(eP.mean()) if eP is not None else np.nan,
            }
        )
        for row, pa, pp, rho in zip(frame.itertuples(), sim.A, sim.P, sim.rho):
            cutoff = float(cut.iloc[i].cut_day)
            split = (
                "training"
                if row.time <= cutoff
                else (
                    "heldout"
                    if cut.iloc[i].rule == "matched_second_off" and row.time <= cutoff + 180
                    else "unused_future"
                )
            )
            for channel, obs, pr in [
                ("A", row.androgen, pa),
                ("PSA", row.psa, pp if kind != "a_only" else None),
            ]:
                if pd.notna(obs) and pr is not None and split != "unused_future":
                    rows.append(
                        dict(
                            patient_id=pid,
                            model=kind,
                            split=split,
                            cut_day=cutoff,
                            time=row.time,
                            days_after_cut=row.time - cutoff,
                            channel=channel,
                            observed=float(obs),
                            predicted=float(pr),
                            rho=float(rho),
                            u=int(row.u),
                        )
                    )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / f"heldout_{kind}_independent_predictions.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / f"heldout_{kind}_integrator_check.csv", index=False)
    metrics = []
    for (pid, split, ch), g in predictions.groupby(["patient_id", "split", "channel"]):
        offset = 0.3 if ch == "A" else 0.1
        metrics.append(
            dict(
                patient_id=pid,
                model=kind,
                split=split,
                channel=ch,
                n=len(g),
                MAE=float(np.mean(abs(g.predicted - g.observed))),
                log_MAE=float(
                    np.mean(abs(np.log(g.predicted + offset) - np.log(g.observed + offset)))
                ),
            )
        )
    pd.DataFrame(metrics).to_csv(OUT / f"heldout_{kind}_patient_metrics.csv", index=False)
    print(
        kind,
        "DOP853 records",
        len(predictions),
        "test",
        len(predictions.query("split=='heldout'")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["joint", "a_only", "simple"])
    a = p.parse_args()
    run(a.kind)
