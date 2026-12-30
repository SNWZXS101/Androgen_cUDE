"""Observed OFF windows, fixed-horizon paired recovery and supported history scenarios."""

import json, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.integrate import solve_ivp, simpson
from scipy.special import expit
from scipy.spatial import cKDTree
from src import six66 as s

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FG = R / "figure_data"
FG.mkdir(exist_ok=True)


def panel(name, rows):
    pd.DataFrame(
        rows, columns=["x", "y", "series", "patient_id", "low", "high", "value", "n"]
    ).to_csv(FG / (name + ".csv"), index=False)


def row(x, y, series, pid=np.nan, low=np.nan, high=np.nan, value=np.nan, n=np.nan):
    return [x, y, series, pid, low, high, value, n]


def run():
    events = pd.read_csv(R / "sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    params = pd.read_csv(R / "primary_patient_parameters.csv").set_index("patient_id")
    windows = []
    observed = []
    pairs = []
    alltraj = {}
    out = R / "primary_trajectories"
    out.mkdir(exist_ok=True)
    for name, alias in [
        ("patient_fit_metrics.csv", "primary_patient_metrics.csv"),
        ("observation_fit_long.csv", "primary_observation_predictions.csv"),
        ("patient_level_rho_summary.csv", "patient_rho_phase_summaries.csv"),
    ]:
        shutil.copyfile(R / name, R / alias)
    for pid in s.IDS:
        f = events[events.patient_id == pid].sort_values("time").reset_index(drop=True)
        tr = (
            pd.read_csv(R / "sixstate_trajectories" / f"patient_{pid:03d}.csv")
            .sort_values("time")
            .reset_index(drop=True)
        )
        shutil.copyfile(
            R / "sixstate_trajectories" / f"patient_{pid:03d}.csv", out / f"patient_{pid:03d}.csv"
        )
        alltraj[pid] = tr
        t = f.time.to_numpy(float)
        u = f.u.to_numpy(int)
        starts = np.flatnonzero((u[1:] == 0) & (u[:-1] == 1)) + 1
        changes = np.flatnonzero(u[1:] != u[:-1]) + 1
        ws = []
        for num, k in enumerate(starts, 1):
            future = changes[(changes > k) & (u[changes] == 1)]
            complete = bool(len(future))
            end = float(t[future[0]]) if complete else float(t[-1])
            dt = end - float(t[k])
            ix = np.flatnonzero(
                (t >= t[k])
                & (t < end if complete else t <= end)
                & np.isfinite(f.androgen.to_numpy(float))
            )
            rec = {
                "patient_id": pid,
                "off_number": num,
                "source_cycle": int(f.cycle.iloc[k]),
                "off_start": float(t[k]),
                "next_on": float(end) if complete else np.nan,
                "end_time": end,
                "complete": complete,
                "length_days": dt,
                "followup_truncated": not complete,
                "observed_A_count": len(ix),
                "off_start_date": f.date.iloc[k],
                "off_end_date": f.date.iloc[future[0]] if complete else None,
            }
            windows.append(rec)
            ws.append(rec)
            for j in ix:
                observed.append(
                    {
                        "patient_id": pid,
                        "off_number": num,
                        "time_from_off": float(t[j] - t[k]),
                        "date": f.date.iloc[j],
                        "androgen": float(f.androgen.iloc[j]),
                    }
                )
        if len(ws) >= 2 and all(x["length_days"] >= 180 for x in ws[:2]):
            a, b = ws[:2]
            r = []
            aa = []
            for w in (a, b):
                grid = w["off_start"] + np.arange(181)
                rate = np.interp(grid, tr.time, tr.rho)
                r.append(float(np.trapezoid(rate, dx=1) / 180))
                sel = [
                    x["androgen"]
                    for x in observed
                    if x["patient_id"] == pid
                    and x["off_number"] == w["off_number"]
                    and 150 <= x["time_from_off"] <= 180
                ]
                aa.append(float(np.median(sel)) if sel else np.nan)
            pairs.append(
                {
                    "patient_id": pid,
                    "off1_start": a["off_start"],
                    "off2_start": b["off_start"],
                    "off1_length": a["length_days"],
                    "off2_length": b["length_days"],
                    "R1_180": r[0],
                    "R2_180": r[1],
                    "delta_R": r[1] - r[0],
                    "A1_150_180": aa[0],
                    "A2_150_180": aa[1],
                    "delta_A_obs": aa[1] - aa[0],
                    "paired_A_available": bool(np.isfinite(aa).all()),
                    "off1_complete": a["complete"],
                    "off2_complete": b["complete"],
                }
            )
    W = pd.DataFrame(windows)
    O = pd.DataFrame(observed)
    Q = pd.DataFrame(pairs)
    W.to_csv(R / "all_recorded_off_windows.csv", index=False)
    O[(O.time_from_off >= 150) & (O.time_from_off <= 180)].to_csv(
        R / "observed_androgen_150_180day.csv", index=False
    )
    Q.to_csv(R / "matched_off_180day_pairs.csv", index=False)
    # Fig 4: each x/y datum is a patient or a patient-cycle summary, not interpolated observations.
    panel(
        "Fig4a",
        [
            row(
                x.off_number,
                x.length_days,
                "complete" if x.complete else "truncated",
                x.patient_id,
                n=np.nan,
            )
            for x in W.itertuples()
        ],
    )
    panel(
        "Fig4b",
        [
            row(k, getattr(x, "R" + str(k) + "_180"), "paired", x.patient_id)
            for x in Q.itertuples()
            for k in (1, 2)
        ],
    )
    qa = Q[Q.paired_A_available]
    panel(
        "Fig4c",
        [
            row(k, getattr(x, "A" + str(k) + "_150_180"), "paired", x.patient_id)
            for x in qa.itertuples()
            for k in (1, 2)
        ],
    )
    rr = [row(x.delta_R, x.delta_A_obs, "observed", x.patient_id) for x in qa.itertuples()]
    if len(qa) >= 3 and qa.delta_R.nunique() > 1:
        coef = np.polyfit(qa.delta_R, qa.delta_A_obs, 1)
        xx = np.linspace(qa.delta_R.min(), qa.delta_R.max(), 100)
        rr += [row(x, coef[0] * x + coef[1], "line") for x in xx]
    panel("Fig4d", rr)
    of = O[
        O.patient_id.isin(qa.patient_id) & O.off_number.isin([1, 2]) & (O.time_from_off <= 180)
    ].copy()
    of["bin"] = np.minimum((of.time_from_off // 30).astype(int), 5)
    per = of.groupby(["patient_id", "off_number", "bin"], as_index=False).androgen.median()
    er = []
    for (cycle, bin), g in per.groupby(["off_number", "bin"]):
        er.append(
            row(
                bin * 30 + 15,
                g.androgen.median(),
                "first" if cycle == 1 else "second",
                low=g.androgen.quantile(0.25),
                high=g.androgen.quantile(0.75),
                n=len(g),
            )
        )
    panel("Fig4e", er)
    panel(
        "Fig4f",
        [
            row(1, x.delta_R, "difference", x.patient_id)
            for x in Q.sort_values("delta_R").itertuples()
        ],
    )
    # Isolate C history, holding initial A,D,E and all patient parameters fixed.
    ck = torch.load(ROOT / "models/sixstate/final.pt", map_location="cpu", weights_only=False)
    net = ck["network"]
    weights = tuple(
        net[k].detach().numpy()
        for k in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
    )
    w1, b1, w2, b2, w3, b3 = weights
    trajectories = []
    decomp = []
    support = []
    for v in Q.itertuples():
        tr = alltraj[v.patient_id]
        p = params.loc[v.patient_id]
        z = p[["z1", "z2", "z3", "z4"]].to_numpy(float)
        bias = float(p.bias)
        one = tr.set_index("time").loc[v.off1_start]
        two = tr.set_index("time").loc[v.off2_start]
        D0 = float(one.D)
        E0 = float(one.E)
        A0 = float(one.A)
        cstarts = [float(one.C), float(two.C)]
        tree = cKDTree(tr[["D", "E", "C_bar"]].to_numpy())
        tt = np.arange(181, dtype=float)
        series = []
        dist = []
        for C0 in cstarts:
            D = D0 * np.exp(-tt / 30)
            E = E0 * np.exp(-tt / 90)
            C = C0 + D0 * 30 * (-np.expm1(-tt / 30))
            Cbar = C / (C + 365)
            inputs = np.column_stack([D, E, Cbar])
            dist.append(tree.query(inputs)[0])
            F = np.tanh(inputs @ w1.T + b1)
            F = np.tanh(F @ w2.T + b2)
            F = F @ w3.T + b3
            rho = 6 * expit(F[:, 0] + bias + F[:, 1:] @ z)

            def rhs(t, y):
                d = D0 * np.exp(-t / 30)
                e = E0 * np.exp(-t / 90)
                c = C0 + D0 * 30 * (-np.expm1(-t / 30))
                inp = np.array([d, e, c / (c + 365)])
                f = w3 @ np.tanh(w2 @ np.tanh(w1 @ inp + b1) + b2) + b3
                return [6 * expit(f[0] + bias + z @ f[1:]) - 0.064 * y[0]]

            sol = solve_ivp(
                rhs, (0, 180), [A0], t_eval=tt, method="DOP853", rtol=1e-10, atol=1e-12
            )
            if not sol.success:
                raise RuntimeError("History scenario integration failed")
            series.append((rho, sol.y[0], D, E, Cbar))
        worst = max(np.quantile(x, 0.95) for x in dist)
        maximum = max(np.max(x) for x in dist)
        ok = bool(worst <= 0.10 and maximum <= 0.20)
        support.append(
            {
                "patient_id": v.patient_id,
                "q95_nearest_distance": worst,
                "max_nearest_distance": maximum,
                "supported": ok,
            }
        )
        for k, (rho, A, D, E, Cbar) in enumerate(series, 1):
            for j in range(181):
                trajectories.append(
                    {
                        "patient_id": v.patient_id,
                        "scenario": k,
                        "day": j,
                        "rho": rho[j],
                        "A": A[j],
                        "D": D[j],
                        "E": E[j],
                        "Cbar": Cbar[j],
                        "supported": ok,
                    }
                )
        diff = series[1][0] - series[0][0]
        weighted = diff * np.exp(-0.064 * (180 - tt))
        parts = [
            float(simpson(weighted[a : b + 1], x=tt[a : b + 1]))
            for a, b in [(0, 60), (60, 120), (120, 180)]
        ]
        delta = float(series[1][1][-1] - series[0][1][-1])
        decomp.append(
            {
                "patient_id": v.patient_id,
                "supported": ok,
                "delta_A180": delta,
                "weighted_supply_total": sum(parts),
                "early": parts[0],
                "middle": parts[1],
                "late": parts[2],
                "integral_error": abs(delta - sum(parts)),
                "history1_C0": cstarts[0],
                "history2_C0": cstarts[1],
            }
        )
    T = pd.DataFrame(trajectories)
    H = pd.DataFrame(decomp)
    S = pd.DataFrame(support)
    T.to_csv(R / "history_scenario_trajectories.csv", index=False)
    H.to_csv(R / "androgen_contribution_decomposition.csv", index=False)
    S.to_csv(R / "history_scenario_support.csv", index=False)
    spec = {
        "fixed_A_D_E_from": "first recorded OFF start",
        "C0": "each patient first and second actual OFF start",
        "duration_days": 180,
        "u": 0,
        "nearest_support": "patient-specific Euclidean distance in D,E,Cbar; 95th percentile <=0.10 and maximum <=0.20",
        "paired_total": len(Q),
        "supported_count": int(S.supported.sum()),
        "interpretation": "within-model standardized input, not clinical causal effect",
    }
    (R / "history_scenario_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf8")
    Ts = T[T.supported]
    Hs = H[H.supported]
    for name, col in [("Fig5a", "rho"), ("Fig5b", "A")]:
        arr = []
        for (scenario, day), g in Ts.groupby(["scenario", "day"]):
            arr.append(
                row(
                    day,
                    g[col].median(),
                    "first" if scenario == 1 else "second",
                    low=g[col].quantile(0.25),
                    high=g[col].quantile(0.75),
                    n=len(g),
                )
            )
        panel(name, arr)
    panel(
        "Fig5c",
        [row(v.scenario, v.A, "paired", v.patient_id) for v in Ts[Ts.day == 180].itertuples()],
    )
    panel(
        "Fig5d",
        [
            row(k, getattr(v, c), "contribution", v.patient_id)
            for v in Hs.itertuples()
            for k, c in [(1, "early"), (2, "middle"), (3, "late")]
        ],
    )

    def desc(x):
        x = pd.Series(x).dropna()
        return {
            "n": int(len(x)),
            "median": float(x.median()) if len(x) else None,
            "q25": float(x.quantile(0.25)) if len(x) else None,
            "q75": float(x.quantile(0.75)) if len(x) else None,
            "decrease": int((x < 0).sum()),
            "increase": int((x > 0).sum()),
        }

    summary = {
        "all_off_windows": len(W),
        "patients_with_180day_pairs": len(Q),
        "patients_with_paired_observed_A": len(qa),
        "delta_R_all_180_pairs": desc(Q.delta_R),
        "delta_R_matched_observed_A": desc(qa.delta_R),
        "delta_observed_A": desc(qa.delta_A_obs),
        "scenario_support": spec,
        "scenario_delta_A": desc(Hs.delta_A180),
        "max_integral_discretization_error": float(Hs.integral_error.max()) if len(Hs) else None,
        "observed_followup_note": "first two actual ON-to-OFF transitions; no PSA peak selection",
    }
    (R / "primary_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary


if __name__ == "__main__":
    print(run())
