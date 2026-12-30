"""Derive Figures 1 and 2 directly from the restored primary model."""

from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figure_data"
COLS = ["x", "y", "series", "patient_id", "low", "high", "value", "n"]


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(OUT / (name + ".csv"), index=False)


def run():
    m = pd.read_csv(ROOT / "results/primary_patient_metrics.csv").set_index("patient_id")
    obs = pd.read_csv(ROOT / "results/primary_observation_predictions.csv")
    events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    records = []
    for pid, g in events.groupby("patient_id"):
        g = g.sort_values("time")
        time = g.time.to_numpy(float)
        u = g.u.to_numpy(int)
        switch = np.flatnonzero(u[1:] != u[:-1]) + 1
        for k in switch[u[switch] == 0]:
            following = switch[(switch > k) & (u[switch] == 1)]
            end = time[following[0]] if len(following) else time[-1]
            records.append(
                {
                    "patient_id": pid,
                    "start": time[k],
                    "available_end": end,
                    "complete": bool(len(following)),
                }
            )
    off = pd.DataFrame(records)
    metrics = (m.A_logMAE + m.PSA_logMAE) / 2
    median = metrics.median()
    first = min(metrics.index, key=lambda i: (abs(metrics.loc[i] - median), i))
    counts = off.groupby("patient_id").size()
    multi = metrics[metrics.index.map(counts).fillna(0) >= 2]
    mid = multi.median()
    pool = [i for i in multi.index if i != first]
    second = min(pool, key=lambda i: (abs(multi.loc[i] - mid), i))
    selection = pd.DataFrame(
        [
            {
                "role": "cohort_median",
                "patient_id": first,
                "selection_rule": "min absolute difference from cohort median of mean(A_logMAE,PSA_logMAE); tie by ID",
                "score": metrics.loc[first],
            },
            {
                "role": "multi_cycle_median",
                "patient_id": second,
                "selection_rule": "at least two recorded ON-to-OFF intervals; nearest subgroup median of mean(A_logMAE,PSA_logMAE), excluding first representative; tie by ID",
                "score": metrics.loc[second],
            },
        ]
    )
    selection.to_csv(ROOT / "results/representative_patient_selection.csv", index=False)
    for rep, letters in [(first, "ab"), (second, "cd")]:
        t = pd.read_csv(
            ROOT / "results/primary_trajectories" / f"patient_{rep:03d}.csv"
        ).sort_values("time")
        u = t.u.to_numpy()
        starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
        intervals = [
            (
                t.time.iloc[j],
                t.time.iloc[starts[k + 1]] if k + 1 < len(starts) else t.time.iloc[-1],
            )
            for k, j in enumerate(starts)
            if u[j] == 1
        ]
        for col, letter, kind in [("A", letters[0], "androgen"), ("P", letters[1], "PSA")]:
            z = obs[(obs.patient_id == rep) & (obs.analyte == kind)]
            rows = (
                [(a, b, "on", rep, np.nan, np.nan, np.nan, np.nan) for a, b in intervals]
                + [
                    (x, y, "model", rep, np.nan, np.nan, np.nan, np.nan)
                    for x, y in zip(t.time, t[col])
                ]
                + [
                    (x, y, "observed", rep, np.nan, np.nan, np.nan, np.nan)
                    for x, y in zip(z.time, z.observed)
                ]
            )
            write("Fig1" + letter, rows)
    for letter, kind, offset in [("e", "androgen", 0.3), ("f", "PSA", 0.1)]:
        v = obs[obs.analyte == kind]
        write(
            "Fig1" + letter,
            [
                (
                    np.log10(a + offset),
                    np.log10(b + offset),
                    "observed",
                    i,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                )
                for a, b, i in zip(v.observed, v.simulated, v.patient_id)
            ],
        )
    for letter, col in [("g", "A_logMAE"), ("h", "PSA_logMAE")]:
        write(
            "Fig1" + letter,
            [(1, y, "patient", i, np.nan, np.nan, np.nan, np.nan) for i, y in m[col].items()],
        )
    t = pd.read_csv(ROOT / "results/primary_trajectories" / f"patient_{first:03d}.csv")
    write(
        "Fig2a",
        [
            (x, y, label, first, np.nan, np.nan, np.nan, np.nan)
            for label, col in [("patient", "rho"), ("shared reference", "rho_shared")]
            for x, y in zip(t.time, t[col])
        ],
    )
    p = pd.read_csv(ROOT / "results/patient_rho_phase_summaries.csv")
    write(
        "Fig2c",
        [
            (x, getattr(v, col), label, v.patient_id, np.nan, np.nan, np.nan, np.nan)
            for v in p.itertuples()
            for x, col, label in [
                (1, "rho_ON_mean_timeweighted", "ON"),
                (2, "rho_OFF_mean_timeweighted", "OFF"),
            ]
            if np.isfinite(getattr(v, col))
        ],
    )
    trajectories = []
    for pid, g in off.groupby("patient_id"):
        eligible = g[g.available_end - g.start >= 180].sort_values("start")
        if eligible.empty:
            continue
        start = float(eligible.start.iloc[0])
        t = pd.read_csv(
            ROOT / "results/primary_trajectories" / f"patient_{pid:03d}.csv"
        ).sort_values("time")
        days = np.arange(0, 181, 5)
        rho = np.interp(start + days, t.time, t.rho)
        trajectories.append((int(pid), days, rho))
    rows = [
        (x, y, "individual", pid, np.nan, np.nan, np.nan, np.nan)
        for pid, days, rho in trajectories
        for x, y in zip(days, rho)
    ]
    if trajectories:
        allrho = np.vstack([z[2] for z in trajectories])
        n = len(allrho)
        for j, x in enumerate(trajectories[0][1]):
            q = np.quantile(allrho[:, j], [0.25, 0.5, 0.75])
            rows.extend(
                [
                    (x, q[1], "median", np.nan, np.nan, np.nan, np.nan, n),
                    (x, q[1], "band", np.nan, q[0], q[2], np.nan, n),
                ]
            )
    write("Fig2b", rows)
    ordered = sorted(trajectories, key=lambda v: (-(v[2][-1] - v[2][0]), v[0]))
    heat = [
        (x, rank, "heat", pid, np.nan, np.nan, y, np.nan)
        for rank, (pid, days, rho) in enumerate(ordered, 1)
        for x, y in zip(days, rho)
    ]
    missing = sorted(set(m.index) - {v[0] for v in trajectories})
    heat.extend(
        (x, len(ordered) + rank, "missing", pid, np.nan, np.nan, np.nan, np.nan)
        for rank, pid in enumerate(missing, 1)
        for x in np.arange(0, 181, 5)
    )
    write("Fig2d", heat)
    return {
        "representatives": [int(first), int(second)],
        "multi_cycle_definition": "at least two recorded ON-to-OFF intervals",
        "first_OFF_recovery_minimum_days": 180,
        "recovery_patients": len(trajectories),
        "heatmap_order": "decreasing rho(day180)-rho(day0), ID tie break",
    }
