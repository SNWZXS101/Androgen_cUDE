"""Check cohort size, scenario definitions and evaluation outputs."""

from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/robustness_and_benchmarks"
name = lambda m, l, s: f"{m}_lambda_{l:.3f}_seed_{s}"
jobs = (
    [("joint", x, 20261105) for x in (0.032, 0.048, 0.064, 0.080, 0.096)]
    + [("aonly", 0.064, 20261105), ("linear", 0.064, 20261105)]
    + [("joint", x, 20261106) for x in (0.032, 0.064, 0.096)]
)
formal = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv").set_index("patient_id")
want = set(formal.index)
rows = []
for model, lam, seed in jobs:
    n = name(model, lam, seed)
    folder = OUT / n
    info = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    ck = OUT / (n + "_best.pt")
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == info["checkpoint_sha256"]
    pair = pd.read_csv(folder / "matched_off_pairs.csv").set_index("patient_id")
    assert len(pair) == 41 and set(pair.index) == want
    obs = pair[pair.paired_A_available]
    ref = formal.loc[obs.index]
    assert len(obs) == 18 and np.allclose(obs.delta_A_obs, ref.delta_A_obs, rtol=0, atol=1e-12)
    patients = pd.read_csv(folder / "patient_metrics.csv").set_index("patient_id")
    assert len(patients) == 66 and patients.index.is_unique
    prediction = pd.read_csv(folder / "observation_predictions.csv")
    assert set(prediction.channel.unique()) == ({"A"} if model == "aonly" else {"A", "PSA"})
    expected = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
    expected = expected[expected.used_for_model == 1]
    assert len(prediction.query("channel=='A'")) == int(expected.androgen.notna().sum())
    if model != "aonly":
        assert len(prediction.query("channel=='PSA'")) == int(expected.psa.notna().sum())
    minima = {"A": np.inf, "q": np.inf, "X": np.inf, "P": np.inf, "rho": np.inf}
    maxrho = -np.inf
    for pid in patients.index:
        tr = pd.read_csv(folder / f"patient_{pid:03d}_trajectory.csv")
        cols = ["A", "rho"] if model == "aonly" else ["A", "q", "X", "P", "rho"]
        assert np.isfinite(tr[cols].to_numpy()).all()
        for col in cols:
            minima[col] = min(minima[col], float(tr[col].min()))
        maxrho = max(maxrho, float(tr.rho.max()))
    assert (
        all(
            minima[x] >= -1e-7
            for x in (["A", "rho"] if model == "aonly" else ["A", "q", "X", "P", "rho"])
        )
        and maxrho <= 6 + 1e-12
    )
    z = {
        "model": model,
        "lambda_A": lam,
        "seed": seed,
        "n_patients": len(patients),
        "n_pairs": len(pair),
        "observed_pairs": len(obs),
        "A_obs": len(prediction.query("channel=='A'")),
        "PSA_obs": len(prediction.query("channel=='PSA'")),
        "delta_R_median": float(pair.delta_R.median()),
        "delta_R_negative": int((pair.delta_R < 0).sum()),
        "delta_R_positive": int((pair.delta_R > 0).sum()),
        "delta_R_zero": int((pair.delta_R == 0).sum()),
        "A_logmesh_max": float(patients.A_mesh_log_difference.max()),
        "PSA_logmesh_max": float(patients.PSA_mesh_log_difference.max())
        if model != "aonly"
        else np.nan,
        "rho_min": minima["rho"],
        "rho_max": maxrho,
        "A_min": minima["A"],
        "q_min": minima["q"] if model != "aonly" else np.nan,
        "X_min": minima["X"] if model != "aonly" else np.nan,
        "P_min": minima["P"] if model != "aonly" else np.nan,
    }
    for col in ["A_MAE", "A_logMAE", "PSA_MAE", "PSA_logMAE"]:
        z[col + "_median"] = (
            float(patients[col].median()) if patients[col].notna().any() else np.nan
        )
    rows.append(z)
check = pd.DataFrame(rows)
check.to_csv(OUT / "full_evaluation_quality_audit.csv", index=False)
summary = pd.read_csv(OUT / "lambda_sensitivity_summary.csv")
assert summary.seed.eq(20261105).all() and summary.status.eq("complete").all()
for row in summary.itertuples():
    t = check[
        (check["model"] == "joint") & (check.lambda_A == row.lambda_A) & (check.seed == 20261105)
    ].iloc[0]
    assert (
        np.isclose(t.delta_R_median, row.delta_R_median, atol=1e-12)
        and t.delta_R_negative == row.delta_R_negative
    )
seeds = pd.read_csv(OUT / "seed_stability.csv")
assert len(seeds) == 3 and seeds.status.eq("complete").all()
for rec in seeds.itertuples():
    a = OUT / name("joint", rec.lambda_A, 20261105)
    b = OUT / name("joint", rec.lambda_A, 20261106)
    maes = []
    cors = []
    for pid in patients.index:
        x = pd.read_csv(a / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
        y = pd.read_csv(b / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
        z = x.merge(y, on="time", suffixes=("_a", "_b"), validate="one_to_one").sort_values("time")
        assert len(z) == len(x) == len(y)
        t = z.time.to_numpy()
        u = z.rho_a.to_numpy()
        v = z.rho_b.to_numpy()
        dt = np.diff(t)
        weights = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]
        weights /= weights.sum()
        mu = np.dot(weights, u)
        mv = np.dot(weights, v)
        den = np.sqrt(np.dot(weights, (u - mu) ** 2) * np.dot(weights, (v - mv) ** 2))
        maes.append(float(np.dot(weights, abs(u - v))))
        cors.append(float(np.dot(weights, (u - mu) * (v - mv)) / den))
    assert np.isclose(
        np.median(maes), rec.patient_rho_time_weighted_MAE_median, atol=1e-12
    ) and np.isclose(np.median(cors), rec.patient_rho_time_weighted_correlation_median, atol=1e-12)
    pa = pd.read_csv(a / "matched_off_pairs.csv")
    pb = pd.read_csv(b / "matched_off_pairs.csv")
    p = pa.merge(pb, on="patient_id", suffixes=("_a", "_b"), validate="one_to_one")
    assert (
        len(p) == 41
        and int((np.sign(p.delta_R_a) == np.sign(p.delta_R_b)).sum()) == rec.same_direction_count
    )
print(
    "PASS: 10 models; 66 patients/model; 41 matched pairs; 18 observed pairs; states/rates finite; seed summaries independently reconstructed."
)
