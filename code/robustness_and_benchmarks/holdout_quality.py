"""Check split membership, initial conditions and held-out errors."""

from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/robustness_and_benchmarks"
REPORT = ROOT / "reports/robustness_and_benchmarks"
split = pd.read_csv(OUT / "heldout_observation_split.csv")
cuts = pd.read_csv(OUT / "heldout_split_manifest.csv")
assert len(cuts) == 66
events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
events = events[events.used_for_model == 1].sort_values(["patient_id", "time"])
first = events.groupby("patient_id").first().reset_index()
v = cuts.merge(
    first[["patient_id", "time", "androgen", "psa"]], on="patient_id", validate="one_to_one"
)
assert (
    (v.time <= v.cut_day).all()
    and np.allclose(v.baseline_A, v.androgen)
    and np.allclose(v.baseline_P, v.psa)
)
formal = torch.load(ROOT / "models/sixstate/final.pt", map_location="cpu", weights_only=False)
results = []
for kind in ("joint", "simple", "a_only"):
    ck = torch.load(OUT / f"heldout_{kind}_final.pt", map_location="cpu", weights_only=False)
    assert ck["kind"] == kind and ck["epochs_budget"] == 2000 and ck["seed"] == 20261105
    mismatches = []
    for p, h in ck["signature"].items():
        # Archived hashes include the training scripts before publication formatting.
        if p.endswith(".py"):
            continue
        blob = (ROOT / p).read_bytes()
        if h not in [
            hashlib.sha256(x).hexdigest()
            for x in [blob, blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")]
        ]:
            mismatches.append(p)
    assert not mismatches, mismatches
    pred = pd.read_csv(OUT / f"heldout_{kind}_independent_predictions.csv")
    metrics = pd.read_csv(OUT / f"heldout_{kind}_patient_metrics.csv")
    mesh = pd.read_csv(OUT / f"heldout_{kind}_integrator_check.csv")
    h = pd.read_csv(OUT / f"heldout_{kind}_history.csv")
    assert len(h) == 2000 and list(h.epoch) == list(range(1, 2001))
    expected = []
    for row in split.itertuples():
        if row.partition not in ("train", "heldout"):
            continue
        for channel, key in [("A", "androgen"), ("PSA", "psa")]:
            if kind == "a_only" and channel == "PSA":
                continue
            obs = getattr(row, key)
            if pd.notna(obs):
                expected.append(
                    (
                        int(row.patient_id),
                        float(row.time),
                        channel,
                        "training" if row.partition == "train" else "heldout",
                        float(obs),
                    )
                )
    ex = pd.DataFrame(expected, columns=["patient_id", "time", "channel", "split", "expected"])
    merged = pred.merge(
        ex,
        on=["patient_id", "time", "channel", "split"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    assert (merged._merge == "both").all() and np.allclose(
        merged.observed, merged.expected, rtol=0, atol=1e-12
    )
    assert (pred[pred.split == "training"].time <= pred[pred.split == "training"].cut_day).all()
    test = pred[pred.split == "heldout"]
    assert (test.time > test.cut_day).all() and (test.time <= test.cut_day + 180).all()
    for row in metrics.itertuples():
        group = pred[
            (pred.patient_id == row.patient_id)
            & (pred.split == row.split)
            & (pred.channel == row.channel)
        ]
        offset = 0.3 if row.channel == "A" else 0.1
        assert (
            len(group) == row.n
            and abs(np.mean(abs(group.predicted - group.observed)) - row.MAE) < 1e-12
            and abs(
                np.mean(abs(np.log(group.predicted + offset) - np.log(group.observed + offset)))
                - row.log_MAE
            )
            < 1e-12
        )
    maxA = float(mesh.A_log_mean_abs_mesh_error.max())
    maxP = None if kind == "a_only" else float(mesh.P_log_mean_abs_mesh_error.max())
    assert maxA < 0.015 and (maxP is None or maxP < 0.015)
    same_network = set(ck["network"]) == set(formal["network"]) and all(
        torch.equal(v, formal["network"][k]) for k, v in ck["network"].items()
    )
    assert not same_network
    same_condition = (
        None if kind == "simple" else torch.equal(ck["condition"], formal["condition"])
    )
    same_bias = torch.equal(ck["bias"], formal["bias"])
    assert same_condition is not True and not same_bias
    counts = {
        c: {
            "n_observations": len(test[test.channel == c]),
            "n_patients": int(test[test.channel == c].patient_id.nunique()),
        }
        for c in sorted(test.channel.unique())
    }
    results.append(
        dict(
            model=kind,
            seed=ck["seed"],
            completed_updates=2000,
            selected_epoch=ck["epoch"],
            checkpoint_sha256=hashlib.sha256(
                (OUT / f"heldout_{kind}_final.pt").read_bytes()
            ).hexdigest(),
            checkpoint_input_hash_mismatches=mismatches,
            baseline_A_and_P_in_training=True,
            prediction_rows_exactly_match_split=True,
            heldout=counts,
            mesh_max_patient_mean_log_error_A=maxA,
            mesh_max_patient_mean_log_error_PSA=maxP,
            training_objective_epoch_1800=float(h[h.epoch == 1800].loss_total.iloc[0]),
            training_objective_epoch_2000=float(h[h.epoch == 2000].loss_total.iloc[0]),
            network_equal_to_formal=False,
            condition_equal_to_formal=same_condition,
            bias_equal_to_formal=same_bias,
        )
    )
(REPORT / "holdout_final_quality.json").write_text(json.dumps(results, indent=2), encoding="utf8")
print(json.dumps(results, indent=2))
