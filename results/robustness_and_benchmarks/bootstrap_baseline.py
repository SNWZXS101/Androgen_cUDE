"""Read-only fixed-model cohort baseline and patient-cluster bootstrap."""

from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
paths = [
    "models/sixstate/final.pt",
    "models/sixstate/pre_refinement.pt",
    "models/sixstate/epoch_2000.pt",
    "data/raw/dataTanaka.zip",
    "results/primary_patient_metrics.csv",
    "results/patient_rho_phase_summaries.csv",
    "results/matched_off_180day_pairs.csv",
    "results/sixstate_audit/canonical_events.csv",
    "config/run_config.yaml",
    "seed_manifest.json",
    "logs/training_history.csv",
    "src/six66.py",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


start = time.monotonic()
import sys

sys.path.insert(0, str(ROOT))
from src.phase_checkpoint_verify import verify

check = verify()
assert check["patients"] == 66 and check["updates"] == 2000
assert (
    check["sha256"]["models/sixstate/final.pt"]
    == check["sha256"]["models/sixstate/pre_refinement.pt"]
)
metrics = pd.read_csv(ROOT / "results/primary_patient_metrics.csv")
rho = pd.read_csv(ROOT / "results/patient_rho_phase_summaries.csv")
pair = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv")
assert len(metrics) == len(rho) == 66 and metrics.patient_id.is_unique and rho.patient_id.is_unique
assert metrics.A_n.sum() == 2938 and metrics.PSA_n.sum() == 3246
assert len(pair) == 41 and pair.patient_id.is_unique
assert set(pair.patient_id).issubset(set(metrics.patient_id))
obs = pair.loc[pair.paired_A_available.astype(bool)].copy()
assert len(obs) == 18 and obs.delta_A_obs.notna().all()
assert np.allclose(pair.R2_180 - pair.R1_180, pair.delta_R, rtol=0, atol=1e-12)
assert np.allclose(obs.A2_150_180 - obs.A1_150_180, obs.delta_A_obs, rtol=0, atol=1e-12)
base = metrics.merge(rho, on="patient_id", validate="one_to_one", suffixes=("", "_rho"))
base = base.merge(pair, on="patient_id", how="left", validate="one_to_one")
base.to_csv(OUT / "formal_baseline_patient.csv", index=False)
np.random.seed(20261111)
rng = np.random.default_rng(20261111)
draw41 = rng.integers(0, len(pair), size=(5000, len(pair)))
draw18 = rng.integers(0, len(obs), size=(5000, len(obs)))
series = [
    ("model_delta_rho_41", pair.delta_R.to_numpy(), draw41, "nmol/L/day"),
    ("observed_delta_A_18", obs.delta_A_obs.to_numpy(), draw18, "nmol/L"),
    ("model_delta_rho_18", obs.delta_R.to_numpy(), draw18, "nmol/L/day"),
]
rows = []
replicates = []
for name, values, draw, unit in series:
    med = np.median(values[draw], axis=1)
    rows.append(
        dict(
            metric=name,
            n=len(values),
            unit=unit,
            median=float(np.median(values)),
            q1=float(np.quantile(values, 0.25)),
            q3=float(np.quantile(values, 0.75)),
            negative=int((values < 0).sum()),
            positive=int((values > 0).sum()),
            zero=int((values == 0).sum()),
            bootstrap_n=5000,
            seed=20261111,
            ci_method="percentile linear 2.5%-97.5%",
            ci_lower=float(np.quantile(med, 0.025)),
            ci_upper=float(np.quantile(med, 0.975)),
        )
    )
    replicates.extend((name, i + 1, v) for i, v in enumerate(med))
pd.DataFrame(rows).to_csv(OUT / "bootstrap_summary.csv", index=False)
pd.DataFrame(replicates, columns=["metric", "replicate", "median"]).to_csv(
    OUT / "bootstrap_replicates.csv", index=False
)
summary = {}
for col in ("A_MAE", "A_logMAE", "PSA_MAE", "PSA_logMAE"):
    v = metrics[col]
    summary[col] = {
        "n": len(v),
        "median": float(v.median()),
        "q1": float(v.quantile(0.25)),
        "q3": float(v.quantile(0.75)),
    }
for col in ("rho_ON_mean_timeweighted", "rho_OFF_mean_timeweighted"):
    v = rho[col].dropna()
    summary[col] = {
        "n": len(v),
        "median": float(v.median()),
        "q1": float(v.quantile(0.25)),
        "q3": float(v.quantile(0.75)),
    }
training = pd.read_csv(ROOT / "logs/training_history.csv")
assert len(training) == 2000 and int(training.iloc[-1].epoch) == 2000
summary.update(
    patients=66,
    A_observations=int(metrics.A_n.sum()),
    PSA_observations=int(metrics.PSA_n.sum()),
    n_pairs=41,
    n_paired_observed=18,
    seed=20261111,
    bootstrap_replicates=5000,
    formal_training_seed=json.loads((ROOT / "seed_manifest.json").read_text(encoding="utf8")),
    final_training_losses=training.iloc[-1][["loss_total", "loss_A", "loss_P"]].to_dict(),
    elapsed_seconds=time.monotonic() - start,
    source_hashes={p: sha(ROOT / p) for p in paths},
    script_hash=sha(Path(__file__).resolve()),
    baseline_checkpoint_verification=check,
)
(OUT / "formal_baseline_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
)
print(pd.DataFrame(rows).to_string(index=False))
