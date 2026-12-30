"""Descriptive, within-record comparison of 180-day OFF phase pairs."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
O = R / "phase_onoff"
old = pd.read_csv(R / "matched_off_180day_pairs.csv")
old = old[old.paired_A_available].copy()
new = pd.read_csv(O / "phase_pair_changes.csv")
manifest = pd.read_csv(O / "phase_episode_manifest.csv")
merged = old.merge(new, on="patient_id", how="left", validate="one_to_one")
assert len(merged) == 18 and merged.first_window.notna().all()
starts = manifest.set_index("window_id").start_time
assert np.allclose(merged.off1_start, merged.first_window.map(starts), rtol=0, atol=1e-8)
assert np.allclose(merged.off2_start, merged.second_window.map(starts), rtol=0, atol=1e-8)
assert np.isclose(merged.delta_A_obs, merged.A2_150_180 - merged.A1_150_180).all()
for feature in ("delta_amplitude", "delta_late"):
    da = merged.delta_A_obs.to_numpy()
    dr = merged[feature].to_numpy()
    valid = (da != 0) & (dr != 0)
    merged[f"{feature}_same_direction"] = pd.array(
        np.where(valid, np.sign(da) == np.sign(dr), None), dtype="boolean"
    )

cols = [
    "patient_id",
    "first_window",
    "second_window",
    "first_cycle",
    "second_cycle",
    "off1_start",
    "off2_start",
    "A1_150_180",
    "A2_150_180",
    "delta_A_obs",
    "first_amplitude",
    "second_amplitude",
    "delta_amplitude",
    "delta_amplitude_same_direction",
    "first_late",
    "second_late",
    "delta_late",
    "delta_late_same_direction",
    "delta_R",
]
merged[cols].sort_values("patient_id").to_csv(
    O / "phase_18patient_observed_correspondence.csv", index=False
)
summary = {
    "analysis": "Descriptive same-patient sign comparison; model was calibrated to these observations, so this is not independent validation.",
    "matched_patients": len(merged),
    "time_definition": "First two actual OFF episodes >=180 days, median observed androgen within 150-180 days in each episode, comparing second minus first.",
    "zero_sign_rule": "A tie in either change has undefined direction and is excluded from directional denominators.",
}
for feature in ("delta_amplitude", "delta_late"):
    x = merged[f"{feature}_same_direction"]
    summary[feature] = {
        "same_direction": int(x.fillna(False).sum()),
        "opposite_direction": int((~x).fillna(False).sum()),
        "ties": int(x.isna().sum()),
        "denominator": int(x.notna().sum()),
    }
for f in [
    R / "matched_off_180day_pairs.csv",
    O / "phase_pair_changes.csv",
    O / "phase_episode_manifest.csv",
]:
    summary[str(f.relative_to(ROOT)) + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
(O / "phase_18patient_observed_correspondence.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
