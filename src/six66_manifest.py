"""Cohort and input-file manifests for the trial archive."""

import hashlib, json
from pathlib import Path
import pandas as pd


def run(root):
    root = Path(root)
    a = root / "results/sixstate_audit"
    raw = pd.read_csv(a / "raw_rows.csv")
    ev = pd.read_csv(a / "canonical_events.csv")
    inc = pd.read_csv(a / "patient_inclusion.csv")
    ev = ev[ev.used_for_model == 1]
    rows = []
    for row in inc.itertuples():
        f = ev[ev.patient_id == row.patient_id].sort_values("time")
        r = raw[raw.patient_id == row.patient_id]
        rows.append(
            dict(
                patient_id=int(row.patient_id),
                target=bool(row.target),
                included=bool(row.eligible),
                reason=row.reason,
                raw_rows=len(r),
                baseline_date=row.baseline_date if row.eligible else None,
                last_date=str(f.date.iloc[-1]) if len(f) else None,
                A_count=int(f.androgen.notna().sum()),
                PSA_count=int(f.psa.notna().sum()),
                A_missing=int(f.androgen.isna().sum()),
                PSA_missing=int(f.psa.isna().sum()),
                A_zero=int((f.androgen == 0).sum()),
                PSA_zero=int((f.psa == 0).sum()),
                A0=float(f.androgen.iloc[0]) if len(f) else None,
                P0=float(f.psa.iloc[0]) if len(f) else None,
                baseline_A_below_offset=bool(f.androgen.iloc[0] < 0.3) if len(f) else None,
            )
        )
    cohort = pd.DataFrame(rows)
    cohort.to_csv(root / "results/cohort_manifest.csv", index=False)
    members = pd.read_csv(a / "raw_manifest.csv")
    members["patient_id"] = members.member.str.extract(r"patient(\d+)\.txt$")[0]
    members["unit_statement"] = (
        "Archive readme does not specify units; protocol adopts androgen nmol/L and PSA ng/mL"
    )
    outer = []
    for name in ["data/raw/dataTanaka.zip", "data/raw/bruchovsky_S3_parameters.csv"]:
        p = root / name
        outer.append(
            {
                "member": name,
                "size_bytes": p.stat().st_size,
                "crc32": None,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "is_directory": False,
                "patient_id": None,
                "unit_statement": "Input file; S3 supplies IDs only",
            }
        )
    pd.concat([pd.DataFrame(outer), members], ignore_index=True).to_csv(
        root / "results/source_manifest.csv", index=False
    )
    if (
        int(cohort.included.sum()) != 66
        or int(cohort.baseline_A_below_offset.fillna(False).sum()) > 0
    ):
        raise RuntimeError("Cohort or baseline mismatch; audit required")
    info = {
        "included": 66,
        "A_count": int(cohort.A_count.sum()),
        "PSA_count": int(cohort.PSA_count.sum()),
        "A0_min": float(cohort.A0.min()),
        "P0_min": float(cohort.P0.min()),
        "zero_policy": "zeros retained; offsets 0.3/0.1 are loss stabilizers not detection limits",
        "missing_policy": "missing excluded from corresponding channel only; same-day conflicting channel omitted",
        "ON_OFF": "right-continuous proxy, last row on same date",
        "baseline": "first same-day strictly positive A and PSA",
        "units": "assumed nmol/L and ng/mL, archive does not state units",
    }
    (root / "results/sixstate_audit/manifest_summary.json").write_text(
        json.dumps(info, indent=2), encoding="utf8"
    )
    return info
