"""Source changes at fixed testosterone trajectories, without recalibration."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/robustness_and_benchmarks"
pairs = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv")
out = []
for p in pairs.itertuples(index=False):
    tr = pd.read_csv(ROOT / "results/primary_trajectories" / f"patient_{p.patient_id:03d}.csv")
    t = np.arange(181, dtype=float)
    avg = []
    for start in (p.off1_start, p.off2_start):
        avg.append(np.trapezoid(np.interp(start + t, tr.time, tr.A), t) / 180)
    delta_A = avg[1] - avg[0]
    for lam in [0.032, 0.048, 0.064, 0.08, 0.096]:
        out.append(
            {
                "patient_id": p.patient_id,
                "lambda_A": lam,
                "delta_A_mean": delta_A,
                "delta_rho_formal": p.delta_R,
                "delta_rho_fixed_A_algebra": p.delta_R + (lam - 0.064) * delta_A,
            }
        )
tab = pd.DataFrame(out)
tab.to_csv(OUT / "fixed_A_algebra_patient.csv", index=False)
summary = []
for lam, g in tab.groupby("lambda_A"):
    x = g.delta_rho_fixed_A_algebra
    summary.append(
        {
            "lambda_A": lam,
            "n": len(x),
            "median": x.median(),
            "q1": x.quantile(0.25),
            "q3": x.quantile(0.75),
            "negative": int((x < 0).sum()),
            "positive": int((x > 0).sum()),
            "zero": int((x == 0).sum()),
        }
    )
pd.DataFrame(summary).to_csv(OUT / "fixed_A_algebra_summary.csv", index=False)
positivity = []
for path in sorted((ROOT / "results/primary_trajectories").glob("patient_*.csv")):
    data = pd.read_csv(path, usecols=["patient_id", "A", "rho"])
    pid = int(data.patient_id.iloc[0])
    for lam in [0.032, 0.048, 0.064, 0.08, 0.096]:
        values = data.rho + (lam - 0.064) * data.A
        positivity.append(
            {
                "patient_id": pid,
                "lambda_A": lam,
                "minimum_reexpressed_rho": float(values.min()),
                "any_negative": bool((values < 0).any()),
            }
        )
pd.DataFrame(positivity).to_csv(OUT / "fixed_A_algebra_positivity.csv", index=False)
print("Algebraic re-expression only; no recalibration")
print(pd.DataFrame(summary).to_string(index=False))
