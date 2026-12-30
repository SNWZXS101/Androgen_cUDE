from pathlib import Path
import pandas as pd, numpy as np

O = Path(__file__).resolve().parents[1] / "results/phase_onoff"
a = pd.read_csv(O / "patient_phase_mean_curves.csv")
b = pd.read_csv(O / "population_phase_symbolic_predictions.csv")
out = []
for (ph, pid), g in a.groupby(["phase", "patient_id"]):
    g = g.sort_values("elapsed_day")
    h = b[b.phase == ph].sort_values("elapsed_day")
    t = g.elapsed_day.to_numpy()
    d = g.rho.to_numpy() - h.prediction.to_numpy()
    out.append(
        dict(
            phase=ph,
            patient_id=pid,
            n_windows=int(g.n_windows.iloc[0]),
            rmse=float(np.sqrt(np.trapezoid(d * d, t) / 180)),
            mae=float(np.trapezoid(abs(d), t) / 180),
        )
    )
z = pd.DataFrame(out)
z.to_csv(O / "population_patient_formula_errors.csv", index=False)
print(z.groupby("phase").rmse.quantile([0.5, 0.9]))
