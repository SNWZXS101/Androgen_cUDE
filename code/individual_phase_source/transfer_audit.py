"""Concentration transfer error under a piecewise-linear source."""

from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]
O = R / "results/individual_phase_source"
D = pd.read_csv(O / "individual_source_curves.csv")
out = []
for (phase, wid), g in D.groupby(["phase", "episode_id"]):
    g = g.sort_values("t")
    t = g.t.to_numpy()
    rho = g.rho_neural.to_numpy()
    actual = g.A_neural.to_numpy()
    a = np.empty(len(t))
    a[0] = actual[0]
    lam = 0.064
    for j, dt in enumerate(np.diff(t)):
        e = np.exp(-lam * dt)
        m = (rho[j + 1] - rho[j]) / dt
        a[j + 1] = e * a[j] + rho[j] * (1 - e) / lam + m * (dt / lam - (1 - e) / lam**2)
    weights = (
        np.r_[np.diff(t)[0] / 2, (np.diff(t)[:-1] + np.diff(t)[1:]) / 2, np.diff(t)[-1] / 2] / 180
    )
    out.append(
        dict(
            patient_id=g.patient_id.iloc[0],
            episode_id=wid,
            phase=phase,
            linear_interpolation_A_rmse=np.sqrt(np.sum(weights * (a - actual) ** 2)),
            max_abs_A_error=np.max(abs(a - actual)),
        )
    )
pd.DataFrame(out).to_csv(O / "neural_input_interpolation_audit.csv", index=False)
