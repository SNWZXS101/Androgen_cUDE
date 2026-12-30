"""Evaluate a 60-coefficient approximation to the neural source."""

import os, json, importlib

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import OrthogonalMatchingPursuit
from src import six66 as s
from src import six66_symbolic as solver

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def run():
    global solver
    solver = importlib.reload(
        solver
    )  # The sparse run substitutes its own callback; restore this reference's five-output rate.
    data = pd.read_csv(OUT / "shared_function_samples.csv")
    par = pd.read_csv(OUT / "fitted_parameters.csv").set_index("patient_id")
    rng = np.random.default_rng(20261105)
    chosen = []
    for _, g in data.groupby(["patient_id", "u"]):
        chosen.extend(rng.choice(g.index.to_numpy(), min(len(g), 600), replace=False))
    chosen = np.array(sorted(set(chosen)))
    X = PolynomialFeatures(3, include_bias=False).fit_transform(data[["D", "E", "C_bar"]])
    scale = np.sqrt(np.mean(X[chosen] ** 2, axis=0))
    scale = np.where(scale < 1e-12, 1.0, scale)
    coeff = []
    intercepts = []
    pred = []
    for j in range(5):
        fit = OrthogonalMatchingPursuit(n_nonzero_coefs=12, fit_intercept=True).fit(
            (X / scale)[chosen], data[f"f{j}"].to_numpy()[chosen]
        )
        coef = fit.coef_ / scale
        coeff.append(coef.tolist())
        intercepts.append(float(fit.intercept_))
        pred.append(fit.intercept_ + X @ coef)
    F = np.column_stack(pred)
    z = par.loc[data.patient_id, ["z1", "z2", "z3", "z4"]].to_numpy()
    b = par.loc[data.patient_id, "bias"].to_numpy()
    rho = 6 * expit(F[:, 0] + b + np.sum(z * F[:, 1:], axis=1))
    rmse = float(np.sqrt(np.mean((rho - data.rho.to_numpy()) ** 2)))
    chosen = {
        "coefficients": coeff,
        "intercepts": intercepts,
        "method": "12-term orthogonal matching pursuit for each of five outputs; technical reference only",
        "seed": 20261105,
        "nonzero_coefficients": int(np.count_nonzero(coeff)),
        "rho_RMSE": rmse,
        "neural_parameters_reestimated": False,
    }
    events = pd.read_csv(OUT / "sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    rows = []
    for pid in s.IDS:
        f = events[events.patient_id == pid].sort_values("time").reset_index(drop=True)
        v = par.loc[pid]
        p = {
            "mu": v.mu_m,
            "S": v.S,
            "tau": v.tau_q,
            "alpha": v.alpha,
            "bias": v.bias,
            "z": v[["z1", "z2", "z3", "z4"]].to_numpy(float),
        }
        res = solver.integrate(f, p, chosen)
        ref = (
            pd.read_csv(OUT / "sixstate_trajectories" / f"patient_{pid:03d}.csv")
            .set_index("time")
            .loc[f.time.to_numpy(float)]
        )
        rows.append(
            {
                "patient_id": pid,
                "A_logdiff": float(
                    np.mean(abs(np.log(res.A + 0.3) - np.log(ref.A.to_numpy() + 0.3)))
                ),
                "PSA_logdiff": float(
                    np.mean(abs(np.log(res.P + 0.1) - np.log(ref.P.to_numpy() + 0.1)))
                ),
            }
        )
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "symbolic_reference_reintegration.csv", index=False)
    chosen.update(
        patients_reintegrated=len(m),
        A_logdiff_median=float(m.A_logdiff.median()),
        PSA_logdiff_median=float(m.PSA_logdiff.median()),
        A_logdiff_p90=float(m.A_logdiff.quantile(0.9)),
        PSA_logdiff_p90=float(m.PSA_logdiff.quantile(0.9)),
    )
    (OUT / "symbolic_reference.json").write_text(json.dumps(chosen, indent=2), encoding="utf8")
    fig = OUT / "figure_data/Fig3a.csv"
    v = pd.read_csv(fig)
    v = v[v.series != "reference"]
    v = pd.concat(
        [
            v,
            pd.DataFrame(
                [
                    {
                        "x": chosen["nonzero_coefficients"],
                        "y": rmse,
                        "series": "reference",
                        "patient_id": np.nan,
                        "low": np.nan,
                        "high": np.nan,
                        "value": 60,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    v.to_csv(fig, index=False)
    print({k: v for k, v in chosen.items() if k not in ["coefficients", "intercepts"]}, flush=True)


if __name__ == "__main__":
    run()
