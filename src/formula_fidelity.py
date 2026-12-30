"""Numerical fidelity of the published population formulae."""

from pathlib import Path
import importlib.util, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase_onoff"
F = ROOT / "results/phase_onoff"
final = json.loads((F / "symbolic_population_final.json").read_text(encoding="utf8"))["selections"]
metrics = pd.read_csv(F / "clinical_formula_metrics.csv")
curves = pd.read_csv(F / "clinical_formula_curves.csv")
patient = pd.read_csv(F / "population_patient_formula_errors.csv")
spec = importlib.util.spec_from_file_location("rate", F / "population_rate.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows = []
checks = {}
for phase in ("ON", "OFF"):
    ref = json.loads(
        (F / "clinical_reference" / f"{phase.lower()}_simple_exp.json").read_text(encoding="utf8")
    )["params"]
    c = curves[curves.phase == phase].sort_values("elapsed_day")
    t = c.elapsed_day.to_numpy()
    y = mod.population_rate(phase, t)
    x = t / 180
    if phase == "ON":
        formula = (
            0.707360020327672
            * np.exp(10.8320950596492 * x * (2 * x + np.exp(x)) * np.exp(-np.exp(x)))
            / (819.023313962762 * x + np.exp(x))
        )
        ex = ref[0] + ref[1] * np.exp(-t / ref[2])
    else:
        formula = (
            (x + 0.229879013235385)
            * np.exp(-2.75170509994837 * np.exp(-38.8065242029652 * x))
            * np.exp(-0.30330487424903 * np.exp(x))
        )
        ex = ref[0] + ref[1] * (1 - np.exp(-t / ref[2]))
    dense = mod.population_rate(phase, np.linspace(0, 180, 3601))
    assert np.all(np.isfinite(dense)) and dense.min() >= 0
    assert (
        np.max(np.abs(y - formula)) < 1e-13
        and np.max(np.abs(y - c.symbolic_rho)) < 1e-12
        and np.max(np.abs(ex - c.reference_rho)) < 1e-12
    )
    # The saved grid is nonuniform, so time-integrated RMSE is essential.
    p = patient[patient.phase == phase]
    ar = np.sqrt(np.trapezoid((c.symbolic_A - c.neural_A) ** 2, t) / 180)
    expr_a = np.sqrt(np.trapezoid((c.reference_A - c.neural_A) ** 2, t) / 180)
    checks[phase] = {
        "n_grid": len(dense),
        "min": float(dense.min()),
        "max": float(dense.max()),
        "max_abs_saved_curve_discrepancy": float(np.max(np.abs(y - c.symbolic_rho))),
        "A_symbolic_rmse": float(ar),
        "A_exponential_rmse": float(expr_a),
        "patient_n": len(p),
        "patient_rmse_median": float(p.rmse.median()),
        "patient_rmse_q1": float(p.rmse.quantile(0.25)),
        "patient_rmse_q3": float(p.rmse.quantile(0.75)),
        "patient_rmse_p90": float(p.rmse.quantile(0.9)),
    }
    for _, m in metrics[metrics.phase == phase].iterrows():
        r = m.to_dict()
        r["A_transfer_rmse_nmol_L"] = ar if m["method"] == "symbolic" else expr_a
        rows.append(r)

pd.DataFrame(rows).to_csv(OUT / "symbolic_fidelity_summary.csv", index=False)
(OUT / "symbolic_verification.json").write_text(
    json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
)
