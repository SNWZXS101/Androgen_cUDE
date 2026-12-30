"""Sparse shared-basis symbolic approximation and 66-patient ODE reintegration."""

import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import expit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import OrthogonalMatchingPursuit
from src import six66 as s

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261105


def fit():
    data = pd.read_csv(ROOT / "results/shared_function_samples.csv")
    params = pd.read_csv(ROOT / "results/fitted_parameters.csv").set_index("patient_id")
    rng = np.random.default_rng(SEED)
    if data.patient_id.nunique() != 66:
        raise RuntimeError("Symbolic samples do not cover all 66 patients")
    # Each patient and recorded ON/OFF group contributes at most 600 actual trajectory points.
    chosen = []
    for _, g in data.groupby(["patient_id", "u"]):
        n = min(len(g), 600)
        chosen.extend(rng.choice(g.index.to_numpy(), n, replace=False).tolist())
    for _, g in data.groupby("patient_id"):
        g = g.sort_values("time")
        t = g.time.to_numpy()
        u = g.u.to_numpy()
        switch = t[np.flatnonzero(u[1:] != u[:-1]) + 1]
        near = np.zeros(len(g), dtype=bool)
        for v in switch:
            near |= abs(t - v) <= 3
        chosen.extend(g.index.to_numpy()[near].tolist())
    chosen = sorted(set(chosen))
    data.loc[chosen].to_csv(ROOT / "results/symbolic_training_samples.csv", index=False)
    inp = data[["D", "E", "C_bar"]].to_numpy(float)
    poly = PolynomialFeatures(3, include_bias=False)
    X = poly.fit_transform(inp)
    names = poly.get_feature_names_out(["D", "E", "Cbar"])
    scale = np.sqrt(np.mean(X[chosen] ** 2, axis=0))
    scale = np.where(scale < 1e-12, 1.0, scale)
    Xn = X / scale
    Z = params.loc[data.patient_id, ["z1", "z2", "z3", "z4"]].to_numpy()
    b = params.loc[data.patient_id, "bias"].to_numpy()
    truth = data.rho.to_numpy()
    candidates = []
    for k in (6, 12, 19):
        weights = []
        intercepts = []
        fs = []
        for j in range(5):
            model = OrthogonalMatchingPursuit(n_nonzero_coefs=k, fit_intercept=True)
            model.fit(Xn[chosen], data.loc[chosen, f"f{j}"].to_numpy())
            coef = model.coef_ / scale
            weights.append(coef.tolist())
            intercepts.append(float(model.intercept_))
            fs.append(model.intercept_ + X @ coef)
        pred = np.column_stack(fs)
        rho = 6 * expit(pred[:, 0] + b + np.sum(Z * pred[:, 1:], axis=1))
        err = rho - truth
        coefarr = np.asarray(weights)
        expr = []
        for j in range(5):
            terms = [
                f"({coefarr[j, i]:.12g})*{names[i].replace(' ', '*')}"
                for i in np.flatnonzero(abs(coefarr[j]) > 1e-12)
            ]
            expr.append(f"({intercepts[j]:.12g})" + "".join(" + " + x for x in terms))
        candidates.append(
            {
                "candidate": f"poly3_omp{k}",
                "max_terms_per_basis": k,
                "operators": ["+", "*", "integer powers 1..3"],
                "term_names": names.tolist(),
                "coefficients": weights,
                "intercepts": intercepts,
                "expressions": expr,
                "nonzero_terms": int((abs(coefarr) > 1e-12).sum()),
                "rho_RMSE_all": float(np.sqrt(np.mean(err**2))),
                "rho_MAE_all": float(np.mean(abs(err))),
            }
        )
    # Fixed rule before examination: smallest candidate with actual-support rho RMSE <= 0.03, otherwise lowest error.
    eligible = [x for x in candidates if x["rho_RMSE_all"] <= 0.03]
    selected = (
        min(eligible, key=lambda x: x["nonzero_terms"])
        if eligible
        else min(candidates, key=lambda x: x["rho_RMSE_all"])
    )
    (ROOT / "results/symbolic_candidates.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "sampling": "actual patient trajectories, stratified by patient and recorded ON/OFF, up to 600 points per stratum plus all saved points within 3 days of a switch",
                "degree": 3,
                "selection": "smallest with rho RMSE <= 0.03 nmol/L/day on actual support; else minimum rho RMSE",
                "candidates": candidates,
                "selected": selected["candidate"],
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return selected


def terms(d, e, c):
    return np.array(
        [
            d,
            e,
            c,
            d * d,
            d * e,
            d * c,
            e * e,
            e * c,
            c * c,
            d**3,
            d * d * e,
            d * d * c,
            d * e * e,
            d * e * c,
            d * c * c,
            e**3,
            e * e * c,
            e * c * c,
            c**3,
        ]
    )


def symbolic_rate(d, e, c, p, chosen):
    x = terms(d, e, c / (c + 365.0))
    f = np.asarray(chosen["intercepts"]) + np.asarray(chosen["coefficients"]) @ x
    return float(6 * expit(f[0] + p["bias"] + np.dot(p["z"], f[1:])))


def integrate(f, p, chosen):
    times = f.time.to_numpy(float)
    us = f.u.to_numpy(int)
    a0 = float(f.androgen.iloc[0])
    p0 = float(f.psa.iloc[0])
    g0 = 2 * a0 / (10 + a0)
    d = e = float(us[0])
    c = 0.0
    y = np.array([a0, a0 / 2, 1.0, p0])
    switch = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]
    out = []
    for i, k in enumerate(switch):
        start = times[k]
        end = times[switch[i + 1]] if i + 1 < len(switch) else times[-1]
        u = int(us[k])
        d0 = d
        e0 = e
        c0 = c
        td = 1.0 if u else 30.0

        def histories(t):
            dt = t - start
            return (
                u + (d0 - u) * np.exp(-dt / td),
                u + (e0 - u) * np.exp(-dt / 90),
                c0 + u * dt + (d0 - u) * td * (-np.expm1(-dt / td)),
            )

        def rhs(t, y):
            A, q, X, P = y
            D, E, C = histories(t)
            K = 10 * (1 - p["alpha"] * C / (C + 365))
            G = s.numpy_growth(A, q, K)
            H = 0.15 + 0.85 * G / (G + g0)
            rho = symbolic_rate(D, E, C, p, chosen)
            return [
                rho - 0.064 * A,
                (A / 2 - q) / p["tau"],
                (p["mu"] * G - 0.0039 - 0.013 * X) * X,
                0.25 * (p["S"] * (0.05 * A / a0 + 0.95 * X * H / 0.575) - P),
            ]

        selected = times[
            (times >= start) & ((times < end) if i + 1 < len(switch) else (times <= end))
        ]
        te = np.unique(np.r_[start, selected, end])
        if end > start:
            sol = solve_ivp(
                rhs, (start, end), y, method="DOP853", t_eval=te, rtol=1e-9, atol=1e-11
            )
            if not sol.success or not np.isfinite(sol.y).all() or sol.y.min() < -1e-7:
                raise RuntimeError("symbolic ODE failure")
            vals = sol.y.T
            y = vals[-1]
            d, e, c = histories(end)
        else:
            vals = np.array([y])
        for t in selected:
            D, E, C = histories(t)
            A, q, X, P = vals[np.searchsorted(te, t)]
            out.append([t, A, q, X, P, symbolic_rate(D, E, C, p, chosen)])
    return pd.DataFrame(out, columns=["time", "A", "q", "X", "P", "rho"])


def run():
    chosen = fit()
    data = pd.read_csv(ROOT / "results/shared_function_samples.csv")
    params = pd.read_csv(ROOT / "results/fitted_parameters.csv").set_index("patient_id")
    poly = PolynomialFeatures(3, include_bias=False)
    X = poly.fit_transform(data[["D", "E", "C_bar"]])
    F = X @ np.asarray(chosen["coefficients"]).T + np.asarray(chosen["intercepts"])
    Z = params.loc[data.patient_id, ["z1", "z2", "z3", "z4"]].to_numpy()
    b = params.loc[data.patient_id, "bias"].to_numpy()
    data["rho_symbolic"] = 6 * expit(F[:, 0] + b + np.sum(Z * F[:, 1:], axis=1))
    data["abs_error"] = abs(data.rho_symbolic - data.rho)
    data["squared_error"] = (data.rho_symbolic - data.rho) ** 2
    data[["patient_id", "time", "u", "rho", "rho_symbolic", "abs_error"]].to_csv(
        ROOT / "results/symbolic_rate_pointwise.csv", index=False
    )
    data.groupby(["patient_id", "u"], as_index=False).agg(
        MAE=("abs_error", "mean"), samples=("abs_error", "size")
    ).to_csv(ROOT / "results/symbolic_patient_phase_errors.csv", index=False)
    phase = data.groupby("u", as_index=False).agg(
        MAE=("abs_error", "mean"), MSE=("squared_error", "mean"), samples=("abs_error", "size")
    )
    phase["RMSE"] = np.sqrt(phase.MSE)
    phase.to_csv(ROOT / "results/symbolic_phase_summary.csv", index=False)
    events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    out = ROOT / "results/symbolic_trajectories"
    out.mkdir(exist_ok=True)
    rows = []
    for pid in s.IDS:
        f = events[events.patient_id == pid].sort_values("time").reset_index(drop=True)
        v = params.loc[pid]
        p = {
            "mu": v.mu_m,
            "S": v.S,
            "tau": v.tau_q,
            "alpha": v.alpha,
            "bias": v.bias,
            "z": v[["z1", "z2", "z3", "z4"]].to_numpy(float),
        }
        sol = integrate(f, p, chosen)
        sol.to_csv(out / f"patient_{pid:03d}.csv", index=False)
        ref = (
            pd.read_csv(ROOT / "results/sixstate_trajectories" / f"patient_{pid:03d}.csv")
            .set_index("time")
            .loc[f.time.to_numpy(float)]
        )
        A = f.androgen.to_numpy(float)
        P = f.psa.to_numpy(float)
        ma = np.isfinite(A)
        mp = np.isfinite(P)
        rows.append(
            {
                "patient_id": pid,
                "A_logMAE": float(
                    np.mean(abs(np.log(sol.A.to_numpy()[ma] + 0.3) - np.log(A[ma] + 0.3)))
                ),
                "PSA_logMAE": float(
                    np.mean(abs(np.log(sol.P.to_numpy()[mp] + 0.1) - np.log(P[mp] + 0.1)))
                ),
                "A_vs_neural_log_difference": float(
                    np.mean(abs(np.log(sol.A + 0.3) - np.log(ref.A.to_numpy() + 0.3)))
                ),
                "PSA_vs_neural_log_difference": float(
                    np.mean(abs(np.log(sol.P + 0.1) - np.log(ref.P.to_numpy() + 0.1)))
                ),
            }
        )
    met = pd.DataFrame(rows)
    met.to_csv(ROOT / "results/symbolic_reintegration_metrics.csv", index=False)
    summary = {
        "candidate": chosen["candidate"],
        "rho_RMSE_all": chosen["rho_RMSE_all"],
        "rho_MAE_all": chosen["rho_MAE_all"],
        "patients_reintegrated": len(met),
        "A_logMAE_median": float(met.A_logMAE.median()),
        "PSA_logMAE_median": float(met.PSA_logMAE.median()),
        "A_vs_neural_median": float(met.A_vs_neural_log_difference.median()),
        "PSA_vs_neural_median": float(met.PSA_vs_neural_log_difference.median()),
    }
    (ROOT / "results/symbolic_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary
