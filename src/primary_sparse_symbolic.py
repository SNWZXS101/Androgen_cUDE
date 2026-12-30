"""Sparse conditional approximation of the full source function."""

import json, ast, os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit
from src import six66 as model
from src import six66_symbolic as solver

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 20261105
EPS = 0.03
BUDGET = {
    "rho_RMSE_max": 0.04,
    "A_trajectory_logdiff_median_max": 0.05,
    "P_trajectory_logdiff_median_max": 0.05,
    "A_trajectory_logdiff_p90_max": 0.15,
    "P_trajectory_logdiff_p90_max": 0.15,
    "A_logMAE_median_increase_max": 0.03,
    "P_logMAE_median_increase_max": 0.03,
    "epsilon_rho": EPS,
    "sample_seed": SEED,
    "sample_max_per_patient_phase": 100,
    "sample_target": "rate residual plus 0.05 times log-rate residual",
    "evaluation": "all observed-support points and all 66 independent full ODE solutions",
    "phase_rule": "within 30 days after recorded treatment switch is transition, remaining points ON or OFF",
}
SPECS = [
    ("linear_4", ["1", "D", "E", "C"], ["1", "D"]),
    ("interaction_6", ["1", "D", "E", "C", "D*E", "D*C"], ["1", "D"]),
    ("quadratic_8", ["1", "D", "E", "C", "D*E", "D*C", "E*C", "C*C"], ["1", "D"]),
    ("memory_6", ["1", "D", "E-D", "C", "D*(E-D)", "D*C"], ["1", "D"]),
    ("conditional_E_6", ["1", "D", "E", "C", "D*E", "D*C"], ["1", "D", "E"]),
    ("conditional_E_8", ["1", "D", "E", "C", "D*E", "D*C", "E*C", "C*C"], ["1", "D", "E"]),
    ("conditional_C_8", ["1", "D", "E", "C", "D*E", "D*C", "E*C", "C*C"], ["1", "D", "C"]),
    ("conditional_DE_8", ["1", "D", "E", "C", "D*E", "D*C", "E*C", "C*C"], ["1", "D", "D*E"]),
]


def values(d, e, c):
    return {
        "1": np.ones_like(d),
        "D": d,
        "E": e,
        "C": c,
        "D*E": d * e,
        "D*C": d * c,
        "E*C": e * c,
        "C*C": c * c,
        "E-D": e - d,
        "D*(E-D)": d * (e - d),
    }


def design(d, e, c, z, terms, cond):
    v = values(d, e, c)
    out = []
    names = []
    for term in terms:
        out.append(v[term])
        names.append(term)
        if term in cond:
            for k in range(4):
                out.append(v[term] * z[:, k])
                names.append(term + "*z" + str(k + 1))
    return np.column_stack(out), names


def predict(d, e, c, z, b, choice):
    d = np.atleast_1d(d)
    e = np.atleast_1d(e)
    c = np.atleast_1d(c)
    z = np.atleast_2d(z)
    x, _ = design(d, e, c, z, choice["terms"], choice["conditional_terms"])
    return 6 * expit(x @ np.asarray(choice["coefficients"]) + b)


def phase_data(df, events):
    phases = np.where(df.u.to_numpy() == 1, "ON", "OFF").astype(object)
    for pid, g in df.groupby("patient_id"):
        ev = events[events.patient_id == pid]
        t = ev.time.to_numpy()
        u = ev.u.to_numpy()
        switch = t[np.flatnonzero(u[1:] != u[:-1]) + 1]
        now = g.time.to_numpy()
        idx = np.searchsorted(switch, now, side="right") - 1
        valid = idx >= 0
        near = np.zeros(len(g), dtype=bool)
        near[valid] = now[valid] - switch[idx[valid]] < 30
        phases[g.index.to_numpy()[near]] = "transition"
    return phases


def run():
    (OUT / "symbolic_budget.json").write_text(json.dumps(BUDGET, indent=2), encoding="utf8")
    data = pd.read_csv(OUT / "shared_function_samples.csv").reset_index(drop=True)
    par = pd.read_csv(OUT / "fitted_parameters.csv").set_index("patient_id")
    events = pd.read_csv(OUT / "sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    assert data.patient_id.nunique() == 66
    data["phase"] = phase_data(data, events)
    rng = np.random.default_rng(SEED)
    picked = []
    for _, g in data.groupby(["patient_id", "phase"]):
        picked.extend(rng.choice(g.index.to_numpy(), min(100, len(g)), replace=False))
    picked = np.sort(np.array(picked))
    data["sampled"] = False
    data.loc[picked, "sampled"] = True
    data["sampling_weight"] = 0.0
    data.loc[picked, "sampling_weight"] = 1.0
    data[
        [
            "patient_id",
            "time",
            "u",
            "phase",
            "D",
            "E",
            "C_bar",
            "rho",
            "sampled",
            "sampling_weight",
        ]
    ].to_csv(OUT / "symbolic_sampling_manifest.csv", index=False)
    d, e, c = [data[x].to_numpy(float) for x in ["D", "E", "C_bar"]]
    z = par.loc[data.patient_id, ["z1", "z2", "z3", "z4"]].to_numpy(float)
    b = par.loc[data.patient_id, "bias"].to_numpy(float)
    y = data.rho.to_numpy()
    choices = []
    for name, terms, cond in SPECS:
        X, names = design(d[picked], e[picked], c[picked], z[picked], terms, cond)
        yt = y[picked]
        bt = b[picked]
        init = np.linalg.lstsq(X, logit(np.clip(yt / 6, 1e-12, 1 - 1e-12)) - bt, rcond=1e-10)[0]

        def fun(v):
            r = 6 * expit(X @ v + bt)
            return np.r_[r - yt, 0.05 * (np.log(r + EPS) - np.log(yt + EPS))]

        def jac(v):
            r = 6 * expit(X @ v + bt)
            q = r * (1 - r / 6)
            return np.vstack([X * q[:, None], X * (0.05 * q / (r + EPS))[:, None]])

        opt = least_squares(fun, init, jac=jac, max_nfev=80, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        pred = predict(
            d, e, c, z, b, {"terms": terms, "conditional_terms": cond, "coefficients": opt.x}
        )
        err = pred - y
        expr = "b+" + "+".join(f"({v:.17g})*({n})" for n, v in zip(names, opt.x))
        nodes = sum(
            isinstance(t, (ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant))
            for t in ast.walk(ast.parse(expr, mode="eval"))
        )
        choices.append(
            {
                "name": name,
                "terms": terms,
                "conditional_terms": cond,
                "coefficient_names": names,
                "coefficients": opt.x.tolist(),
                "term_count": len(terms),
                "nonzero_coefficients": int(np.count_nonzero(abs(opt.x) > 1e-12)),
                "node_count": int(nodes),
                "node_count_definition": "AST binary/unary operations, symbols and constants in expanded pre-sigmoid expression",
                "rho_RMSE": float(np.sqrt(np.mean(err**2))),
                "rho_MAE": float(np.mean(abs(err))),
                "optimization_success": bool(opt.success),
                "optimization_message": str(opt.message),
                "nfev": int(opt.nfev),
            }
        )
        print("fit", name, "rmse", choices[-1]["rho_RMSE"], flush=True)
    allmetrics = []
    baseline = pd.read_csv(OUT / "patient_fit_metrics.csv").set_index("patient_id")

    def ode_rate(D, E, C, p, choice):
        return float(predict(D, E, C / (C + 365), p["z"], p["bias"], choice)[0])

    solver.symbolic_rate = ode_rate
    for choice in choices:
        rows = []
        for pid in model.IDS:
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
            res = solver.integrate(f, p, choice)
            ref = (
                pd.read_csv(OUT / "sixstate_trajectories" / f"patient_{pid:03d}.csv")
                .set_index("time")
                .loc[f.time.to_numpy(float)]
            )
            A = f.androgen.to_numpy(float)
            P = f.psa.to_numpy(float)
            ma = np.isfinite(A)
            mp = np.isfinite(P)
            rows.append(
                {
                    "candidate": choice["name"],
                    "patient_id": pid,
                    "A_logMAE": float(
                        np.mean(abs(np.log(res.A.to_numpy()[ma] + 0.3) - np.log(A[ma] + 0.3)))
                    ),
                    "PSA_logMAE": float(
                        np.mean(abs(np.log(res.P.to_numpy()[mp] + 0.1) - np.log(P[mp] + 0.1)))
                    ),
                    "A_logdiff": float(
                        np.mean(abs(np.log(res.A + 0.3) - np.log(ref.A.to_numpy() + 0.3)))
                    ),
                    "PSA_logdiff": float(
                        np.mean(abs(np.log(res.P + 0.1) - np.log(ref.P.to_numpy() + 0.1)))
                    ),
                }
            )
        m = pd.DataFrame(rows)
        allmetrics += rows
        stats = {
            "A_logdiff_median": float(m.A_logdiff.median()),
            "PSA_logdiff_median": float(m.PSA_logdiff.median()),
            "A_logdiff_p90": float(m.A_logdiff.quantile(0.9)),
            "PSA_logdiff_p90": float(m.PSA_logdiff.quantile(0.9)),
            "A_logMAE_increase": float(m.A_logMAE.median() - baseline.A_logMAE.median()),
            "PSA_logMAE_increase": float(m.PSA_logMAE.median() - baseline.PSA_logMAE.median()),
        }
        choice.update(stats)
        choice["passes_budget"] = bool(
            choice["rho_RMSE"] <= 0.04
            and stats["A_logdiff_median"] <= 0.05
            and stats["PSA_logdiff_median"] <= 0.05
            and stats["A_logdiff_p90"] <= 0.15
            and stats["PSA_logdiff_p90"] <= 0.15
            and stats["A_logMAE_increase"] <= 0.03
            and stats["PSA_logMAE_increase"] <= 0.03
        )
        print("integrated", choice["name"], stats, "passes", choice["passes_budget"], flush=True)

    def violation(v):
        return (
            v["rho_RMSE"] / 0.04
            + v["A_logdiff_median"] / 0.05
            + v["PSA_logdiff_median"] / 0.05
            + v["A_logdiff_p90"] / 0.15
            + v["PSA_logdiff_p90"] / 0.15
        )

    for v in choices:
        v["descriptive_budget_ratio_score"] = violation(v)
    passes = [v for v in choices if v["passes_budget"]]
    best = (
        min(passes, key=lambda v: (v["nonzero_coefficients"], v["rho_RMSE"]))
        if passes
        else min(choices, key=violation)
    )
    best["selection_status"] = "budget_pass" if passes else "no_candidate_passes_budget"
    best["fallback_rule"] = (
        "sum of rho RMSE and A/PSA trajectory-difference medians and 90th percentiles normalized by their respective fixed budgets; applied after initial run to correct an initial rate-only fallback; not validation and no budget was changed"
    )
    latex_terms = []
    cn = best["coefficient_names"]
    cv = best["coefficients"]
    for term in best["terms"]:
        ii = cn.index(term)
        v = cv[ii]
        inside = f"{v:.6g}"
        if term in best["conditional_terms"]:
            for j in range(4):
                inside += f"{cv[ii + j + 1]:+.6g}z_{{i,{j + 1}}}"
        term_latex = term.replace("C", r"\bar C").replace("*", r"\,")
        latex_terms.append(
            ("(" + inside + ")" if term in best["conditional_terms"] else inside)
            + (term_latex if term != "1" else "")
        )
    best["latex_formula"] = (
        r"\begin{aligned}\widehat\rho_i &= 6\,\operatorname{sigmoid}(b_i+"
        + r"\\ &\quad +".join(latex_terms)
        + r")\end{aligned}"
    )
    (OUT / "symbolic_candidates.json").write_text(
        json.dumps({"budget": BUDGET, "candidates": choices, "selected": best["name"]}, indent=2),
        encoding="utf8",
    )
    (OUT / "symbolic_final.json").write_text(json.dumps(best, indent=2), encoding="utf8")
    pd.DataFrame(allmetrics).to_csv(OUT / "symbolic_candidate_reintegrations.csv", index=False)
    met = pd.DataFrame(allmetrics)
    met[met.candidate == best["name"]].to_csv(
        OUT / "symbolic_reintegration_patient_metrics.csv", index=False
    )
    pd.DataFrame({"coefficient": best["coefficient_names"], "value": best["coefficients"]}).to_csv(
        OUT / "symbolic_coefficients_full_precision.csv", index=False
    )
    data["rho_symbolic"] = predict(d, e, c, z, b, best)
    data["abs_error"] = abs(data.rho_symbolic - data.rho)
    data["squared_error"] = (data.rho_symbolic - data.rho) ** 2
    data[["patient_id", "time", "u", "phase", "rho", "rho_symbolic", "abs_error"]].to_csv(
        OUT / "symbolic_rate_pointwise.csv", index=False
    )
    groups = data.groupby(["patient_id", "phase"], as_index=False).agg(
        MAE=("abs_error", "mean"), MSE=("squared_error", "mean"), n=("abs_error", "size")
    )
    groups["RMSE"] = np.sqrt(groups.MSE)
    groups.to_csv(OUT / "symbolic_phase_errors.csv", index=False)
    # Full 66-patient repeat using rounded displayed coefficients; verify roundoff against unrounded solutions.
    rounded = dict(best)
    rounded["coefficients"] = [float(f"{x:.6g}") for x in best["coefficients"]]
    rounded_rows = []
    trajectory_dir = OUT / "primary_symbolic_trajectories"
    trajectory_dir.mkdir(exist_ok=True)
    for pid in model.IDS:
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
        a = solver.integrate(f, p, best)
        a.to_csv(trajectory_dir / f"patient_{pid:03d}.csv", index=False)
        q = solver.integrate(f, p, rounded)
        rounded_rows.append(
            {
                "patient_id": pid,
                "A_logdiff": float(np.mean(abs(np.log(a.A + 0.3) - np.log(q.A + 0.3)))),
                "PSA_logdiff": float(np.mean(abs(np.log(a.P + 0.1) - np.log(q.P + 0.1)))),
            }
        )
    pd.DataFrame(rounded_rows).to_csv(OUT / "symbolic_rounding_verification.csv", index=False)
    # Export executable numerical expressions without inventing additional patient-specific terms.
    names = best["coefficient_names"]
    coef = best["coefficients"]
    expr = " + ".join(f"({v:.17g})*({name.replace('^', '**')})" for name, v in zip(names, coef))
    (OUT / "symbolic_final.py").write_text(
        'import numpy as np\ndef rho(D,E,C,z1,z2,z3,z4,b):\n    """C is the normalized cumulative history Cbar, not raw cumulative exposure."""\n    ell=b + '
        + expr
        + "\n    return 6/(1+np.exp(-np.clip(ell,-700,700)))\n",
        encoding="utf8",
    )
    mexpr = expr.replace("**", ".^").replace("*", ".*")
    (OUT / "symbolic_final.m").write_text(
        "function rho = symbolic_final(D,E,C,z1,z2,z3,z4,b)\n% C denotes Cbar = Cumulative_D/(Cumulative_D+365).\nell=b + "
        + mexpr
        + ";\nrho=6./(1+exp(-max(-700,min(700,ell))));\nend\n",
        encoding="utf8",
    )
    fig = OUT / "figure_data"
    fig.mkdir(exist_ok=True)

    def panel(name, rows):
        v = pd.DataFrame(rows)
        cols = ["x", "y", "series", "patient_id", "low", "high", "value"]
        for col in cols:
            if col not in v:
                v[col] = np.nan
        v[cols].to_csv(fig / f"Fig3{name}.csv", index=False)

    panel(
        "a",
        [
            {
                "x": v["nonzero_coefficients"],
                "y": v["rho_RMSE"],
                "series": "selected" if v["name"] == best["name"] else "candidate",
                "value": v["term_count"],
            }
            for v in choices
        ],
    )
    panel(
        "b",
        [
            {
                "x": float(data.rho.iloc[i]),
                "y": float(data.rho_symbolic.iloc[i]),
                "series": data.phase.iloc[i],
                "patient_id": int(data.patient_id.iloc[i]),
            }
            for i in picked
        ],
    )
    phaseindex = {"ON": 1, "OFF": 2, "transition": 3}
    panel(
        "c",
        [
            {"x": phaseindex[r.phase], "y": r.RMSE, "series": r.phase, "patient_id": r.patient_id}
            for r in groups.itertuples()
        ],
    )
    chosen_met = met[met.candidate == best["name"]]
    panel(
        "d",
        [
            {"x": x, "y": float(getattr(r, col)), "series": s, "patient_id": int(r.patient_id)}
            for r in chosen_met.itertuples()
            for x, col, s in [(1, "A_logdiff", "A"), (2, "PSA_logdiff", "PSA")]
        ],
    )
    # Central local derivatives are descriptive perturbations on actual support, not causal effects.
    for letter, var in [("e", "D"), ("f", "C")]:
        step = 1e-5
        if var == "D":
            up = np.minimum(1, d + step)
            down = np.maximum(0, d - step)
            pr = predict(up, e, c, z, b, best)
            pl = predict(down, e, c, z, b, best)
        else:
            up = np.minimum(1, c + step)
            down = np.maximum(0, c - step)
            pr = predict(d, e, up, z, b, best)
            pl = predict(d, e, down, z, b, best)
        deriv = (pr - pl) / (up - down)
        v = pd.DataFrame({"patient_id": data.patient_id, "derivative": deriv})
        v = (
            v.groupby("patient_id")
            .derivative.agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            .reset_index()
        )
        panel(
            letter,
            [
                {
                    "x": int(r[0]),
                    "y": float(r[1]),
                    "low": float(r[2]),
                    "high": float(r[3]),
                    "series": var,
                    "patient_id": int(r[0]),
                }
                for r in v.itertuples(index=False, name=None)
            ],
        )
    print("final", best["name"], best["selection_status"], flush=True)
    return best


if __name__ == "__main__":
    run()
