"""Patient-balanced population curves and genetic-programming symbolic search."""

import json, hashlib
import numpy as np, pandas as pd, sympy as sp
from scipy.optimize import least_squares

from gplearn.genetic import SymbolicRegressor
import gplearn.genetic as genetic
from gplearn.functions import make_function
from sklearn import __version__ as sklearn_version
import gplearn
from src.population_means import CK, O, T, curves, patient


def trapezoid_weights(t, cut):
    w = np.zeros(len(t))
    dt = np.diff(t)
    weight = np.where(t[:-1] < cut, 0.5 / cut, 0.5 / (180 - cut))
    w[:-1] += dt * weight / 2
    w[1:] += dt * weight / 2
    return w


def ex(v):
    return np.exp(np.clip(v, -50, 50))


expfun = make_function(function=ex, name="exp", arity=1)
SEEDS = [202611051, 202611052, 202611053]
rows = []
predictions = []
transfer = []
finals = {}
allprograms = {}
raw_frontier = []
xx = sp.symbols("x")
op = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "exp": sp.exp,
}


def makeexpr(nodes):
    const = []
    pos = [0]

    def parse():
        v = nodes[pos[0]]
        pos[0] += 1
        if hasattr(v, "arity"):
            return op[v.name](*[parse() for _ in range(v.arity)])
        if isinstance(v, (int, np.integer)):
            return xx
        sym = sp.Symbol("c" + str(len(const)))
        const.append(float(v))
        return sym

    e = parse()
    return e, const


def metric(t, y, p, cut):
    def rm(a, b):
        x = (t >= a) & (t <= b)
        return np.sqrt(np.trapezoid((p[x] - y[x]) ** 2, t[x]) / (b - a))

    return dict(
        rmse=rm(0, 180),
        early_rmse=rm(0, cut),
        late_rmse=rm(cut, 180),
        max_abs=float(np.max(abs(y - p))),
        late_bias=float(np.trapezoid((p - y)[t >= 150], t[t >= 150]) / 30),
    )


config = {
    "tool": "gplearn.SymbolicRegressor",
    "version": gplearn.__version__,
    "sklearn": sklearn_version,
    "algorithm": "genetic programming expression trees",
    "seeds": SEEDS,
    "generations": 40,
    "population_size": 600,
    "init_depth": [2, 5],
    "operators": ["add", "sub", "mul", "div", "exp"],
    "archive": "All evaluated trees streamed from _parallel_evolve before gplearn prunes its historical populations; final numerical optimization applies to up to 100 distinct surviving trees per phase.",
    "A_reference": "Piecewise linear-source convolution of neural rho from original ODE phase-start A; consistency with original independent ODE at shared time points in population_A_ode_consistency.csv.",
    "protected_search": "gplearn protected division and exp clip ±50; final expressions use ordinary operations and are independently checked",
    "selection": "valid unprotected dense 0-180, nonnegative <=6, <=30 nodes, prefer weighted RMSE within 15% of best with minimum complexity",
    "weights": "ON 0–7 and 7–180 each 1/2; OFF 0–60 and 60–180 each 1/2; trapezoid within segment",
    "units": "x=s/180 day; y=rho/(1 nmol L^-1 day^-1)",
    "source_sha256": hashlib.sha256(CK.read_bytes()).hexdigest(),
}
(O / "symbolic_search_config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
for phase in ("ON", "OFF"):
    c = curves[curves.phase == phase]
    y = c["mean"].to_numpy()
    cut = 7 if phase == "ON" else 60
    weight = trapezoid_weights(T, cut)
    x = (T / 180)[:, None]
    programs = []
    for seed in SEEDS:
        archive = O / f"symbolic_trees_{phase}_{seed}.jsonl"
        orig_evolve = genetic._parallel_evolve
        generation = [0]
        best_by_length = {}

        def record_evolve(*args, **kwargs):
            result = orig_evolve(*args, **kwargs)
            with archive.open("a", encoding="utf8") as out:
                for prog in result:
                    nodes = [
                        {"op": v.name, "arity": v.arity}
                        if hasattr(v, "arity")
                        else {"input": int(v)}
                        if isinstance(v, (int, np.integer))
                        else {"constant": float(v)}
                        for v in prog.program
                    ]
                    out.write(
                        json.dumps(
                            {
                                "generation": generation[0],
                                "raw_weighted_rmse": float(prog.raw_fitness_),
                                "nodes": nodes,
                                "length": prog.length_,
                                "depth": prog.depth_,
                            }
                        )
                        + "\n"
                    )
                    old = best_by_length.get(prog.length_)
                    if old is None or prog.raw_fitness_ < old["raw_weighted_rmse"]:
                        best_by_length[prog.length_] = {
                            "phase": phase,
                            "seed": seed,
                            "generation": generation[0],
                            "length": prog.length_,
                            "raw_weighted_rmse": float(prog.raw_fitness_),
                            "tree": str(prog),
                        }
            generation[0] += 1
            return result

        archive.write_text("", encoding="utf8")
        genetic._parallel_evolve = record_evolve
        model = SymbolicRegressor(
            population_size=600,
            generations=40,
            tournament_size=20,
            stopping_criteria=0.00001,
            const_range=(-3, 3),
            init_depth=(2, 5),
            function_set=("add", "sub", "mul", "div", expfun),
            metric="rmse",
            parsimony_coefficient=0.00005,
            p_crossover=0.85,
            p_subtree_mutation=0.05,
            p_hoist_mutation=0.03,
            p_point_mutation=0.05,
            max_samples=1.0,
            random_state=seed,
            n_jobs=1,
            low_memory=False,
        )
        try:
            model.fit(x, y, sample_weight=weight)
        finally:
            genetic._parallel_evolve = orig_evolve
        print(phase, seed, "generations", len(model.run_details_["generation"]), flush=True)
        raw_frontier.extend(best_by_length.values())
        for gen, group in enumerate(model._programs):
            if group:
                for p in group:
                    if p is not None and p.length_ <= 30:
                        programs.append((seed, gen, p))
        allprograms[str(seed) + "_" + phase] = len(model.run_details_["generation"])
    # Optimize numerical constants for an error/complexity frontier of raw trees.
    programs.sort(key=lambda a: a[2].raw_fitness_)
    candidates = []
    seen = set()
    for seed, gen, prog in programs:
        if len(candidates) >= 100:
            break
        try:
            expr, co = makeexpr(prog.program)
            key = str(expr)
            if key in seen or len(co) > 8:
                continue
            seen.add(key)
            syms = sorted(expr.free_symbols - {xx}, key=lambda q: int(str(q)[1:]))
            co = [co[int(str(v)[1:])] for v in syms]
            fn = sp.lambdify((xx, *syms), expr, modules="numpy", cse=True)

            def evaluate(t, v):
                with np.errstate(all="ignore"):
                    out = np.asarray(fn(t / 180, *v), float)
                    return np.broadcast_to(out, np.shape(t)).copy()

            def residual(v):
                try:
                    out = evaluate(T, v)
                    return np.nan_to_num(
                        (out - y) * np.sqrt(weight), nan=1e6, posinf=1e6, neginf=-1e6
                    )
                except Exception:
                    return np.ones(len(T)) * 1e6

            if co:
                opt = least_squares(residual, co, max_nfev=200, bounds=(-1000, 1000))
                vals = opt.x
            else:
                vals = np.array([])
            dense = np.linspace(0, 180, 3601)
            v = evaluate(dense, vals)
            if not np.all(np.isfinite(v)) or v.min() < 0 or v.max() > 6:
                continue
            # Exclude near-poles even if the dense grid did not land exactly on one.
            den = sp.denom(sp.together(expr))
            df = sp.lambdify((xx, *syms), den, "numpy")
            dv = np.asarray(df(dense / 180, *vals))
            dv = np.broadcast_to(dv, dense.shape)
            if (
                not np.all(np.isfinite(dv))
                or np.min(abs(dv)) < 1e-6
                or np.any(dv[:-1] * dv[1:] < 0)
            ):
                continue
            pred = evaluate(T, vals)
            m = metric(T, y, pred, cut)
            score = float(np.sqrt(np.sum(weight * (pred - y) ** 2)))
            fitted = expr.subs(dict(zip(syms, map(float, vals))))
            candidates.append(
                dict(
                    phase=phase,
                    seed=seed,
                    generation=gen,
                    tree=str(prog),
                    nodes=prog.length_,
                    simplified_operations=int(sp.count_ops(fitted)),
                    depth=prog.depth_,
                    n_constants=len(vals),
                    effective_float_coefficients=len(fitted.atoms(sp.Float)),
                    constants=json.dumps(vals.tolist()),
                    expression=str(fitted),
                    weighted_rmse=score,
                    valid_dense=True,
                    **m,
                )
            )
        except Exception:
            continue
    if not candidates:
        raise RuntimeError("No valid searched candidate: " + phase)
    best = min(v["weighted_rmse"] for v in candidates)
    feasible = [v for v in candidates if v["weighted_rmse"] <= best * 1.15]
    winner = min(feasible, key=lambda v: (v["nodes"], v["weighted_rmse"]))
    winner["selected"] = True
    for v in candidates:
        v.setdefault("selected", False)
    rows.extend(candidates)
    finals[phase] = winner
    expression = sp.sympify(winner["expression"], locals={"x": xx})
    f = sp.lambdify(xx, expression, "numpy")
    pred = np.broadcast_to(np.asarray(f(T / 180), float), T.shape)
    a0 = c.A_mean.iloc[0]
    dt = np.diff(T)
    dec = np.exp(-0.064 * dt)
    k0 = -np.expm1(-0.064 * dt) / 0.064
    k1 = 1 / 0.064 - k0 / (0.064 * dt)
    ap = np.empty(len(T))
    ap[0] = a0
    for j in range(len(dt)):
        ap[j + 1] = ap[j] * dec[j] + pred[j] * k0[j] + (pred[j + 1] - pred[j]) * k1[j]
    predictions.extend(
        dict(phase=phase, elapsed_day=t, mean=y[k], prediction=pred[k], residual=pred[k] - y[k])
        for k, t in enumerate(T)
    )
    transfer.extend(
        dict(
            phase=phase,
            elapsed_day=t,
            A_mean=c.A_mean.iloc[k],
            A_symbolic=ap[k],
            difference=ap[k] - c.A_mean.iloc[k],
        )
        for k, t in enumerate(T)
    )
    print("SELECTED", phase, winner, flush=True)
pd.DataFrame(rows).to_csv(O / "symbolic_population_candidates.csv", index=False)
pd.DataFrame(predictions).to_csv(O / "population_phase_symbolic_predictions.csv", index=False)
pd.DataFrame(transfer).to_csv(O / "population_mean_A_transfer.csv", index=False)
pr = pd.DataFrame(patient)
pred = pd.DataFrame(predictions)
errors = []
for (phase, pid), g in pr.groupby(["phase", "patient_id"]):
    pred_phase = pred[pred.phase == phase].sort_values("elapsed_day")
    g = g.sort_values("elapsed_day")
    d = g.rho.to_numpy() - pred_phase.prediction.to_numpy()
    errors.append(
        {
            "phase": phase,
            "patient_id": pid,
            "n_windows": int(g.n_windows.iloc[0]),
            "rmse": float(np.sqrt(np.trapezoid(d * d, T) / 180)),
            "mae": float(np.trapezoid(abs(d), T) / 180),
        }
    )
pd.DataFrame(errors).to_csv(O / "population_patient_formula_errors.csv", index=False)
front = pd.DataFrame(raw_frontier).sort_values(["phase", "seed", "length"])
front["pareto"] = front.groupby(["phase", "seed"]).raw_weighted_rmse.transform(
    lambda s: s.eq(s.cummin())
)
front.to_csv(O / "symbolic_raw_complexity_frontier.csv", index=False)
(O / "symbolic_population_final.json").write_text(
    json.dumps({"selections": finals, "generations_completed": allprograms}, indent=2),
    encoding="utf8",
)
functions = "import numpy as np\ndef population_rate(phase, s):\n    s = np.asarray(s, dtype=float)\n    if np.any(~np.isfinite(s)) or np.any((s < 0) | (s > 180)): raise ValueError('s must be finite and within 0–180 days')\n    x = s/180.0\n"
mat = "function y=population_rate(phase,s)\nif any(~isfinite(s(:))) || any(s(:)<0 | s(:)>180), error('s must be finite and within 0–180 days'); end\nx=s./180;\nswitch upper(phase)\n"
for phase in ("ON", "OFF"):
    expr = sp.sympify(finals[phase]["expression"], locals={"x": xx})
    py = sp.pycode(expr).replace("math.exp", "np.exp")
    mc = sp.octave_code(expr)
    functions += f"    if phase.upper() == '{phase}': return {py}\n"
    mat += f"case '{phase}'\n y={mc};\n"
functions += "    raise ValueError('phase must be ON or OFF')\n"
mat += "otherwise\n error('phase must be ON or OFF');\nend\nend\n"
(O / "population_rate.py").write_text(functions, encoding="utf8")
(O / "population_rate.m").write_text(mat, encoding="utf8")
(O / "symbolic_population_latex.json").write_text(
    json.dumps(
        {
            phase: sp.latex(sp.sympify(finals[phase]["expression"], locals={"x": xx}))
            for phase in ("ON", "OFF")
        },
        indent=2,
    ),
    encoding="utf8",
)
