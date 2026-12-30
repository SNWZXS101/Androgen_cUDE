"""One six-state conditional UDE, trained jointly on 66 longitudinal records."""

import copy, math, os, sys, random, shutil, hashlib
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd, torch
from scipy.special import logit, expit
from scipy.integrate import solve_ivp, quad
from src import model as base_model


class Adapter:
    model = base_model

    @staticmethod
    def bounds(raw, lo, hi):
        return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.sigmoid(raw))

    @staticmethod
    def inv(v, lo, hi):
        return logit(
            np.clip(
                (np.log(np.clip(v, lo, hi)) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0.002, 0.998
            )
        )


old = Adapter()
ROOT = Path(__file__).resolve().parents[1]
IDS = sorted(
    pd.read_csv(ROOT / "results/cohort_manifest.csv")
    .query("included == True")
    .patient_id.astype(int)
    .tolist()
)
assert len(IDS) == 66
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)
CFG = {
    "seed": 20261105,
    "updates": 2000,
    "warm_updates": 200,
    "warm_P_weight": 0.1,
    "tau_D_on": 1.0,
    "tau_D_off": 30.0,
    "tau_E": 90.0,
    "lambda_A": 0.064,
    "dX": 0.0039,
    "delta": 0.013,
    "cP": 0.25,
    "H0": 0.15,
    "fC": 0.95,
    "rho_max": 6.0,
    "tau_bounds": [10.0, 365.0],
    "alpha_max": 0.8,
    "mu_bounds": [0.002, 0.5],
    "S_ratio_bounds": [0.05, 20.0],
    "step": 1.0,
    "lr_theta": 0.002,
    "lr_condition": 0.006,
    "lr_mechanism": 0.003,
    "regularization": 0.0001,
}


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(3, 12)
        self.l2 = torch.nn.Linear(12, 12)
        self.l3 = torch.nn.Linear(12, 5)
        torch.nn.init.normal_(self.l3.weight, 0.0, 0.08)
        with torch.no_grad():
            self.l3.bias.zero_()
            self.l3.bias[0] = -2.2

    def forward(self, v, z, b):
        f = self.l3(torch.tanh(self.l2(torch.tanh(self.l1(v)))))
        shared = 6 * torch.sigmoid(f[..., 0])
        rho = 6 * torch.sigmoid(f[..., 0] + b[:, None] + torch.sum(z[:, None, :] * f[..., 1:], -1))
        return rho, shared, f


@torch.jit.script
def growth(A: torch.Tensor, q: torch.Tensor, K: torch.Tensor):
    m = torch.maximum(A, 2 * q)
    safe = torch.where(m > 0, m, torch.ones_like(m))
    a = A / safe
    b = 2 * q / safe
    den = a * a + b * b
    den = torch.where(den > 0, den, torch.ones_like(den))
    v = 4 * (A / (K + A)) * a * b / den
    return torch.where(m > 0, v, torch.zeros_like(v))


@torch.jit.script
def integrate(
    t: torch.Tensor,
    rho: torch.Tensor,
    barC: torch.Tensor,
    a0: torch.Tensor,
    p0: torch.Tensor,
    mu: torch.Tensor,
    S: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
):
    A = a0
    q = A / 2
    X = torch.ones_like(A)
    P = p0
    G0 = 2 * a0 / (10 + a0)
    As = [A]
    qs = [q]
    Xs = [X]
    Ps = [P]
    for j in range(t.shape[1] - 1):
        dt = t[:, j + 1] - t[:, j]
        K = 10 * (1 - alpha * barC[:, j])
        G = growth(A, q, K)
        H = 0.15 + 0.85 * G / (G + G0)
        Ae = A * torch.exp(-0.064 * dt) + rho[:, j] * (-torch.expm1(-0.064 * dt)) / 0.064
        qe = q * torch.exp(-dt / tau) + 0.25 * (A + Ae) * (-torch.expm1(-dt / tau))
        v = mu * G - 0.0039
        safe = torch.where(torch.abs(v) < 1e-10, torch.ones_like(v), v)
        integ = torch.where(torch.abs(v) < 1e-10, dt, torch.expm1(v * dt) / safe)
        Xe = X * torch.exp(v * dt) / (1 + 0.013 * X * integ)
        target = S * (0.05 * 0.5 * (A + Ae) / a0 + 0.95 * 0.5 * (X + Xe) * H / 0.575)
        Pe = P * torch.exp(-0.25 * dt) + target * (-torch.expm1(-0.25 * dt))
        A = Ae
        q = qe
        X = Xe
        P = Pe
        As.append(A)
        qs.append(q)
        Xs.append(X)
        Ps.append(P)
    return torch.stack(As, 1), torch.stack(qs, 1), torch.stack(Xs, 1), torch.stack(Ps, 1)


def setup(step=1.0):
    events = pd.read_csv(ROOT / "results/sixstate_audit/canonical_events.csv")
    events = events[events.used_for_model == 1]
    frames = [
        events[events.patient_id == i].sort_values("time").reset_index(drop=True) for i in IDS
    ]
    config = {"tau_on": 1.0, "tau_off": 30.0, "tau_E": 90.0}
    b = old.model.make_batch(frames, config, step)
    D = np.zeros(b["D"].shape)
    E = np.zeros_like(D)
    C = np.zeros_like(D)
    for i, (f, g) in enumerate(zip(frames, b["grids"])):
        d = float(f.u.iloc[0])
        e = d
        c = 0.0
        ts = g["t"]
        for j, u in enumerate(g["u"]):
            dt = ts[j + 1] - ts[j]
            tau = 1.0 if u else 30.0
            h = dt / 2
            D[i, j] = u + (d - u) * np.exp(-h / tau)
            E[i, j] = u + (e - u) * np.exp(-h / 90)
            C[i, j] = c + u * h + (d - u) * tau * (-np.expm1(-h / tau))
            c += u * dt + (d - u) * tau * (-np.expm1(-dt / tau))
            d = u + (d - u) * np.exp(-dt / tau)
            e = u + (e - u) * np.exp(-dt / 90)
    b["D"] = torch.tensor(D)
    b["E"] = torch.tensor(E)
    b["C"] = torch.tensor(C)
    b["barC"] = b["C"] / (b["C"] + 365)
    yp = torch.full_like(b["obs"], float("nan"))
    for i, (f, g) in enumerate(zip(frames, b["grids"])):
        for row in f.itertuples():
            if pd.notna(row.psa):
                yp[i, np.argmin(abs(g["t"] - row.time))] = float(row.psa)
    b["psa"] = yp
    b["p0"] = torch.tensor([float(f.psa.iloc[0]) for f in frames])
    random.seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.cuda.manual_seed_all(CFG["seed"])
    net = Network()
    condition = torch.nn.Parameter(torch.randn(len(IDS), 4) * 0.05)
    bias = torch.nn.Parameter(torch.zeros(len(IDS)))
    mu = torch.nn.Parameter(torch.full((len(IDS),), float(old.inv(0.02, *CFG["mu_bounds"]))))
    scale = torch.nn.Parameter(torch.full((len(IDS),), float(old.inv(1.0, 0.05, 20))))
    tau = torch.nn.Parameter(torch.tensor(float(old.inv(90.0, 10, 365))))
    alpha = torch.nn.Parameter(torch.tensor(float(logit(0.2 / 0.8))))
    return frames, b, net, condition, bias, mu, scale, tau, alpha


def phys(b, condition, bias, mu, scale, tau, alpha):
    z = 2 * torch.tanh(condition - condition.mean(0, keepdim=True))
    bi = 3 * torch.tanh(bias - bias.mean())
    return (
        z,
        bi,
        old.bounds(mu, 0.002, 0.5),
        b["p0"] * old.bounds(scale, 0.05, 20),
        old.bounds(tau, 10, 365),
        0.8 * torch.sigmoid(alpha),
    )


def calc(b, net, condition, bias, mu, scale, tau, alpha):
    z, bi, m, S, t, al = phys(b, condition, bias, mu, scale, tau, alpha)
    rho, shared, f = net(torch.stack([b["D"], b["E"], b["barC"]], -1), z, bi)
    A, q, X, P = integrate(b["t"], rho, b["barC"], b["a0"], b["p0"], m, S, t, al)
    return A, q, X, P, rho, shared, f


def loss(b, net, condition, bias, mu, scale, tau, alpha):
    A, q, X, P, rho, shared, f = calc(b, net, condition, bias, mu, scale, tau, alpha)
    return old.model.loss_by_patient(A, b["obs"], 0.3).mean(), old.model.loss_by_patient(
        P, b["psa"], 0.1
    ).mean()


def gradcheck(ck=None):
    f, b, n, z, bi, m, s, t, a = setup()
    if ck is not None:
        n.load_state_dict(ck["network"])
        for v, key in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (s, "scale"),
            (t, "tau"),
            (a, "alpha"),
        ]:
            v.data.copy_(ck[key])
    lp = loss(b, n, z, bi, m, s, t, a)[1]
    g = torch.autograd.grad(lp, n.l3.bias)[0]
    rows = []
    for i in (0, 1):
        eps = 1e-5
        with torch.no_grad():
            n.l3.bias[i] += eps
        hi = float(loss(b, n, z, bi, m, s, t, a)[1].detach())
        with torch.no_grad():
            n.l3.bias[i] -= 2 * eps
        lo = float(loss(b, n, z, bi, m, s, t, a)[1].detach())
        with torch.no_grad():
            n.l3.bias[i] += eps
        fd = (hi - lo) / (2 * eps)
        rows.append(
            dict(
                index=i,
                autograd=float(g[i]),
                finite_difference=fd,
                abs_error=abs(fd - float(g[i])),
            )
        )
    pd.DataFrame(rows).to_csv(
        ROOT
        / (
            "results/six_final_gradient_qa.csv"
            if ck is not None
            else "results/six_gradient_qa.csv"
        ),
        index=False,
    )
    if (
        not torch.isfinite(g).all()
        or float(g.norm()) < 1e-10
        or max(x["abs_error"] for x in rows) > 1e-5
    ):
        raise RuntimeError("PSA-to-network gradient failed")
    return rows


def parameter_gradients(ck):
    f, b, n, z, bi, m, scale, t, a = setup()
    n.load_state_dict(ck["network"])
    for v, key in [
        (z, "condition"),
        (bi, "bias"),
        (m, "mu"),
        (scale, "scale"),
        (t, "tau"),
        (a, "alpha"),
    ]:
        v.data.copy_(ck[key])
    la, lp = loss(b, n, z, bi, m, scale, t, a)
    gz, gb, gm, gs, gt, ga = torch.autograd.grad(la + lp, (z, bi, m, scale, t, a))
    out = {
        "condition_gradient_norm": float(gz.norm()),
        "bias_gradient_norm": float(gb.norm()),
        "mu_gradient_norm": float(gm.norm()),
        "scale_gradient_norm": float(gs.norm()),
        "tau_raw_gradient": float(gt),
        "alpha_raw_gradient": float(ga),
    }
    if not np.isfinite(list(out.values())).all():
        raise RuntimeError("nonfinite final parameter gradients")
    pd.DataFrame([out]).to_csv(ROOT / "results/final_parameter_gradients.csv", index=False)
    return out


def numpy_growth(A, q, K):
    if min(A, q) < -1e-7:
        raise ValueError("negative state in growth")
    A = max(0.0, A)
    q = max(0.0, q)
    m = max(A, 2 * q)
    if m == 0:
        return 0.0
    x = A / m
    y = 2 * q / m
    return 4 * (A / (K + A)) * x * y / (x * x + y * y)


def solve(frame, p, weights, extra=True):
    times = frame.time.to_numpy(float)
    us = frame.u.to_numpy(int)
    a0 = float(frame.androgen.iloc[0])
    p0 = float(frame.psa.iloc[0])
    g0 = 2 * a0 / (10 + a0)
    d = e = float(us[0])
    c = 0.0
    y = np.array([a0, a0 / 2, 1.0, p0])
    switch = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]
    req = np.unique(np.r_[times, np.arange(0, times[-1] + 1, 1.0)]) if extra else times
    req = req[req <= times[-1]]
    out = []
    w1, b1, w2, b2, w3, b3 = weights

    def rate(d, e, c):
        v = np.array([d, e, c / (c + 365)])
        f = w3 @ np.tanh(w2 @ np.tanh(w1 @ v + b1) + b2) + b3
        shared = 6 * expit(f[0])
        rho = 6 * expit(f[0] + p["bias"] + np.dot(p["z"], f[1:]))
        return rho, shared, f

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
            bar = C / (C + 365)
            K = 10 * (1 - p["alpha"] * bar)
            G = numpy_growth(A, q, K)
            H = 0.15 + 0.85 * G / (G + g0)
            rho, _, _ = rate(D, E, C)
            return [
                rho - 0.064 * A,
                (A / 2 - q) / p["tau"],
                (p["mu"] * G - 0.0039 - 0.013 * X) * X,
                0.25 * (p["S"] * (0.05 * A / a0 + 0.95 * X * H / 0.575) - P),
            ]

        selected = req[(req >= start) & ((req < end) if i + 1 < len(switch) else (req <= end))]
        te = np.unique(np.r_[start, selected, end])
        if end > start:
            sol = solve_ivp(
                rhs, (start, end), y, t_eval=te, method="DOP853", rtol=1e-9, atol=1e-11
            )
            if not sol.success or not np.isfinite(sol.y).all() or sol.y.min() < -1e-7:
                raise RuntimeError("independent integration error: " + sol.message)
            vals = sol.y.T
            y = vals[-1]
            d, e, c = histories(end)
        else:
            vals = np.array([y])
        for tt in selected:
            A, q, X, P = vals[np.searchsorted(te, tt)]
            D, E, C = histories(tt)
            bar = C / (C + 365)
            K = 10 * (1 - p["alpha"] * bar)
            G = numpy_growth(A, q, K)
            H = 0.15 + 0.85 * G / (G + g0)
            rho, shared, f = rate(D, E, C)
            out.append(
                [
                    tt,
                    u,
                    D,
                    E,
                    C,
                    bar,
                    A,
                    q,
                    X,
                    P,
                    G,
                    K,
                    shared,
                    rho - shared,
                    rho,
                    *f,
                    0.25 * p["S"] * 0.05 * A / a0,
                    0.25 * p["S"] * 0.95 * X * H / 0.575,
                ]
            )
    return pd.DataFrame(
        out,
        columns=[
            "time",
            "u",
            "D",
            "E",
            "C",
            "C_bar",
            "A",
            "q",
            "X",
            "P",
            "G",
            "KQ_eff",
            "rho_shared",
            "delta_rho",
            "rho",
            "f0",
            "f1",
            "f2",
            "f3",
            "f4",
            "background_PSA_rate",
            "state_PSA_rate",
        ],
    )


def snapshot(ck=None, step=1.0, emit=False):
    frames, b, n, z, bi, m, s, t, a = setup(step)
    if ck is not None:
        n.load_state_dict(ck["network"])
        for v, key in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (s, "scale"),
            (t, "tau"),
            (a, "alpha"),
        ]:
            v.data.copy_(ck[key])
    zz, bb, mu, S, tau, alpha = [v.detach().numpy() for v in phys(b, z, bi, m, s, t, a)]
    state = n.state_dict()
    weights = tuple(
        state[k].detach().numpy()
        for k in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
    )
    with torch.no_grad():
        A, q, X, P, rho, shared, f = calc(b, n, z, bi, m, s, t, a)
    rows = []
    params = []
    for i, pid in enumerate(IDS):
        p = dict(
            mu=float(mu[i]),
            S=float(S[i]),
            tau=float(tau),
            alpha=float(alpha),
            bias=float(bb[i]),
            z=zz[i],
        )
        df = solve(frames[i], p, weights, emit)
        idx = np.searchsorted(b["grids"][i]["t"], frames[i].time.to_numpy(float))
        at = df.set_index("time").loc[frames[i].time.to_numpy(float)]
        aa = A[i, idx].numpy()
        pp = P[i, idx].numpy()
        rows.append(
            dict(
                patient_id=pid,
                step=step,
                A_log_difference=float(
                    np.mean(abs(np.log(aa + 0.3) - np.log(at.A.to_numpy() + 0.3)))
                ),
                P_log_difference=float(
                    np.mean(abs(np.log(pp + 0.1) - np.log(at.P.to_numpy() + 0.1)))
                ),
                min_A=float(df.A.min()),
                min_q=float(df.q.min()),
                min_X=float(df.X.min()),
                min_P=float(df.P.min()),
                rho_min=float(df.rho.min()),
                rho_max=float(df.rho.max()),
            )
        )
        if emit:
            df.to_csv(
                ROOT / "results/sixstate_trajectories" / f"patient_{pid:03d}.csv", index=False
            )
            params.append(
                dict(
                    patient_id=pid,
                    mu_m=p["mu"],
                    S=p["S"],
                    tau_q=p["tau"],
                    alpha=p["alpha"],
                    bias=p["bias"],
                    **{f"z{k + 1}": float(p["z"][k]) for k in range(4)},
                    A0=float(frames[i].androgen.iloc[0]),
                    P0=float(frames[i].psa.iloc[0]),
                )
            )
    if emit:
        pd.DataFrame(params).to_csv(ROOT / "results/fitted_parameters.csv", index=False)
    df = pd.DataFrame(rows)
    if (
        df.A_log_difference.max() > 0.015
        or df.P_log_difference.max() > 0.015
        or df[["min_A", "min_q", "min_X", "min_P"]].min().min() < 0
    ):
        raise RuntimeError(
            f"mesh/independent validation failed: {df.A_log_difference.max()}, {df.P_log_difference.max()}"
        )
    return df


def quality():
    samples = [
        (0.2, 1.0, 10.0),
        (1.0, 1.0, 10.0),
        (2.0, 1.0, 10.0),
        (1e-100, 1e-100, 10.0),
        (0.0, 0.0, 10.0),
    ]
    rows = []
    for q, A, K in samples:
        y = growth(torch.tensor(A), torch.tensor(q), torch.tensor(K))
        yn = numpy_growth(A, q, K)
        rows.append(dict(A=A, q=q, K=K, G_torch=float(y), G_numpy=yn, abs_diff=abs(float(y) - yn)))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/sixstate_audit/growth_qa.csv", index=False)
    if not np.isfinite(df.G_torch).all() or (df.G_torch < 0).any() or df.abs_diff.max() > 1e-12:
        raise RuntimeError("growth validation failed")
    deriv = []
    for A, q, K in [(1.0, 0.2, 10.0), (1.0, 2.0, 10.0), (10.0, 5.0, 7.0)]:
        at = torch.tensor(A, requires_grad=True)
        qt = torch.tensor(q, requires_grad=True)
        atg, qtg = torch.autograd.grad(growth(at, qt, torch.tensor(K)), (at, qt))
        eps = 1e-5
        da = (numpy_growth(A + eps, q, K) - numpy_growth(A - eps, q, K)) / (2 * eps)
        dq = (numpy_growth(A, q + eps, K) - numpy_growth(A, q - eps, K)) / (2 * eps)
        deriv.append(max(abs(float(atg) - da), abs(float(qtg) - dq)))
    if max(deriv) > 1e-7:
        raise RuntimeError("growth derivative check failed")
    history = []
    for d0, u, dt in [(0.2, 1.0, 3.0), (0.8, 0.0, 123.0), (1.0, 1.0, 80.0), (0.0, 0.0, 5.0)]:
        tau = 1.0 if u else 30.0
        exact = u * dt + (d0 - u) * tau * (-np.expm1(-dt / tau))
        num = quad(lambda t: u + (d0 - u) * np.exp(-t / tau), 0, dt, epsabs=1e-10)[0]
        history.append(
            dict(
                D0=d0,
                u=u,
                duration=dt,
                analytic_C=exact,
                quadrature_C=num,
                abs_error=abs(exact - num),
            )
        )
    hd = pd.DataFrame(history)
    hd.to_csv(ROOT / "results/sixstate_audit/history_qa.csv", index=False)
    if hd.abs_error.max() > 1e-8 or (hd.analytic_C < 0).any():
        raise RuntimeError("cumulative history integration failed")
    frames, b, n, z, bi, m, s, t, a = setup()
    lp = loss(b, n, z, bi, m, s, t, a)[1]
    alpha_grad = float(torch.autograd.grad(lp, a)[0])
    g = gradcheck()
    d = snapshot()
    d.to_csv(ROOT / "results/sixstate_audit/solver_qa.csv", index=False)
    return {
        "growth_gradient_max_error": max(deriv),
        "history_quadrature_max_error": float(hd.abs_error.max()),
        "initial_alpha_psa_gradient": alpha_grad,
        "gradient_max_abs_error": max(x["abs_error"] for x in g),
        "max_A_log_error": float(d.A_log_difference.max()),
        "max_P_log_error": float(d.P_log_difference.max()),
    }


def train(resume=False):
    frames, b, n, z, bi, m, s, t, a = setup()
    initial = {k: v.detach().clone() for k, v in n.state_dict().items()}
    opt = torch.optim.Adam(
        [
            {"params": list(n.parameters()), "lr": CFG["lr_theta"]},
            {"params": [z, bi], "lr": CFG["lr_condition"]},
            {"params": [m, s, t, a], "lr": CFG["lr_mechanism"]},
        ]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda j: 0.2 + 0.8 * (1 - j / CFG["updates"]))
    start = 0
    best = float("inf")
    beststate = None
    hist = []
    path = ROOT / "models/sixstate/progress.pt"
    sources = [
        ROOT / "src/six66.py",
        ROOT / "src/model.py",
        ROOT / "MODEL_SPEC_6STATE.txt",
        ROOT / "config/run_config.yaml",
        ROOT / "results/sixstate_audit/canonical_events.csv",
    ]
    signature = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    }

    def capture(j):
        return {
            "network": copy.deepcopy(n.state_dict()),
            "condition": z.detach().clone(),
            "bias": bi.detach().clone(),
            "mu": m.detach().clone(),
            "scale": s.detach().clone(),
            "tau": t.detach().clone(),
            "alpha": a.detach().clone(),
            "optimizer": copy.deepcopy(opt.state_dict()),
            "scheduler": copy.deepcopy(sched.state_dict()),
            "rng": torch.get_rng_state().clone(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "epoch": j,
            "patient_ids": IDS,
            "input_source_hashes": signature,
        }

    if resume:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        n.load_state_dict(ck["network"])
        for o, key in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (s, "scale"),
            (t, "tau"),
            (a, "alpha"),
        ]:
            o.data.copy_(ck[key])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng"):
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        if (
            ck["config"] != CFG
            or ck["patient_ids"] != IDS
            or ck["input_source_hashes"] != signature
        ):
            raise RuntimeError("Checkpoint cohort, config or source mismatch")
        start = ck["epoch"]
        best = ck["best_loss"]
        beststate = ck["best_state"]
        hist = (
            pd.read_csv(ROOT / "logs/training_history.csv")
            .query("epoch <= @start")
            .to_dict("records")
        )
    for epoch in range(start + 1, CFG["updates"] + 1):
        opt.zero_grad()
        la, lp = loss(b, n, z, bi, m, s, t, a)
        zc, bc, *_ = phys(b, z, bi, m, s, t, a)
        reg = CFG["regularization"] * (zc.square().mean() + bc.square().mean())
        L = la + (CFG["warm_P_weight"] if epoch <= CFG["warm_updates"] else 1.0) * lp + reg
        if not torch.isfinite(L):
            raise RuntimeError(f"nonfinite loss at {epoch}")
        value = float(L.detach())
        if epoch > CFG["warm_updates"] and value < best:
            best = value
            beststate = capture(epoch - 1)
        L.backward()
        gn = math.sqrt(sum(float(p.grad.square().sum()) for p in n.parameters()))
        ag = float(a.grad.abs())
        zg = float(z.grad.norm())
        if not np.isfinite([gn, ag, zg]).all():
            raise RuntimeError("nonfinite gradient")
        change = math.sqrt(
            sum(float((v.detach() - initial[k]).square().sum()) for k, v in n.state_dict().items())
        )
        torch.nn.utils.clip_grad_norm_(list(n.parameters()) + [z, bi, m, s, t, a], 1.0)
        opt.step()
        sched.step()
        zp, bp, mp, Sp, tp, ap = phys(b, z, bi, m, s, t, a)
        hist.append(
            dict(
                epoch=epoch,
                phase="androgen_weighted" if epoch <= 200 else "joint",
                loss_total=value,
                loss_A=float(la.detach()),
                loss_P=float(lp.detach()),
                grad_theta=gn,
                grad_condition=zg,
                grad_alpha=ag,
                theta_change=change,
                tau_q=float(tp.detach()),
                alpha=float(ap.detach()),
                lr_theta=float(opt.param_groups[0]["lr"]),
            )
        )
        if epoch % 200 == 0 or epoch == CFG["updates"]:
            ck = capture(epoch)
            ck.update(best_loss=best, best_state=beststate, config=CFG)
            tmp = path.with_suffix(".tmp")
            torch.save(ck, tmp)
            os.replace(tmp, path)
            shutil.copy2(path, ROOT / "models/sixstate" / f"epoch_{epoch:04d}.pt")
            pd.DataFrame(hist).to_csv(ROOT / "logs/training_history.csv", index=False)
        if epoch % 100 == 0:
            print(
                "update",
                epoch,
                "A",
                round(float(la.detach()), 5),
                "P",
                round(float(lp.detach()), 5),
                "alpha",
                round(float(ap.detach()), 5),
                flush=True,
            )
    with torch.no_grad():
        la, lp = loss(b, n, z, bi, m, s, t, a)
        zz, bb, *_ = phys(b, z, bi, m, s, t, a)
        last = float(la + lp + CFG["regularization"] * (zz.square().mean() + bb.square().mean()))
    if last < best:
        best = last
        beststate = capture(CFG["updates"])
    beststate.update(
        best_loss=best,
        updates_completed=CFG["updates"],
        selected_epoch=beststate["epoch"],
        config=CFG,
    )
    torch.save(beststate, ROOT / "models/sixstate/final.pt")
    return {"updates": CFG["updates"], "selected_epoch": beststate["epoch"], "best_loss": best}
