"""Compare blockwise and sequential integration and their gradients."""

from pathlib import Path
import sys, json, time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from src import six66 as s


@torch.jit.script
def sequential(
    t: torch.Tensor,
    rho: torch.Tensor,
    barC: torch.Tensor,
    a0: torch.Tensor,
    p0: torch.Tensor,
    mu: torch.Tensor,
    S: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    lam: float,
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
        G = s.growth(A, q, K)
        H = 0.15 + 0.85 * G / (G + G0)
        Ae = A * torch.exp(-lam * dt) + rho[:, j] * (-torch.expm1(-lam * dt)) / lam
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


def scan(p, b, y0, block=32):
    pieces = [y0[:, None]]
    cur = y0[:, None]
    for j in range(0, p.shape[1], block):
        pp = p[:, j : j + block]
        bb = b[:, j : j + block]
        prod = torch.cumprod(pp, dim=1)
        values = prod * (cur + torch.cumsum(bb / prod, dim=1))
        pieces.append(values)
        cur = values[:, -1:]
    return torch.cat(pieces, 1)


def vector(t, rho, bar, a0, p0, mu, S, tau, alpha, lam):
    dt = t[:, 1:] - t[:, :-1]
    pa = torch.exp(-lam * dt)
    A = scan(pa, rho * (-torch.expm1(-lam * dt)) / lam, a0)
    pq = torch.exp(-dt / tau)
    q = scan(pq, 0.25 * (A[:, :-1] + A[:, 1:]) * (-torch.expm1(-dt / tau)), a0 / 2)
    K = 10 * (1 - alpha * bar)
    G = s.growth(A[:, :-1], q[:, :-1], K)
    G0 = 2 * a0[:, None] / (10 + a0[:, None])
    H = 0.15 + 0.85 * G / (G + G0)
    v = mu[:, None] * G - 0.0039
    safe = torch.where(torch.abs(v) < 1e-10, torch.ones_like(v), v)
    integ = torch.where(torch.abs(v) < 1e-10, dt, torch.expm1(v * dt) / safe)
    px = torch.exp(-v * dt)
    inverse = scan(px, 0.013 * px * integ, torch.ones_like(a0))
    X = 1 / inverse
    target = S[:, None] * (
        0.05 * 0.5 * (A[:, :-1] + A[:, 1:]) / a0[:, None]
        + 0.95 * 0.5 * (X[:, :-1] + X[:, 1:]) * H / 0.575
    )
    P = scan(torch.exp(-0.25 * dt), target * (-torch.expm1(-0.25 * dt)), p0)
    return A, q, X, P


def run():
    frames, b, n, z, bi, m, sc, tau, alpha = s.setup()
    ck = torch.load(ROOT / "models/sixstate/final.pt", map_location="cpu", weights_only=False)
    assert ck["updates_completed"] == 2000
    rows = []
    progress = torch.load(
        ROOT / "results/robustness_and_benchmarks/joint_lambda_0.032_seed_20261105_progress.pt",
        map_location="cpu",
        weights_only=False,
    )
    for state in ["random", "formal", "progress"]:
        if state in ("formal", "progress"):
            chosen = ck if state == "formal" else progress
            n.load_state_dict(chosen["network"])
            for obj, k in [
                (z, "condition"),
                (bi, "bias"),
                (m, "mu"),
                (sc, "scale"),
                (tau, "tau"),
                (alpha, "alpha"),
            ]:
                obj.data.copy_(chosen[k])
        for lam in [0.032, 0.048, 0.064, 0.080, 0.096]:
            result = []
            vars = list(n.parameters()) + [z, bi, m, sc, tau, alpha]
            for name, fun in [("sequential", sequential), ("scan", vector)]:
                start = time.perf_counter()
                zz, bb, mm, S, tt, aa = s.phys(b, z, bi, m, sc, tau, alpha)
                rho = n(torch.stack([b["D"], b["E"], b["barC"]], -1), zz, bb)[0]
                v = fun(b["t"], rho, b["barC"], b["a0"], b["p0"], mm, S, tt, aa, lam)
                loss = (
                    s.old.model.loss_by_patient(v[0], b["obs"], 0.3).mean()
                    + s.old.model.loss_by_patient(v[3], b["psa"], 0.1).mean()
                )
                grad = torch.autograd.grad(loss, vars)
                elapsed = time.perf_counter() - start
                result.append((v, loss, grad, elapsed))
            a, c = result
            states = [float((x - y).abs().max()) for x, y in zip(a[0], c[0])]
            state_relative = [e / max(float(x.abs().max()), 1e-300) for e, x in zip(states, a[0])]
            ge = [float((x - y).abs().max()) for x, y in zip(a[2], c[2])]
            grad_relative = max(ge) / max(max(float(x.abs().max()) for x in a[2]), 1e-300)
            finite = all(bool(torch.isfinite(v).all()) for v in c[0] + c[2])
            rows.append(
                dict(
                    state=state,
                    progress_epoch=int(progress["epoch"]) if state == "progress" else None,
                    lambda_A=lam,
                    A_max_abs=states[0],
                    q_max_abs=states[1],
                    X_max_abs=states[2],
                    P_max_abs=states[3],
                    state_max_relative=max(state_relative),
                    loss_abs=abs(float(a[1] - c[1])),
                    gradient_max_abs=max(ge),
                    gradient_relative=grad_relative,
                    finite=finite,
                    sequential_seconds=a[3],
                    scan_seconds=c[3],
                )
            )
            print(rows[-1], flush=True)
            if not finite or max(states) > 1e-7 or rows[-1]["loss_abs"] > 1e-9 or max(ge) > 1e-8:
                raise RuntimeError("Block scan check failed: " + str(rows[-1]))
    # Synthetic exact v=0 at start, with a zero-length padded interval.
    t0 = torch.tensor([[0.0, 0.5, 0.5, 1.0]], dtype=torch.float64)
    rho = torch.tensor([[0.2, 0.3, 0.4]], dtype=torch.float64)
    bar = torch.zeros_like(rho)
    a0 = torch.tensor([1.0])
    p0 = torch.tensor([2.0])
    S = torch.tensor([1.0])
    tt = torch.tensor(90.0)
    alpha0 = torch.tensor(0.2)
    m0 = torch.tensor([0.0039 / (2 / 11)], requires_grad=True)
    st = sequential(t0, rho, bar, a0, p0, m0, S, tt, alpha0, 0.064)
    vs = vector(t0, rho, bar, a0, p0, m0, S, tt, alpha0, 0.064)
    gs = torch.autograd.grad(st[2].sum() + st[3].sum(), m0, retain_graph=True)[0]
    gv = torch.autograd.grad(vs[2].sum() + vs[3].sum(), m0)[0]
    edge = {
        "state": "synthetic_v_zero_and_dt_zero",
        "state_max_abs": max(float((a - b).abs().max()) for a, b in zip(st, vs)),
        "gradient_abs": float((gs - gv).abs().max()),
    }
    print(edge, flush=True)
    if edge["state_max_abs"] > 1e-10 or edge["gradient_abs"] > 1e-10:
        raise RuntimeError("Synthetic zero branch mismatch")
    p = ROOT / "reports/robustness_and_benchmarks/vectorization_validation.json"
    p.write_text(json.dumps({"comparisons": rows, "edge": edge}, indent=2), encoding="utf8")
    return rows


if __name__ == "__main__":
    run()
