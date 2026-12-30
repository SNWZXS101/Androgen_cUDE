"""Full-cohort calibration for turnover and source-model comparisons."""

import argparse, copy, hashlib, math, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
from src import six66 as s

OUT = ROOT / "results/robustness_and_benchmarks"


@torch.jit.script
def integrate_var(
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
        Ps.append(P)
    return torch.stack(As, 1), torch.stack(Ps, 1)


@torch.jit.script
def integrate_androgen(t: torch.Tensor, rho: torch.Tensor, a0: torch.Tensor, lam: float):
    A = a0
    out = [A]
    for j in range(t.shape[1] - 1):
        dt = t[:, j + 1] - t[:, j]
        A = A * torch.exp(-lam * dt) + rho[:, j] * (-torch.expm1(-lam * dt)) / lam
        out.append(A)
    return torch.stack(out, 1)


class LinearSource(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coeff = torch.nn.Parameter(torch.tensor([-2.2, 0.0, 0.0, 0.0]))

    def forward(self, v, z, b):
        h = self.coeff[0] + (v * self.coeff[1:]).sum(-1)
        f = torch.stack(
            [
                h,
                torch.zeros_like(h),
                torch.zeros_like(h),
                torch.zeros_like(h),
                torch.zeros_like(h),
            ],
            -1,
        )
        return 6 * torch.sigmoid(h + b[:, None]), 6 * torch.sigmoid(h), f


def hashfile(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["joint", "aonly", "linear"], required=True)
    p.add_argument("--lambda-a", type=float, default=0.064)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--updates", type=int, default=2000)
    a = p.parse_args()
    if a.updates != 2000:
        raise SystemExit("The pre-registered full experiment requires 2000 updates.")
    if a.lambda_a not in [0.032, 0.048, 0.064, 0.08, 0.096]:
        raise SystemExit("lambda is outside the pre-registered grid")
    if a.model != "joint" and a.lambda_a != 0.064:
        raise SystemExit("ablations use baseline lambda")
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.model}_lambda_{a.lambda_a:.3f}_seed_{a.seed}"
    path = OUT / (name + "_progress.pt")
    history = OUT / (name + "_history.csv")
    final = OUT / (name + "_best.pt")
    frames, b, n, z, bi, m, sc, t, al = s.setup()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    # setup initializes its own default seed; reinitialize all trainable values when seed differs.
    if a.seed != s.CFG["seed"]:
        n = s.Network()
        z = torch.nn.Parameter(torch.randn(len(s.IDS), 4) * 0.05)
    if a.model == "linear":
        n = LinearSource()
        z = torch.nn.Parameter(torch.zeros_like(z), requires_grad=False)
    params = list(n.parameters()) + [bi] + ([] if a.model == "linear" else [z])
    if a.model != "aonly":
        params += [m, sc, t, al]
    groups = [
        {"params": list(n.parameters()), "lr": s.CFG["lr_theta"]},
        {"params": [bi] + ([] if a.model == "linear" else [z]), "lr": s.CFG["lr_condition"]},
    ]
    if a.model != "aonly":
        groups.append({"params": [m, sc, t, al], "lr": s.CFG["lr_mechanism"]})
    opt = torch.optim.Adam(groups)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda j: 0.2 + 0.8 * (1 - j / 2000))
    v = torch.stack([b["D"], b["E"], b["barC"]], -1)
    hist = []
    start = 0
    best = float("inf")
    beststate = None
    signature = {
        str(p.relative_to(ROOT)): hashfile(p)
        for p in [
            ROOT / "data/raw/dataTanaka.zip",
            ROOT / "results/sixstate_audit/canonical_events.csv",
            ROOT / "config/run_config.yaml",
            ROOT / "src/six66.py",
            Path(__file__).resolve(),
        ]
    }
    cfg = {
        "model": a.model,
        "lambda_A": a.lambda_a,
        "seed": a.seed,
        "updates": 2000,
        "warm_updates": 200,
        "warm_P_weight": 0.1,
        "patients": s.IDS,
        "source_hashes": signature,
        "epoch_definition": "one full-cohort optimizer update",
    }

    def capture(epoch):
        return {
            "config": cfg,
            "epoch": epoch,
            "network": copy.deepcopy(n.state_dict()),
            "condition": z.detach().clone(),
            "bias": bi.detach().clone(),
            "mu": m.detach().clone(),
            "scale": sc.detach().clone(),
            "tau": t.detach().clone(),
            "alpha": al.detach().clone(),
            "optimizer": copy.deepcopy(opt.state_dict()),
            "scheduler": copy.deepcopy(schedule.state_dict()),
            "rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }

    if a.resume:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["config"] != cfg:
            raise RuntimeError("configuration or input hashes differ from checkpoint")
        n.load_state_dict(ck["network"])
        for x, k in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (sc, "scale"),
            (t, "tau"),
            (al, "alpha"),
        ]:
            x.data.copy_(ck[k])
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        start = ck["epoch"]
        best = ck["best_loss"]
        beststate = ck["best_state"]
        hist = pd.read_csv(history).query("epoch <= @start").to_dict("records")
    begin = time.monotonic()
    for epoch in range(start + 1, 2001):
        opt.zero_grad()
        zz, bb, mm, ss, tt, aa = s.phys(b, z, bi, m, sc, t, al)
        rho, _, _ = n(v, zz, bb)
        if a.model == "aonly":
            A = integrate_androgen(b["t"], rho, b["a0"], a.lambda_a)
            lp = torch.tensor(0.0)
        else:
            A, P = integrate_var(
                b["t"], rho, b["barC"], b["a0"], b["p0"], mm, ss, tt, aa, a.lambda_a
            )
            lp = s.old.model.loss_by_patient(P, b["psa"], 0.1).mean()
        la = s.old.model.loss_by_patient(A, b["obs"], 0.3).mean()
        reg = 0.0001 * (zz.square().mean() + bb.square().mean())
        objective = la + (0.0 if a.model == "aonly" else (0.1 if epoch <= 200 else 1.0)) * lp + reg
        if not torch.isfinite(objective):
            raise RuntimeError(f"Nonfinite loss {epoch}")
        val = float(objective.detach())
        if epoch > 200 and val < best:
            best = val
            beststate = capture(epoch - 1)
        objective.backward()
        gn = math.sqrt(
            sum(float(x.grad.square().sum()) for x in n.parameters() if x.grad is not None)
        )
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        schedule.step()
        hist.append(
            dict(
                epoch=epoch,
                loss_total=val,
                loss_A=float(la.detach()),
                loss_P=float(lp.detach()) if a.model != "aonly" else np.nan,
                network_grad_norm=gn,
                learning_rate=opt.param_groups[0]["lr"],
                elapsed_seconds=time.monotonic() - begin,
            )
        )
        if epoch % 25 == 0:
            print(
                name,
                "epoch",
                epoch,
                "A",
                round(float(la.detach()), 6),
                "P",
                round(float(lp.detach()), 6),
                flush=True,
            )
        if epoch % 200 == 0:
            ck = capture(epoch)
            ck.update(best_loss=best, best_state=beststate)
            temp = path.with_suffix(".tmp")
            torch.save(ck, temp)
            os.replace(temp, path)
            pd.DataFrame(hist).to_csv(history, index=False)
    # Evaluate the model after the final update under the pre-registered joint objective.
    with torch.no_grad():
        zz, bb, mm, ss, tt, aa = s.phys(b, z, bi, m, sc, t, al)
        rho, _, _ = n(v, zz, bb)
        if a.model == "aonly":
            A = integrate_androgen(b["t"], rho, b["a0"], a.lambda_a)
            lp = torch.tensor(0.0)
        else:
            A, P = integrate_var(
                b["t"], rho, b["barC"], b["a0"], b["p0"], mm, ss, tt, aa, a.lambda_a
            )
            lp = s.old.model.loss_by_patient(P, b["psa"], 0.1).mean()
        la = s.old.model.loss_by_patient(A, b["obs"], 0.3).mean()
        last = float(la + lp + 0.0001 * (zz.square().mean() + bb.square().mean()))
    if last < best:
        best = last
        beststate = capture(2000)
    beststate.update(
        best_loss=best,
        updates_completed=2000,
        selected_epoch=beststate["epoch"],
        elapsed_seconds=time.monotonic() - begin,
    )
    tmp = final.with_suffix(".tmp")
    torch.save(beststate, tmp)
    os.replace(tmp, final)
    print("COMPLETE", name, "selected", beststate["epoch"], "loss", best, flush=True)


if __name__ == "__main__":
    main()
