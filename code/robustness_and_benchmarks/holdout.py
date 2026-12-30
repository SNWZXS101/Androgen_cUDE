"""Conditional prediction of the second recorded treatment interruption."""

from pathlib import Path
import sys, copy, time, argparse, hashlib, random, math

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from src import six66 as s

OUT = ROOT / "results/robustness_and_benchmarks"
OUT.mkdir(parents=True, exist_ok=True)


class LinearRate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.beta = torch.nn.Parameter(torch.tensor([-2.2, 0.0, 0.0, 0.0]))

    def forward(self, v, z, b):
        logits = self.beta[0] + (v * self.beta[1:]).sum(-1)
        shared = 6 * torch.sigmoid(logits)
        rho = 6 * torch.sigmoid(logits + b[:, None])
        return rho, shared, None


def loss_A_only(b, net, z, bi):
    z = 2 * torch.tanh(z - z.mean(0, keepdim=True))
    bi = 3 * torch.tanh(bi - bi.mean())
    v = torch.stack([b["D"], b["E"], b["barC"]], -1)
    rho = net(v, z, bi)[0]
    t = b["t"]
    start = t[:, :-1]
    end = t[:, 1:]
    dt = end - start
    weights = torch.exp(0.064 * start) * torch.expm1(0.064 * dt) / 0.064
    A_end = torch.exp(-0.064 * end) * (b["a0"][:, None] + torch.cumsum(rho * weights, dim=1))
    return torch.cat([b["a0"][:, None], A_end], dim=1)


def cuts(frames):
    pairs = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv").set_index("patient_id")
    off = pd.read_csv(ROOT / "results/all_recorded_off_windows.csv")
    out = []
    for pid, f in zip(s.IDS, frames):
        if pid in pairs.index:
            cut = float(pairs.loc[pid, "off2_start"])
            rule = "matched_second_off"
        else:
            o = off[off.patient_id == pid].sort_values("off_number")
            if len(o) >= 2:
                cut = float(o.iloc[1].off_start)
                rule = "other_second_off"
            elif len(o) == 1:
                cut = float(o.iloc[0].off_start)
                rule = "other_first_off"
            else:
                cut = float(f.time.max() * 0.7)
                rule = "other_70pct_record"
        assert (
            float(f.time.iloc[0]) <= cut
            and np.isfinite(float(f.androgen.iloc[0]))
            and np.isfinite(float(f.psa.iloc[0]))
        )
        out.append(
            {
                "patient_id": pid,
                "cut_day": cut,
                "rule": rule,
                "baseline_A": float(f.androgen.iloc[0]),
                "baseline_P": float(f.psa.iloc[0]),
            }
        )
    return pd.DataFrame(out)


def run(kind, epochs=2000, resume=False):
    startclock = time.time()
    frames, b, n, z, bi, m, scale, tau, alpha = s.setup()
    cut = cuts(frames)
    cut.to_csv(OUT / "heldout_split_manifest.csv", index=False)
    ids = tuple(cut.patient_id)
    assert ids == tuple(s.IDS)
    for k in ("obs", "psa"):
        obs = b[k].clone()
        mask = b["t"] > torch.tensor(cut.cut_day.to_numpy())[:, None]
        obs[mask] = float("nan")
        b[k + "_original"] = b[k]
        b[k] = obs
        assert not torch.isfinite(obs[mask]).any()
    if kind == "simple":
        n = LinearRate()
    mechanism = [m, scale, tau, alpha] if kind != "a_only" else []
    condition = [bi] if kind == "simple" else [z, bi]
    groups = [
        {"params": list(n.parameters()), "lr": s.CFG["lr_theta"]},
        {"params": condition, "lr": s.CFG["lr_condition"]},
    ]
    if mechanism:
        groups.append({"params": mechanism, "lr": s.CFG["lr_mechanism"]})
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda j: 0.2 + 0.8 * (1 - j / epochs))
    hist = []
    start = 0
    best = float("inf")
    best_state = None
    path = OUT / f"heldout_{kind}_progress.pt"
    signature = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
        for p in [
            "results/sixstate_audit/canonical_events.csv",
            "results/matched_off_180day_pairs.csv",
            "results/all_recorded_off_windows.csv",
            "src/six66.py",
            "src/model.py",
            "code/robustness_and_benchmarks/holdout.py",
        ]
    }

    def snap(epoch):
        return {
            "epoch": epoch,
            "network": copy.deepcopy(n.state_dict()),
            "condition": z.detach().clone(),
            "bias": bi.detach().clone(),
            "mu": m.detach().clone(),
            "scale": scale.detach().clone(),
            "tau": tau.detach().clone(),
            "alpha": alpha.detach().clone(),
            "optimizer": copy.deepcopy(opt.state_dict()),
            "scheduler": copy.deepcopy(sch.state_dict()),
            "rng": torch.get_rng_state().clone(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "seed": s.CFG["seed"],
            "epochs_budget": epochs,
            "kind": kind,
            "signature": signature,
        }

    if resume:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert (
            ck["kind"] == kind and ck["epochs_budget"] == epochs and ck["signature"] == signature
        )
        n.load_state_dict(ck["network"])
        for obj, key in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (scale, "scale"),
            (tau, "tau"),
            (alpha, "alpha"),
        ]:
            obj.data.copy_(ck[key])
        opt.load_state_dict(ck["optimizer"])
        sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        start = ck["epoch"]
        best = ck["best_loss"]
        best_state = ck["best_state"]
        hist = (
            pd.read_csv(OUT / f"heldout_{kind}_history.csv")
            .query("epoch<=@start")
            .to_dict("records")
        )
    for epoch in range(start + 1, epochs + 1):
        opt.zero_grad()
        if kind == "a_only":
            A = loss_A_only(b, n, z, bi)
            la = s.old.model.loss_by_patient(A, b["obs"], 0.3).mean()
            lp = torch.zeros_like(la)
        else:
            la, lp = s.loss(b, n, z, bi, m, scale, tau, alpha)
        zz = 2 * torch.tanh(z - z.mean(0, keepdim=True))
        bb = 3 * torch.tanh(bi - bi.mean())
        reg = 0.0001 * (bb.square().mean() + (zz.square().mean() if kind != "simple" else 0))
        L = la + (0.1 if epoch <= 200 else 1) * lp + reg
        if not torch.isfinite(L):
            raise RuntimeError(f"nonfinite loss at {epoch}")
        value = float(L.detach())
        if epoch > 200 and value < best:
            best = value
            best_state = snap(epoch - 1)
        L.backward()
        grad = math.sqrt(
            sum(float(p.grad.square().sum()) for p in n.parameters() if p.grad is not None)
        )
        torch.nn.utils.clip_grad_norm_(list(n.parameters()) + condition + mechanism, 1.0)
        opt.step()
        sch.step()
        hist.append(
            {
                "epoch": epoch,
                "loss_A": float(la.detach()),
                "loss_P": float(lp.detach()),
                "loss_total": value,
                "grad_network": grad,
                "elapsed_seconds": time.time() - startclock,
            }
        )
        if epoch % 200 == 0 or epoch == epochs:
            ck = snap(epoch)
            ck.update(best_loss=best, best_state=best_state)
            torch.save(ck, path)
            pd.DataFrame(hist).to_csv(OUT / f"heldout_{kind}_history.csv", index=False)
            print(
                kind, epoch, "loss", value, "seconds", round(time.time() - startclock), flush=True
            )
        if epoch == 1:
            print(kind, "first_update_seconds", round(time.time() - startclock, 1), flush=True)
    with torch.no_grad():
        if kind == "a_only":
            la = s.old.model.loss_by_patient(loss_A_only(b, n, z, bi), b["obs"], 0.3).mean()
            lp = torch.zeros_like(la)
        else:
            la, lp = s.loss(b, n, z, bi, m, scale, tau, alpha)
        zz = 2 * torch.tanh(z - z.mean(0, keepdim=True))
        bb = 3 * torch.tanh(bi - bi.mean())
        last = float(
            la
            + lp
            + 0.0001 * (bb.square().mean() + (zz.square().mean() if kind != "simple" else 0))
        )
        if last < best:
            best = last
            best_state = snap(epochs)
        assert best_state is not None
        n.load_state_dict(best_state["network"])
        for obj, key in [
            (z, "condition"),
            (bi, "bias"),
            (m, "mu"),
            (scale, "scale"),
            (tau, "tau"),
            (alpha, "alpha"),
        ]:
            obj.data.copy_(best_state[key])
        best_state["selection_training_objective"] = best
        torch.save(best_state, OUT / f"heldout_{kind}_final.pt")
        if kind == "a_only":
            A = loss_A_only(b, n, z, bi)
            P = None
        else:
            A, _, _, P, *_ = s.calc(b, n, z, bi, m, scale, tau, alpha)
        records = []
        for i, (pid, f, g) in enumerate(zip(s.IDS, frames, b["grids"])):
            if cut.iloc[i].rule != "matched_second_off":
                continue
            cutoff = cut.iloc[i].cut_day
            for row in f.itertuples():
                if not (cutoff < row.time <= cutoff + 180):
                    continue
                j = int(np.argmin(abs(g["t"] - row.time)))
                for channel, obs, pred in [
                    ("A", row.androgen, A[i, j]),
                    ("PSA", row.psa, None if P is None else P[i, j]),
                ]:
                    if pd.notna(obs) and pred is not None:
                        records.append(
                            {
                                "patient_id": pid,
                                "cut_day": cutoff,
                                "time": row.time,
                                "days_after_cut": row.time - cutoff,
                                "channel": channel,
                                "observed": float(obs),
                                "predicted": float(pred),
                                "model": kind,
                                "known_future_treatment_input": True,
                            }
                        )
        pd.DataFrame(
            records,
            columns=[
                "patient_id",
                "cut_day",
                "time",
                "days_after_cut",
                "channel",
                "observed",
                "predicted",
                "model",
                "known_future_treatment_input",
            ],
        ).to_csv(OUT / f"heldout_{kind}_predictions.csv", index=False)
    print(
        kind,
        "complete best_epoch",
        best_state["epoch"],
        "train_objective",
        best,
        "test observations",
        len(records),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["joint", "a_only", "simple"])
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run(a.kind, a.epochs, a.resume)
