"""Compare sequential and blockwise integrators at a saved holdout fit."""

import argparse, sys, json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import holdout, vectorization_check as v

s = holdout.s
OUT = holdout.OUT


def run(kind):
    f, b, n, z, bi, m, sc, t, a = s.setup()
    cut = holdout.cuts(f)
    for key in ("obs", "psa"):
        b[key] = b[key].clone()
        b[key][b["t"] > torch.tensor(cut.cut_day.to_numpy())[:, None]] = float("nan")
    path = OUT / f"heldout_{kind}_progress.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["epoch"] >= 200 and ck["kind"] == kind
    if kind == "simple":
        n = holdout.LinearRate()
    n.load_state_dict(ck["network"])
    for obj, key in [
        (z, "condition"),
        (bi, "bias"),
        (m, "mu"),
        (sc, "scale"),
        (t, "tau"),
        (a, "alpha"),
    ]:
        obj.data.copy_(ck[key])
    variables = list(n.parameters()) + [bi, m, sc, t, a] + ([z] if kind == "joint" else [])
    res = []
    for fn in (v.sequential, v.vector):
        zz, bb, mm, ss, tt, aa = s.phys(b, z, bi, m, sc, t, a)
        rho = n(torch.stack([b["D"], b["E"], b["barC"]], -1), zz, bb)[0]
        y = fn(b["t"], rho, b["barC"], b["a0"], b["p0"], mm, ss, tt, aa, 0.064)
        loss = (
            s.old.model.loss_by_patient(y[0], b["obs"], 0.3).mean()
            + s.old.model.loss_by_patient(y[3], b["psa"], 0.1).mean()
            + 0.0001 * (bb.square().mean() + (zz.square().mean() if kind == "joint" else 0))
        )
        grad = torch.autograd.grad(loss, variables)
        res.append((y, loss, grad))
    ar, br = res
    state = max(float((x - y).abs().max()) for x, y in zip(ar[0], br[0]))
    loss = abs(float(ar[1] - br[1]))
    gradient = max(float((x - y).abs().max()) for x, y in zip(ar[2], br[2]))
    finite = all(bool(torch.isfinite(x).all()) for x in br[0] + br[2])
    out = {
        "model": kind,
        "epoch": ck["epoch"],
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "state_max_abs_error": state,
        "loss_abs_error": loss,
        "gradient_max_abs_error": gradient,
        "all_finite": finite,
    }
    if not finite or state > 1e-7 or loss > 1e-9 or gradient > 1e-8:
        raise RuntimeError(str(out))
    (
        ROOT / "reports/robustness_and_benchmarks" / f"holdout_{kind}_checkpoint_validation.json"
    ).write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["joint", "simple"], required=True)
    run(p.parse_args().kind)
