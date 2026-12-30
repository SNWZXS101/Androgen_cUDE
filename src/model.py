"""Time discretisation and patient-level log-residual loss."""

import math
import numpy as np
import pandas as pd
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def advance(d, e, u, h, c):
    tau = c["tau_on"] if u else c["tau_off"]
    return u + (d - u) * np.exp(-h / tau), u + (e - u) * np.exp(-h / c["tau_E"])


def mesh(frame, c, step):
    t = frame.time.to_numpy(float)
    u = frame.u.to_numpy(int)
    switch = t[np.r_[True, u[1:] != u[:-1]]]
    special = np.unique(np.r_[t, (switch[:, None] + np.array([0.25, 0.5, 1, 2, 4])).ravel()])
    special = special[(special >= 0) & (special <= t[-1])]
    nodes = [0.0]
    for left, right in zip(special[:-1], special[1:]):
        n = max(1, math.ceil((right - left) / step))
        nodes.extend(np.linspace(left, right, n + 1)[1:])
    nodes = np.asarray(nodes)
    d = float(u[0])
    e = d
    ds = []
    es = []
    us = []
    for left, right in zip(nodes[:-1], nodes[1:]):
        idx = np.searchsorted(t, left + 1e-8, side="right") - 1
        v = int(u[idx])
        h = right - left
        mid = advance(d, e, v, h / 2, c)
        ds.append(mid[0])
        es.append(mid[1])
        us.append(v)
        d, e = advance(d, e, v, h, c)
    return {"t": nodes, "Dmid": np.array(ds), "Emid": np.array(es), "u": np.array(us)}


def make_batch(frames, c, step):
    grids = [mesh(f, c, step) for f in frames]
    N = len(frames)
    K = max(len(g["Dmid"]) for g in grids)
    D = np.zeros((N, K))
    E = np.zeros((N, K))
    tm = np.zeros((N, K + 1))
    y = np.full((N, K + 1), np.nan)
    for j, (g, f) in enumerate(zip(grids, frames)):
        k = len(g["Dmid"])
        D[j, :k] = g["Dmid"]
        E[j, :k] = g["Emid"]
        tm[j, : k + 1] = g["t"]
        tm[j, k + 1 :] = g["t"][-1]
        for row in f.itertuples():
            if pd.notna(row.androgen):
                ix = int(np.argmin(abs(g["t"] - row.time)))
                if abs(g["t"][ix] - row.time) > 1e-6:
                    raise ValueError("observation missing from grid")
                y[j, ix] = row.androgen
    return {
        "D": torch.tensor(D),
        "E": torch.tensor(E),
        "t": torch.tensor(tm),
        "obs": torch.tensor(y),
        "a0": torch.tensor([float(f.androgen.iloc[0]) for f in frames]),
        "grids": grids,
    }


def loss_by_patient(pred, obs, offset):
    mask = torch.isfinite(obs)
    target = torch.where(mask, obs, torch.zeros_like(obs))
    x = torch.log(pred + offset) - torch.log(target + offset)
    a = x.abs()
    h = torch.where(a <= 1, 0.5 * x * x, a - 0.5)
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)
