"""Patient-balanced population curves from recorded switches."""

from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/phase_onoff"
CK = ROOT / "models/sixstate/pre_refinement.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
assert ck["epoch"] == 2000 and len(ck["patient_ids"]) == 66
ids = list(map(int, ck["patient_ids"]))
state = ck["network"]
W = [
    state[x].detach().numpy()
    for x in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
]
z = ck["condition"].detach().numpy()
z = 2 * np.tanh(z - z.mean(0))
b = ck["bias"].detach().numpy()
b = 3 * np.tanh(b - b.mean())


def rho(d, e, c, i):
    x = np.column_stack((d, e, c / (c + 365)))
    w1, b1, w2, b2, w3, b3 = W
    f = np.tanh(np.tanh(x @ w1.T + b1) @ w2.T + b2) @ w3.T + b3
    return 6 * expit(f[:, 0] + b[i] + f[:, 1:] @ z[i])


grid = np.unique(
    np.round(
        np.r_[
            np.arange(0, 3.001, 0.05),
            np.arange(3, 30.001, 0.25),
            np.arange(30, 181, 1),
            7,
            60,
            150,
            180,
        ],
        10,
    )
)
T = grid
episodes = pd.read_csv(O / "phase_episode_manifest.csv")
long = pd.read_csv(O / "phase_rate_long.csv")
selected = episodes[episodes.eligible_180].copy()
inclusion = episodes.copy()
inclusion["weight"] = 0.0
patient = []
curve = []
ode_checks = []
for phase in ("ON", "OFF"):
    ep = selected[selected.phase == phase]
    ns = ep.groupby("patient_id").size()
    N = len(ns)
    K = len(ep)
    inclusion.loc[ep.index, "weight"] = [1 / (N * ns[p]) for p in ep.patient_id]
    by = {}
    first = {}
    for r in ep.sort_values("start_time").itertuples():
        i = ids.index(r.patient_id)
        start = long[long.window_id == r.window_id].iloc[0]
        d0, e0, c0 = start.D, start.E, start.C
        u = int(phase == "ON")
        td = 1 if u else 30
        D = u + (d0 - u) * np.exp(-T / td)
        E = u + (e0 - u) * np.exp(-T / 90)
        C = c0 + u * T + (d0 - u) * td * (-np.expm1(-T / td))
        rr = rho(D, E, C, i)
        dt = np.diff(T)
        dec = np.exp(-0.064 * dt)
        k0 = -np.expm1(-0.064 * dt) / 0.064
        k1 = 1 / 0.064 - k0 / (0.064 * dt)
        a = np.empty(len(T))
        a[0] = start.original_A
        for j in range(len(dt)):
            a[j + 1] = a[j] * dec[j] + rr[j] * k0[j] + (rr[j + 1] - rr[j]) * k1[j]
        raw = pd.read_csv(
            ROOT / "results/primary_trajectories" / f"patient_{r.patient_id:03d}.csv"
        )
        t = raw.time.to_numpy()
        orig = raw.A.to_numpy()
        at = np.flatnonzero(np.isin(np.round(T + r.start_time, 8), np.round(t, 8)))
        dif = a[at] - np.interp(T[at] + r.start_time, t, orig)
        ode_checks.append(
            dict(
                window_id=r.window_id,
                phase=phase,
                patient_id=r.patient_id,
                matched_samples=len(at),
                max_abs=float(np.max(np.abs(dif))),
                rmse=float(np.sqrt(np.mean(dif * dif))),
            )
        )
        a[at] = np.interp(
            T[at] + r.start_time, t, orig
        )  # independent DOP853 reference at its actual saved points
        by.setdefault(r.patient_id, []).append((rr, a))
        first.setdefault(r.patient_id, rr)
    matrix = np.array([np.mean([x[0] for x in by[p]], axis=0) for p in ns.index])
    am = np.array([np.mean([x[1] for x in by[p]], axis=0) for p in ns.index])
    ear = np.array([first[p] for p in ns.index])
    for j, p in enumerate(ns.index):
        patient.extend(
            dict(
                phase=phase,
                patient_id=p,
                elapsed_day=t,
                rho=matrix[j, k],
                A=am[j, k],
                n_windows=ns[p],
            )
            for k, t in enumerate(T)
        )
    for k, t in enumerate(T):
        q = np.quantile(matrix[:, k], [0.25, 0.5, 0.75])
        curve.append(
            dict(
                phase=phase,
                elapsed_day=t,
                N=N,
                K=K,
                mean=matrix[:, k].mean(),
                median=q[1],
                q25=q[0],
                q75=q[2],
                min=matrix[:, k].min(),
                max=matrix[:, k].max(),
                earliest_mean=ear[:, k].mean(),
                A_mean=am[:, k].mean(),
            )
        )
inclusion.to_csv(O / "population_phase_inclusion.csv", index=False)
pd.DataFrame(patient).to_csv(O / "patient_phase_mean_curves.csv", index=False)
curves = pd.DataFrame(curve)
curves.to_csv(O / "population_phase_curves.csv", index=False)
pd.DataFrame(ode_checks).to_csv(O / "population_A_ode_consistency.csv", index=False)
print("Population curves complete", flush=True)
