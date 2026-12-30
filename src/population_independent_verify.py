"""Independent consistency checks of population weighting and A trajectories."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase_onoff"


def run():
    ep = pd.read_csv(OUT / "phase_episode_manifest.csv")
    ep = ep[ep.eligible_180]
    old = pd.read_csv(OUT / "phase_rate_long.csv")
    old = old[old.eligible_180]
    curves = pd.read_csv(OUT / "population_phase_curves.csv")
    protected_trajectories = {
        pid: pd.read_csv(ROOT / "results/primary_trajectories" / f"patient_{pid:03d}.csv")
        for pid in ep.patient_id.unique()
    }
    days = np.arange(181, dtype=float)
    records = []
    for phase in ("ON", "OFF"):
        windows = ep[ep.phase == phase]
        patients = sorted(windows.patient_id.unique())
        groups = []
        for pid in patients:
            traj = protected_trajectories[pid]
            patient_windows = []
            for e in windows[windows.patient_id == pid].itertuples():
                t = e.start_time + days
                patient_windows.append(np.interp(t, traj.time.to_numpy(), traj.A.to_numpy()))
            groups.append(np.mean(patient_windows, axis=0))
        actual = np.mean(groups, axis=0)
        model = curves[(curves.phase == phase) & (curves.elapsed_day.isin(days))].sort_values(
            "elapsed_day"
        )
        if not np.array_equal(model.elapsed_day.to_numpy(), days):
            raise RuntimeError("Missing daily population grid")
        dif = model.A_mean.to_numpy() - actual
        observations = old[(old.phase == phase) & (old.elapsed_day.isin(days))]
        source = (
            observations.groupby(["patient_id", "elapsed_day"])
            .rho.mean()
            .groupby("elapsed_day")
            .mean()
            .reindex(days)
        )
        rdiff = model["mean"].to_numpy() - source.to_numpy()
        for j, t in enumerate(days):
            records.append(
                dict(
                    phase=phase,
                    elapsed_day=t,
                    A_primary_mean=actual[j],
                    A_reconstructed=model.A_mean.iloc[j],
                    A_difference=dif[j],
                    rho_difference=rdiff[j],
                    N=len(patients),
                    windows=len(windows),
                )
            )
        if np.max(abs(rdiff)) > 1e-10:
            raise RuntimeError("Patient-weighted rate means mismatch")
    result = pd.DataFrame(records)
    result.to_csv(OUT / "population_independent_validation.csv", index=False)
    return (
        result.groupby("phase")
        .agg(
            A_max_abs_difference=("A_difference", lambda x: float(abs(x).max())),
            rho_max_abs_difference=("rho_difference", lambda x: float(abs(x).max())),
            patients=("N", "first"),
            windows=("windows", "first"),
        )
        .to_string()
    )


if __name__ == "__main__":
    print(run())
