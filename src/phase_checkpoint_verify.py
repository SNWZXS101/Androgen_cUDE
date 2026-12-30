"""Read-only verification of the original 2000-update model used for phase analysis."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify():
    from src import six66 as s

    model_dir = ROOT / "models/sixstate"
    old = torch.load(model_dir / "pre_refinement.pt", map_location="cpu", weights_only=False)
    current = torch.load(model_dir / "final.pt", map_location="cpu", weights_only=False)
    epoch = torch.load(model_dir / "epoch_2000.pt", map_location="cpu", weights_only=False)
    if (
        old.get("updates_completed") != 2000
        or old.get("selected_epoch") != 2000
        or len(old.get("patient_ids", [])) != 66
    ):
        raise ValueError(
            "The original checkpoint is not the expected 2000-update, 66-person state."
        )
    keys = ("condition", "bias", "mu", "scale", "tau", "alpha")
    for other_name, other in (("final", current), ("epoch_2000", epoch)):
        if other.get("refinement_applied"):
            raise ValueError(f"{other_name} contains individual refinement")
        for k in keys:
            if not torch.equal(old[k], other[k]):
                raise ValueError(f"{other_name} differs in {k}")
        if set(old["network"]) != set(other["network"]) or any(
            not torch.equal(v, other["network"][k]) for k, v in old["network"].items()
        ):
            raise ValueError(f"{other_name} differs in shared network")
    _, batch, network, z, bias, mu, scale, tau, alpha = s.setup()
    network.load_state_dict(old["network"])
    for variable, key in (
        (z, "condition"),
        (bias, "bias"),
        (mu, "mu"),
        (scale, "scale"),
        (tau, "tau"),
        (alpha, "alpha"),
    ):
        variable.data.copy_(old[key])
    zz, bb, mm, ss, tt, aa = [
        x.detach().cpu().numpy() for x in s.phys(batch, z, bias, mu, scale, tau, alpha)
    ]
    tab = (
        pd.read_csv(ROOT / "results/primary_patient_parameters.csv")
        .set_index("patient_id")
        .loc[s.IDS]
    )
    comparisons = {
        "z": np.max(np.abs(tab[["z1", "z2", "z3", "z4"]].to_numpy() - zz)),
        "bias": np.max(np.abs(tab["bias"].to_numpy() - bb)),
        "mu_m": np.max(np.abs(tab["mu_m"].to_numpy() - mm)),
        "S": np.max(np.abs(tab["S"].to_numpy() - ss)),
        "tau_q": np.max(np.abs(tab["tau_q"].to_numpy() - tt)),
        "alpha": np.max(np.abs(tab["alpha"].to_numpy() - aa)),
    }
    if max(comparisons.values()) > 1e-10:
        raise ValueError(
            f"Patient parameter table is inconsistent with the checkpoint: {comparisons}"
        )
    paths = [
        model_dir / "final.pt",
        model_dir / "pre_refinement.pt",
        model_dir / "epoch_2000.pt",
        ROOT / "results/primary_patient_parameters.csv",
        ROOT / "results/sixstate_audit/canonical_events.csv",
        ROOT / "src/six66.py",
        ROOT / "config/run_config.yaml",
        ROOT / "data/raw/dataTanaka.zip",
    ]
    paths += sorted((ROOT / "results/primary_trajectories").glob("patient_*.csv"))
    if len(paths) - 8 != 66:
        raise ValueError(f"Expected 66 primary trajectories, found {len(paths) - 8}")
    return {
        "updates": 2000,
        "patients": len(s.IDS),
        "parameter_table_max_abs_differences": {k: float(v) for k, v in comparisons.items()},
        "condition_center_raw": z.detach().mean(0).tolist(),
        "bias_center_raw": float(bias.detach().mean()),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
