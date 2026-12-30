"""Combine cohort, turnover and source-model estimates."""

from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/robustness_and_benchmarks"
base_seed = 20261105
primary = [("joint", v, base_seed) for v in (0.032, 0.048, 0.064, 0.080, 0.096)]
extra = [("joint", v, 20261106) for v in (0.032, 0.064, 0.096)]
ablations = [("aonly", 0.064, base_seed), ("linear", 0.064, base_seed)]


def label(model, lam, seed):
    return f"{model}_lambda_{lam:.3f}_seed_{seed}"


def output_label(model, lam, seed):
    return label(model, lam, seed) + "_evaluated"


def get(model, lam, seed):
    name = label(model, lam, seed)
    candidates = [OUT / name, OUT / output_label(model, lam, seed)]
    folder = next((p for p in candidates if (p / "summary.json").exists()), None)
    checkpoint = OUT / (name + "_best.pt")
    row = {
        "model": model,
        "lambda_A": lam,
        "seed": seed,
        "status": "pending",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
    }
    if folder is None:
        if checkpoint.exists():
            row["status"] = "trained_not_evaluated"
        return row, None
    files = [
        "patient_metrics.csv",
        "patient_parameters.csv",
        "matched_off_pairs.csv",
        "history_scenario_trajectories.csv",
        "history_scenario_support.csv",
        "observation_predictions.csv",
        "population_phase_curves.csv",
    ]
    if any(not (folder / x).exists() for x in files):
        row["status"] = "incomplete_evaluation"
        return row, None
    info = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    patients = pd.read_csv(folder / "patient_metrics.csv")
    pairs = pd.read_csv(folder / "matched_off_pairs.csv")
    hist = pd.read_csv(folder / "history_scenario_trajectories.csv")
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != info.get(
        "checkpoint_sha256"
    ):
        row["status"] = "stale_or_missing_checkpoint"
        return row, None
    if (
        len(patients) != 66
        or len(pairs) != 41
        or patients.patient_id.nunique() != 66
        or pairs.patient_id.nunique() != 41
    ):
        row["status"] = "invalid_patient_count"
        return row, None
    if len(hist) != 41 * 2 * 181:
        row["status"] = "invalid_history_count"
        return row, None
    row.update(
        status="complete",
        selected_epoch=info.get("selected_epoch"),
        checkpoint_sha256=info.get("checkpoint_sha256"),
        training_selected_loss=info.get("training_selected_loss"),
        training_elapsed_seconds=info.get("training_elapsed_seconds"),
        shared_network_parameter_count=info.get("shared_network_parameter_count"),
        evaluation_elapsed_seconds=info.get("elapsed_seconds"),
    )
    switch = OUT / "training_integrator_switch.csv"
    if switch.exists():
        segments = pd.read_csv(switch)
        match = segments[segments.model == name]
        if len(match) > 1:
            raise ValueError("multiple switch rows need explicit segment accounting: " + name)
        pre = float(match.pre_switch_elapsed_seconds.iloc[0]) if len(match) else 0.0
        post = info.get("training_elapsed_seconds")
        row["training_pre_switch_seconds"] = pre
        row["training_last_segment_seconds"] = post
        row["training_total_seconds"] = (pre + float(post)) if post is not None else None
        row["training_elapsed_note"] = (
            "checkpointed pre-switch + resumed segment" if len(match) else "single segment"
        )
    for key, value in info.get("boundary_diagnostics", {}).items():
        row["boundary_" + key] = value
    for key, value in (info.get("last_100_update_loss_trend") or {}).items():
        row["last100_" + key] = value
    for name in (
        "A_MAE",
        "A_logMAE",
        "PSA_MAE",
        "PSA_logMAE",
        "A_mesh_log_difference",
        "PSA_mesh_log_difference",
    ):
        v = info["patient_metrics"][name]
        for k in ("median", "q1", "q3", "n", "max"):
            row[name + "_" + k] = v.get(k)
    for key, prefix in [
        ("delta_R_41", "delta_R"),
        ("history_delta_A_180_all41", "history_delta_A180"),
        ("history_delta_rho_180_all41", "history_delta_rho180"),
    ]:
        for k, v in info[key].items():
            row[prefix + "_" + k] = v
    row.update(
        observed_subset_n=info["observed_subset_n"],
        direction_same=info["delta_R_delta_A_direction_same"],
        observed_r2=info["observed_r2"],
        history_supported_count=info["history_supported_count"],
    )
    wide = hist[hist.day == 180].pivot(index="patient_id", columns="scenario", values=["A", "rho"])
    scenario = pd.DataFrame(
        {
            "patient_id": wide.index,
            "history_delta_A180": (wide["A"][2] - wide["A"][1]).to_numpy(),
            "history_delta_rho180": (wide["rho"][2] - wide["rho"][1]).to_numpy(),
        }
    )
    patients = patients.merge(pairs, on="patient_id", how="left", validate="one_to_one").merge(
        scenario, on="patient_id", how="left", validate="one_to_one"
    )
    patients.insert(0, "experiment", label(model, lam, seed))
    return row, patients


def patient_tables(specs):
    summaries = []
    patients = []
    for args in specs:
        s, p = get(*args)
        summaries.append(s)
        if p is not None:
            patients.append(p)
    return pd.DataFrame(summaries), pd.concat(
        patients, ignore_index=True
    ) if patients else pd.DataFrame(columns=["experiment", "patient_id"])


def run():
    lam, lp = patient_tables(primary)
    expected = ["delta_R_" + k for k in ("median", "q1", "q3", "negative", "positive", "zero")] + [
        name + "_" + k
        for name in ("A_MAE", "A_logMAE", "PSA_MAE", "PSA_logMAE")
        for k in ("median", "q1", "q3")
    ]
    for name in expected:
        if name not in lam:
            lam[name] = np.nan
    lam.to_csv(OUT / "lambda_sensitivity_summary.csv", index=False)
    lp.to_csv(OUT / "lambda_sensitivity_patient.csv", index=False)
    directions = []
    patient_directions = []
    reference = OUT / label("joint", 0.064, base_seed) / "matched_off_pairs.csv"
    for _, lv, seed in primary:
        path = OUT / label("joint", lv, seed) / "matched_off_pairs.csv"
        result = {"lambda_A": lv, "reference_lambda_A": 0.064, "status": "pending"}
        if (
            reference.exists()
            and path.exists()
            and lam.loc[lam.lambda_A.eq(lv), "status"].iloc[0] == "complete"
            and lam.loc[lam.lambda_A.eq(0.064), "status"].iloc[0] == "complete"
        ):
            a = pd.read_csv(reference)[["patient_id", "delta_R"]]
            b = pd.read_csv(path)[["patient_id", "delta_R"]]
            both = a.merge(
                b, on="patient_id", suffixes=("_reference", "_scenario"), validate="one_to_one"
            )
            assert len(both) == 41
            both["same_direction"] = np.sign(both.delta_R_reference) == np.sign(
                both.delta_R_scenario
            )
            both["lambda_A"] = lv
            patient_directions.append(both)
            result.update(
                status="complete",
                n=41,
                same_direction=int(both.same_direction.sum()),
                different_direction=int((~both.same_direction).sum()),
                median_abs_delta_R_difference=float(
                    (both.delta_R_reference - both.delta_R_scenario).abs().median()
                ),
            )
        directions.append(result)
    pd.DataFrame(directions).to_csv(OUT / "lambda_direction_agreement.csv", index=False)
    (
        pd.concat(patient_directions, ignore_index=True)
        if patient_directions
        else pd.DataFrame(
            columns=[
                "patient_id",
                "delta_R_reference",
                "delta_R_scenario",
                "same_direction",
                "lambda_A",
            ]
        )
    ).to_csv(OUT / "lambda_direction_agreement_patient.csv", index=False)
    abl, ap = patient_tables([("joint", 0.064, base_seed)] + ablations)
    abl.to_csv(OUT / "ablation_baselines_summary.csv", index=False)
    ap.to_csv(OUT / "ablation_baselines_patient.csv", index=False)
    agreement = []
    agreement_patients = []
    for model in ("aonly", "linear"):
        ref, _ = get("joint", 0.064, base_seed)
        alt, _ = get(model, 0.064, base_seed)
        row = {
            "reference": "joint",
            "comparison": model,
            "lambda_A": 0.064,
            "seed": base_seed,
            "status": "pending",
            "interpretation": "between-model agreement, not ground-truth error",
        }
        if ref["status"] == "complete" and alt["status"] == "complete":
            a = OUT / label("joint", 0.064, base_seed)
            b = OUT / label(model, 0.064, base_seed)
            errs = []
            cors = []
            for pid in pd.read_csv(a / "patient_metrics.csv").patient_id:
                x = pd.read_csv(a / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
                y = pd.read_csv(b / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
                z = x.merge(
                    y, on="time", suffixes=("_joint", "_comparison"), validate="one_to_one"
                ).sort_values("time")
                assert len(z) == len(x) == len(y) and len(z) > 1
                t = z.time.to_numpy()
                u = z.rho_joint.to_numpy()
                v = z.rho_comparison.to_numpy()
                dt = np.diff(t)
                assert np.all(dt > 0)
                w = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]
                w = w / w.sum()
                um = np.dot(w, u)
                vm = np.dot(w, v)
                den = np.sqrt(np.dot(w, (u - um) ** 2) * np.dot(w, (v - vm) ** 2))
                cor = float(np.dot(w, (u - um) * (v - vm)) / den) if den > 0 else np.nan
                err = float(np.dot(w, abs(u - v)))
                errs.append(err)
                cors.append(cor)
                agreement_patients.append(
                    {
                        "comparison": model,
                        "patient_id": pid,
                        "rho_time_weighted_MAE": err,
                        "rho_time_weighted_correlation": cor,
                        "n_grid_points": len(z),
                    }
                )
            pa = pd.read_csv(a / "matched_off_pairs.csv")[["patient_id", "delta_R"]]
            pb = pd.read_csv(b / "matched_off_pairs.csv")[["patient_id", "delta_R"]]
            pair = pa.merge(
                pb, on="patient_id", suffixes=("_joint", "_comparison"), validate="one_to_one"
            )
            assert len(pair) == 41
            row.update(
                status="complete",
                patients=66,
                paired_patients=41,
                rho_MAE_median=float(np.nanmedian(errs)),
                rho_MAE_q1=float(np.nanquantile(errs, 0.25)),
                rho_MAE_q3=float(np.nanquantile(errs, 0.75)),
                rho_correlation_median=float(np.nanmedian(cors)),
                paired_delta_same_direction=int(
                    (np.sign(pair.delta_R_joint) == np.sign(pair.delta_R_comparison)).sum()
                ),
                paired_delta_correlation=float(pair.delta_R_joint.corr(pair.delta_R_comparison)),
            )
        agreement.append(row)
    pd.DataFrame(agreement).to_csv(OUT / "ablation_source_agreement.csv", index=False)
    (
        pd.DataFrame(agreement_patients)
        if agreement_patients
        else pd.DataFrame(
            columns=[
                "comparison",
                "patient_id",
                "rho_time_weighted_MAE",
                "rho_time_weighted_correlation",
                "n_grid_points",
            ]
        )
    ).to_csv(OUT / "ablation_source_agreement_patient.csv", index=False)
    seed_individual, _ = patient_tables(
        [("joint", lv, seed) for lv in (0.032, 0.064, 0.096) for seed in (base_seed, 20261106)]
    )
    seed_individual.to_csv(OUT / "seed_individual_summary.csv", index=False)
    stability = []
    for _, lv, seed in extra:
        base, _ = get("joint", lv, base_seed)
        alt, _ = get("joint", lv, seed)
        rec = {
            "lambda_A": lv,
            "base_seed": base_seed,
            "comparison_seed": seed,
            "status": "pending",
        }
        if base["status"] == "complete" and alt["status"] == "complete":
            a = OUT / label("joint", lv, base_seed)
            b = OUT / label("joint", lv, seed)
            pa = pd.read_csv(a / "matched_off_pairs.csv").set_index("patient_id")
            pb = pd.read_csv(b / "matched_off_pairs.csv").set_index("patient_id")
            pa, pb = pa.align(pb, join="inner", axis=0)
            rec.update(
                status="complete",
                paired_patients=len(pa),
                same_direction_count=int((np.sign(pa.delta_R) == np.sign(pb.delta_R)).sum()),
                delta_R_median_absolute_difference=float((pa.delta_R - pb.delta_R).abs().median()),
            )
            errs = []
            corrs = []
            for pid in pd.read_csv(a / "patient_metrics.csv").patient_id:
                x = pd.read_csv(a / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
                y = pd.read_csv(b / f"patient_{pid:03d}_trajectory.csv")[["time", "rho"]]
                z = x.merge(
                    y, on="time", suffixes=("_a", "_b"), validate="one_to_one"
                ).sort_values("time")
                assert len(z) == len(x) == len(y) and len(z) > 1
                t = z.time.to_numpy()
                u = z.rho_a.to_numpy()
                v = z.rho_b.to_numpy()
                dt = np.diff(t)
                assert np.all(dt > 0)
                w = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]
                w = w / w.sum()
                um = np.dot(w, u)
                vm = np.dot(w, v)
                den = np.sqrt(np.dot(w, (u - um) ** 2) * np.dot(w, (v - vm) ** 2))
                corrs.append(float(np.dot(w, (u - um) * (v - vm)) / den) if den > 0 else np.nan)
                errs.append(float(np.dot(w, abs(u - v))))
            rec["patient_rho_time_weighted_MAE_median"] = float(np.nanmedian(errs))
            rec["patient_rho_time_weighted_correlation_median"] = float(np.nanmedian(corrs))
        stability.append(rec)
    pd.DataFrame(stability).to_csv(OUT / "seed_stability.csv", index=False)
    print("lambda status:", lam[["lambda_A", "status"]].to_dict("records"))
    print("ablation status:", abl[["model", "status"]].to_dict("records"))


if __name__ == "__main__":
    run()
