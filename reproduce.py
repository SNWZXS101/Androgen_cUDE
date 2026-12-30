"""Data acquisition, cohort reconstruction and evaluation of the published model."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/sixstate"
REF = ROOT / "reference"
RESULTS = ROOT / "results"
RAW = ROOT / "data/raw"
BENCH = RESULTS / "robustness_and_benchmarks"
CLINICAL_URL = "https://www.nicholasbruchovsky.com/dataTanaka.zip"
ARCHIVE_HASH = "845683954e99253ddf68e488a48223e89c19247a92aec27daa79130d8f46904f"
MODEL_HASH = "f356c66bc310ed90cd4e4814fd65c66ac76890f4d156cd38b0a3707e7b33cdb6"
EPOCH_HASH = "62686cae6bc11a3b0bf3fba232f8fdf0b2ff201397414829c36f0bce43cdbc03"
ID_HASH = "060831c8fc9311a3b7c1905e17c641c2b49426d8766a46b9530ce33511dad479"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONHASHSEED"] = "20261105"
sys.dont_write_bytecode = True


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch or missing file {path.relative_to(ROOT)}")


def verify():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        expected, file = line.split("  ", 1)
        require(ROOT / file, expected)
    with (REF / "primary_patient_metrics.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    counts = (
        len(set(r["patient_id"] for r in rows)),
        sum(int(r["A_n"]) for r in rows),
        sum(int(r["PSA_n"]) for r in rows),
    )
    if counts != (66, 2938, 3246):
        raise ValueError(counts)
    print(
        f"{len(lines)} files verified. {counts[0]} participants, {counts[1]} testosterone and {counts[2]} PSA measurements."
    )


def download():
    if shutil.which("curl"):
        return subprocess.check_output(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--max-time",
                "90",
                CLINICAL_URL,
            ]
        )
    with urllib.request.urlopen(CLINICAL_URL, timeout=90) as response:
        return response.read()


def prepare(archive=None):
    from src import six66_audit, six66_manifest

    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "dataTanaka.zip"
    ids = ROOT / "data/phan_table_s3_ids.csv"
    require(ids, ID_HASH)
    if archive:
        contents = Path(archive).expanduser().read_bytes()
    elif target.exists():
        contents = target.read_bytes()
    else:
        try:
            contents = download()
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "Download failed. Use prepare --archive PATH with the study ZIP."
            ) from error
    if hashlib.sha256(contents).hexdigest() != ARCHIVE_HASH:
        raise ValueError("Trial archive differs from the study input. No files extracted.")
    if target.exists():
        require(target, ARCHIVE_HASH)
    else:
        target.write_bytes(contents)
    shutil.copyfile(ids, RAW / "bruchovsky_S3_parameters.csv")
    summary = six66_audit.run(ROOT, RESULTS)
    info = six66_manifest.run(ROOT)
    counts = (summary["target_ids"], summary["eligible"], info["A_count"], info["PSA_count"])
    if counts != (71, 66, 2938, 3246) or summary["missing_target_ids"] != [7, 8, 33, 48, 107]:
        raise ValueError(f"Cohort differs from the analysis cohort {counts}")
    canonical = (RESULTS / "sixstate_audit/canonical_events.csv").read_bytes()
    normalized = canonical.replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(normalized.replace(b"\n", b"\r\n")).hexdigest()
        != "237afbe70abdaab259e824ba3c1cabef3d045dc4dc44cc874f898d0ddcfb5c5b"
    ):
        raise ValueError("Canonical records differ from the study input. Check software versions.")
    print("Trial archive and canonical event data verified. Counts", counts, flush=True)


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True)


def compare(path, keys, columns, tol=1e-8, expected=None):
    import numpy as np
    import pandas as pd

    ref = pd.read_csv(REF / (expected or path)).set_index(keys).sort_index()
    new = pd.read_csv(RESULTS / path).set_index(keys).sort_index()
    if not (ref.index.is_unique and ref.index.equals(new.index)):
        raise ValueError(f"Unmatched or duplicate rows in {path}")
    np.testing.assert_allclose(
        new[columns].values, ref[columns].values, atol=tol, rtol=tol, equal_nan=True, err_msg=path
    )
    print(f"Confirmed {len(new)} rows in {path}", flush=True)


def evaluate():
    require(MODEL / "final.pt", MODEL_HASH)
    require(MODEL / "epoch_2000.pt", EPOCH_HASH)
    original = MODEL / "pre_refinement.pt"
    if original.exists():
        require(original, MODEL_HASH)
    else:
        shutil.copyfile(MODEL / "final.pt", original)
    import torch
    import pandas as pd
    from src import six66 as s, six66_results, primary_cycles, primary_figure_data
    from src.phase_checkpoint_verify import verify as check_parameters

    ck = torch.load(MODEL / "final.pt", map_location="cpu", weights_only=False)
    if s.CFG != ck["config"] or ck["patient_ids"] != s.IDS or ck["selected_epoch"] != 2000:
        raise ValueError("Unexpected cohort, epoch or settings")
    print("Evaluating saved parameters with DOP853 and the calibration integrator.", flush=True)
    six66_results.run()
    par = pd.read_csv(RESULTS / "fitted_parameters.csv").set_index("patient_id").loc[s.IDS]
    for k in range(4):
        par[f"xi{k + 1}"] = ck["condition"][:, k].cpu().numpy()
    par["beta"] = ck["bias"].cpu().numpy()
    cols = "xi1 xi2 xi3 xi4 beta z1 z2 z3 z4 bias mu_m S tau_q alpha A0 P0".split()
    par[cols].to_csv(RESULTS / "primary_patient_parameters.csv")
    compare("primary_patient_parameters.csv", ["patient_id"], cols[:-2], tol=1e-10)
    d = primary_cycles.run()
    print(json.dumps(d, indent=2))
    print(primary_figure_data.run())
    for p in (REF / "figure_data").glob("Fig3*.csv"):
        shutil.copyfile(p, RESULTS / "figure_data" / p.name)
    print("Parameter differences", check_parameters()["parameter_table_max_abs_differences"])
    compare(
        "primary_patient_metrics.csv",
        ["patient_id"],
        ["A_MAE", "A_logMAE", "PSA_MAE", "PSA_logMAE"],
    )
    compare("matched_off_180day_pairs.csv", ["patient_id"], ["R1_180", "R2_180", "delta_R"])
    compare("androgen_contribution_decomposition.csv", ["patient_id"], ["delta_A180"])
    if (
        d["patients_with_180day_pairs"],
        d["patients_with_paired_observed_A"],
        d["delta_R_all_180_pairs"]["decrease"],
    ) != (41, 18, 32):
        raise ValueError("Paired cohort mismatch")
    verify_sources()
    run("results/robustness_and_benchmarks/bootstrap_baseline.py")


def verify_sources():
    import numpy as np
    import pandas as pd

    reference = pd.read_csv(REF / "source_timecourse.csv.gz")
    columns = ["time", "rho", "rho_shared", "delta_rho", "f0", "f1", "f2", "f3", "f4"]
    for pid, part in reference.groupby("patient_id"):
        actual = pd.read_csv(RESULTS / f"primary_trajectories/patient_{pid:03d}.csv")
        np.testing.assert_allclose(actual[columns], part[columns], rtol=1e-9, atol=1e-9)
    print(f"Verified {len(reference)} source evaluations.", flush=True)


def phases():
    require(MODEL / "final.pt", MODEL_HASH)
    require(MODEL / "pre_refinement.pt", MODEL_HASH)
    o = RESULTS / "phase_onoff"
    for module in (
        "phase_onoff_analysis",
        "phase_observed_correspondence",
        "population_means",
        "population_independent_verify",
    ):
        run("-m", "src." + module)
    compare(
        "phase_onoff/population_phase_curves.csv", ["phase", "elapsed_day"], ["mean", "A_mean"]
    )
    for name in (
        "population_rate.py",
        "population_rate.m",
        "symbolic_population_final.json",
        "population_phase_symbolic_predictions.csv",
        "population_mean_A_transfer.csv",
        "clinical_reference/on_simple_exp.json",
        "clinical_reference/off_simple_exp.json",
    ):
        (o / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REF / "phase_onoff" / name, o / name)
    for module in (
        "population_patient_errors",
        "clinical_formula_reference",
        "off_transient_diagnostic",
    ):
        run("-m", "src." + module)
    compare(
        "phase_onoff/clinical_formula_metrics.csv",
        ["phase", "method"],
        ["time_rmse", "weighted_rmse", "max_abs"],
    )

    run("-m", "src.formula_fidelity")
    run("-m", "src.paired_summary")
    compare(
        "phase_onoff/symbolic_fidelity_summary.csv",
        ["phase", "method"],
        ["A_transfer_rmse_nmol_L"],
    )


def windows():
    # Figure 5 and Figure S2 use the paired recovery features from the sensitivity analysis.
    p = RESULTS / "recovery_feature_revision"
    p.mkdir(exist_ok=True)
    for table in ("recovery_features_patient.csv", "recovery_features_summary.csv"):
        if not (p / table).exists():
            shutil.copyfile(REF / p.name / table, p / table)
    for name in ["fit", "derive_features", "transfer_audit"]:
        run("code/individual_phase_source/" + name + ".py")
    run("code/history_symbolic_diagnostic.py")
    run("-m", "src.history_summary")
    compare(
        "individual_phase_source/paired_off_features.csv",
        ["patient_id"],
        [
            "delta_start_neural",
            "delta_late_neural",
            "delta_increase_neural",
            "delta_late_approx",
            "delta_increase_approx",
        ],
    )


def stage_benchmarks(prefixes):
    source = REF / "robustness_and_benchmarks"
    for mask in prefixes:
        for original in sorted(source.glob(mask)):
            dest = BENCH / original.name
            if dest.exists():
                require(dest, digest(original))
            else:
                shutil.copyfile(original, dest)


def holdout():
    verify()
    stage_benchmarks(["heldout*.pt", "heldout*_history.csv"])
    folder = ROOT / "code/robustness_and_benchmarks"
    for kind in ("joint", "a_only", "simple"):
        run(folder / "holdout_evaluate.py", "--kind", kind)
    run(folder / "summarize_heldout_metrics.py")
    run(folder / "holdout_quality.py")
    compare(
        "robustness_and_benchmarks/heldout_summary.csv",
        ["model", "channel"],
        ["n_patients", "n_observations", "MAE_median", "log_MAE_median"],
    )


def sensitivity():
    verify()
    stage_benchmarks(["*_best.pt", "*_seed_*_history.csv"])
    folder = ROOT / "code/robustness_and_benchmarks"
    for path in sorted((REF / "robustness_and_benchmarks").glob("*_best.pt")):
        run(folder / "evaluate_full.py", BENCH / path.name)
    run(folder / "aggregate_full.py")
    run(folder / "fixed_trajectory_algebra.py")
    run("code/recovery_feature_revision/recalculate_features.py")
    compare(
        "robustness_and_benchmarks/lambda_sensitivity_patient.csv",
        ["model", "lambda_A", "seed", "patient_id"],
        ["A_MAE", "PSA_MAE", "delta_R"],
    )
    compare(
        "robustness_and_benchmarks/ablation_baselines_patient.csv",
        ["model", "lambda_A", "seed", "patient_id"],
        ["A_MAE", "PSA_MAE", "delta_R"],
    )
    compare(
        "recovery_feature_revision/recovery_features_patient.csv",
        ["model", "patient_id"],
        ["delta_start", "delta_late", "delta_increment"],
    )


def train(destination, resume):
    dest = Path(destination).resolve()
    if dest == ROOT or dest.is_relative_to(ROOT):
        raise ValueError("Training requires a separate directory outside this checkout")
    if not resume:
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Training destination must be empty")
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("src", "config", "data"):
            shutil.copytree(ROOT / name, dest / name, dirs_exist_ok=True)
        for name in ("MODEL_SPEC_6STATE.txt", "seed_manifest.json"):
            shutil.copyfile(ROOT / name, dest / name)
        for name in ("logs", "models/sixstate", "results/sixstate_audit"):
            (dest / name).mkdir(parents=True, exist_ok=True)
        for name in ("cohort_manifest.csv", "sixstate_audit/canonical_events.csv"):
            shutil.copyfile(RESULTS / name, dest / "results" / name)
    elif not (dest / "models/sixstate/progress.pt").is_file():
        raise FileNotFoundError("No local training state")
    command = (
        "from src import six66 as s; "
        + ("" if resume else "print(s.quality()); ")
        + f"print(s.train(resume={resume}))"
    )
    subprocess.run([sys.executable, "-B", "-c", command], cwd=dest, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for mode in (
        "verify",
        "prepare",
        "evaluate",
        "phases",
        "windows",
        "all",
        "train",
        "holdout",
        "sensitivity",
    ):
        p = modes.add_parser(mode)
        if mode in ("prepare", "all"):
            p.add_argument("--archive", type=Path)
        if mode == "train":
            p.add_argument("destination", type=Path)
            p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for path in (RESULTS, BENCH, ROOT / "reports/robustness_and_benchmarks"):
        path.mkdir(parents=True, exist_ok=True)
    if args.action in ("verify", "all"):
        verify()
    if args.action in ("prepare", "all"):
        prepare(args.archive)
    if args.action in ("evaluate", "all"):
        evaluate()
    if args.action in ("phases", "all"):
        phases()
    if args.action in ("windows", "all"):
        windows()
    if args.action == "holdout":
        holdout()
    if args.action == "sensitivity":
        sensitivity()
    if args.action == "train":
        train(args.destination, args.resume)


if __name__ == "__main__":
    main()
