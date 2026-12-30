# Reproducibility

## Primary analysis

The reference environment is recorded in [config/environment.json](config/environment.json). Python 3.12 and the CPU packages in [requirements.txt](requirements.txt) were used for numerical evaluation. The main seed is 20261105. [SHA256SUMS](SHA256SUMS) covers the files in this release, excluding the checksum list itself. Raw input checks are specified in [DATA_SOURCES.md](DATA_SOURCES.md).

`python reproduce.py all` executes the following stages in order.

| Command suffix | Operation | Selected local outputs |
| --- | --- | --- |
| `verify` | Compare release checksums and cohort counts | Console summary |
| `prepare` | Retrieve the clinical ZIP or read `--archive PATH`, filter records and construct the cohort | `results/cohort_manifest.csv`, `results/sixstate_audit/` |
| `evaluate` | Integrate the shared model and compare independent DOP853 solutions with the calibration integrator | `results/primary_trajectories/`, `results/primary_patient_metrics.csv`, `results/matched_off_180day_pairs.csv` |
| `phases` | Align recorded switches, average within each participant, evaluate the published functions and check concentration transfer | `results/phase_onoff/` |
| `windows` | Fit the prespecified window functions to the neural sources and calculate paired features | `results/individual_phase_source/` |

`reference/` holds the published numerical values. `results/` holds the local computations. The evaluation checks participant identifiers and numerical agreement for the fitted parameters, clinical error metrics, paired OFF windows, history contrast and the 114,362 time points in [source_timecourse.csv.gz](reference/source_timecourse.csv.gz). The local trajectory files also contain clinical data or inputs derived from them. Git excludes generated clinical files.

`models/sixstate/final.pt` contains the calibrated network, participant coordinates, offsets and mechanism parameters. `epoch_2000.pt` also records the optimizer, learning-rate schedule and random states. The selected epoch was 2,000. The reproducibility script creates an identical local alias, `pre_refinement.pt`, for phase analyses. The calibration used one joint update per epoch across all 66 participants. The PSA loss weight was 0.1 for 200 updates and 1 thereafter. The testosterone weight remained 1. Participant-level channel means carry equal weight across the cohort.

The main paired statistic is the second minus first difference in the 180-day mean neural source. Late source refers to days 150–180. The recovery increment subtracts the source at interruption from that late mean. [The history contrast](reference/history_scenario_spec.json) changes cumulative exposure at a common model starting state. It differs from the comparison of recorded interruptions.

## Supplementary analyses

Run these commands after `all` in the same checkout.

```
python reproduce.py sensitivity
python reproduce.py holdout
```

`sensitivity` evaluates ten saved parameter sets covering the turnover grid, additional seeds, testosterone-only calibration and the linear-logit source. It recomputes the recovery features and checks them against the reference tables. The experiment identifiers in the two participant-level comparison tables are constructed from model, turnover coefficient and seed. This corrects a label overwritten by a metric name in the original export. Numerical estimates are unchanged.

`holdout` evaluates three models calibrated with truncated records. Clinical measurements strictly after the second OFF boundary are withheld from fitting for the matched participants. Treatment timing remains known. The testosterone-only model contributes a single channel. The remaining two models contribute two channels each.

The original checkpoints retain hashes of scripts before publication formatting and path adjustments. File integrity for the distributed code is recorded separately in `SHA256SUMS`. PyTorch files contain serialized training objects. The reproduction commands check the expected file hashes before loading the supplied weights.

## Figures

From the repository root after `all`, MATLAB R2024b generates editable FIG, vector PDF and PNG files in `manuscript/figures/`. Figures 5 and S2 read the published recovery tables populated by `windows` or recomputed by `sensitivity`. Figure 1 is a conceptual diagram.

```
matlab -batch "addpath('code'); plot_study(false)"
```

To include the 132 individual panels and assemble the 66-participant atlas, run the following commands with MATLAB and pdfLaTeX available on the system path.

```
matlab -batch "addpath('code'); plot_study(true)"
python -c "from src.primary_graphics import atlas; print(atlas())"
```

## Calibration and symbolic methods

After `prepare`, a full calibration from random initialization writes to a separate directory. The second command resumes an interrupted fit from a saved training state.

```
python reproduce.py train ../cohort_fit
python reproduce.py train ../cohort_fit --resume
```

The calibration code is in [src/six66.py](src/six66.py). The optimizer state is saved every 200 updates. Software versions, CPU architecture and numerical libraries can affect a fresh optimization. Independent integration of the distributed weights is the reference for numerical comparisons.

The global sparse approximation did not meet the trajectory fidelity criteria. The corresponding [diagnostic](reference/symbolic_final.json) and the two [phase functions](reference/phase_onoff/symbolic_population_final.json) address different targets. The latter summarize the participant-weighted mean source for days 0–180. The individualized OFF fits use a prespecified stretched exponential, with one common shape exponent and three coefficients per recorded window.

The archived genetic programming search uses [requirements-symbolic.txt](requirements-symbolic.txt) in a separate environment with scikit-learn 1.6.1 and gplearn 0.4.2. The [search settings](reference/phase_onoff/symbolic_search_config.json) record the three search seeds. To repeat the search, run `python -m src.population_symbolic` in a separate checkout with the phase tables already generated. The full-trajectory approximation scripts are `src.primary_sparse_symbolic` and `src.primary_symbolic_reference`. These operations regenerate local search outputs. The default analysis evaluates the saved expressions without selecting new coefficients.
