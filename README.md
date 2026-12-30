# Androgen_cUDE

Six-state conditional universal differential equation (cUDE) analysis of testosterone recovery and prostate-specific antigen (PSA) during intermittent androgen suppression.

The study estimates a time-varying effective testosterone source from longitudinal treatment records, serum testosterone and PSA. The source enters the concentration balance as $dA/dt = \rho - 0.064 A$, with time in days and $A$ in nmol/L. Its magnitude depends on the assumed turnover coefficient. The analysis covers 66 participants, 2,938 testosterone measurements and 3,246 PSA measurements.

## Reproduction

Python 3.12, a CPU build of PyTorch and the versions in [requirements.txt](requirements.txt) constitute the reference environment. Run the following commands in the repository root, in an isolated Python environment.

```
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all
```

`verify` checks the release files offline with the Python standard library. `all` retrieves the [original clinical archive](https://www.nicholasbruchovsky.com/clinicalResearch.html), verifies the inputs, integrates the calibrated model and checks the principal analyses against the published numerical results. For a local copy of the trial archive, use `python reproduce.py all --archive /path/to/dataTanaka.zip`.

The release includes the fitted weights and the original expression search results. Reproduction from these estimates requires neither neural network training nor genetic programming. Separate commands for training, the supplementary comparisons and MATLAB figures appear in [Reproducibility](REPRODUCIBILITY.md).

## Study materials

| Location | Contents |
| --- | --- |
| [Data sources](DATA_SOURCES.md) | Clinical archive, preprint cohort list, inclusion criteria and input checksums |
| [Model specification](MODEL_SPEC_6STATE.txt) and [configuration](config/run_config.yaml) | Equations, parameter bounds, network and calibration settings |
| [src](src) and [code](code) | Data processing, integration, calibration, source approximations, comparisons and MATLAB graphics |
| [models/sixstate](models/sixstate) | Joint cohort fit and optimizer state at update 2,000 |
| [Training history](logs/training_history.csv) | Channel losses, gradient norms and shared parameters |
| [reference](reference) | Model parameters, source trajectories, paired comparisons and summary statistics |
| [Phase analysis](reference/phase_onoff) | Patient-weighted ON and OFF functions on days 0–180 |
| [Individual OFF profiles](reference/individual_phase_source) | Window coefficients, reconstructed sources and paired recovery features |
| [Supplementary comparisons](reference/robustness_and_benchmarks) | Turnover sensitivity, alternative source models and withheld observations |

The primary comparison uses the first two observed interruptions with 180 days of coverage in each of 41 participants. The 18 participants with paired late testosterone measurements form a subset of those 41. The standardized history scenarios are separate model calculations. The supplementary evaluation withholds later measurements under a known treatment schedule.

The clinical records remain at the trial archive. The repository distributes the study code, calibrated models, model-derived data and statistical summaries. Acquisition and reuse of the original records are subject to the source provider's terms.
