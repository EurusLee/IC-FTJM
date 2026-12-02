# IC-FTJM: minimal reproducibility package for E1 (`n=300`)

This repository contains the code and frozen simulation inputs for one
representative experiment from the manuscript: parameter recovery in experiment
E1 with `n=300`, `P=500`, rank `K=3`, and 50 Monte Carlo replicates.

The package demonstrates the complete workflow used for this setting:

1. generate interval-censored high-dimensional longitudinal data;
2. fit the proposed interval-censored joint model (I-J);
3. align estimated components with the truth; and
4. summarize bias, empirical standard deviation, and RMSE.

This is intentionally a **minimal** reproducibility package. It does not contain
ADNI data or code, other simulation settings, comparison methods, manuscript
sources, or previously generated subject-level simulation files. Other settings
reported in the manuscript use the same implementation with different frozen
configurations, but they are not executed here.

## Frozen E1 setting

| Item | Value |
|---|---:|
| Replicates | 50 (`r=0,...,49`) |
| Subjects | `n=300` |
| Longitudinal features | `P=500` |
| Rank | `K=3` |
| Cubic B-spline basis size | `Q=10` |
| Association strength | `gamma=0.8` |
| Loading scales | `(6, 4, 2.5)` |
| Error variance | `0.1` |
| Scheduled visits | `0.1, 0.2, ..., 1.0` |
| Visit attendance probability | `0.85` |
| Feature retention probability | `0.90` |
| Smoothing parameter | `rho=0.001` |
| Fitting / evaluation quadrature | GH7 / GH11 |
| Longitudinal warm-up | 30 iterations |
| Maximum joint iterations | 1000 |
| Baseline hazard | `0.9472958982579976` |

The population truth, calibrated baseline hazard, and deterministic extension
from 300 to 500 loadings are frozen in `data/`. They are read by the workflow and
are never regenerated during a formal run.

## Repository layout

```text
config/e1_n300.json       frozen run configuration (50 I-J replicates)
data/                     frozen truth, calibration, and P=500 loading extension
src/ijm/                  IC-FTJM estimation implementation
src/e1sim/                deterministic E1 data generator
scripts/run_e1.py         plan and run the experiment
scripts/summarize_e1.py   summarize all planned replicates, including failures
reference_results/        archived aggregate results from the manuscript run
tests/test_smoke.py       deterministic generation and one-iteration fit checks
results/                  local output directory (not tracked by Git)
```

## Environment

The manuscript run used Python 3.13.9, NumPy 2.2.6, and SciPy 1.16.3 on Linux.
The pinned versions are recorded in `requirements.txt`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-dev.txt
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

## Verify the package

Run the small deterministic checks; these do not run the 50-replicate study.

```bash
python -m pytest -q
python scripts/run_e1.py plan --config config/e1_n300.json
```

The planning command must report 50 jobs, `rho=0.001`, and
`ready_to_run=true`.

## Run E1 (`n=300`)

Start with one worker when checking a new machine. Each worker fixes BLAS to one
thread, so `--workers` controls process-level parallelism.

```bash
python -u scripts/run_e1.py run \
  --config config/e1_n300.json \
  --output results/e1_n300 \
  --workers 1

python scripts/summarize_e1.py --output results/e1_n300
```

For a server with adequate memory, increase `--workers`. Do not start two
dispatchers for the same output directory.

To resume after an interruption:

```bash
python -u scripts/run_e1.py run \
  --config config/e1_n300.json \
  --output results/e1_n300 \
  --workers 1 \
  --resume
```

Failed or interrupted attempts are retained. Add `--retry-failed` only after
checking the failure; the same replicate seed is reused and a new attempt folder
is created. Completed but nonconverged fits are not silently replaced.

## Outputs

Each replicate records the generated data, actual software versions and run
settings, parameter estimates, convergence history, diagnostics, and aligned
errors. The summary script writes:

- `jobs.csv`: status of every planned replicate;
- `status_summary.csv`: completed, converged, failed, and pending counts; and
- `parameter_summary.csv`: bias, empirical SD, RMSE, and Monte Carlo standard
  errors.

Finite estimates from nonconverged fits remain in the summary; failed fits are
not imputed. This rule prevents favorable post hoc filtering.

The archived aggregate results in `reference_results/` are the expected results
from the completed 50-replicate manuscript run. They are included for comparison,
not consumed by the fitting code.

## Reproducibility and scope

Random streams are deterministic and separated by data component. Replicate
`r` uses the frozen seed construction `[20261017, n, r]`. The run manifest stores
SHA-256 hashes of code, configuration, and frozen truth files; resuming is refused
if those inputs change.

The full 50-replicate experiment is computationally intensive. The smoke tests
confirm executable integrity, not numerical equality of a complete rerun across
all platforms. Small floating-point differences may occur across BLAS and
operating-system builds.

## Citation and license

Please cite the associated manuscript when using this code:

> Li, Y. and Zhao, X. *Low-Rank Functional Joint Modeling for High-Dimensional
> Longitudinal Data and Interval-Censored Event Times*. Manuscript submitted for
> publication.

Machine-readable citation metadata are provided in `CITATION.cff`. The DOI and
journal publication details are intentionally omitted because they have not yet
been assigned; they can be added after acceptance or publication.

The code is released under the MIT License. See `LICENSE` for the full terms.
