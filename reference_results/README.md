# Reference results

These two aggregate CSV files come from the completed manuscript run for E1 with
`n=300`, `P=500`, `K=3`, `rho=0.001`, and 50 I-J replicates.

The run environment was Python 3.13.9, NumPy 2.2.6, and SciPy 1.16.3 on Linux.
All 50 fits completed and met the convergence criterion. The archived values are
comparison targets and are not read by the fitting workflow.

The archived CSV files retain the original internal scenario label `P500`.
`P500` and the public package label `E1_N300` refer to the same E1 setting.

Key manuscript checks:

| Parameter | Bias | Empirical SD | RMSE |
|---|---:|---:|---:|
| `alpha[0]` | 0.106 | 0.293 | 0.309 |
| `alpha[1]` | 0.052 | 0.322 | 0.323 |
| `nu[0]` | -0.010 | 0.097 | 0.096 |
| `nu[1]` | -0.019 | 0.117 | 0.117 |
| `nu[2]` | 0.008 | 0.089 | 0.089 |
| `lambda[0]` | -0.091 | 0.276 | 0.288 |
| `lambda[1]` | -0.017 | 0.166 | 0.165 |
| `lambda[2]` | 0.036 | 0.109 | 0.113 |

Use `parameter_summary.csv` for the unrounded values.
