# Validation protocol (planned, not results)

Use fixed seeds and independently generated signals. For imputation, mask
known observations and score only masked, successfully imputed points; report
coverage (including leading gaps and failures) together with MAE/RMSE. Compare
mean, median, LOCF, ARIMA(1,0,0) and RNN; separate retrospective random masks
from causal contiguous gaps. For classification reserve an untouched test set,
perform model selection only on training, include majority baseline, accuracy,
balanced accuracy, runtime and variation across seeds. Retain per-run CSV,
environment, Julia version, seed, git commit and exact command.

## Smoke benchmark

From the repository root, run `julia --project=. benchmarks/run.jl`. This small
seeded pilot produces imputation and held-out classification CSVs and environment
metadata. It does not yet implement all protocol components; timings include
compilation overhead and should not be used for comparative claims.
