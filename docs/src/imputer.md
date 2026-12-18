# Imputation

```julia
using DataFrames, Dates, Random, SynthPred.Imputer
df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,12)),
               x=[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,missing,12.])
filled, report = impute_advanced(df,"arima";threshold=0.0,rng=MersenneTwister(42))
save_imputation_report(report,"report.json")
```

- Simple methods: mean, median, mode, ffill, bfill. No data are changed in place.
- Distribution: Gaussian sampling using observed column statistics; retrospective only.
- ARIMA: conditional least squares ARIMA(1,0,0), fitted on available history.
- RNN: scalar-input Elman recurrent model with truncated backpropagation through time,
  explicit initialization RNG, and up to 256 recent history values.
- Temporal methods assume regular row spacing and unique timestamps; `time_col`
  can be set explicitly. Leading missing values remain missing, and short
  histories use the last observed or previously filled value.
- All numeric advanced methods promote to Float64 when imputation occurs.
- Reports contain actual imputed and remaining missing values for each eligible column.
- Protect targets and identifiers using `exclude=[:target,:id]`.
- Do not use global retrospective imputation before validation.
