# SynthPred.jl

[![CI](https://github.com/TyMill/SynthPred.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/TyMill/SynthPred.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-source-blue)](docs/src/index.md)
[![Zenodo archive](https://zenodo.org/badge/955290469.svg)](https://doi.org/10.5281/zenodo.15090892)

SynthPred is a Julia package for exploratory analysis, missing-data imputation and lightweight supervised classification. It supports explicit random seeds, training-only feature preprocessing, and auditable missingness reports.

**Status:** v0.2.0 validated release candidate; General registration pending. The Zenodo badge points to the existing archive, not a new v0.2.0 deposit.

## Installation (Julia ≥ 1.10)

Before General registration:

```julia
using Pkg
Pkg.add(url="https://github.com/TyMill/SynthPred.jl.git")
```

For a local checkout, execute `julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'`.

## Validation

The release candidate passed the six OS/Julia test configurations, documentation build, a 36-run pilot and a 440-run extended benchmark. See [extended validation results](benchmarks/EXTENDED_RESULTS.md) for individual scenario results, reproducibility links and limitations. These experiments do not establish universal superiority.

## Classification

```julia
using SynthPred, DataFrames, Random
using SynthPred.AutoML
train = DataFrame(x=[1.,2.,missing,4.,5.,6.],
                  group=["a","a","a","b","b","b"],
                  target=["low","low","low","high","high","high"])
specs, cv_scores = run_automl(train, :target; nfolds=3, rng=MersenneTwister(42))
model = blend_top_models(specs, select(train, Not(:target)), train.target)
predictions = predict_ensemble(model, DataFrame(x=[2.,5.], group=["a","new"]))
```

The candidate set is Gaussian Naive Bayes and KNN with k = 1, 3, 5, 7. All candidates share stratified folds; preprocessing is fitted inside each training fold. Final prediction uses the fitted schema, training means, scaling and categorical vocabulary. Scores are used for model selection, not unbiased performance reporting. Use a held-out test set or nested CV for evaluation. This is a lightweight search, not an unrestricted AutoML system.

## Imputation

```julia
using SynthPred.Imputer, DataFrames, Dates, Random
df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,12)),
               x=[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,missing,12.])
imputed, report = impute_advanced(df, "arima"; threshold=0.0, rng=MersenneTwister(42))
save_imputation_report(report, "reports/imputation.csv")
```

Simple methods: mean, median, mode, forward fill, backward fill. Advanced methods: Gaussian sampling, causal ARIMA(1,0,0) conditional least squares, causal scalar-input Elman RNN trained on past values. Temporal methods assume regular row spacing and unique timestamps; short histories use last observation and leading gaps remain missing. Values are not inferred from later observations. Use `exclude=[:target]` to protect target or identifier columns. Temporal methods process a single series, not multiple interleaved trajectories. Distribution and backward fill are retrospective: never apply them to all data before a predictive validation split. The AutoML pipeline already fits its own missing numeric value replacement and categorical encoding.

See [documentation sources](docs/src/index.md), [changelog](CHANGELOG.md), [release plan](ROADMAP.md), [benchmark protocol](benchmarks/README.md) and [license](LICENSE). Cite the relevant release using [CITATION.cff](CITATION.cff).
