# Synthetic data

The synthetic data module provides complete ground-truth datasets, before
any missingness is injected. Use different explicit random streams for
generation, masking, splitting and model selection. No external data or new
dependency is required.

```julia
using SynthPred, Random

classification = generate_synthetic_data(150; rng=MersenneTwister(11))
ar1 = generate_synthetic_series(153; rng=MersenneTwister(12))
seasonal = generate_synthetic_series(153; process=:seasonal_trend,
    period=12, amplitude=2.0, trend=0.02, noise_sd=0.4,
    rng=MersenneTwister(13))
```

The functions also live under `SynthPred.SyntheticData`. The classification
generator creates independent normal predictors and a binary target determined
by their sum, with optional Gaussian label noise. It is not necessarily
class-balanced. The temporal generator creates a regularly sampled series
on a daily date grid (AR(1) from zero, or sinusoid plus linear trend with
Gaussian noise); it is not a calibrated model of any particular real system.

Both functions return fresh DataFrames. They neither read nor advance the
global RNG when called with their default local RNG. Supplying an RNG
advances that RNG; create a new RNG with the same seed to repeat a draw
within the same Julia environment. Record the Julia version, generator
parameters, RNG type and seed for exact experiment provenance. Random
sequence identity across different Julia versions is not promised.

## Research boundaries

Keep a separate complete copy as ground truth, mask only the available
features, and never pass ground truth to an imputer or fitted model. The
generators do not split data or guarantee balanced classes. For an unbiased
performance estimate, keep a separate holdout and run model selection on
training rows only. For temporal prediction, split in time order.

The v0.2.0 pilot and extended benchmark scripts remain frozen, so their
reported results and seeds are not overwritten by this new API.
