# SynthPred.jl

Exploratory analysis, missingness handling, and lightweight classification in Julia.
Requires Julia 1.10 or later. Installation from the repository:

```julia
using Pkg
Pkg.add(url="https://github.com/TyMill/SynthPred.jl.git")
```

For model selection use the AutoML module directly on unimputed features;
it fits preprocessing separately inside each fold. Temporal imputation is
prefix-only and assumes observations are ordered on a regular time grid.
See the module guides for boundaries and examples. Version 0.2.0 has completed the scoped validation campaign; Julia General
registration is pending.
