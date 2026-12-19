# v0.3.0 baseline audit — 2026-12-19

Audited development baseline `7acbbf24700a98f92cd0f8c01aff34b4d3c25583`
and the v0.2.0 registered-candidate source (not a new release).

## API and compatibility

- Julia 1.10+; preserve package UUID, existing module exports
  (`Exploration`, `Imputer`, `AutoML`) and signatures/return values.
- Exploration emits descriptive/missingness reports and basic normality
  tests. Imputer returns copied data and, for advanced methods, an audit
  DataFrame. AutoML fits preprocessing within shared stratified folds and
  stores the fitted inference schema; CV scores are selection estimates.
- Generative code in `benchmarks/run.jl` and `benchmarks/extended.jl` is
  benchmark-local. No public generator or missingness simulation interface
  existed at the baseline. Add new functionality rather than rewriting the
  archived benchmark protocols or changing their sequences/seeds.
- No new runtime dependency is needed for complete synthetic datasets.

## Validation state and risks

- Last main CI run
  [50352712478](https://github.com/TyMill/SynthPred.jl/actions/runs/50352712478)
  concluded success on the baseline registration commit.
- Existing CI builds docs and runs the Julia 1.10 / stable matrix on Linux,
  macOS and Windows. Development branch pushes were not covered by the
  existing branch filter; a pull request targeting the development branch
  triggers CI. The earlier baseline's checks do not validate new code.
- Current temporal imputation tests check future-value perturbation and
  row-order behavior for one column with `threshold=0.0`.
  The default positive threshold uses full-column missingness fractions;
  changing future missingness can change whether an early gap is filled.
  Also, an RNN RNG is consumed across columns, so changing later gaps in
  an earlier column can alter earlier predictions in a subsequent column.
  Both need targeted tests/decisions before a general strict-causal claim.
- The previous experiment masks use fixed-count independent masking or
  one contiguous gap; neither tests value-dependent MAR/MNAR. Preserve
  existing results as v0.2.0 evidence; new mechanisms require separately
  documented simulations and validation, with explicit mask provenance.

## Changes in this iteration

Introduce two additive public functions in SyntheticData for complete data
generation (binary classification, AR(1) and seasonal trend), explicit
local RNGs, tests and documentation. No mask API or model changes yet.
Synthetic ground truth is not research adoption or empirical superiority.

AI-assisted implementation and audit: ChatGPT (GPT-6.2; exact build
identifier unavailable in this session); code, test design, documentation,
and static inspection. Human maintainer review is pending. Local Julia
runtime unavailable; CI is required to establish execution status.

## CI follow-up (2026-12-19)

[PR #23](https://github.com/TyMill/SynthPred.jl/pull/23) was merged into
`develop/v0.3-v0.5` after [CI run 50460981352](https://github.com/TyMill/SynthPred.jl/actions/runs/50460981352)
reported all six platform/Julia jobs and the docs job succeeded. The Julia
1.10/macOS log confirms 92/92 assertions (62 baseline + 30 new).
Peer/maintainer review is still pending. No new release or registry entry.

Next implementation: introduce an explicit missingness-mask result and
eligibility policy, starting with exact-count MCAR and independent RNGs.
Preserve genuine missing values and protected targets/timestamps, and define
both eligible-cell and overall-mask denominators before MAR/MNAR experiments.
