# Release plan: SynthPred v0.2.0

## Gate A — correctness
- [x] Repair Project.toml UUIDs and dependency compatibility declarations.
- [x] Fit preprocessing inside folds and persist schema for inference.
- [x] Shared deterministic folds, KNN settings, vote tie policy.
- [x] Causal temporal methods; report unresolved and excluded data.
- [x] Tests for leakage, input mutation, schema, edge cases and reproducibility.
- [x] Verify GitHub Actions matrix jobs and documentation build (7/7 checks, commit `fe8f3d9`).
- [ ] Review API compatibility and observed-value preservation on realistic tables.

## Gate B — scientific validation
- [x] Complete executable CI pilot benchmark and artifact export (run 50345864280; see benchmarks/PILOT_RESULTS.md).
- [x] Freeze extended validation protocol on real and synthetic data; CI execution pending.
- [ ] Review extended causal benchmarks across randomly missing and contiguous gaps; MAR/MNAR remain future work.
- [ ] Use independent holdout or nested CV for classification. Include accuracy and
      balanced accuracy, uncertainty across seeds, runtime and memory.
- [ ] Compare standalone imputation and downstream prediction; report failures.
- [ ] Archive commands, dependency resolution, raw results, environment and commit hash.
- [ ] Review scope and limitations; no novelty or performance claim without evidence.

## Gate C — Julia General
- [ ] Confirm name availability and UUID in General; preserve existing UUID.
- [ ] Rename repository to SynthPred.jl (without changing the package name), after
      CI; update repository URLs, Pages configuration and Zenodo metadata.
- [ ] Confirm source license, compat, install/load and documentation.
- [ ] Install/authorize JuliaRegistrator for this repository.
- [ ] Trigger registration from validated main commit with `@JuliaRegistrator register`.
- [ ] Address registry checks and wait for acceptance; establish TagBot or release process.
- [ ] Verify clean-environment `Pkg.add("SynthPred")`, `using SynthPred` and tests.
- [ ] Archive exact v0.2.0 release in Zenodo; update CITATION metadata with version DOI.

Official guidance: https://github.com/JuliaRegistries/General and
https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/.
The historical Zenodo DOI refers to the 2025 release; no new DOI has been minted.
