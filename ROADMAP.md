# Release plan: SynthPred v0.2.0

## Gate A — correctness
- [x] Repair Project.toml UUIDs and dependency compatibility declarations.
- [x] Fit preprocessing inside folds and persist schema for inference.
- [x] Shared deterministic folds, KNN settings, vote tie policy.
- [x] Causal temporal methods; report unresolved and excluded data.
- [x] Tests for leakage, input mutation, schema, edge cases and reproducibility.
- [x] Verify GitHub Actions matrix jobs and documentation build (7/7 checks, commit `fe8f3d9`).
- [x] Review intentional API changes (CHANGELOG) and observed-value preservation on two real series (extended validation).

## Gate B — scientific validation
- [x] Complete executable CI pilot benchmark and artifact export (run 50345864280; see benchmarks/PILOT_RESULTS.md).
- [x] Freeze and execute extended validation protocol on real and synthetic data (run 50349567394).
- [x] Review extended causal benchmarks across randomly missing and contiguous gaps; MAR/MNAR remain future work.
- [x] Repeated stratified holdout classification with accuracy, balanced accuracy, macro-F1 and descriptive variability.
- [ ] Future work: additional datasets, independent replication, rigorous runtime and memory profiling.
- [ ] Future work: combined standalone imputation/downstream prediction comparison.
- [x] CI artifact includes commands, dependency resolution, raw results, environment and commit hash; durable Zenodo archive pending.
- [x] Review scope and limitations; no universal superiority claim (benchmarks/EXTENDED_RESULTS.md).

## Gate C — Julia General
- [x] Confirm no exact SynthPred entry found at S/SynthPred/Package.toml; original UUID preserved. Registry name-similarity checks pending.
- [x] Rename repository to SynthPred.jl and update repository links and citation sources (package name/UUID unchanged).
- [ ] Verify public Pages deployment at the new repository name and update Zenodo metadata.
- [x] Confirm MIT source license, dependency compat, CI install/load and documentation build.
- [x] Maintainer confirmed installation/authorization of JuliaRegistrator.
- [ ] Trigger registration from validated main commit with `@JuliaRegistrator register`.
- [ ] Address registry checks and wait for acceptance; establish TagBot or release process.
- [ ] Verify clean-environment `Pkg.add("SynthPred")`, `using SynthPred` and tests.
- [ ] Archive exact v0.2.0 release in Zenodo; update CITATION metadata with version DOI.

Official guidance: https://github.com/JuliaRegistries/General and
https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/.
The historical Zenodo DOI refers to the 2025 release; no new DOI has been minted.
