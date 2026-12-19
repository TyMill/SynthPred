# SynthPred.jl — development sprint, v0.3–v0.5

**Window:** 2026-12-19 through 2027-01-18 (Europe/Warsaw).
**Baseline:** v0.2.0 registration commit 22ed94973a2acbdeadc8d665d424c23153919fe3.
**Working branch:** develop/v0.3-v0.5. Keep the registered baseline and its tags immutable.
All dates are targets, not release claims.

## Research direction

Develop a reproducible, leakage-aware framework for investigating how missingness affects predictive modelling, particularly environmental time series. Compare credible existing Julia tools and simple baselines instead of claiming universal superiority. Distinguish causal/prefix-only imputation from retrospective imputation. Preserve observed entries and report unfilled values and warm-up requirements.

## v0.3.0 — Data and missingness (Dec 19–28)

- [x] Audit current public API, package tests, and existing benchmark protocols; record compatibility requirements. See [baseline audit](development/BASELINE_AUDIT_2026-12-19.md).
- [x] Design and implement seeded synthetic data generation, including a documented `generate_synthetic_data` example; preserve RNG isolation. [PR #23](https://github.com/TyMill/SynthPred.jl/pull/23), [CI 50460981352](https://github.com/TyMill/SynthPred.jl/actions/runs/50460981352): all six test configurations and docs succeeded.
- [ ] Maintainer review of generator scientific assumptions, API and AI-assisted outputs (required before v0.3 release; not completed by CI).
- [ ] Implement controlled MCAR, observed-covariate MAR, and value-dependent MNAR simulations with explicit assumptions, ground truth, mask provenance, and achieved missingness.
- [ ] Implement contiguous and variable-length time-series gaps, explicit warm-up and timestamp ordering checks.
- [ ] Define input/schema validation and adversarial tests of no observed-value modification, mask consistency, no future information use in strict causal mode, and reproducibility.
- [ ] Document missingness mechanisms, limitations and a complete worked example with holdout evaluation.
- [ ] Add contribution, support and AI-assisted development disclosure guidance; record actual AI contributions and human review status without implying review occurred.
- [ ] Gate: existing tests and new tests pass on supported Julia versions/platforms; no regressions in public API unless documented; version-specific change log and readiness report.

## v0.4.0 — Prediction and evaluation (Dec 29–Jan 7)

- [ ] Audit model selection and preprocessing boundaries; explicitly separate fit, transform and predict stages and training-only parameters.
- [ ] Implement deterministic time-ordered splits/rolling-origin validation alongside existing stratified CV; add grouped splits only if justified.
- [ ] Integrate fold-local preprocessing/imputation; exercise future-perturbation, target exclusion, schema drift and train/test isolation tests.
- [ ] Add appropriate classification and imputation metrics (balanced accuracy, macro-F1, MAE, RMSE, coverage) with explicit undefined cases and per-fold provenance.
- [ ] Design fair baseline comparison against simple approaches and existing Julia ecosystem implementations (e.g. Impute.jl/MLJ where suitable); keep integrations optional when possible.
- [ ] Update holdout and time-series examples; distinguish tuning from final independent evaluation.
- [ ] Gate: seed repeatability, leakage regression tests, CI matrix and documented benchmark limitations.

## v0.5.0 — Research workflow (Jan 8–18)

- [ ] Specify a concrete research question and predefine evaluation protocol, splits, missingness levels, models and metrics before using final test results.
- [ ] Add a configuration-based experiment runner and machine-readable result export.
- [ ] Capture seed, parameters, package/Julia versions, data identity/checksum, split/mask provenance, failures and environment metadata in reproducibility manifests.
- [ ] Select an appropriately licensed public environmental dataset with documented source, missingness and limitations; no private data.
- [ ] Run a real-data research case study plus synthetic controls. Report coverage, variability, failure cases, comparative results and honest limits; do not cherry-pick or fabricate results.
- [ ] Include reproducible benchmark scripts, independent held-out evaluation and repeatability checks; runtime/memory results only when measured with a documented protocol.
- [ ] Prepare documentation, changelog, citation metadata and reproducibility checklist; identify opportunities for genuine researcher feedback.
- [ ] Gate: independently executable workflow, all applicable tests/CI green, verified artifact provenance and a candid readiness/limitations report.

## Daily workflow and acceptance rules

1. Read the current working branch, this checklist, changes since the last run, open PRs/issues and the latest available CI state. Pick the next incomplete high-priority item, not an arbitrary number of commits.
2. Make a coherent substantive change with tests and documentation. Prefer 1–3 logically separable commits per productive day; no empty, cosmetic-only, backdated, fabricated, misleading or artificially fragmented commits to inflate activity. Record the AI-assisted nature and verified testing status.
3. Keep changes on the working branch or a scoped feature branch with a PR targeting it. Never overwrite user changes, force push, alter registered tags, or push to main. Do not edit any other repository or submit new registry registrations without explicit approval.
4. Execute the available package tests and use CI to verify the result; distinguish pending, unexecuted and passing checks. If a change breaks CI, prioritize diagnosing and fixing it. If access or validation is unavailable, report the blocker instead of claiming success. Do not repeatedly submit identical work.
5. Update the checklist based on demonstrably completed work; report commit SHAs/PR links, test status, outstanding risks and the next step. Do not manufacture research evidence, users, reviews, credentials, citations or activity history. A day without an appropriate change may have zero commits.
6. Each version is a release candidate until its gate is satisfied and the maintainer reviews it. Maintain version boundaries with reviewed snapshots/PRs; no autonomous merging to main, publishing, tagging or registry submission. Do not bump version solely to meet the calendar.
7. At sprint end, deliver a factual research-readiness assessment, reproducible results, unresolved issues and a publication plan. JOSS readiness depends on its then-current official scope, development and research-use requirements; the sprint does not guarantee eligibility. Involve the maintainer in core research/design decisions and genuine review; explicitly disclose actual AI-assisted work as required.

## Publication direction

Provisional working title: "SynthPred.jl: A reproducible and leakage-aware framework for missing-data experimentation in environmental time series and predictive modelling."

The article should describe a real scientific use case and software contribution grounded in validated results, existing ecosystem comparisons and limitations. No submission is implied by this roadmap.
