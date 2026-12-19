# Changelog

## Unreleased — v0.3 development

- Add complete seeded synthetic binary classification and regularly sampled
  AR(1)/seasonal-trend data generators, with local RNGs, input validation,
  regression tests and API documentation. Existing v0.2.0 benchmark code is unchanged.

## 0.2.0 — Unreleased

- Fixed incorrect Random and Statistics UUIDs; simplified dependencies.
- Training-fold-only transformations, shared stratified folds, seeded candidate
  search, expanded KNN grid, fitted-schema inference, and deterministic vote ties.
- Replaced fragile external temporal forecasting calls with explicit causal
  ARIMA(1,0,0) and Elman RNN implementations; no use of future rows.
- Corrected simple fill, numeric conversion, missingness reporting and time
  column handling. Added remaining-missing audit counts.
- Added regression tests, CI matrix and documentation build.
- Changed run_basic_tests to return a results table; selection requires at
  least two rows/classes, and prediction validates feature columns.
- This is not a validated release until CI and benchmark gates pass.
