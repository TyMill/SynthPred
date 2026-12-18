# SynthPred v0.2.0 smoke benchmark — completed 2026-12-18

Source: https://github.com/TyMill/SynthPred.jl/actions/runs/50345864280
Commit: `eebfbb8fff93ba5ac3cd4641cbc07046fb1ff83b`
Artifact: `synthpred-smoke-benchmark-julia110-50345864280`.
Three seeds, one synthetic AR(1) process, mean RMSE over seeds.

| Mask | Mean | Median | LOCF | ARIMA(1,0,0) | RNN |
|---|---:|---:|---:|---:|---:|
| MCAR | 1.5987 | 1.6007 | 1.0669 | 0.9899 | 1.1524 |
| Block | 1.1358 | 1.1473 | 1.9130 | 0.9687 | 0.8776 |

Coverage: 100% in every pilot configuration.
Mean accuracy: majority baseline 50.0%; AutoML 93.3% on synthetic held-out samples.

This is a sanity check, not an efficacy claim. Retrospective mean and median
have access to full-column observed values, unlike causal methods. The extended
validation protocol separates causal comparisons.
