# Extended validation results — SynthPred v0.2.0

Completed 2026-12-18; exact tested source commit
`fcc2717df45c5c934c95a318ee56081bc772d528`.
[CI run and reproducibility artifact](https://github.com/TyMill/SynthPred.jl/actions/runs/50349567394).
All 440 planned runs and audit checks succeeded. All masked entries in the
evaluated time-series settings were imputed, and observed entries were preserved.

## Imputation

Mean ± sample SD across 10 seeds; native units (temperature °F, wind mph).
Coverage is computed across masked values after a 24-point warm-up.

| Series | Mask | Method | MAE | RMSE | Coverage |
|---|---|---|---:|---:|---:|
| AR1 | random_eval | past_mean | 1.3973 ± 0.2904 | 1.6431 ± 0.3408 | 100.0% |
| AR1 | random_eval | ffill | 0.7786 ± 0.2355 | 0.9736 ± 0.2762 | 100.0% |
| AR1 | random_eval | arima | 0.7902 ± 0.2260 | 0.9690 ± 0.2926 | 100.0% |
| AR1 | random_eval | rnn | 0.9028 ± 0.2274 | 1.0988 ± 0.2890 | 100.0% |
| AR1 | block_eval | past_mean | 1.4127 ± 0.5481 | 1.6867 ± 0.5638 | 100.0% |
| AR1 | block_eval | ffill | 1.3794 ± 0.5139 | 1.6612 ± 0.5225 | 100.0% |
| AR1 | block_eval | arima | 1.3359 ± 0.5673 | 1.6074 ± 0.5933 | 100.0% |
| AR1 | block_eval | rnn | 1.4343 ± 0.5693 | 1.7199 ± 0.5700 | 100.0% |
| seasonal_trend | random_eval | past_mean | 1.6487 ± 0.2165 | 1.8870 ± 0.2152 | 100.0% |
| seasonal_trend | random_eval | ffill | 0.7780 ± 0.2418 | 0.9424 ± 0.2839 | 100.0% |
| seasonal_trend | random_eval | arima | 0.7512 ± 0.1894 | 0.9209 ± 0.2022 | 100.0% |
| seasonal_trend | random_eval | rnn | 0.9230 ± 0.1795 | 1.1156 ± 0.1861 | 100.0% |
| seasonal_trend | block_eval | past_mean | 1.5249 ± 0.1179 | 1.8025 ± 0.1950 | 100.0% |
| seasonal_trend | block_eval | ffill | 1.5523 ± 0.1716 | 1.9082 ± 0.2419 | 100.0% |
| seasonal_trend | block_eval | arima | 1.4308 ± 0.2161 | 1.6471 ± 0.2381 | 100.0% |
| seasonal_trend | block_eval | rnn | 1.4242 ± 0.1232 | 1.6246 ± 0.1475 | 100.0% |
| airquality_Temp | random_eval | past_mean | 8.5008 ± 1.4851 | 9.8907 ± 1.6985 | 100.0% |
| airquality_Temp | random_eval | ffill | 4.1077 ± 0.9670 | 5.4883 ± 1.3968 | 100.0% |
| airquality_Temp | random_eval | arima | 4.0742 ± 0.8107 | 5.2969 ± 1.3066 | 100.0% |
| airquality_Temp | random_eval | rnn | 4.5173 ± 0.9371 | 5.9407 ± 1.4458 | 100.0% |
| airquality_Temp | block_eval | past_mean | 11.1879 ± 3.8397 | 12.5173 ± 3.8414 | 100.0% |
| airquality_Temp | block_eval | ffill | 7.4462 ± 3.8962 | 8.4959 ± 4.0366 | 100.0% |
| airquality_Temp | block_eval | arima | 9.4186 ± 4.3237 | 10.7299 ± 4.5683 | 100.0% |
| airquality_Temp | block_eval | rnn | 9.1717 ± 5.0112 | 10.3291 ± 5.3696 | 100.0% |
| airquality_Wind | random_eval | past_mean | 2.8144 ± 0.4595 | 3.4919 ± 0.5070 | 100.0% |
| airquality_Wind | random_eval | ffill | 3.2277 ± 0.6392 | 4.0042 ± 0.7761 | 100.0% |
| airquality_Wind | random_eval | arima | 2.6354 ± 0.4343 | 3.3090 ± 0.5183 | 100.0% |
| airquality_Wind | random_eval | rnn | 2.6340 ± 0.4599 | 3.3096 ± 0.5404 | 100.0% |
| airquality_Wind | block_eval | past_mean | 2.8541 ± 0.6934 | 3.4370 ± 0.6954 | 100.0% |
| airquality_Wind | block_eval | ffill | 3.5777 ± 2.1385 | 4.2500 ± 2.0697 | 100.0% |
| airquality_Wind | block_eval | arima | 2.8753 ± 0.7112 | 3.4553 ± 0.7197 | 100.0% |
| airquality_Wind | block_eval | rnn | 2.8139 ± 0.5902 | 3.3838 ± 0.6141 | 100.0% |

## Iris classification

Mean ± sample SD over 10 stratified 80/20 splits with specified feature masking.
Balanced accuracy equals accuracy here because every holdout contains equal
class counts. Selection uses training folds only.

| Missing feature rate | Classifier | Accuracy | Balanced accuracy | Macro F1 |
|---:|---|---:|---:|---:|
| 0% | majority | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 | 0.1667 ± 0.0000 |
| 0% | GaussianNB | 0.9600 ± 0.0306 | 0.9600 ± 0.0306 | 0.9596 ± 0.0313 |
| 0% | KNN3 | 0.9433 ± 0.0353 | 0.9433 ± 0.0353 | 0.9431 ± 0.0354 |
| 0% | AutoML | 0.9567 ± 0.0274 | 0.9567 ± 0.0274 | 0.9563 ± 0.0280 |
| 10% | majority | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 | 0.1667 ± 0.0000 |
| 10% | GaussianNB | 0.9400 ± 0.0410 | 0.9400 ± 0.0410 | 0.9392 ± 0.0422 |
| 10% | KNN3 | 0.9300 ± 0.0457 | 0.9300 ± 0.0457 | 0.9292 ± 0.0466 |
| 10% | AutoML | 0.9200 ± 0.0391 | 0.9200 ± 0.0391 | 0.9190 ± 0.0401 |
| 30% | majority | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 | 0.1667 ± 0.0000 |
| 30% | GaussianNB | 0.8867 ± 0.0689 | 0.8867 ± 0.0689 | 0.8862 ± 0.0694 |
| 30% | KNN3 | 0.8800 ± 0.0477 | 0.8800 ± 0.0477 | 0.8800 ± 0.0465 |
| 30% | AutoML | 0.8833 ± 0.0633 | 0.8833 ± 0.0633 | 0.8823 ± 0.0641 |

## Interpretation and boundaries

ARIMA is effective on the synthetic and randomly masked real series, but RNN
or historical baselines can be preferable in specific settings. For blocked
temperature gaps, LOCF has lower mean RMSE than both advanced approaches.
GaussianNB is slightly better than AutoML on these Iris splits. No model is
claimed universally superior; repeated masks/splits are not independent datasets.
The benchmark does not address MAR/MNAR, multi-trajectory series, uncontrolled
real missingness, or systematic performance profiling. See
[the frozen protocol](VALIDATION_PROTOCOL.md) and archived per-seed CSVs and
environment manifest in the CI artifact. CI artifacts are time-limited;
a durable archive is planned with the release.
