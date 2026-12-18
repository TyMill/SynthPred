# Extended validation protocol (v0.2.0)

## Design frozen before the extended run

Two synthetic series (AR(1), seasonal trend) and real New York daily temperature
and wind measurements (May–September 1973). Each series has 153 values and a
24-observation warm-up. Ten predetermined seeds, two mask patterns at 10% of
the remaining observations: uniformly selected isolated/random positions and
one contiguous gap. The mask is independent of observed values within this
evaluation window; it is not evidence for MAR or MNAR. Four methods:
historical running mean, LOCF, causal ARIMA(1,0,0), causal Elman RNN.
All methods use the same masked series and only prefix information.
Report MAE and RMSE on actually imputed values, coverage on all masks,
observed-value preservation and elapsed seconds (exploratory, includes JIT).
Report per-series results in native units; never pool °F, mph and synthetic scales.

Classification: Iris, ten fixed stratified 80/20 holdout splits; 0%, 10%, and
30% randomly masked feature cells in training and testing, with independent
seeded masks, identical across models. Remove rownames and keep target intact.
Compare a majority baseline, GaussianNB, KNN3 and AutoML. Selection only
uses training folds; report accuracy, balanced accuracy, macro-F1 and time.

Planned output: 320 imputation runs and 120 classification runs.
Repeated seeds on a single real dataset are not independent datasets.
Mean ± sample SD is descriptive; no claims of statistical significance or
superiority beyond this scoped experiment. MAR/MNAR, more external datasets,
stronger independent implementations, resource profiling and uncertainty
quantification remain future work.

## Data provenance

- Iris: R. A. Fisher (1936), UCI DOI https://doi.org/10.24432/C56C76
  (UCI dataset CC BY 4.0); CSV form via R datasets/Rdatasets.
- Airquality: R datasets, New York Air Quality Measurements, 1973.
  https://www.stat.math.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html.
  Only Temp (daily maximum, Fahrenheit) and Wind (mph) are used.
- Both CSV snapshots are downloaded at the immutable Rdatasets commit
  `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae`; SHA-256 verified before execution.
  No third-party data files are committed. Exact sources, checksums, resolved
  Manifest, commands, raw result CSV and summary are archived as CI artifacts.

## Run locally

After fetching the exact CSVs in the workflow, execute:

```sh
julia --project=. benchmarks/extended.jl validation-input/iris.csv validation-input/airquality.csv validation-output
python benchmarks/summarize_extended.py validation-output
```

This protocol is a release-readiness experiment, not a standalone comparative
study or a replacement for validation in each application.
