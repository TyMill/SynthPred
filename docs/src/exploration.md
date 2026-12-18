# Exploration

```julia
using SynthPred.Exploration, DataFrames
df = DataFrame(x=[1.0,2.0,missing,4.0], category=["a","b","a",missing])
describe_data(df)
missing_report(df)
infer_column_types(df)
run_basic_tests(df)
```

The normality function returns a DataFrame with the sample size and Shapiro–Wilk
p-value. Missing p-values indicate inadequate or constant samples.
Failing to reject normality does not establish that the distribution is normal.
