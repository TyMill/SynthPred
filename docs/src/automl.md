# AutoML

```julia
using DataFrames, Random, SynthPred.AutoML
df = DataFrame(x=[1.,2.,missing,4.,5.,6.], category=["a","a","a","b","b","b"],
               target=["A","A","A","B","B","B"])
specs, scores = run_automl(df,:target;nfolds=3,rng=MersenneTwister(42))
model = blend_top_models(specs,select(df,Not(:target)),df.target)
predict_ensemble(model,DataFrame(category=["b","unknown"],x=[4.,missing]))
```

Candidates are Gaussian Naive Bayes and KNN (k=3,1,5,7). Each candidate
is evaluated on the same stratified folds using accuracy across all held-out
observations. Training-fold feature statistics never include validation rows.
Numeric features are mean-imputed and standardized; categorical features are
one-hot encoded with separate missing and unknown buckets. Prediction checks
feature names and reorders columns to match training. The final ensemble
votes; ties favor the best-ranked participating classifier.
CV scores are selection estimates; use independent holdout or nested CV
for external performance claims. The current pipeline assumes exchangeable
observations, not time series or grouped entities.
