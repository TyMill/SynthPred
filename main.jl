using CSV, DataFrames, Random
using SynthPred.Exploration, SynthPred.AutoML

df = CSV.read(joinpath(@__DIR__,"data","example.csv"),DataFrame)
describe_data(df)
println(run_basic_tests(df))
# Deliberately do not impute the full data set before CV.
specs,scores = run_automl(df,:target;rng=MersenneTwister(42))
X = select(df,Not(:target))
ensemble = blend_top_models(specs,X,df.target)
Xnew = select(CSV.read(joinpath(@__DIR__,"data","new_data.csv"),DataFrame),names(X))
println(predict_ensemble(ensemble,Xnew))
