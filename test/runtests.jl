using Test, CSV, DataFrames, Dates, Random
using SynthPred.Exploration
using SynthPred.Imputer
using SynthPred.AutoML

@testset "Exploration" begin
    df = DataFrame(a=[1,2,missing,4], b=["x","y","z",missing],
                   time=[Date(2025,1,i) for i in 1:4], empty=fill(missing,4))
    @test describe_data(df) === nothing
    @test missing_report(df).MissingCount == [1,1,0,4]
    types = infer_column_types(df)
    @test types[:time] == "Datetime"
    @test types[:empty] == "MissingOnly"
    @test missing_report(DataFrame(x=Float64[])).MissingPercent == [0.0]
    normality = run_basic_tests(DataFrame(a=[1.0,2.0,4.0,5.0],b=ones(4)))
    @test 0 <= normality.PValue[1] <= 1
    @test ismissing(normality.PValue[2])
end

@testset "Simple imputation" begin
    df = DataFrame(x=[1,missing,4], y=["apple",missing,"apple"], z=fill(missing,3))
    @test impute_simple(df,"mean").x == [1,2.5,4]
    @test impute_simple(df,"median").x == [1,2.5,4]
    @test impute_simple(df,"mode").y == fill("apple",3)
    @test impute_simple(df,"ffill").x == [1,1,4]
    @test impute_simple(df,"bfill").x == [1,4,4]
    @test all(ismissing,impute_simple(df,"mean").z)
    @test isequal(impute_simple(df,"mean";exclude=[:x]).x,df.x)
    @test ismissing(df.x[2])
    @test_throws ArgumentError impute_simple(df,"invalid")
end

@testset "Advanced imputation" begin
    df = DataFrame(x=[1.0,1.0,missing,1.0])
    x, report = impute_advanced(df,"distribution")
    @test x.x == ones(4)
    @test report.ImputedCount == [1]
    @test report.RemainingMissing == [0]
    d = DataFrame(x=[1.0,3.0,missing,missing])
    a,_ = impute_advanced(d,"distribution";rng=MersenneTwister(9))
    b,_ = impute_advanced(d,"distribution";rng=MersenneTwister(9))
    @test a == b
    @test_throws ArgumentError impute_advanced(d,"rnn")
    @test_throws ArgumentError impute_advanced(d,"bad")
    @test_throws ArgumentError impute_advanced(d,"distribution";threshold=1.1)
    mktempdir() do dir
        path = joinpath(dir,"reports","imputation.csv")
        @test save_imputation_report(report,path) == path
        @test CSV.read(path,DataFrame) == report
        @test isfile(save_imputation_report(report,joinpath(dir,"reports","report.json")))
    end
end

@testset "Causal temporal imputation and row order" begin
    t = collect(Date(2025,1,1):Day(1):Date(2025,1,25))
    y = Union{Missing,Float64}[sin(i/3) for i in 1:25]
    y[1] = missing; y[15] = missing; y[16] = missing
    df = DataFrame(time=t,value=y)
    future = copy(df); future.value[17:end] .+= 1000
    perm = reverse(1:nrow(df))
    for method in ("arima","rnn")
        a,r = impute_advanced(df,method;threshold=0.0,epochs=2)
        b,_ = impute_advanced(future,method;threshold=0.0,epochs=2)
        c,_ = impute_advanced(df[perm,:],method;threshold=0.0,epochs=2)
        @test isequal(a.value[1:16],b.value[1:16])
        @test isequal(a.value[perm],c.value)
        @test ismissing(a.value[1])
        @test all(isfinite,a.value[15:16])
        @test a.value[17:end] == df.value[17:end]
        @test r.ImputedCount == [2]
        @test r.RemainingMissing == [1]
    end
    dup = copy(df); dup.time[2] = dup.time[1]
    @test_throws ArgumentError impute_advanced(dup,"arima";threshold=0.0)
end

@testset "Fitted preprocessing" begin
    X = DataFrame(x=[1.0,3.0,missing],cat=["b","a",missing])
    pre = AutoML.fit_preprocessor(X)
    @test pre.specs[1].mean == 2.0
    @test pre.specs[2].levels == ["a","b"]
    test = DataFrame(cat=["b","new",missing],x=[5.0,missing,1.0])
    encoded = AutoML.transform_features(pre,test)
    @test encoded[1,1] == 3.0
    @test encoded[2,1] == 0.0
    @test encoded[1,3] == 1
    @test encoded[2,5] == 1 # reserved unseen category
    @test encoded[3,4] == 1 # reserved missing category
    @test AutoML.transform_features(pre,test[1:1,:]) == encoded[1:1,:]
    @test_throws ArgumentError AutoML.transform_features(pre,select(test,:x))
end

@testset "AutoML shared folds, deterministic predictions" begin
    df = DataFrame(x=collect(1.0:12.0), cat=repeat(["a","b"],6),
                   target=repeat(["A","B"],6))
    specs,scores = run_automl(df,:target;rng=MersenneTwister(1))
    other,scores2 = run_automl(df,:target;rng=MersenneTwister(1))
    @test getfield.(specs,:name) == getfield.(other,:name)
    @test scores == scores2
    @test length(specs) == 2
    @test all(s -> 0 <= s <= 1,scores)
    X = select(df,Not(:target))
    model = blend_top_models(specs,X,df.target)
    new = DataFrame(cat=["b","new","a"],x=[2.0,4.0,5.0])
    preds = predict_ensemble(model,new)
    @test length(preds) == 3
    @test predict_ensemble(model,new[2:2,:]) == preds[2:2]
    @test predict_ensemble(model,new[[3,1,2],:]) == preds[[3,1,2]]
    @test isempty(predict_ensemble(model,new[1:0,:]))
    @test_throws ArgumentError predict_ensemble(model,select(new,:x))
    @test_throws ArgumentError run_automl(df[1:1,:],:target)
    one,_ = run_automl(df,:target;max_models=1)
    @test length(one) == 1
    @test length(predict_ensemble(blend_top_models(one,X,df.target),new)) == 3
end

include("synthetic_data.jl")
