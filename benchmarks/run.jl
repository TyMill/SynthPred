using CSV, DataFrames, Dates, Random, Statistics, SynthPred
using SynthPred.Imputer, SynthPred.AutoML

# A deliberately small smoke benchmark. Not a substitute for the full protocol.
function imputation_runs(seeds)
    results = DataFrame(seed=Int[],mask=String[],method=String[],masked=Int[],
                        filled=Int[],mae=Union{Missing,Float64}[],rmse=Union{Missing,Float64}[],seconds=Float64[])
    for seed in seeds
        rng = MersenneTwister(seed)
        y = zeros(100)
        for i in 2:length(y)
            y[i] = 0.8*y[i-1] + randn(rng)
        end
        for (mask,idx) in [("MCAR",sort(randperm(rng,length(y))[1:10])),("block",collect(70:79))]
            x = Union{Float64,Missing}[y...]; x[idx] .= missing
            df = DataFrame(t=collect(Date(2025,1,1):Day(1):Date(2025,4,10)),x=x)
            for method in ("mean","median","ffill","arima","rnn")
                elapsed = @elapsed filled = method in ("mean","median","ffill") ?
                    impute_simple(df,method) :
                    first(impute_advanced(df,method;threshold=0.0,epochs=5,rng=MersenneTwister(seed)))
                good = [i for i in idx if !ismissing(filled.x[i])]
                errors = Float64[filled.x[i]-y[i] for i in good]
                push!(results,(seed,mask,method,length(idx),length(good),
                               isempty(errors) ? missing : mean(abs.(errors)),
                               isempty(errors) ? missing : sqrt(mean(abs2,errors)),elapsed))
            end
        end
    end
    return results
end

function classification_runs(seeds)
    results = DataFrame(seed=Int[],method=String[],n_test=Int[],accuracy=Float64[],seconds=Float64[])
    for seed in seeds
        rng = MersenneTwister(seed)
        x = randn(rng,150); z = randn(rng,150)
        df = DataFrame(x=x,z=z,target=ifelse.(x .+ z .> 0,"A","B"))
        p = randperm(rng,nrow(df)); train = df[p[1:100],:]; test = df[p[101:end],:]
        X = select(train,Not(:target)); Xt = select(test,Not(:target))
        counts = [count(==(c),train.target) for c in ("A","B")]
        baseline = ("A","B")[argmax(counts)]
        push!(results,(seed,"majority",nrow(test),mean(test.target .== baseline),0.0))
        seconds = @elapsed begin
            specs,_ = run_automl(train,:target;rng=MersenneTwister(seed))
            model = blend_top_models(specs,X,train.target)
            pred = predict_ensemble(model,Xt)
        end
        push!(results,(seed,"AutoML",nrow(test),mean(pred .== test.target),seconds))
    end
    return results
end

out = isempty(ARGS) ? joinpath(@__DIR__,"results") : ARGS[1]
mkpath(out)
seeds = [11,23,42]
CSV.write(joinpath(out,"imputation.csv"),imputation_runs(seeds))
CSV.write(joinpath(out,"classification.csv"),classification_runs(seeds))
open(joinpath(out,"environment.txt"),"w") do io
    println(io,"Julia: ",VERSION,"; OS: ",Sys.KERNEL,"; seeds: ",seeds)
    commit = try readchomp(`git rev-parse HEAD`) catch; "unknown" end
    println(io,"Git commit: ",commit)
end
