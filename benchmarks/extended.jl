using CSV, DataFrames, Dates, Random, Statistics, SynthPred
using SynthPred.Imputer, SynthPred.AutoML

# Fixed design: independent repeated seeds, shared masks/splits within comparisons.
const SEEDS = [101,103,107,109,113,127,131,137,139,149]
const METHODS = ("past_mean","ffill","arima","rnn")

# Prefix-only baseline. Previous imputations contribute, just as in temporal models.
function past_mean_fill(x)
    out = copy(x)
    total = 0.0
    count_seen = 0
    for i in eachindex(out)
        if ismissing(out[i]) && count_seen > 0
            out[i] = total/count_seen
        end
        if !ismissing(out[i])
            total += out[i]
            count_seen += 1
        end
    end
    return out
end

function make_series(seed, air)
    rng = MersenneTwister(seed)
    n = 153
    ar = zeros(n)
    for i in 2:n
        ar[i] = 0.8*ar[i-1] + randn(rng)
    end
    seasonal = [2*sin(2*pi*i/12) + 0.02*i + 0.4*randn(rng) for i in 1:n]
    dates = collect(Date(1973,5,1):Day(1):Date(1973,9,30))
    @assert nrow(air) == n
    @assert dates == [Date(1973,Int(m),Int(d)) for (m,d) in zip(air.Month,air.Day)]
    @assert all(v -> !ismissing(v) && isfinite(v), air.Temp)
    @assert all(v -> !ismissing(v) && isfinite(v), air.Wind)
    return dates, [("AR1",ar,"synthetic"),("seasonal_trend",seasonal,"synthetic"),
                   ("airquality_Temp",Float64.(air.Temp),"degF"),
                   ("airquality_Wind",Float64.(air.Wind),"mph")]
end

function masks(n, seed; warmup=24)
    rng = MersenneTwister(seed)
    m = round(Int,0.10*(n-warmup))
    candidates = collect(warmup+1:n)
    random_idx = sort(shuffle(rng,candidates)[1:m])
    start = rand(rng,warmup+1:n-m+1)
    return [("random_eval",random_idx),("block_eval",collect(start:start+m-1))]
end

function imputation_runs(air)
    results = DataFrame(seed=Int[],series=String[],unit=String[],mask=String[],
                        method=String[],masked=Int[],filled=Int[],coverage=Float64[],
                        mae=Union{Missing,Float64}[],rmse=Union{Missing,Float64}[],seconds=Float64[])
    for seed in SEEDS
        dates, series = make_series(seed,air)
        for (name,truth,unit) in series, (mask,idx) in masks(length(truth),seed+500)
            x = Union{Missing,Float64}[truth...]
            x[idx] .= missing
            df = DataFrame(time=dates,x=x)
            observed = setdiff(eachindex(truth),idx)
            for method in METHODS
                elapsed = @elapsed begin
                    filled = if method == "past_mean"
                        past_mean_fill(x)
                    elseif method == "ffill"
                        impute_simple(df,method).x
                    else
                        first(impute_advanced(df,method;threshold=0.0,epochs=5,
                                              rng=MersenneTwister(seed+800))).x
                    end
                end
                @assert all(i -> isequal(filled[i],truth[i]),observed) "Observed values changed"
                good = [i for i in idx if !ismissing(filled[i])]
                errors = Float64[filled[i]-truth[i] for i in good]
                @assert all(isfinite,errors)
                mae = isempty(errors) ? missing : mean(abs.(errors))
                rmse = isempty(errors) ? missing : sqrt(mean(abs2,errors))
                push!(results,(seed,name,unit,mask,method,length(idx),length(good),
                               length(good)/length(idx),mae,rmse,elapsed))
            end
        end
    end
    return results
end

function stratified_holdout(y,rng)
    train,test = Int[],Int[]
    for label in sort(unique(y))
        idx = shuffle(rng,findall(==(label),y))
        cutoff = round(Int,0.8*length(idx))
        append!(train,idx[1:cutoff])
        append!(test,idx[cutoff+1:end])
    end
    return shuffle(rng,train),shuffle(rng,test)
end

function missing_features(df,rate,rng)
    out = DataFrame([name => Union{Missing,Float64}[Float64(v) for v in df[!,name]]
                    for name in names(df)])
    n,p = size(out)
    count_mask = round(Int,rate*n*p)
    for j in shuffle(rng,collect(1:n*p))[1:count_mask]
        row,col = mod1(j,n),div(j-1,n)+1
        out[row,col] = missing
    end
    return out
end

function scores(pred,truth,classes)
    acc = mean(pred .== truth)
    recalls = Float64[]
    f1 = Float64[]
    for c in classes
        tp = sum((pred .== c) .& (truth .== c))
        fp = sum((pred .== c) .& (truth .!= c))
        fn = sum((pred .!= c) .& (truth .== c))
        push!(recalls,tp/(tp+fn)) # stratified holdout guarantees support
        push!(f1,2*tp/(2*tp+fp+fn))
    end
    return acc,mean(recalls),mean(f1)
end

function classification_runs(iris)
    @assert nrow(iris) == 150
    y = String.(iris.Species)
    classes = sort(unique(y))
    @assert length(classes) == 3 && all(c -> count(==(c),y)==50,classes)
    X = select(iris,Not([:rownames,:Species])) # never use row ordering as a feature
    results = DataFrame(seed=Int[],mask_rate=Float64[],method=String[],n_test=Int[],
                        accuracy=Float64[],balanced_accuracy=Float64[],macro_f1=Float64[],seconds=Float64[])
    for seed in SEEDS
        train,test = stratified_holdout(y,MersenneTwister(seed))
        for rate in (0.0,0.1,0.3)
            Xtr = missing_features(X[train,:],rate,MersenneTwister(seed+300))
            Xte = missing_features(X[test,:],rate,MersenneTwister(seed+400))
            ytr,yte = y[train],y[test]
            dominant = classes[argmax([count(==(c),ytr) for c in classes])]
            pred = fill(dominant,length(test))
            metrics = scores(pred,yte,classes)
            push!(results,(seed,rate,"majority",length(test),metrics...,0.0))
            specs = AutoML.default_model_specs()
            for (method,spec) in (("GaussianNB",specs[1]),("KNN3",specs[2]))
                elapsed = @elapsed begin
                    model = blend_top_models([spec],Xtr,ytr)
                    pred = predict_ensemble(model,Xte)
                end
                metrics = scores(pred,yte,classes)
                push!(results,(seed,rate,method,length(test),metrics...,elapsed))
            end
            train_df = copy(Xtr); train_df.target = ytr
            elapsed = @elapsed begin
                selected,_ = run_automl(train_df,:target;rng=MersenneTwister(seed+600))
                model = blend_top_models(selected,Xtr,ytr)
                pred = predict_ensemble(model,Xte)
            end
            metrics = scores(pred,yte,classes)
            push!(results,(seed,rate,"AutoML",length(test),metrics...,elapsed))
        end
    end
    return results
end

length(ARGS)==3 || error("Usage: julia --project=. benchmarks/extended.jl IRIS.csv AIRQUALITY.csv OUTPUT")
iris,air = CSV.read(ARGS[1],DataFrame),CSV.read(ARGS[2],DataFrame)
out = ARGS[3]; mkpath(out)
CSV.write(joinpath(out,"imputation_extended.csv"),imputation_runs(air))
CSV.write(joinpath(out,"classification_extended.csv"),classification_runs(iris))
open(joinpath(out,"environment.txt"),"w") do io
    println(io,"Julia: ",VERSION,"; OS: ",Sys.KERNEL,"; seeds: ",SEEDS)
end
