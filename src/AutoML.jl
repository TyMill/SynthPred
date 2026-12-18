module AutoML

using DataFrames
using Dates
using Random
using Statistics
using StatsBase
using Base.MathConstants: π

export run_automl, blend_top_models, predict_ensemble, EnsembleModel

"""A lightweight description of how to fit and predict with a model."""
struct ModelSpec{F,G}
    name::String
    fit::F
    predict::G
end

"""A fitted model paired with the specification that created it."""
struct FittedModel{S,M}
    spec::S
    model::M
end

const AnyModelSpec = ModelSpec{F,G} where {F,G}
const AnyFittedModel = FittedModel{S,M} where {S,M}

"""Training-only feature transformation; unknown categories have a reserved bucket."""
struct FeatureSpec
    name::String
    kind::Symbol
    mean::Float64
    scale::Float64
    levels::Vector{String}
end

struct Preprocessor
    specs::Vector{FeatureSpec}
end

struct EnsembleModel
    models::Vector{AnyFittedModel}
    labels::Vector{Any}
    preprocessor::Preprocessor
end

function numeric_value(v, kind)
    ismissing(v) && return missing
    x = kind == :time ? Float64(Dates.value(v)) : Float64(v)
    isfinite(x) || throw(ArgumentError("non-finite numeric feature"))
    return x
end

"""Fit numeric statistics and categorical vocabularies exclusively on training rows."""
function fit_preprocessor(df::DataFrame)
    nrow(df) > 0 && ncol(df) > 0 || throw(ArgumentError("nonempty feature table required"))
    specs = FeatureSpec[]
    for name in names(df)
        c = df[!, name]
        T = Base.nonmissingtype(eltype(c))
        kind = T === Union{} ? :categorical : T <: Dates.TimeType ? :time : T <: Real ? :numeric : :categorical
        if kind == :categorical
            levels = sort!(unique(String[string(v) for v in skipmissing(c)]))
            push!(specs, FeatureSpec(name, kind, 0.0, 1.0, levels))
        else
            vals = Float64[numeric_value(v, kind) for v in skipmissing(c)]
            mu = isempty(vals) ? 0.0 : mean(vals)
            sigma = length(vals) < 2 ? 1.0 : std(vals; corrected=false)
            (!isfinite(sigma) || sigma <= eps(Float64)) && (sigma = 1.0)
            push!(specs, FeatureSpec(name, kind, mu, sigma, String[]))
        end
    end
    return Preprocessor(specs)
end

"""Apply a fitted transformation, with columns aligned by name."""
function transform_features(pre::Preprocessor, df::DataFrame)
    Set(names(df)) == Set(s.name for s in pre.specs) ||
        throw(ArgumentError("feature schema differs from training data"))
    width = sum(s.kind == :categorical ? length(s.levels) + 2 : 1 for s in pre.specs)
    X = zeros(Float64, nrow(df), width)
    offset = 0
    for s in pre.specs
        c = df[!, s.name]
        if s.kind == :categorical
            mapping = Dict(v => i for (i,v) in enumerate(s.levels))
            for (i,v) in enumerate(c)
                pos = ismissing(v) ? length(s.levels)+1 : get(mapping,string(v),length(s.levels)+2)
                X[i,offset+pos] = 1.0
            end
            offset += length(s.levels)+2
        else
            for (i,v) in enumerate(c)
                X[i,offset+1] = (coalesce(numeric_value(v,s.kind),s.mean)-s.mean)/s.scale
            end
            offset += 1
        end
    end
    return X
end

"""Encode the target vector into integer labels."""
function encode_target(y::AbstractVector)
    if any(ismissing, y)
        throw(ArgumentError("Target column contains missing values."))
    end

    values = collect(y)
    uniques = unique(values)
    mapping = Dict{Any, Int}()
    for (i, val) in enumerate(uniques)
        mapping[val] = i
    end

    encoded = [mapping[val] for val in values]
    return encoded, Vector{Any}(uniques)
end

"""Simple k-nearest neighbours classifier."""
struct KNNModel
    k::Int
    features::Matrix{Float64}
    labels::Vector{Int}
end

function fit_knn(X::Matrix{Float64}, y::Vector{Int}; k::Int=3)
    return KNNModel(k, X, y)
end

function predict_knn(model::KNNModel, Xnew::Matrix{Float64})
    n_samples = size(Xnew, 1)
    preds = Vector{Int}(undef, n_samples)

    for i in 1:n_samples
        distances = [sum((model.features[j, :] .- Xnew[i, :]).^2) for j in 1:size(model.features, 1)]
        k = min(model.k, length(distances))
        idx = partialsortperm(distances, 1:k)
        neighbor_labels = model.labels[idx]
        preds[i] = majority_vote(neighbor_labels)
    end

    return preds
end

"""Gaussian Naive Bayes classifier."""
struct GaussianNBModel
    classes::Vector{Int}
    priors::Vector{Float64}
    means::Vector{Vector{Float64}}
    vars::Vector{Vector{Float64}}
end

function fit_gaussian_nb(X::Matrix{Float64}, y::Vector{Int})
    classes = sort(collect(unique(y)))
    priors = Vector{Float64}(undef, length(classes))
    means = Vector{Vector{Float64}}(undef, length(classes))
    vars = Vector{Vector{Float64}}(undef, length(classes))

    for (idx, c) in enumerate(classes)
        mask = findall(==(c), y)
        subset = X[mask, :]
        priors[idx] = length(mask) / length(y)
        class_means = vec(mean(subset; dims=1))
        class_vars = vec(var(subset; dims=1, corrected=false))
        class_vars .= max.(class_vars, 1e-6)
        means[idx] = class_means
        vars[idx] = class_vars
    end

    return GaussianNBModel(classes, priors, means, vars)
end

function predict_gaussian_nb(model::GaussianNBModel, Xnew::Matrix{Float64})
    n_samples = size(Xnew, 1)
    preds = Vector{Int}(undef, n_samples)

    for i in 1:n_samples
        best_class = model.classes[1]
        best_logprob = -Inf

        for (idx, c) in enumerate(model.classes)
            logprob = log(model.priors[idx])
            for j in 1:length(model.means[idx])
                μ = model.means[idx][j]
                σ2 = model.vars[idx][j]
                x = Xnew[i, j]
                logprob += -0.5 * (log(2π * σ2) + (x - μ)^2 / σ2)
            end

            if logprob > best_logprob
                best_logprob = logprob
                best_class = c
            end
        end

        preds[i] = best_class
    end

    return preds
end

function majority_vote(labels::AbstractVector{Int})
    counts = countmap(labels)
    best_label = first(keys(counts))
    best_count = counts[best_label]

    for (label, count) in counts
        if count > best_count || (count == best_count && label < best_label)
            best_label = label
            best_count = count
        end
    end

    return best_label
end

function accuracy_score(pred::AbstractVector{Int}, truth::AbstractVector{Int})
    return isempty(truth) ? 0.0 : sum(pred .== truth) / length(truth)
end

"""Stratified fold indices with a shared explicit RNG."""
function kfold_indices(y::Vector{Int}, k::Int, rng::AbstractRNG)
    folds = [Int[] for _ in 1:k]
    offset = 0
    for label in sort(unique(y))
        idx = shuffle(rng, findall(==(label), y))
        for (i,j) in enumerate(idx)
            push!(folds[mod(offset+i-1,k)+1],j)
        end
        offset += length(idx)
    end
    return folds
end

function default_model_specs()
    AnyModelSpec[
        ModelSpec("Gaussian Naive Bayes", fit_gaussian_nb, predict_gaussian_nb),
        ModelSpec("K-Nearest Neighbors (k=3)", (X,y) -> fit_knn(X,y;k=3), predict_knn),
        ModelSpec("K-Nearest Neighbors (k=1)", (X,y) -> fit_knn(X,y;k=1), predict_knn),
        ModelSpec("K-Nearest Neighbors (k=5)", (X,y) -> fit_knn(X,y;k=5), predict_knn),
        ModelSpec("K-Nearest Neighbors (k=7)", (X,y) -> fit_knn(X,y;k=7), predict_knn)
    ]
end

"""
    run_automl(df, target_col; max_models=5, nfolds=5, top_k=2, rng=MersenneTwister(42))

Compare candidate classifiers on identical stratified folds. Fit preprocessing
inside each training fold. Scores are selection estimates, not independent
generalization estimates; use a held-out test set or nested CV for reporting.
"""
function run_automl(df::DataFrame, target_col::Symbol; max_models::Int=5,
                    nfolds::Int=5, top_k::Int=2, rng::AbstractRNG=MersenneTwister(42))
    n = nrow(df)
    n >= 2 || throw(ArgumentError("at least two rows are required"))
    nfolds >= 2 || throw(ArgumentError("nfolds must be at least 2"))
    max_models >= 1 && top_k >= 1 || throw(ArgumentError("model counts must be positive"))
    y, _ = encode_target(df[!,target_col])
    length(unique(y)) >= 2 || throw(ArgumentError("at least two target classes are required"))
    features = select(df, Not(target_col))
    folds = kfold_indices(y, min(nfolds,n), rng)
    prepared = map(eachindex(folds)) do i
        test = folds[i]
        train = reduce(vcat, (folds[j] for j in eachindex(folds) if j != i))
        prep = fit_preprocessor(features[train,:])
        (transform_features(prep,features[train,:]), y[train],
         transform_features(prep,features[test,:]), y[test])
    end
    specs = default_model_specs()
    specs = specs[1:min(max_models,length(specs))]
    scores = map(specs) do spec
        correct = 0
        for (Xtr,ytr,Xte,yte) in prepared
            correct += sum(spec.predict(spec.fit(Xtr,ytr),Xte) .== yte)
        end
        correct/n
    end
    order = sortperm(scores; rev=true, alg=Base.Sort.MergeSort)
    selected = order[1:min(top_k,length(order))]
    return specs[selected], scores[selected]
end

"""
    blend_top_models(models, X, y)

Fit selected classifiers and a shared preprocessor on the supplied training set.
The returned ensemble retains the fitted feature schema.
"""
function blend_top_models(models::AbstractVector{<:AnyModelSpec}, X::DataFrame, y)
    isempty(models) && throw(ArgumentError("at least one model required"))
    length(y) == nrow(X) || throw(ArgumentError("feature/target length mismatch"))
    pre = fit_preprocessor(X)
    encoded_X = transform_features(pre,X)
    encoded_y, labels = encode_target(y)
    fitted = AnyFittedModel[FittedModel(spec,spec.fit(encoded_X,encoded_y)) for spec in models]
    return EnsembleModel(fitted,labels,pre)
end

"""
    predict_ensemble(ensemble, Xnew)

Predict using training-time preprocessing. Vote ties go to the
highest-ranked participating model (input model order).
"""
function predict_ensemble(mach::EnsembleModel, Xnew::DataFrame)
    X = transform_features(mach.preprocessor,Xnew)
    votes = [m.spec.predict(m.model,X) for m in mach.models]
    return [begin
        row = [v[i] for v in votes]
        counts = countmap(row)
        top = maximum(values(counts))
        label = first(v for v in row if counts[v] == top)
        mach.labels[label]
    end for i in 1:size(X,1)]
end

end # module
