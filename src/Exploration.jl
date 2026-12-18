module Exploration

using DataFrames, Dates, Statistics, HypothesisTests

export describe_data, infer_column_types, missing_report, run_basic_tests

"""Infer column roles; entirely missing or empty columns are MissingOnly."""
function infer_column_types(df::DataFrame)::Dict{Symbol,String}
    types = Dict{Symbol,String}()
    for name in names(df)
        c = df[!,name]
        T = Base.nonmissingtype(eltype(c))
        types[Symbol(name)] = all(ismissing,c) ? "MissingOnly" :
            T <: Dates.TimeType ? "Datetime" :
            T <: AbstractString || T <: Bool ? "Categorical" :
            T <: Real ? (length(unique(skipmissing(c))) < 10 ? "Categorical" : "Continuous") : "Unknown"
    end
    return types
end

"""Return counts and percentages; empty tables report 0%."""
function missing_report(df::DataFrame)::DataFrame
    counts = [count(ismissing,df[!,c]) for c in names(df)]
    pct = nrow(df) == 0 ? zeros(length(counts)) : round.(100 .* counts ./ nrow(df); digits=2)
    return DataFrame(Column=names(df), MissingCount=counts, MissingPercent=pct)
end

"""Print descriptive statistics and missingness without changing the table."""
function describe_data(df::DataFrame)
    println("Descriptive statistics:")
    show(stdout, MIME"text/plain"(), describe(df))
    println("\nMissing values:")
    show(stdout, MIME"text/plain"(), missing_report(df))
    println()
    return nothing
end

"""Report Shapiro–Wilk results on finite, nonconstant numeric samples of size 3–5000."""
function run_basic_tests(df::DataFrame)
    results = DataFrame(Column=String[], N=Int[], PValue=Union{Missing,Float64}[])
    for name in names(df)
        c = df[!,name]
        Base.nonmissingtype(eltype(c)) !== Union{} && Base.nonmissingtype(eltype(c)) <: Real || continue
        vals = Float64[v for v in skipmissing(c) if isfinite(v)]
        p = if 3 <= length(vals) <= 5000 && length(unique(vals)) > 1
            HypothesisTests.pvalue(HypothesisTests.ShapiroWilkTest(vals))
        else
            missing
        end
        push!(results,(name,length(vals),p))
    end
    return results
end
end
