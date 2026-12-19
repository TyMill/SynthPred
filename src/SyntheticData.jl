module SyntheticData

using DataFrames, Dates, Random

export generate_synthetic_data, generate_synthetic_series

"""
    generate_synthetic_data(n=150; label_noise=0.0, rng=MersenneTwister(42))

Return a complete binary classification DataFrame with independent standard
normal features `x` and `z`. The target is "A" when
`x + z + label_noise * ε > 0` and "B" otherwise, with independent standard
normal noise ε (omitted when label_noise is zero). The result is a synthetic
ground-truth table, not a train/test split. Both classes are not guaranteed
in small samples. The input RNG is advanced; the default is a fresh local RNG.
"""
function generate_synthetic_data(n::Int=150; label_noise::Real=0.0,
                                 rng::AbstractRNG=MersenneTwister(42))
    n > 0 || throw(ArgumentError("n must be positive"))
    σ = Float64(label_noise)
    isfinite(σ) && σ >= 0 || throw(ArgumentError("label_noise must be finite and nonnegative"))
    x, z = randn(rng, n), randn(rng, n)
    latent = x .+ z
    if σ > 0
        latent .+= σ .* randn(rng, n)
    end
    all(isfinite, latent) || throw(ArgumentError("non-finite synthetic latent value"))
    return DataFrame(x=x, z=z, target=ifelse.(latent .> 0, "A", "B"))
end

"""
    generate_synthetic_series(n=153; process=:ar1, start=Date(2000,1,1),
                              phi=0.8, period=12, amplitude=2.0, trend=0.02,
                              noise_sd=1.0, rng=MersenneTwister(42))

Return a complete, daily sampled DataFrame with columns `time` and `x`.
For `:ar1`, x[1] = 0 and x[t] = phi*x[t-1] + noise_sd*ε[t], with
abs(phi) < 1 (no burn-in or stationary initialization).
For `:seasonal_trend`, x[t] = amplitude*sin(2π*t/period) + trend*t +
noise_sd*ε[t], indexing from t = 1. Innovations are independent standard
normal draws; set noise_sd=0 for a deterministic series. Only the parameters
specific to the selected process affect its values. No missingness is imposed.
The caller's RNG is advanced, and the default is a fresh local RNG.
"""
function generate_synthetic_series(n::Int=153; process::Symbol=:ar1,
                                   start::Date=Date(2000,1,1), phi::Real=0.8,
                                   period::Int=12, amplitude::Real=2.0,
                                   trend::Real=0.02, noise_sd::Real=1.0,
                                   rng::AbstractRNG=MersenneTwister(42))
    n > 0 || throw(ArgumentError("n must be positive"))
    process in (:ar1, :seasonal_trend) || throw(ArgumentError("unknown process: $process"))
    σ = Float64(noise_sd)
    isfinite(σ) && σ >= 0 || throw(ArgumentError("noise_sd must be finite and nonnegative"))
    x = zeros(Float64, n)
    if process === :ar1
        ϕ = Float64(phi)
        isfinite(ϕ) && abs(ϕ) < 1 || throw(ArgumentError("abs(phi) must be less than 1"))
        for t in 2:n
            x[t] = ϕ*x[t-1] + (σ == 0 ? 0.0 : σ*randn(rng))
        end
    else
        period >= 2 || throw(ArgumentError("period must be at least 2"))
        a, b = Float64(amplitude), Float64(trend)
        isfinite(a) && isfinite(b) || throw(ArgumentError("amplitude and trend must be finite"))
        for t in 1:n
            x[t] = a*sin(2π*t/period) + b*t + (σ == 0 ? 0.0 : σ*randn(rng))
        end
    end
    all(isfinite, x) || throw(ArgumentError("non-finite synthetic series value"))
    return DataFrame(time=collect(start:Day(1):(start+Day(n-1))), x=x)
end

end # module
