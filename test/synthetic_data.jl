using SynthPred: generate_synthetic_data, generate_synthetic_series

@testset "Seeded synthetic classification" begin
    a = generate_synthetic_data(100; rng=MersenneTwister(11))
    b = generate_synthetic_data(100; rng=MersenneTwister(11))
    c = generate_synthetic_data(100; rng=MersenneTwister(12))
    @test isequal(a,b)
    @test !isequal(a,c)
    @test names(a) == ["x","z","target"]
    @test size(a) == (100,3)
    @test all(isfinite,a.x) && all(isfinite,a.z)
    @test a.target == ifelse.(a.x .+ a.z .> 0,"A","B")
    @test isequal(generate_synthetic_data(),generate_synthetic_data())
    @test isequal(generate_synthetic_data(100; label_noise=0.5,rng=MersenneTwister(5)),
                  generate_synthetic_data(100; label_noise=0.5,rng=MersenneTwister(5)))
    @test nrow(generate_synthetic_data(1)) == 1
    @test_throws ArgumentError generate_synthetic_data(0)
    @test_throws ArgumentError generate_synthetic_data(5; label_noise=-1)
    @test_throws ArgumentError generate_synthetic_data(5; label_noise=NaN)
end

@testset "Seeded synthetic time series" begin
    a = generate_synthetic_series(40; rng=MersenneTwister(7))
    b = generate_synthetic_series(40; rng=MersenneTwister(7))
    c = generate_synthetic_series(40; rng=MersenneTwister(8))
    @test isequal(a,b)
    @test !isequal(a,c)
    @test names(a) == ["time","x"]
    @test a.time == collect(Date(2000,1,1):Day(1):Date(2000,2,9))
    @test a.x[1] == 0
    @test all(isfinite,a.x)
    @test generate_synthetic_series(4; noise_sd=0).x == zeros(4)
    @test generate_synthetic_series(1; start=Date(2025,1,1)).time == [Date(2025,1,1)]
    s = generate_synthetic_series(8; process=:seasonal_trend, period=4,
                                  amplitude=2, trend=0.1, noise_sd=0)
    @test s.x ≈ [2*sin(2π*t/4)+0.1*t for t in 1:8]
    @test isequal(generate_synthetic_series(10; process=:seasonal_trend),
                  generate_synthetic_series(10; process=:seasonal_trend))
    @test_throws ArgumentError generate_synthetic_series(-1)
    @test_throws ArgumentError generate_synthetic_series(5; process=:unknown)
    @test_throws ArgumentError generate_synthetic_series(5; phi=1)
    @test_throws ArgumentError generate_synthetic_series(5; noise_sd=Inf)
    @test_throws ArgumentError generate_synthetic_series(5; process=:seasonal_trend, period=1)
    @test_throws ArgumentError generate_synthetic_series(5; process=:seasonal_trend, trend=NaN)
end

@testset "Generator RNG isolation" begin
    # In a separate task, verify that calls with a default or explicit local RNG
    # do not advance the task's default random stream.
    @test fetch(@async begin
        Random.seed!(123)
        expected = rand(5)
        Random.seed!(123)
        generate_synthetic_data(10)
        generate_synthetic_series(10; rng=MersenneTwister(5))
        rand(5) == expected
    end)
    rng = MersenneTwister(88)
    @test !isequal(generate_synthetic_data(10; rng), generate_synthetic_data(10; rng))
end
