module SynthPred

include("Exploration.jl")
include("Imputer.jl")
include("AutoML.jl")
include("SyntheticData.jl")

using .Exploration
using .Imputer
using .AutoML
using .SyntheticData

export Exploration, Imputer, AutoML, SyntheticData
export generate_synthetic_data, generate_synthetic_series

end
