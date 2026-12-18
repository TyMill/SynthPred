using Documenter, SynthPred
makedocs(
    sitename="SynthPred.jl",
    modules=[SynthPred.Exploration, SynthPred.Imputer, SynthPred.AutoML],
    pages=["Home"=>"index.md","Exploration"=>"exploration.md","Imputer"=>"imputer.md",
           "AutoML"=>"automl.md","API Reference"=>"api.md"],
    checkdocs=:none,
    remotes=nothing
)
# Pages publication is a separate release task; CI builds documentation.
