"""Install/update Julia dependencies and fetch the latest external experiments."""
using Pkg

Pkg.activate(@__DIR__)

const SURROGATE_MODELS_URL = "https://github.com/JoseRodriguezRomero/SurrogateModels.git"
const SURROGATE_MODELS_DIR = joinpath(@__DIR__, "external", "SurrogateModels")

# SurrogateModels contains scripts rather than an installable Julia package.
if !ispath(SURROGATE_MODELS_DIR)
    mkpath(dirname(SURROGATE_MODELS_DIR))
    run(`git clone $SURROGATE_MODELS_URL $SURROGATE_MODELS_DIR`)
else
    changes = read(`git -C $SURROGATE_MODELS_DIR status --porcelain`, String)
    isempty(strip(changes)) || error(
        "SurrogateModels has local changes; preserve them before rerunning setup."
    )
    origin = strip(read(`git -C $SURROGATE_MODELS_DIR remote get-url origin`, String))
    origin == SURROGATE_MODELS_URL || error("Unexpected SurrogateModels origin: $origin")
    run(`git -C $SURROGATE_MODELS_DIR fetch origin HEAD`)
    run(`git -C $SURROGATE_MODELS_DIR checkout --detach FETCH_HEAD`)
end

# Resolve each repository's current default branch, including when a Manifest exists.
for url in (
    "https://github.com/JoseRodriguezRomero/QuantumSavory.jl",
    "https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl",
)
    refs = read(`git ls-remote --symref $url HEAD`, String)
    branch = match(r"ref: refs/heads/([^\s]+)\s+HEAD", refs)
    isnothing(branch) && error("Cannot determine default branch for $url")
    Pkg.add(PackageSpec(url=url, rev=branch.captures[1]))
end
Pkg.update(["QuantumSavory", "GenerativeModelProtocols"])
Pkg.instantiate()
Pkg.precompile()
println("Julia dependencies updated; SurrogateModels source: ", SURROGATE_MODELS_DIR)
