# Load every declared dependency without launching research simulations or training.
using TOML
using UUIDs

project = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))
for (name, uuid) in sort!(collect(project["deps"]); by=first)
    Base.require(Base.PkgId(UUID(uuid), name))
    println("Loaded ", name)
end
println("Julia dependency import checks passed on Julia ", VERSION)
