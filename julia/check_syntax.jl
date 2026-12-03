# Parse scripts without installing the simulation/training stack or running jobs.
for (root, dirs, files) in walkdir(@__DIR__)
    filter!(name -> name != "external", dirs)
    for file in files
        endswith(file, ".jl") || continue
        path = joinpath(root, file)
        Meta.parseall(read(path, String); filename=path) |> expr -> begin
            function check(node)
                node isa Expr || return
                node.head in (:error, :incomplete) && error("Parse failure in $path: $node")
                foreach(check, node.args)
            end
            check(expr)
        end
        println("Parsed ", relpath(path, @__DIR__))
    end
end
