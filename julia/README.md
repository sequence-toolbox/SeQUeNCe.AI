# Julia surrogate experiments

These scripts originate from `surrogate2/SurrogateModels`. QuantumSavory generates
reference simulation data; GenerativeModelProtocols.jl trains generative surrogates
using Lux. Python/PyTorch is not required for this workflow.

Use Julia 1.13. From the repository root:

```bash
julia +1.13 --project=julia julia/setup.jl
julia --project=julia --threads=4 julia/run_simulations/RunSimulations.jl
julia --project=julia julia/train_surrogates/qsavory/train_surrogates.jl
julia --project=julia julia/train_surrogates/qsavory/test_surrogates.jl
```

The simulation writes `julia/qsavory_data/reference_data/F_*/sample_*.h5`.
Defaults generate 350 samples for each fidelity, with 1,000 simulated seconds per
sample; inspect the parameters before running. Training can run for thousands of
epochs and currently selects the Reactant device explicitly. Reactant support must
be checked for the target platform. Change the device in the research scripts if
needed.

`train_surrogates/sequence/` trains from exported SeQUeNCe data in
`julia/sequence_data/reference_data/`. It expects
`linear_17_swap_prob=0.8.h5` and `linear_17_swap_prob=0.9.h5`. These files are not
included. The exporter `sequenceai/hdf5.py` produces the legacy log
schema; current Python chain training files use a different metadata layout.
Check schema compatibility before exchanging datasets.

The `test_surrogates.jl` scripts are research evaluation/plotting programs that
require datasets and trained models, rather than automated unit tests.

`Project.toml` uses the QuantumSavory fork and GenerativeModelProtocols GitHub
repositories. Setup updates both to their current default branches.
The upstream packages, their source histories, and their licenses remain in their
own repositories. Generated datasets, models, plots, and local manifests should
not be committed by default.

To check Julia syntax without installing the dependency stack:

```bash
julia --startup-file=no julia/check_syntax.jl
```

## GitHub Actions

CI installs Julia 1.13 on Ubuntu, runs `julia/setup.jl` to fetch the SurrogateModels source dependency and
instantiate and precompile this environment, and imports every declared dependency using
`julia --project=julia julia/check_installation.jl`. Julia packages and artifacts
are cached between runs. The same checks must pass before a tagged GitHub release
is published. Research simulations and long training jobs are not started by CI.

## SurrogateModels source dependency

Setup downloads `https://github.com/JoseRodriguezRomero/SurrogateModels` to
`julia/external/SurrogateModels`, using its latest default-branch commit. Rerunning
setup fetches and updates this checkout; local changes cause setup to stop rather
than overwrite them. Git is required. This repository contains research scripts rather than a Julia package,
so it is fetched as source instead of added to `[deps]`. Setup does not run its
simulations or training programs. The downloaded source is ignored by Git.
