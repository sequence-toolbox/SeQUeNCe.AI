# Julia surrogate experiments

These scripts originate from `surrogate2/SurrogateModels`. QuantumSavory generates
reference simulation data; GenerativeModelProtocols.jl trains generative surrogates
using Lux. Python/PyTorch is not required for this workflow.

Use Julia 1.12 or later. From the repository root:

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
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
included. The exporter `hdf5.py` in the repository root produces the legacy log
schema; current Python chain training files use a different metadata layout.
Check schema compatibility before exchanging datasets.

The `test_surrogates.jl` scripts are research evaluation/plotting programs that
require datasets and trained models, rather than automated unit tests.

`Project.toml` pins the original QuantumSavory fork and GenerativeModelProtocols
revision because the scripts rely on their protocol serialization extensions.
The upstream packages, their source histories, and their licenses remain in their
own repositories. Generated datasets, models, plots, and local manifests should
not be committed by default.

To check Julia syntax without installing the dependency stack:

```bash
julia --startup-file=no julia/check_syntax.jl
```
