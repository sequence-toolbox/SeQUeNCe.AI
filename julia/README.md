# Julia backend environment

Users train and evaluate models through the Python API. See
[Python generative workflows](../docs/generative-surrogates.md).

Install Julia 1.13, then run setup from the repository root:

```bash
python -m sequenceai.setup_backend install
```

Setup installs the Julia package environment, including PythonCall for juliacall,
and fetches the latest SurrogateModels reference scripts into
`julia/external/SurrogateModels`. Git is required. The GitHub packages follow their
latest default branches; existing source checkouts with local changes are preserved
and cause setup to stop. Julia package versions are resolved into a local manifest.

The copied Julia training and evaluation scripts were replaced by
`sequenceai/generative_surrogate.py`, which calls GenerativeModelProtocols.py.

QuantumSavory also imports the Python package `genqo`. It is a mandatory Python
dependency of sequenceai because the backend uses the same Python interpreter
as the application, selected by `JULIA_PYTHONCALL_EXE`.

## QuantumSavory data generation

The Python command runs the simulation script from the external SurrogateModels
checkout; no local Julia simulation source is maintained here:

```bash
python -m sequenceai.setup_backend simulate --threads 4
```

They write `qsavory_data/reference_data/F_*/sample_*.h5`. Defaults generate
350 runs for each fidelity, each lasting 1,000 simulated seconds. These simulation
scripts are not a Python simulation API; the Python workflow consumes their output.

## GitHub Actions

The shared backend job uses Python 3.14, installs Julia 1.13 and its dependencies,
and checks imports. It then runs a real Python API
integration test: one epoch of GMM training, HDF5 save/load, and sampling. The same
job gates GitHub releases. Full research simulations and long training are excluded.
