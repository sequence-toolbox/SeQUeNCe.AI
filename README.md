# sequenceai

AI surrogate models for quantum network simulation. Generate reference data with
SeQUeNCe or QuantumSavory, train generative models, and sample simulation outputs
at lower computational cost. Accuracy and speedup must be evaluated on held-out
network configurations; a surrogate approximates selected output distributions.

The project, GitHub repository, and Python distribution are named `sequenceai`.
After installation, use `import sequenceai` and import training modules with
`from sequenceai import train_surrogate_chain`.

This repository is independent of the SeQUeNCe simulator. PyTorch and Julia
training dependencies belong here and do not become SeQUeNCe dependencies.

## Workflows

| Workflow | Simulation | Training | Location |
| --- | --- | --- | --- |
| Python | SeQUeNCe | PyTorch link MDN and chain Transformer MDN | `sequenceai/` |
| Python API with Julia backend | QuantumSavory or exported SeQUeNCe data | GenerativeModelProtocols.py | `sequenceai/generative_surrogate.py` |

## Python quick start

Use Python 3.14. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
sequenceai-chain --help
sequenceai-link --help
pytest -q
```

For Conda users, create and activate a Python 3.14 environment instead:

```bash
conda create -n sequenceai python=3.14 pip
conda activate sequenceai
python -m pip install -e .
sequenceai-chain --help
sequenceai-link --help
pytest -q
```

The standard installation includes simulation, training, notebook, testing, and
build dependencies. Generate reference data by running these commands from the root:

```bash
python -m sequenceai.main_chain --help
python -m sequenceai.main_link --help
python -m sequenceai.main_chain -lds 5000 5000 -st 12 -d chain/example
python -m sequenceai.train_surrogate_chain train --input chain/training/h5 --output models/chain_transformer_mdn.pt
python -m sequenceai.train_surrogate_link train --input link/training/h5 --output models/link_mdn.pt
```

The example simulation produces one condition. Training needs multiple conditions
for the training/validation split; use `sequenceai/runner.py` to configure parameter sweeps.
Inspect its configuration before running: the research defaults launch substantial
simulation batches. `tune_surrogate_chain.py` runs training sweeps, and
`chain_metrics.py` provides marginal and joint distribution comparisons.

A roughly 2 MB research checkpoint and its training metadata are included in
`models/`; `sequenceai/repeater_chain_surrogate.py` uses it by default. Newly trained chain
models require selecting their path through `RepeaterChainASurrogate.model_path`.
The wheel provides all Python modules and the training command-line entry points.
Configurations,
notebooks, and the checkpoint remain in the source checkout; run the simulation
commands above from the repository root so their data paths resolve correctly.

See [recorded benchmarks](docs/benchmarks.md), [data conventions](docs/data.md),
and [migration notes](docs/migration.md). Benchmark figures record the original
experiments and are not performance guarantees on other hardware.

## Generative models through the Python API

The Python-to-Julia bridge, GenerativeModelProtocols.py, is installed automatically
from GitHub as a Python dependency. Julia runtime and package setup remain separate. Run `python -m sequenceai.setup_backend install` to install the Julia packages
and fetch the external SurrogateModels scripts. See [Julia setup](julia/README.md).
The QuantumSavory and GenerativeModelProtocols packages remain external dependencies,
updated from their latest GitHub default branches during Julia setup.

Train, sample, and evaluate using Python:

```bash
python -m sequenceai.generative_surrogate --help
```

See [Python generative workflows](docs/generative-surrogates.md) for examples.
The copied Julia training/evaluation scripts have been replaced by this Python
workflow; Julia remains the backend and supports QuantumSavory data generation.


## CI and releases

GitHub Actions runs Python checks on 3.14: CPU model tests,
checkpoint inference, package builds, and command-line smoke checks. A separate
Julia job installs Julia 1.13, resolves and precompiles its dependencies, checks that every declared dependency can be imported. It also
trains, saves, reloads, and samples a small model through the Python bridge. Full
research simulations and long training runs are not part of CI.

Pushing a version tag such as `v0.1.0` requires the Julia checks to pass, runs the Python checks, and builds a wheel and
source archive, then attaches them to a GitHub release. The tag must match the
version in `pyproject.toml`. No PyPI credentials are needed; this workflow does not
publish to PyPI or deploy a hosted service.

To upload this local repository, create an empty GitHub repository, then:

```bash
git init -b main
git add .
git commit -m "Initialize sequenceai surrogate workflows"
git remote add origin git@github.com:OWNER/sequenceai.git
git push -u origin main
```

For a release after the first push:

```bash
git tag v0.1.0
git push origin v0.1.0
```

To refresh the Python bridge to the latest GitHub code in an existing environment:

```bash
python -m pip install --upgrade --upgrade-strategy only-if-needed -e .
```

Rerun Julia setup to refresh its GitHub dependencies and SurrogateModels checkout.
