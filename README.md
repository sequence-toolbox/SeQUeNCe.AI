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
| Julia | QuantumSavory or exported SeQUeNCe data | GenerativeModelProtocols.jl | `julia/` |

## Python quick start

Use Python 3.12 or 3.13. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
sequenceai-chain --help
sequenceai-link --help
pytest -q
```

Training and inference do not require the simulator. To generate new reference
data, install the simulation dependencies and run the scripts from the root:

```bash
python -m pip install -e '.[simulation]'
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
Install the `simulation` extra to use the simulator integration. Configurations,
notebooks, and the checkpoint remain in the source checkout; run the simulation
commands above from the repository root so their data paths resolve correctly.

See [recorded benchmarks](docs/benchmarks.md), [data conventions](docs/data.md),
and [migration notes](docs/migration.md). Benchmark figures record the original
experiments and are not performance guarantees on other hardware.

## Julia workflow

Julia dependencies are separate from Python. See [Julia setup](julia/README.md).
The QuantumSavory and GenerativeModelProtocols packages remain external dependencies,
pinned to the revisions used by the original research checkout.

## CI and releases

GitHub Actions runs Python checks on 3.12 and 3.13: lint, CPU model tests,
checkpoint inference, package builds, and command-line smoke checks. A separate
Julia job parses the Julia scripts without starting simulations or training.
Julia dependency installation and numerical training are not currently covered by CI.

Pushing a version tag such as `v0.1.0` runs the Python checks and builds a wheel and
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
