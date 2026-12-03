# Generative surrogates through Python

`sequenceai.generative_surrogate` uses the external `generative_model_protocols`
Python API. Model construction, training, sampling, and persistence use that API;
you do not write Julia training scripts. Julia 1.13 remains the execution backend.
The existing PyTorch training modules remain available independently.

## Setup

From the repository root, after installing Julia 1.13 with Juliaup:

```bash
python -m pip install --upgrade -e .
python -m sequenceai.setup_backend install
```

The Python bridge and Julia GitHub sources follow their latest default branches.
The workflow selects the repository's `julia/Project.toml` environment before
loading the bridge. You can select another environment with `--julia-project`
(before the subcommand), or set `PYTHON_JULIACALL_PROJECT` and
`PYTHON_JULIACALL_EXE` before starting Python. If you installed multiple Julia
versions, set Juliaup's default to 1.13 or set `PYTHON_JULIACALL_EXE` to your
Julia 1.13 executable. Setup includes PythonCall, which juliacall needs to connect
the running Python interpreter to Julia.

## Train

Train a separate model per simulation condition, as in the original experiments.
Choose `vae`, `diffusion`, `gan`, `gmm`, or `flow`:

```bash
python -m sequenceai.generative_surrogate train \
  --input qsavory_data/reference_data/F_0.75 \
  --simulator qsavory --model flow --epochs 3500 \
  --device cpu --output models/qsavory_F_0.75_flow.h5

python -m sequenceai.generative_surrogate train \
  --input julia/sequence_data/reference_data/linear_17_swap_prob=0.8.h5 \
  --simulator sequence --model vae --epochs 2500 \
  --latent-layers 2 --output models/sequence_swap_0.8_vae.h5
```

The installed command `sequenceai-generative` is equivalent to
`python -m sequenceai.generative_surrogate`.

For QuantumSavory logs, the loader differences absolute times **within each file**
and pairs each interval with the following sample's ZZ observable. Time remains
in simulation seconds. For SeQUeNCe logs, the loader retains paired time-to-serve
(in milliseconds) and fidelity values. No implicit unit conversion occurs.
Directories are searched recursively for `.h5` files; keep reference files separate
from saved model files and do not mix conditions unless deliberately fitting a
pooled distribution. These generative models are not conditioned on network inputs.

Use `--device reactant_cpu`, `reactant_gpu`, or `reactant_tpu` if supported on your
machine. CPU is the portable default. The bridge performs Julia training in its
own worker process.

## Sample and evaluate

```bash
python -m sequenceai.generative_surrogate predict \
  --model models/qsavory_F_0.75_flow.h5 --sample-count 5000 \
  --output results/samples.npy

python -m sequenceai.generative_surrogate evaluate \
  --model models/qsavory_F_0.75_flow.h5 \
  --input data/held_out/F_0.75 --simulator qsavory \
  --sample-count 5000 --output results/metrics.json
```

Prediction writes a NumPy array with shape `(samples, 2)`: time and observable.
Evaluation reports the KS statistic and Wasserstein distance for each marginal.
Use independent held-out reference runs. These marginal metrics do not establish
that the joint distribution or rare events are reproduced. Samples are not clipped
or filtered to conceal physically invalid predictions.

All copied Julia source files have been removed. Backend setup and checks are
Python commands. QuantumSavory data generation is available through
`python -m sequenceai.setup_backend simulate`, which executes the external
SurrogateModels simulation script. The simulation engine itself remains Julia.

## Backend CI

GitHub Actions installs Julia and its environment, installs the Python package and
bridge, then uses Python to train a small GMM for one epoch, save it, reload it,
and check sampled outputs. Enable the same integration check locally with:

```bash
SEQUENCEAI_TEST_JULIA=1 python -m pytest tests/integration/test_generative_backend.py -q
```
