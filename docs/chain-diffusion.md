# Fixed-configuration chain diffusion

Learn the joint distribution of time-to-serve (milliseconds) and fidelity for one
five-node repeater chain. Configuration values remain metadata; neither model
receives them as inputs. The Julia/Lux backend is driven through the existing
GenerativeModelProtocols Python bridge. PyTorch runs independently of Julia.

## Generate the dataset

Activate your Python 3.14 environment and install this project (`pip install -e .`).
From the repository root, run:

```bash
python -m sequenceai.main_chain \
  --link_distances 2000 3000 4000 5000 \
  --dir chain/fixed_2000_3000_4000_5000

DATASET=$(find chain/fixed_2000_3000_4000_5000/h5 -name '*.h5' -print -quit)
```

The four consecutive link distances are in meters. All other simulation settings,
including the 2002-second stop time, retain their defaults. This default run
produces 200 paired samples; the commands below use 160 for training and 40 for
held-out diagnostics. This is a small local execution check, not a dataset size
recommendation for fitting an accurate surrogate.

## Train locally

Install the Julia environment first if needed:

```bash
python -m sequenceai.setup_backend install
```

Train both versions with three epochs on CPU:

```bash
python -m sequenceai.diffusion_surrogate train \
  --input "$DATASET" --backend julia --epochs 3 \
  --output results/chain_diffusion/julia.h5

python -m sequenceai.diffusion_surrogate train \
  --input "$DATASET" --backend torch --epochs 3 \
  --output results/chain_diffusion/torch.pt
```

Both follow `surrogate2/GenerativeModelProtocols.py/examples/intro_example/dm_example`:
250 diffusion steps, a linear beta schedule from 0.0001 to 0.02, sinusoidal time
embedding, five hidden layers of width 32, three residual blocks, SiLU/Swish
activations, noise-prediction MSE, and Adam (learning rate 0.001, betas 0.95/0.999).
The PyTorch reverse process uses the same DDPM posterior variance as Julia.
Framework initialization and random-number streams differ; weights and training
losses are not expected to match exactly.

Both use the same deterministic 80/20 split (`--seed 42`) and standardize each
output using training-only mean and sample standard deviation. No logarithm,
clipping, or filtering is applied. Each model has a companion JSON file containing
normalization, configuration metadata, hyperparameters, timing, and available loss
history. Keep this JSON file with the model when moving it to a server.

After training, the command reloads the model and writes:

- `*.samples.npy`: 1,000 generated pairs, shape `(samples, 2)`, in original units.
- `*.metrics.json`: held-out marginal KS/Wasserstein metrics and invalid-output fractions.
- `*.png`: reference and generated scatter plots and joint histograms.

Three epochs only verify execution and persistence. Negative times or poor
distribution agreement at this stage are reported rather than concealed. The
random split is a local diagnostic; use independent simulation runs for a final
assessment, especially if successive requests are correlated.

## Sample a saved model

```bash
python -m sequenceai.diffusion_surrogate sample \
  --model results/chain_diffusion/torch.pt --sample-count 5000 \
  --output results/chain_diffusion/torch_more.npy
```

Use the Julia `.h5` path in the same command to sample the Julia model. To select
another installed Julia project, put `--julia-project PATH` before `train` or
`sample`. Set `PYTHON_JULIACALL_EXE` to a Julia 1.13 executable if necessary.

## Train on a GPU server

Increase `--epochs` and optionally `--batch-size`. For PyTorch use `--device cuda`
with a CUDA-enabled PyTorch installation. Julia exposes `--device reactant_gpu`,
which requires the backend's Reactant GPU environment. Local checks use CPU and
do not validate either GPU setup. The Mac PyTorch implementation also accepts
`--device mps` where supported.
