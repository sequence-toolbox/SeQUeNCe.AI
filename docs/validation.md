# Local migration validation

Validated on 2026-12-03 using the existing `surrogate` conda environment:

- Four CPU tests passed: link training gradients, variable-length chain training
  gradients, HDF5 round-trip/invalid-data rejection, and shipped checkpoint inference.
- Both SeQUeNCe simulation scripts passed their `--help` checks.
- Three-second chain and link smoke simulations completed; the corresponding
  training loaders read both generated HDF5 files successfully.
- Python wheel and source archive built using the installed setuptools backend.
- All seven Julia files passed parsing using Julia 1.13.4.
- Python syntax, JSON configurations, TOML metadata, workflow YAML parsing, and
  cleared notebook outputs were checked.

Limitations: fresh dependency installation could not run because network access
was unavailable. Full Julia dependency resolution,
training, and numerical evaluation were not run. GitHub Actions will first run
after upload. The environment blocked creation of `.git`, so Git initialization,
commit creation, and remote configuration must be completed outside this session.

## Python generative workflow

The copied Julia training/evaluation scripts have been replaced by
`sequenceai.generative_surrogate`, using GenerativeModelProtocols.py.

- Eight local tests pass; the Julia integration check is skipped in ordinary runs.
- The enabled integration check also passed separately on Julia 1.13.4/Python
  3.14.6 using the existing installed backend environment: HDF5 input, GMM training
  for one epoch, save/load through the bridge, and finite sampled outputs.
- Inference explicitly passes `training_data=None` to retain the saved normalization
  statistics when loading through the bridge API.
- CLI help, Python syntax, workflow YAML, Julia script syntax, and package build
  were checked. CI now runs the bridge integration check on Ubuntu/Python 3.12.

The local integration check used existing dependencies. A fresh installation from
all latest GitHub branches, GPU training, and the other four model families were
not exercised locally by this check.

CI and release jobs now all select Python 3.14. Local Julia source checks were
removed along with the copied `.jl` files; backend installation and import checks
are invoked through `sequenceai.setup_backend`.
