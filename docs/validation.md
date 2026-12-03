# Local migration validation

Validated on 2026-12-03 using the existing `surrogate` conda environment:

- Four CPU tests passed: link training gradients, variable-length chain training
  gradients, HDF5 round-trip/invalid-data rejection, and shipped checkpoint inference.
- Both SeQUeNCe simulation scripts passed their `--help` checks.
- Three-second chain and link smoke simulations completed; the corresponding
  training loaders read both generated HDF5 files successfully.
- Python wheel and source archive built using the installed setuptools backend.
- All seven Julia files passed parsing using Julia 1.12.7.
- Python syntax, JSON configurations, TOML metadata, workflow YAML parsing, and
  cleared notebook outputs were checked.

Limitations: fresh dependency installation could not run because network access
was unavailable. Ruff was not installed locally. Full Julia dependency resolution,
training, and numerical evaluation were not run. GitHub Actions will first run
after upload. The environment blocked creation of `.git`, so Git initialization,
commit creation, and remote configuration must be completed outside this session.
