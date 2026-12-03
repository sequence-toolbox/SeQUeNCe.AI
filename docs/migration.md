# Migration provenance

This repository starts a new history; the original projects are preserved.

- Python source: `caitaozhan/surrogate`, HEAD
  `fb8afb43f5e4639ba952a41673a50985c9c1308b`. Files were copied from the working
  checkout, including its uncommitted `main_link.py` change.
- Julia source: the six experiment scripts in `surrogate2/SurrogateModels`,
  now under `julia/`. Simulation paths now resolve relative to the script rather
  than the caller's directory. Training entry points are guarded against running
  when included by another Julia script.
- QuantumSavory dependency: `JoseRodriguezRomero/QuantumSavory.jl`,
  `f1d93a81d63593f81d19852f826ac3ba2df78377`.
- GenerativeModelProtocols dependency: `JoseRodriguezRomero/GenerativeModelProtocols.jl`,
  `c2a52c6bf114fedce584ad8f757961efe78c187b`.

Included: Python simulation, training, tuning, evaluation, log conversion,
configurations, benchmark figures, notebooks with outputs cleared, and the existing
small chain checkpoint with metadata. All Python modules, including simulation, training, tuning, and scoring, live under `sequenceai/`; imports use
that package directly and commands use `python -m sequenceai.<module>`.

Excluded: generated simulation datasets, logs, caches, editor files, large generated
plots, and copies of the external QuantumSavory/GenerativeModelProtocols source
repositories. GenerativeModelProtocols.py is installed as a mandatory GitHub dependency tracking
the latest default branch. It provides
the Python bridge to GenerativeModelProtocols.jl through juliacall.

The SeQUeNCe integration uses simulator APIs present in the local SeQUeNCe checkout
at `d5f6592c7c2d09040ad79dcfd711b8a12046f6ed` (version 1.3.1). Simulator integration
must be checked when upgrading that dependency.

No new license has been assigned to the migrated research code. Add the appropriate
project license after confirming the owners' licensing requirements.

The Julia commit IDs above record migration provenance only. Current setup uses
the latest default branches for all GitHub dependencies rather than those commits.

The copied Julia training/evaluation scripts were subsequently replaced by the
Python API workflow in `sequenceai/generative_surrogate.py`. Only backend setup,
installation checks, and QuantumSavory simulation scripts remain under `julia/`.

All remaining local `.jl` files were subsequently removed. Python backend setup
now manages installation, import checks, and execution of external simulation
scripts. `julia/` retains only environment metadata and documentation.
