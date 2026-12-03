# Data conventions

The Python trainers read HDF5 simulation outputs:

| Path | Content |
| --- | --- |
| `qnet/metadata/user_optional` attributes | Simulation input parameters |
| `qnet/simulation_log/time` | Positive time-to-serve samples in milliseconds |
| `qnet/simulation_log/state` | Paired fidelity samples for chain models, in [0, 1] |

Link inputs: `link_distance`, `memory_efficiency`, `detector_efficiency`,
`attenuation`, `classical_delay_node`.

Chain inputs: `link_distances` plus `memory_efficiency`, `detector_efficiency`,
`attenuation`, `classical_delay_node`, `swapping_probability`, `initial_fidelity`,
`coherence_time`, `classical_delay_hop`. Distances are in meters, attenuation is
in dB/m, classical delays are in milliseconds, and coherence time is in seconds.

Keep paired time/fidelity rows together. Split by simulation condition to evaluate
whether the model generalizes to unseen configurations, rather than splitting
samples from the same condition across training and validation.

The Julia/QuantumSavory scripts use protocol logs and Pauli observables, with
simulation times expressed in seconds by their simulation parameters. This is a
separate schema. The datasets are not interchangeable without explicit conversion,
unit checking, and matching the predicted observables.

When producing new datasets, retain simulator revision, input parameters, random
seeds, units, and generation commands alongside them. Existing research files may
not contain all of this provenance. Large datasets and new checkpoints are ignored
by Git; distribute them separately when needed.
