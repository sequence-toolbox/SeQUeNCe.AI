"""Train and evaluate Julia-backed generative surrogates through the Python API."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

TIME_PATH = 'qnet/simulation_log/time'
STATE_PATH = 'qnet/simulation_log/state'
MODELS = ('vae', 'diffusion', 'gan', 'gmm', 'flow')


def load_backend(project: Path | None = None):
    """Select the installed Julia environment before importing the Python bridge."""
    project = (project or Path(__file__).resolve().parents[1] / 'julia').resolve()
    if not (project / 'Project.toml').is_file():
        raise FileNotFoundError(f'Julia Project.toml not found in {project}; pass --julia-project')
    executable = os.environ.get('PYTHON_JULIACALL_EXE') or shutil.which('julia')
    if not executable:
        raise RuntimeError('Install Julia 1.13 and run julia/setup.jl before using this backend')
    os.environ.setdefault('PYTHON_JULIACALL_EXE', executable)
    os.environ.setdefault('PYTHON_JULIACALL_PROJECT', str(project))
    backend = importlib.import_module('generative_model_protocols')
    backend.load_save_load_extension()
    return backend


def read_data(inputs: list[Path], simulator: str) -> np.ndarray:
    """Return (2, samples): time/fidelity or interarrival-time/ZZ observable.

    SeQUeNCe time-to-serve values remain in milliseconds. QuantumSavory absolute
    times are differenced within each file and remain in simulation seconds.
    """
    paths = set()
    for source in inputs:
        if source.is_file():
            paths.add(source)
        elif source.is_dir():
            paths.update(source.rglob('*.h5'))
        else:
            raise FileNotFoundError(source)
    if not paths:
        raise ValueError('No HDF5 files found')
    parts = []
    for path in sorted(paths):
        with h5py.File(path, 'r') as file:
            times = np.asarray(file[TIME_PATH], dtype=np.float64)
            state = np.asarray(file[STATE_PATH], dtype=np.float64)
        if times.ndim != 1:
            raise ValueError(f'{path}: time must be a one-dimensional series')
        if simulator == 'sequence':
            state = state.reshape(-1) if state.ndim <= 2 and state.size == times.size else state
            if state.shape != times.shape:
                raise ValueError(f'{path}: expected one fidelity per time sample')
            if np.any((state < 0) | (state > 1)):
                raise ValueError(f'{path}: fidelity must be in [0, 1]')
            part = np.vstack((times, state))
        else:
            # Julia HDF5 arrays appear transposed in h5py; also accept explicit (2,N).
            if state.shape == (times.size, 2):
                zz = state[:, 1]
            elif state.shape == (2, times.size):
                zz = state[1]
            else:
                raise ValueError(f'{path}: expected two Pauli observables per time sample')
            part = np.vstack((np.diff(times), zz[1:]))
        if part.shape[1] == 0 or not np.isfinite(part).all() or np.any(part[0] <= 0):
            raise ValueError(f'{path}: samples must be finite with positive times')
        parts.append(part)
    return np.concatenate(parts, axis=1)


def create_model(backend, name: str, latent_layers: int = 1, components: int = 300):
    if name == 'vae':
        return backend.default_variational_autoencoder(2, 2, latent_layers)
    if name == 'diffusion':
        return backend.default_diffusion_model(2, 300)
    if name == 'gan':
        return backend.default_generative_adversarial_network(2, 2, latent_layers)
    if name == 'gmm':
        return backend.default_gaussian_mixture_model(2, components)
    if name == 'flow':
        backend.load_differential_equations_extension()
        return backend.default_normalizing_flow(2)
    raise ValueError(f'Unknown model: {name}')


def train(args):
    data = read_data(args.input, args.simulator)
    backend = load_backend(args.julia_project)
    protocol = backend.GenerativeModelProtocol(
        model=create_model(backend, args.model, args.latent_layers, args.components),
        training_data=data,
    )
    options = dict(batchsize=args.batch_size, epochs=args.epochs,
                   optimiser=backend.Adam(eta=args.learning_rate, beta=(0.95, 0.999)),
                   device=backend.Device(args.device))
    if args.model == 'vae':
        options['beta'] = 0.1
    elif args.model == 'gan':
        options.update(optimiser=(backend.Adam(eta=1e-4, beta=(0.0, 0.9)), options['optimiser']),
                       beta=0.1, gamma_vae=1.0, gamma_wgan=0.1, grad_penalty=True,
                       lambda_=10.0, a=1.0, weight_clipping=False, clip_value=0.1)
    protocol.train(**options)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend.save(protocol, str(args.output), metadata={
        'simulator': args.simulator, 'model': args.model,
        'time_unit': 'ms' if args.simulator == 'sequence' else 's',
        'observable': 'fidelity' if args.simulator == 'sequence' else 'ZZ',
    })


def sample(backend, model: Path, count: int):
    protocol, metadata = backend.load(str(model), training_data=None)
    if metadata.get('model') == 'flow':
        backend.load_differential_equations_extension()
    samples = np.asarray(protocol(count), dtype=np.float64)
    if samples.shape != (2, count) or not np.isfinite(samples).all():
        raise ValueError('Backend returned invalid samples; expected finite (2, count) array')
    return samples, metadata


def evaluate_samples(reference: np.ndarray, generated: np.ndarray) -> dict:
    return {name: {'ks': float(ks_2samp(reference[i], generated[i]).statistic),
                   'wasserstein': float(wasserstein_distance(reference[i], generated[i]))}
            for i, name in enumerate(('time', 'observable'))}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--julia-project', type=Path, help='Julia backend environment directory')
    commands = parser.add_subparsers(dest='command', required=True)
    trainer = commands.add_parser('train')
    trainer.add_argument('--input', type=Path, nargs='+', required=True)
    trainer.add_argument('--simulator', choices=('sequence', 'qsavory'), required=True)
    trainer.add_argument('--model', choices=MODELS, default='flow')
    trainer.add_argument('--output', type=Path, required=True)
    trainer.add_argument('--epochs', type=int, default=3500)
    trainer.add_argument('--batch-size', type=int, default=2048)
    trainer.add_argument('--learning-rate', type=float, default=1e-4)
    trainer.add_argument('--latent-layers', type=int, default=1)
    trainer.add_argument('--components', type=int, default=300)
    trainer.add_argument('--device', choices=('cpu', 'reactant_cpu', 'reactant_gpu', 'reactant_tpu'), default='cpu')
    for command in ('predict', 'evaluate'):
        child = commands.add_parser(command)
        child.add_argument('--model', type=Path, required=True)
        child.add_argument('--sample-count', type=int, default=5000)
        child.add_argument('--output', type=Path, required=True)
        if command == 'evaluate':
            child.add_argument('--input', type=Path, nargs='+', required=True)
            child.add_argument('--simulator', choices=('sequence', 'qsavory'), required=True)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    for name in ('epochs', 'batch_size', 'latent_layers', 'components', 'sample_count'):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.command == 'train':
        train(args)
        return
    reference = read_data(args.input, args.simulator) if args.command == 'evaluate' else None
    backend = load_backend(args.julia_project)
    generated, metadata = sample(backend, args.model, args.sample_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'predict':
        with args.output.open('wb') as stream:
            np.save(stream, generated.T)
    else:
        if metadata.get('simulator') != args.simulator:
            raise ValueError('Model and reference data use different simulators/units')
        args.output.write_text(json.dumps(evaluate_samples(reference, generated), indent=2) + '\n')


if __name__ == '__main__':
    main()
