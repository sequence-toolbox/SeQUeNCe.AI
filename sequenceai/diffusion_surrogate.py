"""Unconditional diffusion of paired time-to-serve (ms) and fidelity samples.

The PyTorch implementation follows GenerativeModelProtocols.jl's DiffusionModel
and TabularDenoiser (the surrogate2 intro_example/dm_example). Network
configuration values are never model inputs. Julia is imported only on demand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np

from .generative_surrogate import evaluate_samples, load_backend, read_data


def fit_julia(data, args):
    backend = load_backend(args.julia_project)
    from juliacall import Main as jl
    jl.seval(f'using Random; Random.seed!({args.seed})')
    # Use exactly the same externally standardized samples as PyTorch.
    protocol = backend.GenerativeModelProtocol(
        model=backend.default_diffusion_model(2, args.steps),
        training_data=data.T.copy(), normalize_data=False)
    history = protocol.train(
        epochs=args.epochs, batchsize=args.batch_size, print_epochs=1,
        optimiser=backend.Adam(eta=args.learning_rate, beta=(0.95, 0.999)),
        device=backend.Device(args.device))
    backend.save(protocol, str(args.output.resolve()), metadata={'model': 'diffusion', 'simulator': 'sequence'})
    # Some bridge versions return no trace; the Julia console still reports loss.
    if hasattr(history, 'trace'):
        return {key: np.asarray(value).tolist() for key, value in history.trace.items()}
    return history if isinstance(history, dict) else None


def predict(model_path, count, device='cpu', julia_project=None):
    info = json.loads(model_path.with_suffix('.json').read_text())
    if info['backend'] == 'torch':
        import torch
        from .diffusion_torch import TabularDenoiser, sample_torch
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        # Loading weights should not consume the caller's sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            model = TabularDenoiser(checkpoint['steps']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        normalized = sample_torch(model, count, device)
    else:
        backend = load_backend(julia_project)
        protocol, _ = backend.load(str(model_path.resolve()), training_data=None)
        normalized = np.asarray(protocol(count)).T
    result = normalized * np.asarray(info['scale']) + np.asarray(info['mean'])
    if result.shape != (count, 2) or not np.isfinite(result).all():
        raise ValueError('Expected finite generated samples with shape (count, 2)')
    return result


def plot_comparison(reference, generated, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    combined = np.concatenate((reference, generated))
    bins = [np.linspace(combined[:, i].min(), combined[:, i].max(), 51) for i in range(2)]
    for column, (data, title) in enumerate(((reference, 'Held-out simulation'), (generated, 'Diffusion samples'))):
        axes[0, column].scatter(data[:, 0], data[:, 1], s=3, alpha=0.4)
        axes[0, column].set_title(title)
        axes[1, column].hist2d(data[:, 0], data[:, 1], bins=bins, density=True)
        for row in range(2):
            axes[row, column].set_xlabel('Time to serve (ms)')
            axes[row, column].set_ylabel('Fidelity')
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def train(args):
    data = read_data([args.input], 'sequence').T
    if len(data) < 10:
        raise ValueError('At least ten paired samples are required for a train/test split')
    order = np.random.default_rng(args.seed).permutation(len(data))
    split = int(len(data) * 0.8)
    training, reference = data[order[:split]], data[order[split:]]
    mean, scale = training.mean(axis=0), training.std(axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = ((training - mean) / scale).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.backend == 'torch':
        from .diffusion_torch import fit_torch
        history = fit_torch(normalized, args)
    else:
        history = fit_julia(normalized, args)
    elapsed = time.perf_counter() - started
    info = {'backend': args.backend, 'input': str(args.input.resolve()),
            'features': ['time_to_serve_ms', 'fidelity'], 'conditional': False,
            'mean': mean.tolist(), 'scale': scale.tolist(), 'seed': args.seed,
            'train_samples': len(training), 'test_samples': len(reference),
            'epochs': args.epochs, 'steps': args.steps, 'batch_size': args.batch_size,
            'learning_rate': args.learning_rate, 'device': args.device,
            'julia_project': str(args.julia_project.resolve()) if args.julia_project else None,
            'training_seconds': elapsed, 'loss': history}
    with h5py.File(args.input, 'r') as source:
        group = source.get('qnet/metadata/user_optional')
        info['simulation_configuration'] = ({key: np.asarray(value).tolist()
                                             for key, value in group.attrs.items()}
                                            if group is not None else {})
    args.output.with_suffix('.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    # Reload the saved artifact before sampling to exercise persistence too.
    generated = predict(args.output, args.sample_count, args.device, args.julia_project)
    np.save(args.output.with_suffix('.samples.npy'), generated)
    metrics = evaluate_samples(reference.T, generated.T)
    metrics['invalid_time_fraction'] = float(np.mean(generated[:, 0] <= 0))
    metrics['invalid_fidelity_fraction'] = float(np.mean((generated[:, 1] < 0) | (generated[:, 1] > 1)))
    args.output.with_suffix('.metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    plot_comparison(reference, generated, args.output.with_suffix('.png'))
    print(f'Saved {args.output}; trained in {elapsed:.1f}s; reload and sampling passed', flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--julia-project', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    trainer = commands.add_parser('train')
    trainer.add_argument('--input', type=Path, required=True, help='One fixed-configuration chain HDF5 file')
    trainer.add_argument('--backend', choices=('torch', 'julia'), required=True)
    trainer.add_argument('--output', type=Path, required=True, help='.pt for torch; .h5 for Julia')
    trainer.add_argument('--epochs', type=int, default=3)
    trainer.add_argument('--steps', type=int, default=250)
    trainer.add_argument('--batch-size', type=int, default=256)
    trainer.add_argument('--learning-rate', type=float, default=1e-3)
    trainer.add_argument('--seed', type=int, default=42)
    trainer.add_argument('--threads', type=int, default=2)
    trainer.add_argument('--device', default='cpu', help='torch: cpu/cuda/mps; Julia: cpu/reactant_gpu')
    trainer.add_argument('--sample-count', type=int, default=1000)
    sampler = commands.add_parser('sample')
    sampler.add_argument('--model', type=Path, required=True)
    sampler.add_argument('--sample-count', type=int, default=1000)
    sampler.add_argument('--device', default='cpu')
    sampler.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name in ('epochs', 'batch_size', 'threads', 'sample_count'):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.command == 'train':
        if args.steps < 3 or args.learning_rate <= 0:
            parser.error('steps must be at least 3 and learning-rate must be positive')
        if args.output.suffix != ('.pt' if args.backend == 'torch' else '.h5'):
            parser.error('Use .pt output for torch and .h5 output for Julia')
        if args.output.resolve() == args.input.resolve():
            parser.error('Model output must differ from the input dataset')
        train(args)
    else:
        values = predict(args.model, args.sample_count, args.device, args.julia_project)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('wb') as stream:
            np.save(stream, values)


if __name__ == '__main__':
    main()
