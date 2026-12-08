"""Exercise noise learning, reverse diffusion, and portable checkpoint reload."""
import argparse
import json

import numpy as np
import torch

from sequenceai.diffusion_surrogate import predict
from sequenceai.diffusion_torch import TabularDenoiser, fit_torch, sample_torch


def test_denoiser_time_dependence_and_gradients():
    torch.manual_seed(3)
    model = TabularDenoiser(steps=5)
    x = torch.ones(4, 2)
    early = model(x, torch.ones(4))
    late = model(x, torch.full((4,), 5.0))
    assert early.shape == (4, 2)
    assert not torch.allclose(early, late)
    early.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_save_reload_and_sample(tmp_path):
    data = np.random.default_rng(2).normal(size=(64, 2)).astype(np.float32)
    output = tmp_path / 'diffusion.pt'
    args = argparse.Namespace(seed=2, threads=1, device='cpu', steps=5,
                             learning_rate=1e-3, epochs=2, batch_size=32, output=output)
    losses = fit_torch(data, args)
    assert len(losses) == 2 and np.isfinite(losses).all()
    output.with_suffix('.json').write_text(json.dumps({
        'backend': 'torch', 'mean': [10, 0.8], 'scale': [2, 0.1]}))
    generated = predict(output, 16)
    assert generated.shape == (16, 2) and np.isfinite(generated).all()
    checkpoint = torch.load(output, weights_only=True)
    model = TabularDenoiser(steps=5)
    model.load_state_dict(checkpoint['state_dict'])
    torch.manual_seed(11)
    expected = sample_torch(model, 16, 'cpu') * [2, 0.1] + [10, 0.8]
    torch.manual_seed(11)
    np.testing.assert_allclose(predict(output, 16), expected)
