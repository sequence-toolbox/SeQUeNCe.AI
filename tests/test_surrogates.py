"""Small CPU checks of data loading, training gradients, and shipped inference."""
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from sequenceai import train_surrogate_chain as chain
from sequenceai import train_surrogate_link as link


def test_link_training_step():
    torch.manual_seed(7)
    model = link.build_mdn(5, 8, 1, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = link.negative_log_likelihood(model, torch.randn(8, 5), torch.randn(8, 1))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert link.mdn_distribution(model, torch.zeros(1, 5)).sample((10,)).shape == (10, 1, 1)


def test_chain_training_step_with_variable_lengths():
    torch.manual_seed(7)
    model = chain.ChainTransformerMdn(2, 8, 1, 2, 16, 0.0, 8, 1, 4)
    distances = torch.randn(2, 4, 1)
    mask = torch.tensor([[False, False, True, True], [False, False, False, False]])
    globals_ = torch.randn(2, len(chain.GLOBAL_FEATURE_NAMES))
    distribution = chain.mdn_distribution(model, distances, mask, globals_)
    loss = -distribution.log_prob(torch.randn(2, 2)).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert distribution.sample((10,)).shape == (10, 2, 2)


def test_chain_hdf5_roundtrip_and_validation(tmp_path):
    path = tmp_path / 'chain.h5'
    with h5py.File(path, 'w') as file:
        attrs = file.create_group(chain.USER_OPTIONAL_PATH).attrs
        attrs['link_distances'] = [1000.0, 2000.0]
        for name in chain.GLOBAL_FEATURE_NAMES:
            attrs[name] = 0.9
        file.create_dataset(chain.TIME_PATH, data=[1.0, 2.0, 3.0])
        file.create_dataset(chain.FIDELITY_PATH, data=[0.8, 0.9, 0.95])
    data = chain.read_chain_data(path, None, np.random.default_rng(7))
    np.testing.assert_allclose(data.targets[:, 0], [1, 2, 3])
    np.testing.assert_allclose(data.targets[:, 1], [0.8, 0.9, 0.95])
    with h5py.File(path, 'a') as file:
        file[chain.TIME_PATH][0] = -1
    with pytest.raises(ValueError, match='positive'):
        chain.read_chain_data(path, None, np.random.default_rng(7))


def test_shipped_chain_checkpoint():
    path = Path(__file__).resolve().parents[1] / 'models/combo_big_lr_validation_nll=-0.8771663870.pt'
    artifact = chain.load_model(path, torch.device('cpu'))
    config = dict(zip(chain.GLOBAL_FEATURE_NAMES, [0.9, 0.96, 0.0002, 0.1, 0.9, 0.98, 1.0, 0.03]))
    config['link_distances'] = [5000.0, 5000.0]
    samples = chain.sample_from_model(artifact, config, 16, 7, torch.device('cpu'))
    assert samples.shape == (16, 2)
    assert np.isfinite(samples).all()
    assert (samples[:, 0] > 0).all()
    assert ((samples[:, 1] >= 0) & (samples[:, 1] <= 1)).all()
