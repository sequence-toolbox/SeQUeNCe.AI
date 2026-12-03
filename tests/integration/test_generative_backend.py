"""Real Python-to-Julia workflow check, enabled in backend CI."""
import os
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sequenceai.generative_surrogate import load_backend, sample, train

pytestmark = pytest.mark.skipif(
    os.environ.get('SEQUENCEAI_TEST_JULIA') != '1',
    reason='Run in the Julia-enabled CI job or set SEQUENCEAI_TEST_JULIA=1',
)


def test_python_bridge_training_and_save_load(tmp_path):
    rng = np.random.default_rng(7)
    data_path = tmp_path / 'reference.h5'
    with h5py.File(data_path, 'w') as file:
        file.create_dataset('qnet/simulation_log/time', data=rng.uniform(1, 10, 32))
        file.create_dataset('qnet/simulation_log/state', data=rng.uniform(0.7, 0.95, 32))
    path = tmp_path / 'model.h5'
    train(SimpleNamespace(
        input=[data_path], simulator='sequence', julia_project=None, model='gmm',
        latent_layers=1, components=2, batch_size=16, epochs=1,
        learning_rate=1e-4, device='cpu', output=path,
    ))
    generated, metadata = sample(load_backend(), path, 8)
    assert generated.shape == (2, 8)
    assert np.isfinite(generated).all()
    assert metadata['simulator'] == 'sequence'
    assert metadata['time_unit'] == 'ms'
