"""Real Python-to-Julia training and persistence check, enabled in backend CI."""
import os

import numpy as np
import pytest

from sequenceai.generative_surrogate import load_backend, create_model, sample

pytestmark = pytest.mark.skipif(
    os.environ.get('SEQUENCEAI_TEST_JULIA') != '1',
    reason='Run in the Julia-enabled CI job or set SEQUENCEAI_TEST_JULIA=1',
)


def test_python_bridge_training_and_save_load(tmp_path):
    backend = load_backend()
    data = np.random.default_rng(7).normal(size=(2, 32))
    protocol = backend.GenerativeModelProtocol(
        model=create_model(backend, 'gmm', components=2), training_data=data,
    )
    protocol.train(epochs=1, batchsize=16, device=backend.Device.CPU)
    path = tmp_path / 'model.h5'
    backend.save(protocol, str(path), metadata={'simulator': 'sequence'})
    generated, metadata = sample(backend, path, 8)
    assert generated.shape == (2, 8)
    assert np.isfinite(generated).all()
    assert metadata['simulator'] == 'sequence'
