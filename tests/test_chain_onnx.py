"""Validate full sampling semantics and portable dynamic-shape export."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from sequenceai.chain_onnx import export_chain_onnx
from sequenceai import train_surrogate_chain as chain


def checkpoint():
    return chain.load_model(Path(__file__).resolve().parents[1] / 'models/combo_big_lr_validation_nll=-0.8771663870.pt', torch.device('cpu'))


def test_sampler_matches_original_distribution_moments():
    torch.manual_seed(42)
    artifact = checkpoint()
    model = chain.build_model_from_artifact(artifact)
    model.load_state_dict(artifact['state_dict'])
    model.eval()
    links = artifact['max_links']
    distances = torch.full((1, links, 1), 5000.)
    mask = torch.ones((1, links), dtype=torch.bool)
    mask[:, :2] = False
    globals_ = torch.tensor(artifact['global_mean'])[None]
    count = 50000
    with torch.no_grad():
        actual = model.sample(distances, mask, globals_, sample_count=count)[0].numpy()
        distribution = model.distribution((distances-model.distance_mean)/model.distance_std,
                                              mask, (globals_-model.global_mean)/model.global_std)
        expected = distribution.sample((count,))[:, 0].numpy()
    # Compare in the model's transformed space, avoiding heavy physical-time tails.
    actual = (chain.transform_targets(actual) - np.asarray(artifact['target_mean'])) / np.asarray(artifact['target_std'])
    np.testing.assert_allclose(actual.mean(0), expected.mean(0), atol=0.04, rtol=0.04)
    np.testing.assert_allclose(np.cov(actual.T), np.cov(expected.T), atol=0.06, rtol=0.06)


def test_onnx_sampler_dynamic_shapes(tmp_path):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    artifact = checkpoint()
    path = tmp_path / 'chain.onnx'
    model = chain.build_model_from_artifact(artifact)
    model.load_state_dict(artifact["state_dict"])
    sampler = export_chain_onnx(artifact, path, model=model)
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    for batch, count in [(1, 1), (1, 29), (3, 7)]:
        links = artifact['max_links']
        inputs = (torch.full((batch, links, 1), 5000.), torch.ones((batch, links), dtype=torch.bool),
                  torch.tensor(artifact['global_mean'])[None].expand(batch, -1).clone(),
                  torch.rand(batch, count), torch.randn(batch, count, 2))
        inputs[1][:, :2] = False
        with torch.no_grad():
            expected = sampler(*inputs).numpy()
        actual = session.run(None, {spec.name: value.numpy() for spec, value in zip(session.get_inputs(), inputs)})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("first,second", [
    ("sequenceai.chain_onnx", "sequenceai.train_surrogate_chain"),
    ("sequenceai.train_surrogate_chain", "sequenceai.chain_onnx"),
])
def test_import_order_in_fresh_process(first, second):
    subprocess.run([sys.executable, "-c", f"import {first}; import {second}"],
                   cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True)


def test_model_sample_explicit_noise_and_checkpoint_compatibility():
    artifact = checkpoint()
    model = chain.build_model_from_artifact(artifact)
    model.load_state_dict(artifact['state_dict'], strict=True)
    model.eval()
    assert set(model.state_dict()) == set(artifact['state_dict'])
    distances = torch.full((1, 2, 1), 5000.)
    mask = torch.zeros((1, 2), dtype=torch.bool)
    globals_ = torch.tensor(artifact['global_mean'])[None]
    with torch.no_grad():
        torch.manual_seed(13)
        uniform = torch.rand(1, 11)
        gaussian = torch.randn(1, 11, 2)
        explicit = model.sample(distances, mask, globals_, uniform_noise=uniform, gaussian_noise=gaussian)
        torch.manual_seed(13)
        generated = model.sample(distances, mask, globals_, sample_count=11)
    torch.testing.assert_close(explicit, generated)
    assert generated.shape == (1, 11, 2)
    with pytest.raises(ValueError, match='both'):
        model.sample(distances, mask, globals_, uniform_noise=uniform)
    with pytest.raises(ValueError, match='positive'):
        model.sample(distances, mask, globals_, sample_count=0)
