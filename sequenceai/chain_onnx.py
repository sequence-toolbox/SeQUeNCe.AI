"""Portable full Transformer-MDN sampler with explicit random inputs."""
from pathlib import Path
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


def export_chain_onnx(artifact, path: Path, model: nn.Module):
    """Export and validate a self-contained sampler; return the CPU PyTorch model.

    The caller supplies the reconstructed, trained model.
    Link count is fixed to max_links, with masks for shorter chains; batch size
    and samples per condition are dynamic. Randomness is supplied by the caller.
    """
    model.configure_normalization(artifact)
    model = model.cpu().eval()
    links = int(artifact["max_links"])
    example = (torch.full((2, links, 1), 5000.0), torch.zeros((2, links), dtype=torch.bool),
               torch.tensor(artifact["global_mean"], dtype=torch.float32).expand(2, -1).clone(),
               torch.full((2, 3), 0.37), torch.zeros((2, 3, 2)))
    batch = torch.export.Dim("batch", min=1)
    samples = torch.export.Dim("sample_count", min=1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = ["link_distances", "link_padding_mask", "global_features", "uniform_noise", "gaussian_noise"]
    # Disable fused native attention while tracing; export its portable tensor operations.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        program = torch.onnx.export(
            model, example, dynamo=True, optimize=False, external_data=False,
            input_names=names, output_names=["samples"],
            dynamic_shapes=({0: batch}, {0: batch}, {0: batch}, {0: batch, 1: samples}, {0: batch, 1: samples}))
        program.save(str(path), external_data=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {
        "model_type": "chain_transformer_mdn_sampler", "max_links": str(links),
        "global_feature_names": json.dumps(list(artifact["global_feature_names"])),
        "outputs": "time_ms,fidelity", "noise": "uniform [0,1); independent standard Gaussian",
        "padding": "True means padded link; pad to max_links"})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(*example).numpy()
    actual = session.run(None, {name: value.numpy() for name, value in zip(names, example)})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    return model
