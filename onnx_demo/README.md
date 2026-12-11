# Full Transformer-MDN ONNX demo

From the repository root, in the project's Python environment:

```sh
pip install -e .
python -m onnx_demo.compare_chain
```

The demo loads `models/combo_big_lr_validation_nll=-0.8771663870.pt`, reconstructs
its trained `ChainTransformerMdn`, exports it, then loads the file with ONNX Runtime.
`output/` receives the self-contained ONNX file, overlaid distribution histograms,
sample arrays, and numerical metrics. No retraining is performed.

The PyTorch `model.sample()` method and ONNX Runtime receive identical uniform and Gaussian noise,
so their individual samples must agree within floating-point tolerance.

Use `--config condition.json` for another chain condition, `--samples 20000` for
more samples, or `--checkpoint path/to/model.pt` for another trained checkpoint.

The ONNX file includes input normalization, Transformer/MDN inference, mixture
selection, full-covariance Gaussian sampling, target denormalization, and inverse
log/logit transforms. Inputs are float32 except the boolean padding mask:

| Input | Shape |
| --- | --- |
| `link_distances` | `(batch, max_links, 1)` in original units |
| `link_padding_mask` | `(batch, max_links)`; True for padding |
| `global_features` | `(batch, 8)` in metadata feature order |
| `uniform_noise` | `(batch, samples)` independent uniform values in [0, 1) |
| `gaussian_noise` | `(batch, samples, 2)` independent standard normal values |

Output `samples` has shape `(batch, samples, 2)`: time in milliseconds and fidelity.
Pad chains to the checkpoint's `max_links`; batch and sample count are dynamic.
JSON parsing and condition validation stay in the caller. Inference from the ONNX
file requires ONNX Runtime and numerical arrays, without PyTorch or the checkpoint.

## Python model interface

`ChainTransformerMdn.forward()` takes standardized conditions and returns mixture
parameters for likelihood-based training. `ChainTransformerMdn.distribution()`
uses the same standardized inputs and returns a mixture supporting `log_prob()`
on standardized log-time/logit-fidelity targets. `ChainTransformerMdn.sample()` takes raw
conditions and returns physical time/fidelity pairs:

```python
model = build_model_from_artifact(artifact)
model.load_state_dict(artifact["state_dict"])
model.eval()
with torch.no_grad():
    samples = model.sample(distances, padding_mask, global_features, sample_count=1000)
```

The result has shape `(batch, 1000, 2)`. Alternatively, pass both `uniform_noise`
and `gaussian_noise`; their shapes determine the sample count. Normalization
statistics are attached by `build_model_from_artifact` as nonpersistent buffers,
preserving compatibility with existing checkpoints. ONNX exports the model directly through the five-input `forward()` path, which
delegates to `sample()`. The three-input `forward()` path still returns mixture
parameters for training.
