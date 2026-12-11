"""Export the shipped checkpoint and compare full PyTorch/ORT sampling."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

from sequenceai.chain_onnx import export_chain_onnx
from sequenceai.train_surrogate_chain import GLOBAL_FEATURE_NAMES, load_model, build_model_from_artifact, validate_condition

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/combo_big_lr_validation_nll=-0.8771663870.pt")
    parser.add_argument("--config", type=Path, help="JSON chain condition; defaults to a two-link example")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "onnx_demo/output")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    torch.set_num_threads(2)
    artifact = load_model(args.checkpoint, torch.device("cpu"))
    model = build_model_from_artifact(artifact)
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / args.checkpoint.with_suffix(".onnx").name
    # Export the full sampler, including normalization and output transforms.
    export_chain_onnx(artifact, onnx_path, model=model)
    onnx_model = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    config = dict(zip(GLOBAL_FEATURE_NAMES, [0.9, 0.96, 0.0002, 0.1, 0.9, 0.98, 1.0, 0.03]))
    config["link_distances"] = [5000.0, 5000.0]
    if args.config:
        config = json.loads(args.config.read_text())
    distances, globals_ = validate_condition(artifact, config)
    links = int(artifact["max_links"])
    # Pad to max_links; True mask entries are ignored by attention.
    padded = np.zeros((1, links, 1), dtype=np.float32)
    padded[0, :len(distances), 0] = distances
    mask = np.ones((1, links), dtype=bool)
    mask[0, :len(distances)] = False
    rng = np.random.default_rng(args.seed)
    # Uniform noise selects a component; Gaussian noise samples within it.
    inputs = {"link_distances": padded, "link_padding_mask": mask, "global_features": globals_[None],
              "uniform_noise": rng.random((1, args.samples), dtype=np.float32),
              "gaussian_noise": rng.standard_normal((1, args.samples, 2), dtype=np.float32)}
    with torch.no_grad():
        expected = model.sample(
            torch.from_numpy(padded), torch.from_numpy(mask), torch.from_numpy(globals_[None]),
            uniform_noise=torch.from_numpy(inputs["uniform_noise"]),
            gaussian_noise=torch.from_numpy(inputs["gaussian_noise"])).numpy()
    # Output: (batch, samples, 2), with [time_ms, fidelity] on the last axis.
    actual = onnx_model.run(["samples"], inputs)[0]
    # Identical noise should produce matching samples within floating-point tolerance.
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    if not np.isfinite(actual).all():
        raise RuntimeError("Non-finite samples")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for index, (ax, label) in enumerate(zip(axes, ("Time (ms)", "Fidelity"))):
        edges = np.histogram_bin_edges(np.concatenate((expected[0, :, index], actual[0, :, index])), bins=60)
        ax.hist(expected[0, :, index], bins=edges, density=True, histtype="step", label="PyTorch model.sample()")
        ax.hist(actual[0, :, index], bins=edges, density=True, histtype="step", linestyle="--", label="ONNX Runtime")
        ax.set(xlabel=label, ylabel="Density")
        ax.legend(fontsize=8)
    fig.savefig(args.output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    metrics = {"samples": args.samples, "max_absolute_error": float(np.abs(actual - expected).max()),
               "pytorch_mean": expected[0].mean(0).tolist(), "onnx_mean": actual[0].mean(0).tolist(),
               "condition": config}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(args.output_dir / "samples.npz", pytorch=expected[0], onnx=actual[0])
    print(f"PASS: {args.samples:,} paired samples match (rtol=1e-4, atol=1e-5).")
    print(json.dumps(metrics, indent=2))
    print(f"ONNX, plot, samples and metrics: {args.output_dir}")


if __name__ == "__main__":
    main()
