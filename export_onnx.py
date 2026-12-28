"""Export the detector to ONNX for faster CPU inference in the app.

Usage: python export_onnx.py [weights]   (default: the app's model, models/ppe_cnn_round2_D.pt)
Writes <weights>_384.onnx and <weights>_512.onnx next to the weights. Each file records the
version of the weights it came from; the app refuses a file from other weights.
Needs the onnx package (only for exporting; the app needs only onnxruntime).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

from demo import DEFAULT_WEIGHTS, SINGLE_SIZES, load_cnn, onnx_path


class Outputs(torch.nn.Module):
    """ONNX needs a tuple of outputs, not a dict."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["heatmap"], out["size"], out["offset"]


def export(weights, sizes=SINGLE_SIZES, tolerance=1e-2):
    model, version = load_cnn(weights)
    paths = []
    for size in sizes:
        path = onnx_path(weights, size)
        torch.onnx.export(Outputs(model), torch.zeros(1, 3, size, size), str(path), opset_version=17,
                          input_names=["x"], output_names=["heatmap", "size", "offset"], dynamo=False)
        proto = onnx.load(str(path))
        entry = proto.metadata_props.add()
        entry.key, entry.value = "model_version", version
        onnx.save(proto, str(path))
        x = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(x))
        got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})
        diff = max(float(np.abs(g - expected[k].numpy()).max()) for g, k in zip(got, ("heatmap", "size", "offset")))
        if diff > tolerance:
            path.unlink()
            raise SystemExit(f"{path}: ONNX differs from PyTorch by {diff:.3g}; not saved")
        print(f"wrote {path} (version {version}, largest difference {diff:.1e})")
        paths.append(path)
    return paths


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEIGHTS)
