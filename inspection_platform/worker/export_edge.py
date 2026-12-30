"""Writes the own CNN as an ONNX file for edge_detector.py. Needs PyTorch and onnx, the edge computer needs neither.

python worker/export_edge.py ppe_cnn_v2.pt ppe_cnn_v2_edge.onnx [folder with training photos for an 8 bit file]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from detector_v2 import load
from edge_detector import SIZE, EdgeDetector, place, ready


class Outputs(torch.nn.Module):
    """ONNX needs a tuple, not a dict."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(x)
        return out["heatmap"], out["box"]


def export(weights: Path, target: Path) -> None:
    model, _, size = load(weights)
    if size != SIZE:
        raise SystemExit(f"These weights were trained for {size} pixels, the edge program uses {SIZE}.")
    empty, names = torch.zeros(1, 3, size, size), ["heatmap", "box"]
    torch.onnx.export(
        Outputs(model).eval(),
        (empty,),
        str(target),
        opset_version=17,
        input_names=["photo"],
        output_names=names,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(target)))
    x = np.random.default_rng(0).normal(size=empty.shape).astype(np.float32)
    with torch.no_grad():
        wanted = model(torch.from_numpy(x))
    for name, got in zip(names, EdgeDetector(target).session.run(names, {"photo": x}), strict=True):
        difference = np.abs(got - wanted[name].numpy()).max()
        print(f"{name}: largest difference {difference:.1e}")
        if difference > 0.01:
            target.unlink()
            raise SystemExit("The file does not give the same numbers as PyTorch. It was not kept.")


def quantise(full: Path, target: Path, photos: list[Path]) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Photos(CalibrationDataReader):
        def __init__(self) -> None:
            self.left = iter(photos)

        def get_next(self) -> dict[str, np.ndarray] | None:
            if (path := next(self.left, None)) is None:
                return None
            image = cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            return {"photo": ready(place(image)[0])}

    prepared = target.with_suffix(".tmp.onnx")
    quant_pre_process(str(full), str(prepared), skip_symbolic_shape=True)
    # the last layer of each head stays exact: its numbers are the scores and the distances
    last = [n.name for n in onnx.load(str(prepared)).graph.node if n.op_type == "Conv" and _is_last(n.name)]
    if len(last) != 2:
        raise SystemExit(f"Expected two last layers, found {last}")
    quantize_static(
        str(prepared),
        str(target),
        Photos(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=last,
        op_types_to_quantize=["Conv"],
    )
    prepared.unlink()


def _is_last(name: str) -> bool:
    return any(f"/{head}/{head}.2/" in name for head in ("heatmap", "box"))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    source, goal = map(Path, sys.argv[1:3])
    export(source, goal)
    if len(sys.argv) == 4:
        quantise(goal, goal.with_name(goal.stem + "_8bit.onnx"), sorted(Path(sys.argv[3]).iterdir()))
