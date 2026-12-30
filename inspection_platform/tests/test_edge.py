"""The edge version against the tested code. Needs the packages of the worker, so it is skipped where they are missing:

.venv-worker/Scripts/python -m pytest tests/test_edge.py --noconftest"""

import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "worker"), str(ROOT / "src")]


@pytest.mark.parametrize("shape", [(480, 640), (640, 480), (1300, 900), (97, 1201), (640, 640)])
def test_the_photo_is_placed_in_the_same_way(shape: tuple[int, int]) -> None:
    import detector_v2
    import edge_detector
    import own_detector

    image = np.random.default_rng(1).integers(0, 256, (*shape, 3), dtype=np.uint8)
    old, scale = own_detector.fit(image, 640)
    new, same = edge_detector.place(image)
    assert (new == old).all() and same == scale
    wanted = detector_v2.ready(torch.from_numpy(old)[None], torch.device("cpu")).numpy()
    assert np.abs(edge_detector.ready(new) - wanted).max() < 1e-6


@pytest.mark.parametrize("seed", range(8))
def test_the_answer_is_read_in_the_same_way(seed: int) -> None:
    """Invented answers of a network with many boxes that lie on each other. Seed 0 has none at all."""
    import detector_v2
    import edge_detector

    luck = np.random.default_rng(seed)
    heat = luck.normal(-9 if seed == 0 else -3, 0.1 if seed == 0 else 2, (1, 4, 40, 40)).astype(np.float32)
    sides = luck.uniform(2, 60, (1, 16, 40, 40)).astype(np.float32)
    wanted = {"heatmap": torch.from_numpy(heat), "box": torch.from_numpy(sides)}
    boxes, scores, classes = detector_v2.decode_v2(wanted, threshold=0.05)[0]
    found = edge_detector.decode(heat, sides)
    assert len(found) == len(boxes) and (len(found) > 5) == (seed != 0)
    assert [c for c, _, _ in found] == classes.tolist()
    for (_, score, box), other, truth in zip(found, scores.tolist(), boxes.numpy(), strict=True):
        assert score == pytest.approx(other, abs=1e-6) and np.abs(box - truth).max() < 1e-3


def test_the_edge_version_loads_no_pytorch() -> None:
    code = "import sys; sys.path[:0] = ['worker', 'src']; import edge; assert not {'torch', 'transformers'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)  # noqa: S603
