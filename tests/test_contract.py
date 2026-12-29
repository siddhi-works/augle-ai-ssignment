"""The shapes, the fingerprints and the list of detectors."""

import hashlib
import json
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from assure.contract import Box, Kind, ModelManifest, PolicyRule, RunRequest, Source, fingerprint
from assure.registry import detectors

ZERO = "0" * 64


def test_the_same_run_has_the_same_fingerprint_and_every_input_counts() -> None:
    def key(**change: object) -> str:
        base = {"inspection": UUID(int=1), "photo": ZERO, "manifest": ZERO, "source": Source.LIVE}
        return fingerprint(RunRequest.model_validate(base | change))

    assert key() == key()
    others = {key(inspection=UUID(int=2)), key(photo="1" * 64), key(manifest="1" * 64), key(source=Source.SAVED)}
    assert len(others | {key()}) == 5


def test_a_box_needs_an_area() -> None:
    with pytest.raises(ValidationError):
        Box(x1=5, y1=0, x2=5, y2=9)


@pytest.mark.parametrize("requires", [[], [[]], [["person"]]])
def test_a_policy_without_equipment_is_refused(requires: list[list[str]]) -> None:
    with pytest.raises(ValidationError):
        PolicyRule.model_validate({"requires": requires})


def test_unknown_fields_are_refused() -> None:
    with pytest.raises(ValidationError):
        PolicyRule.model_validate({"requires": [["hard_hat"]], "sites": "all"})


def test_every_detector_says_what_it_can_judge() -> None:
    models = {m.name: m for m in detectors().values()}
    assert Kind.HIVIS_JACKET not in models["own-cnn-v2"].judges
    assert Kind.HIVIS_JACKET in models["own-cnn-v2"].finds
    assert Kind.HIVIS_JACKET in models["photo-pair"].judges
    assert len(models["photo-pair"].weights) == 2


def test_the_fingerprint_covers_every_file_that_can_change_a_box() -> None:
    models = {m.name: m for m in detectors().values()}
    assert {name.split("/")[1] for name in models["photo-pair"].settings} == {"config.json", "preprocessor_config.json"}
    assert len(models["photo-pair"].settings) == 4
    folder = Path("worker")
    for model in models.values():
        for name, known in model.code.items():
            source = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            assert hashlib.sha256(source).hexdigest() == known, f"{name} changed: run scripts/make_manifest.py"
            modules = {
                line.split()[1] for line in source.decode().splitlines() if line.startswith(("from ", "import "))
            }
            local = {f"{m}.py" for m in modules if (folder / f"{m}.py").exists()}
            assert local <= set(model.code), f"{name} uses a file that {model.name} does not name"


def test_a_quietly_changed_cut_off_is_found(tmp_path: Path) -> None:
    rows = json.loads(Path("models.json").read_text())
    rows[0]["manifest"]["cutoffs"]["person"] = 0.99
    changed = tmp_path / "models.json"
    changed.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="new fingerprint"):
        detectors(changed)


def test_a_detector_cannot_judge_what_it_does_not_find() -> None:
    first = next(iter(detectors().values())).model_dump()
    with pytest.raises(ValidationError):
        ModelManifest.model_validate(first | {"finds": ("person",)})
