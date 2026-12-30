"""The detectors this installation knows, read from models.json. A changed entry is refused."""

import json
from pathlib import Path

from assure.contract import ModelManifest, fingerprint

FILE = Path("models.json")


def detectors(path: Path = FILE) -> dict[str, ModelManifest]:
    """{fingerprint of the manifest: manifest}"""
    found: dict[str, ModelManifest] = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        manifest = ModelManifest.model_validate(row["manifest"])
        if fingerprint(manifest) != row["sha256"]:
            raise ValueError(f"{manifest.name}: the entry in {path} was changed without a new fingerprint")
        found[row["sha256"]] = manifest
    return found
