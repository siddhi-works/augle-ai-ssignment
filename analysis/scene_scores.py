"""Atharion test scores with and without the photos that share a person or place with training.

    python analysis/scene_scores.py MODEL [MODEL ...]

The groups come from a by-eye review (data/atharion_test_scenes.json). They
were made after the scores were known and also differ in crowding and person size,
so the gap is not a measure of the overlap alone, and the photos without a found
overlap are not that many independent sites. Original labels, 512 px, single pass.
A model can also be a detections file, as in compare_models.py (teacher_{set}.json).
Adds the models to outputs/atharion_test_groups.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_models import NAMES, load_set, model_detections, photo_matches  # noqa: E402
from train import map_at_50  # noqa: E402

OUT, GROUPS, CUT = Path("outputs/atharion_test_groups.json"), Path("data/atharion_test_scenes.json"), 0.30
APP = dict(zip(NAMES, (0.30, 0.40, 0.40)))  # model D in the app (config/app_cutoffs.json)


def score_groups(truths, found, names, groups):
    """{group: scores} for named groups of photos."""
    matches, result = [photo_matches(t, d) for t, d in zip(truths, found)], {}
    for title, members in groups.items():
        chosen = [k for k, name in enumerate(names) if name in members]
        mean, per_class = map_at_50([truths[k] for k in chosen], [found[k] for k in chosen], NAMES)
        hit = sum(int(matches[k][0][1][matches[k][0][0] >= CUT].sum()) for k in chosen)
        at_app = {}
        for i, name in enumerate(NAMES):
            right = sum(int(matches[k][i][1][matches[k][i][0] >= APP[name]].sum()) for k in chosen)
            drawn = sum(int((matches[k][i][0] >= APP[name]).sum()) for k in chosen)
            at_app[name] = [round(right / max(drawn, 1), 4), round(right / max(sum(matches[k][i][2] for k in chosen), 1), 4)]
        result[title] = {"photos": len(chosen), "mAP50": round(mean, 3), **{n: round(v, 3) for n, v in per_class.items()},
                         f"people found at {CUT}": hit, "people": sum(matches[k][0][2] for k in chosen), "precision, recall at the app's cut-offs": at_app}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    data, truths = load_set("atharion_test")
    names = [i["file_name"] for i in data.images]
    groups = {"all": set(names), **{k: set(v) for k, v in json.loads(GROUPS.read_text(encoding="utf-8")).items() if isinstance(v, list)}}
    groups["new to the round 1 model"] = groups["shared only with data added in round 2"] | groups["no shared scene seen"]
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for model in parser.parse_args().models:
        digest = hashlib.sha256(Path(model.format(set="atharion_test")).read_bytes()).hexdigest()[:12]
        title = f"{Path(model).name if model.endswith('.json') else model} ({digest})"
        report[title] = score_groups(truths, model_detections(model, "atharion_test", data), names, groups)
        print(title, json.dumps(report[title], indent=1), flush=True)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
