"""The project report: structure and facts that must not drift."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))

import build_report  # noqa: E402
import content as C  # noqa: E402


def test_every_section_has_a_flowchart_questions_and_valid_rows():
    ids = [s["id"] for s in C.SECTIONS]
    assert len(ids) == len(set(ids)) == 20
    for s in C.SECTIONS:
        assert len(s["flow"]) >= 4, s["id"]
        assert len(s["qa"]) >= 2, s["id"]
        assert s["phase"] in {p[0] for p in C.PHASES}, s["id"]
        for row in s["rows"]:
            assert len(row) == 6 and all(row), (s["id"], row)


def test_body_starts_with_star_then_master_and_links_resolve():
    study = json.loads((ROOT / "outputs" / "final_cutoff_study.json").read_text(encoding="utf-8"))
    body = build_report.build_body(study)
    assert body.index("STAR summary") < body.index("Master workflow") < body.index('id="s1"')
    for letter in ("Situation", "Task", "Action", "Result"):
        assert f"<h3>{letter}</h3>" in body
    ids = set(re.findall(r'id="([a-z0-9-]+)"', body))
    for target in re.findall(r'data-sec="(s\d+)"', body):
        assert target in ids


def test_headline_numbers_match_the_scores_file():
    scores = json.loads((ROOT / "outputs" / "final_scores.json").read_text(encoding="utf-8"))
    final = scores["progress"][-1]
    assert round(final["atharion_test_human"], 3) == 0.710
    assert round(final["our31_hand_corrected"], 3) == 0.428
    assert round(final["our31_automatic"], 3) == 0.468
    text = json.dumps([C.STAR, C.TILES])
    assert "0.710" in text and "0.428" in text and "0.468" in text


def test_dataset_numbers_match_the_annotation_file():
    coco = json.loads((ROOT / "data" / "annotations.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    counts = {}
    for a in coco["annotations"]:
        counts[names[a["category_id"]]] = counts.get(names[a["category_id"]], 0) + 1
    assert dict(C.DATASET) == {"person": counts["person"], "hard hat": counts["hard hat"],
                               "safety vest": counts["safety vest"]}
    assert len(coco["annotations"]) == 5078 and len(coco["images"]) == 500


def test_report_reads_as_a_professional_document_not_personal_revision_notes():
    study = json.loads((ROOT / "outputs" / "final_cutoff_study.json").read_text(encoding="utf-8"))
    body = build_report.build_body(study).lower()
    for word in ("interview", "revision", "cheat sheet", "quiz", "last-minute"):
        assert word not in body, word
    assert 'id="skills"' in body


def test_quick_sheet_is_one_page_and_has_the_key_numbers():
    study = json.loads((ROOT / "outputs" / "final_cutoff_study.json").read_text(encoding="utf-8"))
    body = build_report.build_body(study)
    sheet = body[body.index('id="qsheet"'):body.index('id="star"')]
    for text in ("0.71", "0.43", "429 of 736", "0.597", "0.699", "77"):
        assert text in sheet, text
    pdf = (ROOT / "report" / "Quick_Report.pdf").read_bytes()
    assert len(re.findall(rb"/Type\s*/Page[^s]", pdf)) == 1
