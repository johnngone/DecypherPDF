from folderocr.bookmark_evidence import build_pool
from folderocr.navigation import resolve, scan


def record(*titles):
    return {
        "size_pt": [400, 500],
        "lines": [
            {"text": title, "quad": [[40, y], [200, y], [200, y + 7], [40, y + 7]]}
            for y, title in zip(range(65, 400, 30), titles)
        ],
    }


def test_piece_list_scope_skips_empty_back_and_nests_sheets():
    records = [
        record("PIECE LIST X-408"),
        record(),
        record("P.L. X-408", "Sheet 2"),
        record(),
        record("P.L. Y-408", "Sheet 3"),
    ]
    assert resolve(records, [{}] * len(records))[1] == [
        [1, "Piece List X-408", 1],
        [2, "Sheet 2", 3],
    ]


def test_ocr_evidence_keeps_identity_and_deduplicates_candidates():
    records = [record("Starting Procedure"), record("Inspection Schedule")]
    features = [{}, {}]
    evidence, audit = build_pool(
        records,
        features,
        [[1, "Starting Procedure", 1]],
        scan(records, features),
    )
    node = evidence[0]["candidates"][0]
    assert node["title"] == "Starting Procedure"
    assert any(row["reason"] == "deduplicated" for row in audit)
    assert any(
        row["title"] == "Inspection Schedule" for row in evidence[1]["candidates"]
    )
