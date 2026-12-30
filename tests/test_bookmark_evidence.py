from folderocr.bookmark_evidence import (
    CropRead,
    build_pool,
    estimated_tokens,
    pack_chooser,
)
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


def test_crop_evidence_and_packing_keep_identity_and_bound_payload():
    records = [record("Starting Procedure"), record("Figure B Wiring Detail")]
    features = [{}, {}]
    evidence, audit = build_pool(
        records,
        features,
        [[1, "Starting Procedure", 1]],
        scan(records, features),
        [
            CropRead(1, "h1", "Starting Procedure"),
            CropRead(2, "t2", "Figure B Wiring Detail", "title-block crop"),
        ],
    )
    node = evidence[0]["candidates"][0]
    assert "blind crop read" in node["sources"]
    assert {"crop_id": "h1"} in node["evidence"]
    assert any(row["reason"] == "deduplicated" for row in audit)
    assert any(
        row["title"] == "Figure B Wiring Detail" for row in evidence[1]["candidates"]
    )
    batches = pack_chooser(evidence, limit=180, calls=1)
    assert len(batches) == 1
    assert estimated_tokens(batches[0][0]) <= 180
