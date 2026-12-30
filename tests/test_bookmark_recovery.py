import json

from folderocr import assistant, bookmark_recovery, navigation


def page(*printed, kind=None, size=(600, 800)):
    return {
        "size_pt": list(size),
        "lines": [
            {"text": text, "quad": [[x, y], [x + w, y], [x + w, y + 16], [x, y + 16]]}
            for text, x, y, w in printed
        ],
        "_kind": kind,
    }


def test_recovery_preserves_established_hierarchy_and_contents():
    records = [page(("Anything", 40, 60, 100)) for _ in range(8)]
    features = [{}] * len(records)
    scanned = navigation.scan(records, features)
    structured = [
        [1, "Manual", 1],
        [2, "First", 2],
        [2, "Second", 3],
        [2, "Third", 4],
        [1, "Appendix", 6],
    ]
    assert bookmark_recovery.recover(records, features, scanned, structured) == structured
    table = {
        1: [[1, "Contents", 1]], 2: [[1, "One", 2]], 3: [[1, "Two", 3]],
        4: [[1, "Three", 4]], 5: [[1, "Four", 5]],
    }
    assert bookmark_recovery.recover(
        records, features, ({1: "Contents"}, [], {}, {}), table
    ) == table


def test_recovery_adds_cover_and_numbered_openers():
    records = [
        page(("Operator Manual", 180, 80, 220), kind="cover"),
        page(("Chapter One", 240, 62, 120), ("Checking the Pump", 205, 88, 190)),
        page(("Chapter Two", 240, 62, 120), ("Servicing the Pump", 205, 88, 190)),
        page(("Chapter Three", 240, 62, 120), ("Storing the Pump", 205, 88, 190)),
        page(("Chapter Four", 240, 62, 120), ("Shipping the Pump", 205, 88, 190)),
        page(("Index", 70, 90, 80)),
    ]
    features = [{"kind": "cover"}] + [{}] * 5
    scanned = navigation.scan(records, features)
    outline = bookmark_recovery.recover(records, features, scanned, [])
    assert outline == [
        [1, "Cover", 1],
        [1, "Chapter One - Checking the Pump", 2],
        [1, "Chapter Two - Servicing the Pump", 3],
        [1, "Chapter Three - Storing the Pump", 4],
        [1, "Chapter Four - Shipping the Pump", 5],
    ]


def test_repeated_groups_need_a_denser_matching_next_page():
    def row(lines, headings):
        return {
            "kind": None,
            "headings": headings,
            "plain": [],
            "folio": None,
            "lines": lines,
            "marker": None,
        }

    grid = {
        1: row(20, [(0.10, "PUMP MAINTENANCE PROCEDURE")]),
        2: row(70, [(0.11, "PUMP MAINTENANCE PROCEDURE")]),
        3: row(20, [(0.12, "VALVE ADJUSTMENT GUIDE")]),
        4: row(65, [(0.13, "VALVE ADJUSTMENT GUIDE")]),
        5: row(20, [(0.10, "ONE OF A KIND")]),
        6: row(65, [(0.11, "DIFFERENT HEADING HERE")]),
    }
    groups = bookmark_recovery.repeated_groups(grid)
    assert [title for _, title, _ in groups] == [
        "PUMP MAINTENANCE PROCEDURE", "VALVE ADJUSTMENT GUIDE",
    ]


def test_contents_rows_pair_numbers_and_titles_in_a_column():
    from folderocr.indexed_navigation import lines_for

    record = page(
        ("TABLE OF CONTENTS", 300, 45, 180),
        ("Brake Valve", 300, 100, 160),
        ("2", 505, 100, 20),
        ("Cutout Switch", 300, 140, 160),
        ("3", 505, 140, 20),
        ("Motor Controller", 300, 180, 160),
        ("4", 505, 180, 20),
        size=(1200, 800),
    )
    lines = lines_for(record)
    legend = next(line for line in lines if line.text == "TABLE OF CONTENTS")
    assert bookmark_recovery._contents_rows(lines, legend) == [
        (2, "Brake Valve"),
        (3, "Cutout Switch"),
        (4, "Motor Controller"),
    ]


def test_assist_chooser_is_wired_and_uses_system_prompt(monkeypatch):
    from folderocr.bookmark_chooser import CHOOSER_SYSTEM
    from folderocr.bookmark_evidence import build_pool

    records = [
        page(("Sample Pump Manual", 200, 80, 240)),
        page(("Pump Disassembly", 70, 100, 180)),
        page(("Replacing the Shaft Seal", 70, 140, 190)),
        page(("Periodic Inspection", 70, 100, 190)),
        page(("Lubrication Schedule", 70, 100, 190)),
        page(("Storage", 70, 100, 100)),
    ]
    features = [{}] * len(records)
    scanned = navigation.scan(records, features)
    cards, _ = build_pool(records, features, [], scanned, [])
    target = next(
        candidate
        for card in cards
        for candidate in card["candidates"]
        if "Disassembly" in candidate["title"]
    )
    seen = []

    def complete(paths, db, job, prompt, **kwargs):
        seen.append(kwargs)
        return {
            "content": json.dumps({"bookmarks": [{"id": target["id"]}]}),
            "usage": {"input": 100, "output": 20, "cost": 0.001},
        }

    monkeypatch.setattr(assistant, "complete", complete)
    result = navigation.assist_chooser(
        None, None, {}, records, features, [], {"mode": "local"}, lambda: None,
    )
    assert len(seen) == 1
    assert seen[0]["system_prompt"] == CHOOSER_SYSTEM
    assert 0 < seen[0]["timeout"] <= 90
    assert result["status"] == "applied"
    assert [row[1] for row in result["verified"]] == [target["title"]]
    assert result["usage"] == {"input": 100, "output": 20, "cost": 0.001}
