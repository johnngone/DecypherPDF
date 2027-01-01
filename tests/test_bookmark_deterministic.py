from folderocr import bookmark_deterministic as v2
from folderocr import bookmark_fallback as fallback


def line(text, x, y, width=120, height=12):
    return {
        "text": text,
        "quad": [
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
        ],
    }


def record(lines, size=(612, 792)):
    return {"size_pt": list(size), "lines": lines}


def toc_document():
    """Three-page synthetic manual with a two-level printed TOC."""
    toc_lines = [
        line("TABLE OF CONTENTS", 200, 70, 150),
        line("1.", 60, 180, 14),
        line("GENERAL INFORMATION", 100, 180, 150),
        line("2", 540, 180, 8),
        line("1.1", 60, 210, 22),
        line("Scope", 100, 210, 40),
        line("2", 540, 210, 8),
        line("2.", 60, 240, 14),
        line("MAINTENANCE", 100, 240, 120),
        line("3", 540, 240, 8),
        line("2.1", 60, 270, 22),
        line("Inspection", 100, 270, 60),
        line("3", 540, 270, 8),
    ]
    body_two = [
        line("1. GENERAL INFORMATION", 60, 90, 180),
        line("1.1 Scope", 60, 120, 80),
        line("General description of equipment and operating principles.", 60, 150, 300),
        line("2", 540, 760, 8),
    ]
    body_three = [
        line("2. MAINTENANCE", 60, 90, 140),
        line("2.1 Inspection", 60, 120, 90),
        line("Inspect components regularly during maintenance.", 60, 150, 260),
        line("3", 540, 760, 8),
    ]
    records = [
        record(toc_lines),
        record(body_two),
        record(body_three),
    ]
    features = [
        {"size": [612, 792], "folio": None, "kind": "page"},
        {"size": [612, 792], "folio": 2, "kind": "page"},
        {"size": [612, 792], "folio": 3, "kind": "page"},
    ]
    return records, features


def test_v2_parses_multi_level_printed_toc():
    records, features = toc_document()

    views = v2.page_views(records)
    assert v2.detect_toc_pages(views) == [(1, 0)]
    pages, rows = v2.parse_structured_toc(views)
    assert pages == [(1, 0)]
    assert {(r.ident, r.folio) for r in rows} == {
        ("1", ("int", 2)),
        ("1.1", ("int", 2)),
        ("2", ("int", 3)),
        ("2.1", ("int", 3)),
    }

    outline, method, notes = v2.extract_v2(records, features)
    assert method == "structured_toc"
    assert notes == ["4 TOC rows parsed, 4 resolved", "levels {'1': 3, '2': 2}"]
    assert outline == [
        [1, "Cover", 1],
        [1, "1. GENERAL INFORMATION", 2],
        [2, "1.1 Scope", 2],
        [1, "2. MAINTENANCE", 3],
        [2, "2.1 Inspection", 3],
    ]


def test_fallback_leaves_normal_v2_document_unchanged():
    records, features = toc_document()
    v2_outline, v2_method, v2_notes = v2.extract_v2(records, features)

    result = fallback.extract_fallback(records, features)

    assert result["outline"] == v2_outline
    assert result["method"] == v2_method == "structured_toc"
    assert result["notes"] == v2_notes
    assert result["v2_outline"] == v2_outline
    assert result["v2_method"] == v2_method
    assert result["fallback_applied"] is False
    assert result["diagnostics"] == {}


def foldout_document(foldout_pages=(4, 5, 6)):
    sizes = []
    for page in range(1, 10):
        if page in foldout_pages:
            sizes.append((1000, 1100))
        elif page == 9:
            sizes.append((1224, 792))  # two-page spread, not a foldout
        else:
            sizes.append((612, 792))
    records = [record([], size=size) for size in sizes]
    features = [
        {
            "size": list(size),
            "folio": None,
            "kind": "cover" if page == 1 else "page",
        }
        for page, size in enumerate(sizes, 1)
    ]
    return records, features


def test_foldout_detection_uses_page_geometry_and_skips_spreads():
    records, features = foldout_document((4, 5, 6))

    foldouts, geo = fallback.detect_foldout_pages(records, features)

    assert foldouts == [4, 5, 6]
    assert geo["median_size"] == [612.0, 792.0]
    assert sorted(geo["foldouts"]) == [4, 5, 6]


def test_fallback_applies_foldout_outline_when_gate_is_met():
    records, features = foldout_document((4, 5, 6))

    result = fallback.extract_fallback(records, features)

    assert result["fallback_applied"] is True
    assert result["method"] == "foldout_frontmatter"
    assert result["outline"] == [
        [1, "Front cover", 1],
        [1, "Foldout diagram 4", 4],
        [1, "Foldout diagram 5", 5],
        [1, "Foldout diagram 6", 6],
    ]
    assert "foldout" in result["diagnostics"]
    assert result["v2_method"] == "none"
    assert result["v2_outline"] == []


def test_fallback_gate_requires_three_foldout_pages():
    records, features = foldout_document((4, 5))

    foldouts, _geo = fallback.detect_foldout_pages(records, features)
    assert foldouts == [4, 5]

    result = fallback.extract_fallback(records, features)

    assert result["fallback_applied"] is False
    assert result["method"] == result["v2_method"] == "none"
    assert result["outline"] == []
    assert result["diagnostics"] == {}
