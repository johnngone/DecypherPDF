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


def test_section_index_uses_body_heading_and_resolves_index_contradictions():
    pages = [
        record([line("STREET RAILWAY EQUIPMENT", 200, 120, 200)]),
        record([line("PREFACE", 200, 120, 100)]),
        record(
            [
                line("INDEX", 220, 70, 100),
                line("Section I. Alpha", 120, 160, 180),
                line("Section II. Beta", 120, 190, 180),
                line("Section III. Motor", 120, 220, 180),
                line("Section IV. Control", 120, 250, 180),
            ]
        ),
        record(
            [
                line("Section I Page 1", 300, 25, 140),
                line("ALPHA", 150, 70, 100),
                line("Alpha equipment description and operation.", 50, 140, 300),
            ]
        ),
        record(
            [
                line("Section II Page 1", 290, 25, 150),
                line("BETA", 150, 70, 100),
                line("Beta equipment description and operation.", 50, 140, 300),
            ]
        ),
        record(
            [
                line("Section III Page 1", 290, 25, 160),
                line("WARNING", 150, 45, 80),
                line("GAMMA", 150, 70, 100),
                line("railway motors railway motors railway motors railway motors", 50, 140, 500),
            ]
        ),
        record(
            [
                line("Section IV Page 1", 290, 25, 160),
                line("RAILWAYMOTORS", 150, 70, 220),
                line("railway motors railway motors railway motors railway motors", 50, 140, 500),
            ]
        ),
    ]
    features = [{"kind": "cover" if i == 0 else "page"} for i in range(len(pages))]

    outline = v2.section_index_outline(
        pages, features, v2.page_views(pages)
    )

    assert outline[1] == [1, "Index", 3]
    assert [1, "Alpha", 4] in outline
    assert [1, "Beta", 5] in outline
    # The printed index says Motor for Section III and Control for Section IV,
    # but the body openers say GAMMA and RAILWAY MOTORS.
    assert [1, "Gamma", 6] in outline
    assert [1, "Railway Motors", 7] in outline
    assert [1, "Motor", 6] not in outline
    assert [1, "Control", 7] not in outline
    assert [1, "Warning", 6] not in outline

    # Conservative glued-word split: only one-off very long compound headings
    # whose parts are independently common are split, not legitimate words.
    from collections import Counter

    assert (
        v2._split_glued_heading_word(
            "RAILWAYMOTORS", Counter({"RAILWAYMOTORS": 1, "RAILWAY": 50, "MOTORS": 40})
        )
        == "RAILWAY MOTORS"
    )
    assert (
        v2._split_glued_heading_word(
            "COUNTERSHAFT", Counter({"COUNTERSHAFT": 1, "COUNTER": 50, "SHAFT": 40})
        )
        == "COUNTERSHAFT"
    )
    assert (
        v2._split_glued_heading_word(
            "OVERHAUL", Counter({"OVERHAUL": 1, "OVER": 50, "HAUL": 40})
        )
        == "OVERHAUL"
    )
    assert (
        v2._split_glued_heading_word(
            "TROUBLESHOOTING",
            Counter({"TROUBLESHOOTING": 1, "TROUBLE": 50, "SHOOTING": 40}),
        )
        == "TROUBLESHOOTING"
    )

    # An opener with a series kicker line above the real title.
    assert (
        v2._choose_section_heading(
            ["High-Current Protective Devices", "Line Breakers"], "Line Breakers"
        )
        == "Line Breakers"
    )


def _manual_page(*items, size=(612, 792)):
    return record([line(text, x, y, w) for text, x, y, w in items], size=size)


def test_structured_refinement_ignores_toc_anchors_and_keeps_wrapped_destination():
    pages = [
        record([line("MANUAL", 200, 100, 100)]),
        # A TOC page starting with a PART row must not become a body anchor.
        record([line("PART II - HYDRAULICS 25", 50, 30, 400)]),
        record([line("Some other page", 50, 70, 200)]),
        record([line("PART I - GENERAL", 50, 70, 300)]),
        record([line("PUMP", 60, 70, 80), line("TESTING", 60, 88, 100)]),
        record([line("PUMP TESTING PROCEDURES", 60, 70, 300)]),
        record([line("Some body prose at top", 50, 70, 300)]),
        record([line("PART II - HYDRAULICS", 50, 70, 300)]),
    ]
    features = [{} for _ in pages]
    views = v2.page_views(pages)
    rows = [
        v2.TocRow(2, 0, 0.30, "", "PART I - GENERAL", ("int", 1), 0.1, "PART I - GENERAL"),
        v2.TocRow(2, 0, 0.32, "", "Pump Testing", ("int", 2), 0.1, "Pump Testing"),
        v2.TocRow(2, 0, 0.34, "", "PART II - HYDRAULICS", ("int", 25), 0.1, "PART II - HYDRAULICS"),
    ]
    resolved = [(rows[0], 4), (rows[1], 5), (rows[2], 8)]

    refined = v2._refine_structured_resolution(
        rows, resolved, views, pages, features, {2}
    )

    assert [(row.title, page) for row, page in refined] == [
        ("PART I - GENERAL", 4),
        ("Pump Testing", 5),
        ("PART II - HYDRAULICS", 8),
    ]


def test_structured_refinement_requires_matching_section_identifier():
    pages = [
        record([line("MANUAL", 200, 100, 100)]),
        record([line("TABLE OF CONTENTS", 200, 70, 150)]),
        record([line("PART I - GENERAL", 50, 70, 300)]),
        record(
            [
                line("4.3.1.1.Localisation", 50, 70, 220),
                line("4.3.1.2.Purpose", 50, 100, 160),
            ]
        ),
        record([line("Filler page", 50, 70, 200)]),
        record(
            [
                line("4.3.10.1.Localisation", 50, 260, 240),
                line("4.3.10.2.Purpose", 50, 290, 180),
                line("4.3.10.7.Inhibition flags", 50, 320, 220),
            ]
        ),
        record([line("APPENDIX A", 50, 70, 200)]),
    ]
    features = [{"kind": "cover" if i == 0 else "page"} for i in range(len(pages))]
    views = v2.page_views(pages)

    def row(ident, title, page):
        return v2.TocRow(2, 0, 0.30, ident, title, ("int", page), 0.1, title)

    rows = [
        row("", "PART I - GENERAL", 3),
        row("4.3.1.1", "Localisation", 4),
        row("4.3.1.2", "Purpose", 4),
        # Wrong destination: page 4 has the same generic titles but belongs
        # to section 4.3.1, not 4.3.10.
        row("4.3.10.1", "Localisation", 4),
        row("4.3.10.2", "Purpose", 4),
        # The printed contents list 4.3.9.4, but the body page only carries
        # 4.3.10.7. It must not be cross-linked to the wrong numbered heading.
        row("4.3.9.4", "Inhibition flags", 6),
        row("", "APPENDIX A", 7),
    ]
    resolved = [
        (rows[0], 3),
        (rows[1], 4),
        (rows[2], 4),
        (rows[3], 4),
        (rows[4], 4),
        (rows[5], 6),
        (rows[6], 7),
    ]

    refined = v2._refine_structured_resolution(
        rows, resolved, views, pages, features, {2}
    )

    assert [(r.ident, dest) for r, dest in refined] == [
        ("", 3),
        ("4.3.1.1", 4),
        ("4.3.1.2", 4),
        ("4.3.10.1", 6),
        ("4.3.10.2", 6),
        ("", 7),
    ]


def test_heading_identifier_boundaries_and_separated_wrapped_titles():
    # Digit-leading titles are not section identifiers.
    assert v2._split_heading_ident("5G Networks") == (None, "5G Networks")
    assert v2._split_heading_ident("3D Printing") == (None, "3D Printing")
    assert v2._split_heading_ident("2019 Annual Report") == (None, "2019 Annual Report")
    assert v2._split_heading_ident("4.3.10.1.Localisation") == (
        "4.3.10.1",
        "Localisation",
    )

    spaced = [
        record(
            [
                line("4.3.10.1", 60, 250, 70),
                line("Localisation", 60, 290, 120),
            ]
        )
    ]
    spaced_views = v2.page_views(spaced)
    assert (
        v2._heading_match_on_page(
            "Localisation",
            spaced_views,
            1,
            ident="4.3.10.1",
            max_y=0.92,
            require_ident=True,
        )
        is not None
    )

    digit_title = [
        record(
            [
                line("4.3.10.2", 60, 250, 70),
                line("5G Networks", 60, 290, 120),
            ]
        )
    ]
    assert (
        v2._heading_match_on_page(
            "5G Networks",
            v2.page_views(digit_title),
            1,
            ident="4.3.10.2",
            max_y=0.92,
            require_ident=True,
        )
        is not None
    )


def test_structured_refinement_rescans_unnumbered_caption_and_low_heading():
    pages = [
        record([line("MANUAL", 200, 100, 100)]),
        record([line("TABLE OF CONTENTS", 200, 70, 150)]),
        record([line("PART I - GENERAL", 50, 70, 300)]),
        # Wrong old destination: a caption, not a numbered heading.
        record([line("Localisation of faults", 50, 380, 250)]),
        record([line("Filler page", 50, 70, 200)]),
        record([line("4.3.10.1.Localisation", 50, 70, 240)]),
        # A real numbered heading low on a dense page (below y=0.76).
        record([line("4.3.10.2.Localisation", 50, 630, 240)]),
        # Number and title split over two lines with a larger OCR gap.
        record(
            [
                line("4.3.10.3", 60, 250, 70),
                line("Localisation", 60, 290, 120),
            ]
        ),
        record([line("APPENDIX A", 50, 70, 200)]),
    ]
    features = [{"kind": "cover" if i == 0 else "page"} for i in range(len(pages))]
    views = v2.page_views(pages)

    def row(ident, title, page):
        return v2.TocRow(2, 0, 0.30, ident, title, ("int", page), 0.1, title)

    rows = [
        row("", "PART I - GENERAL", 3),
        row("4.3.10.1", "Localisation", 4),
        row("4.3.10.2", "Localisation", 4),
        row("4.3.10.3", "Localisation", 5),
        row("", "APPENDIX A", 9),
    ]
    resolved = [
        (rows[0], 3),
        (rows[1], 4),
        (rows[2], 4),
        (rows[3], 5),
        (rows[4], 9),
    ]

    refined = v2._refine_structured_resolution(
        rows, resolved, views, pages, features, {2}
    )

    assert [(r.ident, dest) for r, dest in refined] == [
        ("", 3),
        ("4.3.10.1", 6),
        ("4.3.10.2", 7),
        ("4.3.10.3", 8),
        ("", 9),
    ]


def test_overhaul_manual_repairs_missing_chapter_and_section_metadata():
    pages = [
        _manual_page(("OVERHAUL PROCESS MANUAL", 150, 100, 250)),
        _manual_page(("PUBLICATION NOTE", 180, 100, 180)),
        _manual_page(("SAFETY NOTICE", 180, 100, 180)),
        _manual_page(("TABLE OF CONTENTS", 180, 100, 200), ("CHAPTERS 1-13", 180, 130, 150)),
        # Chapter 1: OCR dropped the chapter number on the index page and the
        # folio token on the last row.
        _manual_page(
            ("NEW YORK CITY TRANSIT AUTHORITY", 40, 20, 430),
            ("CHAPTER", 250, 32, 80),
            ("PG. 2 OF 58", 430, 32, 100),
            ("SUB PROCEDURE INDEX", 220, 180, 180),
            ("FOR WABCO TEST VALVE PORTION", 170, 205, 280),
            ("I.", 120, 330, 20),
            ("REMOVAL FROM CAR", 230, 330, 160),
            ("3", 520, 330, 20),
            ("II.", 120, 355, 24),
            ("OVERHAUL", 230, 355, 120),
            ("7", 520, 355, 20),
            ("III.", 120, 380, 26),
            ("SHIPPING", 230, 380, 100),
        ),
        _manual_page(("CHAPTER 1 SECT. I REMOVAL FROM CAR PG. 3 OF 58", 30, 25, 550)),
        _manual_page(("CHAPTER 1 SECT. II OVERHAUL PG. 7 OF 58", 30, 25, 550)),
        _manual_page(("CHAPTER 1 SECT. III SHIPPING PG. 10 OF 58", 30, 25, 550)),
        # Chapter 2: chapter index has a page range row with its roman missing.
        _manual_page(
            ("CHAPTER 2 PG. 1 OF 40", 250, 25, 160),
            ("APPROVAL FOR IMPLEMENTATION", 200, 150, 250),
        ),
        _manual_page(
            ("CHAPTER 2 PG. 2 OF 40", 250, 25, 160),
            ("SUB PROCEDURE INDEX", 220, 180, 180),
            ("FOR WABCO TEST VALVE PORTION", 170, 205, 280),
            ("I.", 120, 330, 20),
            ("REMOVAL FROM CAR", 230, 330, 160),
            ("3", 520, 330, 20),
            ("II.", 120, 355, 24),
            ("OVERHAUL", 230, 355, 120),
            ("7", 520, 355, 20),
            ("ON-CAR STATIC TEST", 230, 380, 160),
            ("10", 520, 380, 20),
        ),
        _manual_page(("CHAPTER 2 SECT. I REMOVAL FROM CAR PG. 3 OF 40", 30, 25, 550)),
        _manual_page(("CHAPTER 2 SECT. II OVERHAUL PG. 7 OF 40", 30, 25, 550)),
        _manual_page(("CHAPTER 2 SECT. III ON-CAR STATIC TEST PG. 10 OF 40", 30, 25, 550)),
        # Chapter 3: index folios are ranges and the index itself is PG. ii.
        _manual_page(
            ("CHAPTER 3 PG. 1 OF 20", 250, 25, 160),
            ("APPROVAL FOR IMPLEMENTATION", 200, 150, 250),
        ),
        _manual_page(
            ("CHAPTER 3 PG. ii OF 20", 250, 25, 160),
            ("SUB PROCEDURE INDEX", 220, 180, 180),
            ("FOR WABCO TEST VALVE PORTION", 170, 205, 280),
            ("Approval Sign Off Page", 230, 250, 220),
            ("Sub Procedure Index Page", 230, 270, 220),
            ("I.", 120, 330, 20),
            ("REMOVAL FROM CAR", 230, 330, 160),
            ("1-5", 520, 330, 30),
            ("II.", 120, 355, 24),
            ("OVERHAUL", 230, 355, 120),
            ("1-45", 520, 355, 40),
        ),
        _manual_page(("CHAPTER 3 SECT. I REMOVAL FROM CAR PG. 1 OF 5", 30, 25, 550)),
        _manual_page(("CHAPTER 3 SECT. II OVERHAUL PG. 1 OF 45", 30, 25, 550)),
    ]
    # Enough PG-folio pages to satisfy the overhaul-manual detector.
    pages += [
        _manual_page((f"PLATE {i} PG. {i} OF 30", 40, 25, 500))
        for i in range(14, 22)
    ]
    features = [{"kind": "cover" if i == 0 else "page"} for i in range(len(pages))]

    outline, method, _notes = v2.extract_v2(pages, features)

    assert method == "overhaul_process_manual"
    assert [1, "Chapter 1 - Test Valve", 5] in outline
    assert [2, "Removal from Car", 6] in outline
    assert [2, "Overhaul", 7] in outline
    assert [2, "Shipping", 8] in outline
    assert [1, "Chapter 2 - Test Valve", 9] in outline
    assert [2, "Removal from Car", 11] in outline
    assert [2, "Overhaul", 12] in outline
    assert [2, "On-Car Static Test", 13] in outline
    assert [1, "Chapter 3 - Test Valve", 14] in outline
    assert [2, "Subprocedure Index", 15] in outline
    assert [2, "Removal from Car", 16] in outline
    assert [2, "Overhaul", 17] in outline


def test_heading_match_prefers_top_heading_over_low_table_label():
    top = record(
        [
            line("ENERGY", 150, 70, 100),
            line("The most straightforward manner in which the data are shown.", 330, 72, 250),
            line("Revenue service test", 50, 220, 160),
            line("prose in the right column", 330, 222, 180),
        ]
    )
    low = record(
        [
            line("Body prose at the top of the page discussing the results.", 50, 70, 400),
            line("II. Revenue service tests", 50, 595, 180),
        ]
    )
    views = v2.page_views([top, low])
    top_hit = v2._heading_match_on_page("Revenue service test", views, 1)
    low_hit = v2._heading_match_on_page("Revenue service test", views, 2)
    assert top_hit is not None and low_hit is not None
    assert top_hit[0] > low_hit[0]
    assert v2._heading_match_on_page("Energy", views, 1) is not None

    # A wrapped heading in the same column must beat a one-line partial match.
    wrapped = record(
        [
            line("PUMP", 60, 70, 60),
            line("TESTING", 60, 86, 80),
        ]
    )
    partial = record([line("PUMP TESTING PROCEDURES", 60, 70, 260)])
    wrapped_views = v2.page_views([wrapped, partial])
    wrapped_hit = v2._heading_match_on_page("PUMP TESTING", wrapped_views, 1)
    partial_hit = v2._heading_match_on_page("PUMP TESTING", wrapped_views, 2)
    assert wrapped_hit is not None and partial_hit is not None
    assert wrapped_hit[0] > partial_hit[0]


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


def test_unnumbered_printed_toc_keeps_indentation_hierarchy():
    toc_page = record(
        [
            line("TABLE OF CONTENTS", 200, 60, 150),
            line("PART ONE", 50, 120, 80),
            line("2", 540, 120, 8),
            line("Alpha", 70, 140, 40),
            line("2", 540, 140, 8),
            line("One", 90, 160, 30),
            line("2", 540, 160, 8),
            line("Beta", 70, 180, 40),
            line("3", 540, 180, 8),
            line("PART TWO", 50, 200, 80),
            line("4", 540, 200, 8),
            line("Gamma", 70, 220, 50),
            line("4", 540, 220, 8),
        ]
    )
    records = [
        toc_page,
        record(
            [
                line("PART ONE", 60, 70, 100),
                line("Alpha", 60, 100, 60),
                line("One", 60, 130, 40),
            ]
        ),
        record([line("Beta", 60, 70, 60)]),
        record(
            [
                line("PART TWO", 60, 70, 100),
                line("Gamma", 60, 100, 70),
            ]
        ),
    ]
    features = [
        {"size": [612, 792], "folio": None, "kind": "page"},
        {"size": [612, 792], "folio": 2, "kind": "page"},
        {"size": [612, 792], "folio": 3, "kind": "page"},
        {"size": [612, 792], "folio": 4, "kind": "page"},
    ]
    structured = v2.extract_structured({"records": records, "features": features})
    assert structured is not None
    assert structured["outline"] == [
        [1, "Cover", 1],
        [1, "PART ONE", 2],
        [2, "Alpha", 2],
        [3, "One", 2],
        [2, "Beta", 3],
        [1, "PART TWO", 4],
        [2, "Gamma", 4],
    ]
    # Numbered/digit-led titles are not misread as section identifiers.
    assert v2._split_heading_ident("2.4.l.2 Auxiliary Mode") == (
        "2.4.1.2",
        "Auxiliary Mode",
    )
    assert v2._split_heading_ident("5G Networks") == (None, "5G Networks")


def test_runin_numbered_heading_repairs_off_by_one_toc_page():
    rows = [
        v2.TocRow(2, 0, 0.2, "2.4.2", "GTO Thyristor Stack", ("composite", "2", 10), 0.2, ""),
    ]
    pages = [
        record([line("Cover", 100, 100, 80)]),
        record([line("2.4.2 GTO Thyristor Stack", 60, 300, 200)]),
        record(
            [
                line("The GTO thyristor stack is described in the following prose.", 60, 200, 400),
                line("Other body text continues here without the section heading.", 60, 230, 400),
            ]
        ),
    ]
    views = v2.page_views(pages)
    repaired = v2._repair_structured_destinations(
        [(rows[0], 3)], views, len(pages), set()
    )
    assert repaired[0][1] == 2
    assert v2._runin_heading_prefix(
        "2.4.3.1 High Voltage Divider Network. The high voltage divider"
    ) == "2.4.3.1 High Voltage Divider Network"


def _spread_record(lines):
    return record([line(text, x, y, width) for text, x, y, width in lines], size=(1200, 800))


def test_spread_headings_suppress_repeated_mastheads_and_fullwidth_duplicates():
    pages = [
        _spread_record(
            [
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 50, 70, 260),
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 650, 70, 260),
            ]
        ),
        _spread_record(
            [
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 50, 70, 260),
                ("WILSON TROLLEY CATCHER PARTS", 80, 140, 220),
                ("ELECTRIC SER\uff36ICE SUPPLIES COMPANY", 650, 70, 260),
                ("THE KNUTSON TROLLEY RETRIEVER", 650, 140, 240),
            ]
        ),
        _spread_record(
            [
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 50, 70, 260),
                ("KNUTSON RETRIEVER PARTS", 80, 140, 220),
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 650, 70, 260),
                ("KNUTSON RETRIEVER PARTS", 650, 140, 220),
            ]
        ),
        _spread_record(
            [
                ("ELECTRIC SERVICE", 50, 70, 120),
                ("SUPPLIES COMPANY", 50, 82, 150),
                ("THE PEERLESS TROLLEY RETRIEVER", 80, 140, 240),
                ("ELECTRIC SERVICE SUPPLIES COMPANY", 650, 70, 260),
                ("PEERLESS RETRIEVER PARTS", 650, 140, 200),
            ]
        ),
    ]
    features = [{"kind": "cover" if i == 0 else "page"} for i in range(len(pages))]
    outline = v2.spread_heading_outline(pages, features, v2.page_views(pages))
    titles = [row[1] for row in outline]
    assert "Cover" in titles
    assert not any("Supplies Company" in t or "SUPPLIES COMPANY" in t for t in titles)
    assert "The Knutson Trolley Retriever" in titles
    assert "The Peerless Trolley Retriever" in titles
    assert titles.count("Knutson Retriever Parts") == 1


def test_printed_indentation_ignores_page_margin_shift_and_tiny_outliers():
    # Page 2 and page 3 have different left margins; that is not a hierarchy.
    shifted = [
        v2.TocRow(2, 0, 0.20, "", f"Page two entry {i}", ("int", i + 2), 0.154, "")
        for i in range(5)
    ] + [
        v2.TocRow(3, 0, 0.20, "", f"Page three entry {i}", ("int", i + 7), 0.168, "")
        for i in range(4)
    ]
    assert v2._indent_levels(shifted) == {}

    # Four stray far-left OCR rows among 29 normal rows must not make every
    # normal entry look like a level-2 child.
    outlier = [
        v2.TocRow(2, 0, 0.2, "", f"OCR shifted {i}", ("int", i + 1), 0.118, "")
        for i in range(4)
    ] + [
        v2.TocRow(2, 0, 0.2, "", f"Normal chapter {i}", ("int", i + 5), 0.154, "")
        for i in range(29)
    ]
    assert v2._indent_levels(outlier) == {}

    # A genuine two-level TOC still yields nested levels.
    real = [
        v2.TocRow(2, 0, 0.2, "", "Description", ("int", 3), 0.177, ""),
        v2.TocRow(2, 0, 0.2, "", "Operation", ("int", 11), 0.176, ""),
    ] + [
        v2.TocRow(2, 0, 0.2, "", f"Sub entry {i}", ("int", i + 12), 0.202, "")
        for i in range(5)
    ]
    levels = v2._indent_levels(real)
    assert levels[0] == levels[1] == 1
    assert all(levels[i] == 2 for i in range(2, len(real)))

    # A continuation page containing only child/grandchild columns keeps the
    # levels of the shared ladder instead of restarting at level 1.
    cont = [
        v2.TocRow(2, 0, 0.2, "", f"Root {i}", ("int", 2), 0.10, "")
        for i in range(2)
    ] + [
        v2.TocRow(2, 0, 0.2, "", f"Child {i}", ("int", 2), 0.14, "")
        for i in range(3)
    ] + [
        v2.TocRow(3, 0, 0.2, "", f"Cont child {i}", ("int", 3), 0.14, "")
        for i in range(2)
    ] + [
        v2.TocRow(3, 0, 0.2, "", f"Grandchild {i}", ("int", 3), 0.18, "")
        for i in range(2)
    ]
    cont_levels = v2._indent_levels(cont)
    assert all(cont_levels[i] == 1 for i in range(2))
    assert all(cont_levels[i] == 2 for i in range(2, 7))
    assert all(cont_levels[i] == 3 for i in range(7, 9))

    # A shifted continuation page with the same two columns keeps levels 1/2.
    shifted_cols = (
        [v2.TocRow(2, 0, 0.2, "", f"Root {i}", ("int", 2), 0.10, "") for i in range(2)]
        + [v2.TocRow(2, 0, 0.2, "", f"Child {i}", ("int", 2), 0.115, "") for i in range(3)]
        + [v2.TocRow(3, 0, 0.2, "", f"Root {i}", ("int", 3), 0.15, "") for i in range(2)]
        + [v2.TocRow(3, 0, 0.2, "", f"Child {i}", ("int", 3), 0.165, "") for i in range(3)]
    )
    shifted_levels = v2._indent_levels(shifted_cols)
    assert all(shifted_levels[i] == 1 for i in (0, 1, 5, 6))
    assert all(shifted_levels[i] == 2 for i in (2, 3, 4, 7, 8, 9))

    # Two top-level rows among many children remain a valid top level.
    small_top = (
        [v2.TocRow(2, 0, 0.2, "", f"Chapter {i}", ("int", i), 0.10, "") for i in range(2)]
        + [v2.TocRow(2, 0, 0.2, "", f"Child {i}", ("int", i + 3), 0.14, "") for i in range(16)]
    )
    small_levels = v2._indent_levels(small_top)
    assert all(small_levels[i] == 1 for i in range(2))
    assert all(small_levels[i] == 2 for i in range(2, 18))

    # A single far-left stray row in a four-row group is ignored.
    assert v2._indent_levels(
        [
            v2.TocRow(2, 0, 0.2, "", "Stray", ("int", 1), 0.10, ""),
            v2.TocRow(2, 0, 0.2, "", "A", ("int", 1), 0.14, ""),
            v2.TocRow(2, 0, 0.2, "", "B", ("int", 1), 0.14, ""),
            v2.TocRow(2, 0, 0.2, "", "C", ("int", 1), 0.14, ""),
        ]
    ) == {}

    # A far-right singleton outlier does not invent an extra level.
    right_outlier = [
        v2.TocRow(2, 0, 0.2, "", f"R{i}", ("int", 1), 0.10, "")
        for i in range(2)
    ] + [
        v2.TocRow(2, 0, 0.2, "", f"C{i}", ("int", 1), 0.14, "")
        for i in range(3)
    ] + [v2.TocRow(2, 0, 0.2, "", "Stray right", ("int", 1), 0.20, "")]
    assert set(v2._indent_levels(right_outlier).values()) <= {1, 2}


def test_spread_headings_skip_index_half_and_keep_all_valve_siblings():
    pages = [
        record([line("COVER", 150, 100, 100)]),
        _spread_record(
            [
                ("INDEX", 30, 70, 60),
                ("MAGNET VALVE VOLTAGE", 80, 110, 200),
                ('"A-1\' TYPE MAGNET VALVES', 650, 70, 220),
            ]
        ),
        _spread_record(
            [
                ('"B-1\' TYPE MAGNET VALVES', 40, 70, 200),
                ('"C-3" TYPE MAGNET VALVES', 650, 70, 200),
            ]
        ),
        _spread_record([('"D-3" TYPE MAGNET VALVES', 40, 70, 200)]),
    ]
    features = [{"kind": "cover"}] + [{"kind": "page"} for _ in range(3)]
    outline = v2.spread_heading_outline(pages, features, v2.page_views(pages))
    titles = [row[1] for row in outline]
    assert titles == [
        "Cover",
        '"A-1\' Type Magnet Valves',
        '"B-1\' Type Magnet Valves',
        '"C-3" Type Magnet Valves',
        '"D-3" Type Magnet Valves',
    ]
    assert all(row[0] == 1 for row in outline)


def test_local_destination_repair_keeps_title_exact_page():
    pages = [
        record([line("Cover", 100, 100, 80)]),
        record([line("2.4.2 GTO Thyristor Stack", 80, 120, 220)]),
        record([line("Filler page", 80, 100, 100)]),
        record([line("GTO Thyristor Stack", 80, 400, 200)]),
        record([line("Filler page", 80, 100, 100)]),
    ]
    views = v2.page_views(pages)
    row = v2.TocRow(1, 0, 0.1, "2.4.2", "GTO Thyristor Stack", ("int", 4), 0.1, "")
    repaired = v2._repair_structured_destinations(
        [(row, 4)], views, len(pages), set()
    )
    assert repaired[0][1] == 4


def test_major_headings_keep_first_prologue_and_spread_right_half():
    pages = [record([line("TITLE", 200, 100, 100)])]
    for p in range(2, 41):
        lines = []
        if p == 2:
            lines.append(line("PROLOGUE", 250, 90, 120))
        elif 3 <= p <= 7:
            # running header on multiple pages
            lines.append(line("PROLOGUE", 60, 20, 90))
            lines.append(line(f"Body text for page {p}.", 80, 200, 300))
        elif p == 10:
            lines.append(line("PART I", 250, 90, 80))
            lines.append(line("Body text for page 10.", 80, 200, 300))
        elif p in (20, 30):
            lines.append(line("REFERENCES", 250, 90, 120))
            lines.append(line(f"Body text for page {p}.", 80, 200, 300))
        elif p == 40:
            lines.append(line("APPENDIX A", 250, 90, 120))
            lines.append(line("Body text for page 40.", 80, 200, 300))
        else:
            lines.append(line(f"Plain page {p}", 80, 200, 200))
        pages.append(record(lines))
    features = [{"kind": "cover"}] + [{"kind": "page"} for _ in pages[1:]]
    outline = v2.major_heading_outline(pages, features, v2.page_views(pages))
    assert [1, "PROLOGUE", 2] in outline
    assert [1, "PART I", 10] in outline
    assert [1, "REFERENCES", 20] in outline
    assert [1, "REFERENCES", 30] in outline
    assert all(row[2] != p for row in outline for p in range(3, 8))

    # A spread whose left half is CONTENTS keeps a major heading in the right half.
    spread_pages = [
        record([line("COVER", 150, 100, 100)], size=(1200, 800)),
        record(
            [
                line("CONTENTS", 50, 80, 100),
                line("PART ONE", 680, 90, 120),
            ],
            size=(1200, 800),
        ),
        record([line("APPENDIX A", 100, 90, 130)], size=(1200, 800)),
    ]
    spread_features = [{"kind": "cover"}, {"kind": "page"}, {"kind": "page"}]
    spread = v2.major_heading_outline(
        spread_pages, spread_features, v2.page_views(spread_pages)
    )
    assert [1, "PART ONE", 2] in spread
    assert [1, "APPENDIX A", 3] in spread


def test_extract_v2_returns_structured_toc_indented_for_anchored_unnumbered_toc():
    toc_items = [
        ("PART ONE", 50, 2),
        ("Alpha", 70, 2),
        ("Beta", 70, 2),
        ("Gamma", 70, 4),
        ("Delta", 70, 3),
        ("Epsilon", 70, 4),
        ("Zeta", 70, 4),
        ("Eta", 70, 5),
        ("Theta", 70, 5),
        ("Iota", 70, 6),
        ("APPENDIX A", 50, 7),
    ]
    toc_lines = [line("TABLE OF CONTENTS", 200, 50, 150)]
    y = 100
    for title, x, folio in toc_items:
        toc_lines.append(line(title, x, y, max(30, len(title) * 7)))
        toc_lines.append(line(str(folio), 540, y, 8))
        y += 22
    pages = [record(toc_lines)]
    per_page = {
        2: ["PART ONE", "Alpha", "Beta"],
        3: ["Delta"],
        4: ["Gamma", "Epsilon", "Zeta"],
        5: ["Eta", "Theta"],
        6: ["Iota"],
        7: ["APPENDIX A"],
    }
    for page in range(2, 8):
        lines = []
        for i, title in enumerate(per_page[page]):
            lines.append(line(title if title in {"PART ONE", "APPENDIX A"} else title.upper(), 60, 70 + i * 30, 220))
        pages.append(record(lines))
    features = [
        {"size": [612, 792], "folio": None, "kind": "cover"}
    ] + [
        {"size": [612, 792], "folio": page, "kind": "page"}
        for page in range(2, 8)
    ]
    outline, method, notes = v2.extract_v2(pages, features)
    assert method == "structured_toc_indented"
    assert len(outline) == 12
    assert outline[:4] == [
        [1, "Cover", 1],
        [1, "PART ONE", 2],
        [2, "Alpha", 2],
        [2, "Beta", 2],
    ]
    assert outline[-1] == [1, "APPENDIX A", 7]
    # Printed order is kept: Gamma's later page precedes Delta's earlier page.
    titles = [row[1] for row in outline]
    assert titles.index("Gamma") < titles.index("Delta")
    assert any("indented printed TOC" in note for note in notes)


def test_bare_tables_in_body_does_not_hide_major_heading_or_label_list_page():
    body_page = record(
        [
            line("PART II — TEST DATA REPORT", 200, 50, 220),
            line("ENERGY", 60, 85, 60),
            line("tables", 300, 190, 40),
            line("The body text mentions tables during the discussion.", 60, 240, 320),
        ]
    )
    list_page = record(
        [
            line("TABLES", 240, 50, 80),
            line("Table 1 Scope ..... 5", 60, 100, 180),
            line("Table 2 Results ..... 9", 60, 120, 180),
        ]
    )
    assert v2.toc_label(v2.page_views([body_page])[0][0]) is None
    assert v2.toc_label(v2.page_views([list_page])[0][0]) == "list"

    # Even a bare list word in the top margin is not enough without list rows.
    top_word_page = record(
        [line("TABLES", 240, 50, 80), line("PART II — TEST DATA REPORT", 200, 100, 220)]
    )
    assert v2.toc_label(v2.page_views([top_word_page])[0][0]) is None

    # Numeric data rows with a top TABLES heading are not a list of tables.
    data_page = record(
        [
            line("TABLES", 240, 50, 80),
            line("Item", 60, 100, 40),
            line("100", 300, 100, 30),
            line("200", 520, 100, 30),
            line("300", 590, 100, 30),
            line("Other", 60, 120, 50),
            line("400", 300, 120, 30),
            line("500", 520, 120, 30),
            line("600", 590, 120, 30),
        ]
    )
    assert v2.toc_label(v2.page_views([data_page])[0][0]) is None
    pages = [record([line("COVER", 200, 60, 80)]), body_page, record([
        line("APPENDIX A", 200, 60, 120),
        line("Body text for appendix A.", 60, 150, 200),
    ])]
    major = v2.major_heading_outline(
        pages,
        [{"kind": "cover"}, {"kind": "page"}, {"kind": "page"}],
        v2.page_views(pages),
    )
    assert [1, "PART II — TEST DATA REPORT", 2] in major


def test_standalone_heading_checks_later_spread_view():
    page = _spread_record(
        [
            ("Power", 50, 200, 40),
            ("is", 92, 200, 20),
            ("discussed", 114, 200, 60),
            ("in", 176, 200, 20),
            ("detail", 198, 200, 40),
            ("Power", 650, 200, 50),
        ]
    )
    views = v2.page_views([page])
    hit = v2._standalone_heading_hit("Power", views, 1, max_y=0.5)
    assert hit is not None
    assert hit[2] == "Power"


def test_same_folio_anchor_prefers_standalone_heading_over_prose():
    pages = [
        record([line("COVER", 200, 60, 80)]),
        record(
            [
                line("PART II — TEST DATA REPORT", 200, 50, 220),
                line("ENERGY", 60, 85, 60),
                line("Body text describing the energy measurements.", 60, 250, 280),
            ]
        ),
        record([line("Filler page with no section heading.", 60, 200, 280)]),
        record(
            [
                line("The", 60, 350, 20),
                line("energy", 84, 350, 35),
                line("figures", 124, 350, 40),
                line("are", 170, 350, 20),
                line("collected", 195, 350, 55),
                line("during", 255, 350, 45),
                line("each", 305, 350, 30),
                line("run.", 340, 350, 25),
            ]
        ),
        record(
            [
                line("APPENDIX A", 200, 50, 120),
                line("Appendix body.", 60, 150, 120),
            ]
        ),
    ]
    rows = [
        v2.TocRow(1, 0, 0.1, "", "TEST DATA REPORT", ("int", 11), 0.08, ""),
        v2.TocRow(1, 0, 0.1, "", "Energy", ("int", 11), 0.08, ""),
        v2.TocRow(1, 0, 0.1, "", "APPENDIX A", ("int", 20), 0.08, ""),
    ]
    refined = v2._refine_structured_resolution(
        rows,
        [(rows[0], 2), (rows[1], 4), (rows[2], 5)],
        v2.page_views(pages),
        pages,
        [{"kind": "cover"}, {"kind": "page"}, {"kind": "page"}, {"kind": "page"}, {"kind": "page"}],
        set(),
    )
    assert [(row.title, page) for row, page in refined] == [
        ("TEST DATA REPORT", 2),
        ("Energy", 2),
        ("APPENDIX A", 5),
    ]


def test_trusted_tree_keeps_printed_parents_repeated_titles_and_unresolved_parent():
    def row(title, page):
        return v2.TocRow(1, 0, 0.1, "", title, ("int", page), 0.1, "")

    rows = [
        row("PART ONE", 2),
        row("Alpha", 2),
        row("Late child", 5),
        row("Beta", 3),
        row("Duplicate", 4),
        row("Gamma", 3),
        row("Dup", 5),
        row("Dup", 5),
        row("Missing parent", 6),
        row("Orphan child", 7),
    ]
    hierarchy = {}
    for i, (level, parent) in enumerate(
        [
            (1, None),
            (2, 0),
            (3, 1),
            (2, 0),
            (2, 0),
            (2, 0),
            (3, 3),
            (3, 5),
            (2, 0),
            (3, 8),
        ]
    ):
        hierarchy[id(rows[i])] = {
            "row_id": i,
            "level": level,
            "source": "indent",
            "parent_id": parent,
            "parent_title": rows[parent].title if parent is not None else None,
        }
    resolved = [(rows[i], rows[i].folio[1]) for i in (0, 1, 2, 3, 4, 5, 6, 7, 9)]
    ids = []
    outline = v2.build_outline(
        resolved,
        hierarchy=hierarchy,
        trusted_tree=True,
        row_ids_out=ids,
    )
    assert outline == [
        [1, "Cover", 1],
        [1, "PART ONE", 2],
        [2, "Alpha", 2],
        [3, "Late child", 5],
        [2, "Beta", 3],
        [3, "Dup", 5],
        [2, "Duplicate", 4],
        [2, "Gamma", 3],
        [3, "Dup", 5],
        [2, "Orphan child", 7],
    ]
    assert ids == [None, 0, 1, 2, 3, 6, 4, 5, 7, 9]


def test_four_page_repeated_section_title_is_not_treated_as_masthead():
    pages = [
        _spread_record([("GENERAL INFORMATION", 60, 70, 220)]),
        _spread_record([("GENERAL INFORMATION", 60, 70, 220)]),
        _spread_record([("OTHER TOPIC", 60, 70, 180)]),
        _spread_record([("ANOTHER TOPIC", 60, 70, 180)]),
    ]
    rows = [
        (p, [(0, merged)]) for p, merged in enumerate(
            [v2.merged_view_rows(v, y_max=0.3) for pviews in v2.page_views(pages) for v in pviews[:1]], 1
        )
    ]
    banners = v2._spread_banner_keys(rows)
    assert "generalinformation" not in banners
