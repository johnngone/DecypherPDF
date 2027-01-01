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
