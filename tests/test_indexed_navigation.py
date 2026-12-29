import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from folderocr import assistant, navigation, navigation_survey
from folderocr.config import builtin_profiles
from folderocr.indexed_navigation import (
    Entry,
    IndexedOutline,
    Target,
    lines_for,
    normalize_procedures,
)
from folderocr.web import create_app
from folderocr.worker import process_job


def sheet(*rows):
    lines = [
        dict(text=text, quad=[[x, y], [x + w, y], [x + w, y + 8], [x, y + 8]])
        for y, x, w, text in rows
    ]
    return {"size_pt": [600, 800], "lines": lines}


def test_prefixed_procedure_index_resolves_body_start_and_ignores_continuation():
    pages = [
        sheet((120, 120, 250, "11 - Coupler Assembly"), (740, 280, 30, "11-1")),
        sheet(
            (190, 480, 40, "PAGE #"),
            (215, 70, 40, "11-F"),
            (218, 125, 170, "Inspect Electric Portion"),
            (222, 480, 35, "11-16"),
            (250, 70, 40, "11-G"),
            (252, 125, 180, "Gauge Electric Portion"),
            (255, 480, 35, "11-22"),
        ),
        sheet(
            (160, 70, 40, "11-F"),
            (160, 125, 250, "Inspect Electric Portion (Cont'd)"),
            (740, 280, 35, "11-16"),
        ),
        sheet(
            (160, 70, 40, "11-F"),
            (161, 125, 170, "Inspect Electric Portion"),
            (740, 280, 35, "11-16"),
        ),
        sheet(
            (160, 70, 40, "11-G"),
            (161, 125, 170, "Gauge Electric Portion"),
            (740, 280, 35, "11-22"),
        ),
    ]
    assert navigation.resolve(pages, [{}] * len(pages)) == (
        [],
        [
            [1, "11. Coupler Assembly", 1],
            [2, "Procedure Index", 2],
            [2, "11-F Inspect Electric Portion", 4],
            [2, "11-G Gauge Electric Portion", 5],
        ],
    )


def test_ocr_identifier_correction_does_not_overwrite_another_bookmark():
    original = Entry(1, "11-B", "Check for Leaks in Gasket Sockets", ("11", 6), "11")
    other = Entry(1, "11-E", "Gauge the Coupler Face", ("11", 10), "11")
    data = [
        (2, original.folio, [("11-B", original.title, 0.2, False)], False),
        (3, other.folio, [("11-B", other.title, 0.2, False)], False),
    ]
    rows, options = normalize_procedures([original, other], data)
    plan = IndexedOutline(rows, [("11", "", "Coupler", 1)], options)
    assert plan.outline(plan.local()) == [
        [1, "Coupler", 1],
        [2, "11-B Check for Leaks in Gasket Sockets", 2],
        [2, "11-E Gauge the Coupler Face", 3],
    ]


def test_numbered_contents_links_divider_and_preserves_child_nesting():
    pages = [
        sheet(
            (65, 200, 170, "TABLE OF CONTENTS"),
            (125, 70, 20, "4."),
            (125, 120, 170, "TRACK TEST PROCEDURE"),
            (155, 110, 25, "4.1"),
            (155, 155, 165, "Instrument Setup"),
            (155, 475, 45, "R28-20"),
            (185, 110, 25, "4.2"),
            (185, 155, 165, "Typical Test Run Procedure"),
            (185, 475, 45, "R28-21"),
        ),
        sheet((350, 190, 20, "4."), (350, 225, 185, "TRACK TEST PROCEDURE")),
        sheet(
            (40, 70, 25, "4."),
            (40, 120, 180, "TRACK TEST PROCEDURE"),
            (80, 110, 25, "4.1"),
            (80, 155, 165, "Instrument Setup"),
            (740, 280, 45, "R28-20"),
        ),
        sheet(
            (510, 110, 25, "4.2"),
            (510, 155, 165, "Typical Test Run Procedure"),
            (740, 280, 45, "R28-21"),
        ),
    ]
    assert navigation.resolve(pages, [{}] * len(pages)) == (
        [],
        [
            [1, "Table of Contents", 1],
            [1, "4. TRACK TEST PROCEDURE", 2],
            [2, "4.1 Instrument Setup", 3],
            [2, "4.2 Typical Test Run Procedure", 4],
        ],
    )


def test_release_notice_index_keeps_existing_procedure_navigation():
    pages = [
        sheet(
            (45, 180, 100, "Table of Content"),
            (120, 70, 60, "08.1A-5"),
            (120, 154, 130, "Coupler Inspection"),
            (145, 70, 60, "08.1A-6"),
            (145, 154, 130, "Draft Gear Rebuild"),
            (150, 480, 40, "34-1"),
            (178, 70, 55, "2.1"),
            (178, 154, 130, "Draft Gear Inspection"),
            (178, 480, 40, "34-2"),
        ),
        sheet((80, 160, 180, "Document Release Notice"), (110, 160, 60, "08,1A.5")),
        sheet((80, 160, 180, "Document Release Notice"), (110, 160, 60, "08.1A-6")),
    ]
    _, outline = navigation.resolve(pages, [{}] * len(pages))
    assert outline == [
        [1, "Contents", 1],
        [1, "08.1A-5 - Coupler Inspection", 2],
        [1, "08.1A-6 - Draft Gear Rebuild", 3],
    ]


def test_chapter_survey_rejects_a_contents_row_and_accepts_split_mastheads():
    def chapter(number, title, x=260):
        return lines_for(
            sheet(
                (82, x, 64, "CHAPTER"),
                (82, x + 63, 12, str(number)),
                (105, x, 150, title),
                (128, 140, 28, f"{number}.1."),
                (128, 190, 150, "GENERAL DESCRIPTION"),
            )
        )

    pages = [
        chapter(1, "CARBODY", x=150),
        chapter(1, "CARBODY"),
        chapter(2, "PROPULSION"),
        chapter(3, "DOORS"),
    ]
    assert navigation_survey.chapter_starts(pages, [None] * 4, set()) == [
        ("1", 2, "CARBODY"),
        ("2", 3, "PROPULSION"),
        ("3", 4, "DOORS"),
    ]


def test_inspection_sheet_uses_a_short_title_and_skips_a_mid_operation_fragment():
    page = (
        (70, 160, 300, "CARS & SHOPS WORK MANUAL"),
        (106, 330, 150, "JOB NO. WM 4.4.0"),
    )
    title = lines_for(sheet(*page, (135, 250, 45, "Doors:"), (149, 126, 30, "4.4.1")))
    fragment = lines_for(
        sheet(
            *page,
            (135, 225, 190, "Inspect keepers and open holders"),
            (135, 126, 30, "4.4.3"),
        )
    )
    assert navigation_survey.inspection_page(2, title).title == "Doors"
    assert navigation_survey.inspection_page(3, fragment) is None


def test_smart_bundle_publishes_index_bookmarks_instead_of_filename_links(paths):
    scans = []
    documents = [
        [[(100, 100, "Workshop Manual")]],
        [
            [(120, 120, "11 - Coupler Assembly"), (280, 745, "11-1")],
            [
                (480, 190, "PAGE"),
                (70, 215, "11-F"),
                (125, 215, "Inspect Electric Portion"),
                (480, 215, "11-16"),
                (70, 250, "11-G"),
                (125, 250, "Gauge Electric Portion"),
                (480, 250, "11-22"),
            ],
            [
                (70, 160, "11-F"),
                (125, 160, "Inspect Electric Portion"),
                (280, 745, "11-16"),
            ],
            [
                (70, 160, "11-G"),
                (125, 160, "Gauge Electric Portion"),
                (280, 745, "11-22"),
            ],
        ],
    ]
    for index, pages in enumerate(documents):
        with pymupdf.open() as doc:
            for entries in pages:
                page = doc.new_page(width=600, height=800)
                for x, y, text in entries:
                    page.insert_text((x, y), text)
            scans.append(
                ("files", (f"scan-{index}.pdf", doc.tobytes(), "application/pdf"))
            )
    app = create_app(paths, background=False)
    profile = builtin_profiles()["smart"].model_copy(update={"auto_layout": False})
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/combine",
            files=scans,
            data={
                "name": "Workshop Manual",
                "profile_options": profile.model_dump_json(),
            },
        )
    assert response.status_code == 200, response.text
    job_id = response.json()["jobs"][0]["id"]
    process_job(job_id, paths, "cpu")
    job = app.state.service.db.get(job_id)
    assert job["state"] == "completed"
    with pymupdf.open(job["outputs"]["pdf"]) as doc:
        assert len(doc) == 5
        assert doc.get_toc() == [
            [1, "Cover", 1],
            [1, "11. Coupler Assembly", 2],
            [2, "Procedure Index", 3],
            [2, "11-F Inspect Electric Portion", 4],
            [2, "11-G Gauge Electric Portion", 5],
        ]


def test_assisted_validation_handles_an_unnumbered_approval_bookmark(monkeypatch):
    records = [sheet(), sheet()]
    local = [[1, "Chapter 6 - Charging Check Valve", 2]]
    monkeypatch.setattr(navigation, "process_contents", lambda *_: iter(local))
    accepted, rejected = navigation.validate(
        [{"level": 1, "title": local[0][1], "page": 2}],
        ({}, [], {}, {}),
        records,
        local,
    )
    assert accepted == local
    assert rejected == []


@pytest.mark.parametrize(
    ("mode", "model"), [("local", "qwen3.5:9b"), ("cloud", "deepseek-flash")]
)
def test_provider_selects_only_supplied_destinations_under_the_printed_parent(
    monkeypatch,
    mode,
    model,
):
    row = Entry(2, "11-F", "Inspect Electric Portion", ("11", 16), "11")
    plan = IndexedOutline(
        [row],
        [("11", "", "11. Coupler", 1)],
        [
            [
                Target(4, row.title, row.folio, row.key, 0.3, 39, True),
                Target(5, row.title, row.folio, "", 0.3, 39, True),
            ]
        ],
    )
    images = []

    def fake_complete(*args, **kwargs):
        prompt = args[-1]
        assert (
            "JSON object" in prompt and "11-F" in prompt and "printed_footer" in prompt
        )
        assert kwargs["destination_choices"]
        assert kwargs["image"] == (b"crops" if mode == "local" else None)
        return {
            "content": json.dumps(
                {
                    "destinations": [
                        {"id": 0, "page": 99},
                        {"id": 1, "page": 4},
                        {"id": 0, "page": 4},
                    ]
                }
            )
        }

    def image_for(targets):
        images.append(targets)
        return b"crops"

    monkeypatch.setattr(assistant, "complete", fake_complete)
    result = navigation.assist_indexed(
        None, None, {}, plan, {"mode": mode, "model": model}, lambda: None, image_for
    )
    assert images == ([{4: 0.3, 5: 0.3}] if mode == "local" else [])
    assert result["status"] == "applied"
    assert result["outline"] == [
        [1, "11. Coupler", 1],
        [2, "11-F Inspect Electric Portion", 4],
    ]
