import json

import pytest

from folderocr import assistant, bookmark_structure, bookmark_visual, navigation
from folderocr.bookmark_drawings import Drawing


@pytest.mark.parametrize(
    ("mode", "images"), [("local", False), ("cloud", False), ("cloud", True)]
)
def test_visual_drawing_requires_a_real_candidate_and_matching_sheet(
    monkeypatch, mode, images
):
    plan = (
        [[1, "Table of Contents", 1]],
        [
            (Drawing(5, "Table of Lamps", False), 2, False, [2, 3]),
            (Drawing(6, "Switch Panel", False), 4, True, [4]),
        ],
    )
    records = [{"size_pt": [600, 800], "lines": []} for _ in range(4)]
    local = [[1, "Table of Contents", 1], [1, "6. Switch Panel", 4]]
    rendered = []

    def render(pages):
        rendered.append(pages)
        return b"crops"

    def complete(*args, **kwargs):
        expect_image = mode == "local" or images
        assert kwargs["image"] == (b"crops" if expect_image else None)
        return {
            "content": json.dumps(
                {
                    "blocks": [
                        {"page": 99, "sheet": "5-1", "title": "Table of Lamps"},
                        {"page": 2, "sheet": "4-1", "title": "Table of Lamps"},
                        {"page": 3, "sheet": "5-1", "title": "Table of Lamps"},
                    ],
                }
            ),
        }

    monkeypatch.setattr(assistant, "complete", complete)
    result = navigation.assist_drawings(
        None,
        None,
        {},
        records,
        plan,
        local,
        {"mode": mode, "images": images},
        lambda: None,
        render,
    )
    assert bool(rendered) == (mode == "local" or images)
    assert result["outline"] == [local[0], [1, "5. Table of Lamps", 3], local[1]]


def page(*printed):
    return {
        "size_pt": [600, 800],
        "lines": [
            {"text": text, "quad": [[x, y], [x + w, y], [x + w, y + 8], [x, y + 8]]}
            for text, x, y, w in printed
        ],
    }


@pytest.mark.parametrize(
    ("masthead", "label"),
    [
        ("Table of Contents", "Table of Contents"),
        ("Index to Preliminary Instructions", "Index"),
    ],
)
def test_local_contents_keeps_same_page_headings_and_is_preserved_by_assist(
    monkeypatch, masthead, label
):
    subjects = [
        "Introduction",
        "Preliminary Inspection",
        "Motor Removal",
        "Maintenance",
        "1. Inspect Components",
        "2. Gauge Assembly",
        "References",
    ]
    printed = [1, 1, 2, 3, 3, 4, 5]
    table = [(masthead, 235, 65, 132)]
    for i, (title, number) in enumerate(zip(subjects, printed)):
        y = 110 + i * 38
        table += [(title, 90 if i in (4, 5) else 70, y, 160), (str(number), 510, y, 10)]
    records = [
        page(*table),
        page(
            (subjects[0], 70, 110, 110),
            (subjects[1], 70, 650, 120),
            ("Page 1", 260, 753, 40),
        ),
        page((subjects[2], 72, 140, 120), ("Page 2", 260, 753, 40)),
        page(
            (subjects[3], 74, 100, 112),
            (subjects[4], 74, 150, 128),
            ("Page 3", 260, 753, 40),
        ),
        page((subjects[5], 74, 646, 115), ("Page 4", 260, 753, 40)),
        page((subjects[6], 74, 100, 75), ("Page 5", 260, 753, 40)),
    ]
    _, outline = navigation.resolve(records, [{}] * len(records))
    assert outline == [
        [1, label, 1],
        [1, "Introduction", 2],
        [1, "Preliminary Inspection", 2],
        [1, "Motor Removal", 3],
        [1, "Maintenance", 4],
        [2, "1. Inspect Components", 4],
        [2, "2. Gauge Assembly", 5],
        [1, "References", 6],
    ]
    monkeypatch.setattr(
        assistant, "load", lambda _: {"config": {"mode": "local", "automatic": True}}
    )

    def unexpected_request(*args, **kwargs):
        pytest.fail("An established printed outline should skip AI review")

    monkeypatch.setattr(assistant, "complete", unexpected_request)
    assert (
        navigation.assist(None, None, {}, records, [{}] * len(records), outline) is None
    )


def test_visual_survey_cannot_promote_an_extra_heading_above_existing_children(
    monkeypatch,
):
    local = [[1, "Instructions on the Air Brake", 3], [2, "The Triple Valve", 5]]
    candidate = bookmark_structure.Heading(4, "The Main Reservoir", 0.17, "heading")
    monkeypatch.setattr(
        bookmark_structure, "heading_survey", lambda *_: ([candidate], [], [], True)
    )
    monkeypatch.setattr(
        assistant,
        "complete",
        lambda *args, **kwargs: {"content": '{"headings":[{"id":0,"kind":"section"}]}'},
    )

    def outline(records, features, selected=()):
        if not selected:
            return local
        assert selected[0].kind == "heading"
        return [local[0], [2, selected[0].text, selected[0].page], local[1]]

    monkeypatch.setattr(bookmark_structure, "heading_outline", outline)
    result = navigation.survey_headings(
        None,
        None,
        {},
        [{}] * 5,
        [{}] * 5,
        local,
        {"mode": "local"},
        lambda: None,
        None,
    )
    assert result["outline"] == [
        [1, "Instructions on the Air Brake", 3],
        [2, "The Main Reservoir", 4],
        [2, "The Triple Valve", 5],
    ]


@pytest.mark.parametrize("mode,images", [("local", False), ("cloud", False), ("cloud", True)])
def test_shared_agent_uses_tools_and_vision_without_contents(paths, db, monkeypatch, mode, images):
    records = [
        page(("Sample Pump Manual", 200, 100, 200)),
        page(("Pump Disassembly", 70, 100, 160)),
        page(("Replacing the Shaft Seal", 70, 140, 150)),
        page(),
        page(),
        page(("Periodic Inspection", 70, 100, 170)),
    ]
    url, model = (
        ("http://localhost:11434/v1", "qwen3.5:9b")
        if mode == "local"
        else ("https://api.deepseek.com/v1", "deepseek-flash")
    )
    monkeypatch.setattr(
        assistant,
        "load",
        lambda _: {
            "config": {
                "mode": mode,
                "images": images,
                "allow_http": mode == "local",
                "automatic": True,
                "url": url,
                "model": model,
            }
        },
    )
    rendered = []
    calls = []

    def render(pages):
        rendered.append(list(pages))
        return b"labeled scans"

    plan = {
        "decision": "generate",
        "bookmarks": [
            {
                "id": "main",
                "parent_id": None,
                "page": 2,
                "title": "Pump Disassembly",
                "role": "section",
                "quote": "Pump Disassembly",
                "evidence": ["E2"],
            },
            {
                "id": "seal",
                "parent_id": "main",
                "page": 3,
                "title": "Replacing the Shaft Seal",
                "role": "subsection",
                "quote": "Replacing the Shaft Seal",
                "evidence": ["E3"],
            },
        ],
        "unresolved": [],
        "reparent": [],
    }

    def provider(saved, route, payload):
        assert route == "chat/completions"
        calls.append(payload)
        if len(calls) == 1:
            assert payload["tools"]
            assert payload["messages"][0]["role"] == "system"
            start = json.loads(payload["messages"][1]["content"])
            assert start["image_sharing"] == (mode == "local" or images)
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [1, 2, 3, 4], "images": True}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        image_sent = any(
            isinstance(message.get("content"), list)
            and any(part.get("type") == "image_url" for part in message["content"])
            for message in payload["messages"]
        )
        assert bool(rendered) == (mode == "local" or images) == image_sent
        if mode == "local" or images:
            assert rendered == [[1, 2, 3, 4]]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(plan),
                        "tool_calls": [],
                    }
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
        }

    monkeypatch.setattr(assistant, "request", provider)
    result = navigation.assist(
        paths, db, {"id": f"shared-{mode}-{images}"},
        records, [{}] * len(records), [], overview_for=render,
    )
    assert result["status"] == "applied"
    assert result["outline"] == [
        [1, "Pump Disassembly", 2],
        [2, "Replacing the Shaft Seal", 3],
    ]
    assert len(calls) == 2


def test_visual_workflow_starts_at_drawing_with_matching_masthead():
    masthead = "TYPE J-4 BRAKE VALVE"
    proposal = bookmark_visual.Landmark(3, "section", masthead, masthead)
    cues = {2: [(0.12, masthead)], 3: [(0.16, masthead)]}
    lines = {2: [masthead] * 12, 3: [masthead] * 45}
    assert bookmark_visual.earlier_drawing(proposal, cues, lines).page == 2
    cues[2] = [(0.12, "TYPE J-3 BRAKE VALVE")]
    assert bookmark_visual.earlier_drawing(proposal, cues, lines).page == 3


def test_visual_workflow_uses_first_title_instead_of_a_repeated_masthead():
    title = "Parts of the Type J Brake Valve"
    pages = [page((title, 180, y, 200)) for y in (110, 80, 80, 460)]
    lines = {n: bookmark_visual.lines_for(record) for n, record in enumerate(pages, 1)}
    header = bookmark_visual.Landmark(3, "section", title, title)
    assert bookmark_visual.remove_running_heading(header, lines).page == 1
    subheading = bookmark_visual.Landmark(4, "subsection", title, title)
    assert bookmark_visual.remove_running_heading(subheading, lines) == subheading


def test_visual_workflow_verifies_printed_chapter_sequence():
    titles = ("Installing the Controller", "Testing the Controller", "Servicing the Controller")
    pages = [page((f"Chapter {number}", 240, 62, 120), (title, 205, 88, 190))
             for number, title in zip(("One", "Two", "3"), titles)]
    lines = {n: bookmark_visual.lines_for(record) for n, record in enumerate(pages, 1)}
    assert [item.heading for item in bookmark_visual.numbered_openers(lines)] == list(titles)
    lines[3] = lines[1]
    assert bookmark_visual.numbered_openers(lines) == []
