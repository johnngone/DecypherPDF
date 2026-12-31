import json

import pytest

from folderocr import assistant, bookmark_visual, navigation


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


def test_visual_workflow_verifies_printed_chapter_sequence():
    from folderocr.indexed_navigation import lines_for

    titles = ("Installing the Controller", "Testing the Controller", "Servicing the Controller")
    pages = [page((f"Chapter {number}", 240, 62, 120), (title, 205, 88, 190))
             for number, title in zip(("One", "Two", "3"), titles)]
    lines = {n: lines_for(record) for n, record in enumerate(pages, 1)}
    assert [item.heading for item in bookmark_visual.numbered_openers(lines)] == list(titles)
    lines[3] = lines[1]
    assert bookmark_visual.numbered_openers(lines) == []
