import base64
import json

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from conftest import FakeEngine
from folderocr import assistant, navigation
from folderocr.config import builtin_profiles
from folderocr.layout import bookmark_overview, bookmark_region
from folderocr.web import create_app
from folderocr.worker import process_job


TITLES = [
    "Traction Motor Manual",
    "Maintenance",
    "Bearing Removal",
    "Reassembly",
    "Parts List",
]


def settings(paths, images=False, per_job=1):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.openai.com/v1",
                model="gpt-6.2-sol",
                per_job=per_job,
                images=images,
            )
        ),
    )


def page(title):
    return {
        "size_pt": [300, 400],
        "lines": [
            {"text": title, "quad": [[35, 55], [220, 55], [220, 70], [35, 70]]},
        ],
    }


def proposal(key, title, n, evidence, parent=None):
    return dict(
        id=key,
        parent_id=parent,
        page=n,
        title=title,
        role="section",
        quote=title,
        evidence=evidence,
    )


def response(*items):
    return {
        "status": "completed",
        "output": list(items),
        "usage": {
            "input_tokens": 300,
            "output_tokens": 50,
            "input_tokens_details": {"cached_tokens": 100},
        },
    }


def reply(plan):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": json.dumps(plan)}],
    }


@pytest.mark.parametrize("images", [True, False])
@pytest.mark.parametrize("fail_after_review", [True, False])
def test_sol_inspects_and_revises_bookmarks(
    paths, db, monkeypatch, images, fail_after_review
):
    settings(paths, images)
    seeds = [[1, "Maintenance", 2]]
    # The first draft points Reassembly at the wrong page and cites a different page's evidence.
    good = proposal("bearing", "Bearing Removal", 3, ["E2"], "L1")
    wrong = proposal("refit", "Reassembly", 3, ["E3"], "L1")
    fixed = proposal("refit", "Reassembly", 4, ["E3"], "L1")
    draft = dict(bookmarks=[good, wrong], unresolved=[], reparent=[])
    final = dict(bookmarks=[good, fixed], unresolved=[], reparent=[])
    tools = [
        ("page_map", dict(first=1, count=5, step=1, images=True)),
        ("search_pages", dict(query="Bearing removal", first=2, last=5)),
        ("inspect_pages", dict(pages=[2, 3, 4], images=True)),
        ("inspect_region", dict(page=3, box=[0.05, 0.1, 0.8, 0.3], clockwise=0)),
        ("review_outline", draft),
    ]
    calls = []

    def mock_request(saved, route, payload):
        assert route == "responses"
        assert payload["model"] == "gpt-6.2-sol"
        assert payload["store"] is False
        assert payload["parallel_tool_calls"] is False
        assert payload["text"]["format"]["strict"] is True
        i = len(calls)
        calls.append(route)
        if i:
            items = payload["input"]
            assert any(item.get("encrypted_content") == "opaque-test" for item in items)
            assert items[-1]["call_id"] == items[-2]["call_id"] == f"call-{i - 1}"
            result = items[-1]["output"]
            if images and tools[i - 1][0] in {
                "page_map",
                "inspect_pages",
                "inspect_region",
            }:
                image = result[1]
                assert image["type"] == "input_image"
                assert base64.b64decode(image["image_url"].split(",")[1]).startswith(
                    b"\x89PNG\r\n"
                )
                result = result[0]["text"]
            data = json.loads(result)
            if i == 2:
                assert [row["page"] for row in data["pages"]] == [3]
            if i == 3:
                assert [row["evidence"] for row in data["pages"]] == ["E1", "E2", "E3"]
            if i == 4:
                assert data["region"]["ocr"][0][2] == "Bearing Removal"
            if i == 5:
                assert data["issues"] == [[1, "Reassembly", 3]]
        if i == len(tools):
            if fail_after_review:
                raise ValueError(
                    "Provider rate limit reached (429). Try again shortly."
                )
            return response(reply(final))
        name, args = tools[i]
        return response(
            {
                "id": f"rs_{i}",
                "type": "reasoning",
                "summary": [],
                "encrypted_content": "opaque-test",
            },
            {
                "type": "function_call",
                "call_id": f"call-{i}",
                "name": name,
                "arguments": json.dumps(args),
            },
        )

    monkeypatch.setattr(assistant, "request", mock_request)

    def render_overview(source, pages):
        assert images, "The opt-out must prevent cloud image rendering"
        return bookmark_overview(source, pages)

    def render_region(source, number, box, clockwise):
        assert images, "The opt-out must prevent cloud image rendering"
        return bookmark_region(source, number, box, clockwise)

    with fitz.open() as doc:
        for title in TITLES:
            doc.new_page(width=300, height=400).insert_text((35, 65), title)
        result = navigation.assist(
            paths,
            db,
            {"id": "sol-review"},
            [page(title) for title in TITLES],
            [{} for _ in TITLES],
            seeds,
            overview_for=lambda pages: render_overview(doc, pages),
            region_for=lambda number, box, clockwise: render_region(
                doc, number, box, clockwise
            ),
        )

    assert len(calls) == len(tools) + 1
    assert result["status"] == "applied"
    assert result["outline"][:2] == [*seeds, [2, "Bearing Removal", 3]]
    settled = len(tools) + (not fail_after_review)
    assert result["usage"]["cost"] == pytest.approx(settled * 0.00091)
    assert "opaque-test" not in json.dumps(result)
    if fail_after_review:
        assert result["outline"] == [*seeds, [2, "Bearing Removal", 3]]
        assert "429" in result["message"]
    else:
        assert result["outline"][-1] == [2, "Reassembly", 4]
        assert result["needs_review"] == []


def test_sol_respects_assistant_budget(paths, db, monkeypatch):
    settings(paths, per_job=0.00001)
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args: pytest.fail("Budget must prevent the request"),
    )
    seeds = [[1, "Maintenance", 2]]
    result = navigation.assist(
        paths,
        db,
        {"id": "sol-budget"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        seeds,
    )
    assert result["status"] == "unavailable"
    assert result["outline"] == seeds
    assert result["message"] == "Assistant budget reached"


def test_worker_writes_verified_sol_navigation(paths, monkeypatch):
    settings(paths)
    with fitz.open() as doc:
        for title in TITLES:
            page = doc.new_page(width=300, height=400)
            page.insert_text((35, 65), title)
            page.insert_text(
                (35, 110),
                "Read the workshop instructions before servicing the equipment.",
                fontsize=8,
            )
        original = doc.tobytes()

    def mock_request(saved, route, payload):
        assert route == "responses"
        if payload["input"][-1].get("type") != "function_call_output":
            return response(
                dict(
                    type="function_call",
                    call_id="call_first",
                    name="inspect_pages",
                    arguments=json.dumps({"pages": [2, 3, 4], "images": False}),
                )
            )
        return response(
            reply(
                dict(
                    bookmarks=[
                        proposal("main", TITLES[1], 2, ["E1"]),
                        proposal("bearing", TITLES[2], 3, ["E2"], "main"),
                        proposal("wrong", "Illustration", 4, ["E3"], "main"),
                    ],
                    unresolved=[],
                    reparent=[],
                )
            )
        )

    monkeypatch.setattr(assistant, "request", mock_request)
    app = create_app(paths, background=False)
    profile = builtin_profiles()["smart"].model_copy(update={"auto_layout": False})
    with TestClient(app) as client:
        upload = client.post(
            "/api/upload",
            files={"files": ("manual.pdf", original)},
            data={"profile_options": profile.model_dump_json()},
        )
    assert upload.is_success, upload.text
    key = upload.json()["jobs"][0]["id"]
    process_job(key, paths, engine_factory=FakeEngine)
    job = app.state.service.db.get(key)
    assert job["state"] == "completed"
    with fitz.open(job["outputs"]["pdf"]) as doc:
        assert len(doc) == len(TITLES)
        assert doc.get_toc() == [[1, TITLES[1], 2], [2, TITLES[2], 3]]
        assert TITLES[2] in doc[2].get_text()
