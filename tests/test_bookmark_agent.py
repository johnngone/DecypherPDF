import base64
import json

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from conftest import FakeEngine, make_pdf
from folderocr import assistant, navigation
from folderocr.config import builtin_profiles
from folderocr.files import fingerprint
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


def test_failed_bookmark_request_refunds_its_spending_reservation(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.deepseek.com",
                model="deepseek-flash",
                per_job=1,
                monthly=10,
            )
        ),
    )
    saved = assistant.load(paths)
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("Provider returned HTTP 429.")
        ),
    )
    with pytest.raises(ValueError):
        assistant.chat_bookmark_response(
            saved,
            db,
            {"id": "failed-request"},
            {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 100,
            },
            1000,
        )
    with db.connection() as con:
        rows = con.execute(
            "SELECT amount FROM spending WHERE job=?", ("failed-request",)
        ).fetchall()
    assert [row[0] for row in rows] == [0]


def test_bookmark_budget_scales_with_pages_and_provider():
    configs = {
        "local": {
            "mode": "local",
            "url": "http://localhost:11434/v1",
            "model": "qwen3.5:9b",
        },
        "deepseek": {
            "mode": "cloud",
            "url": "https://api.deepseek.com",
            "model": "deepseek-flash",
        },
        "sol": {
            "mode": "cloud",
            "url": "https://api.openai.com/v1",
            "model": "gpt-6.2-sol",
        },
        "other": {
            "mode": "cloud",
            "url": "https://openrouter.ai/api/v1",
            "model": "example/model",
        },
    }
    expected = {
        50: (18, 36, {"local": 450, "deepseek": 180, "sol": 540, "other": 360}),
        150: (19, 38, {"local": 475, "deepseek": 190, "sol": 570, "other": 380}),
        300: (21, 42, {"local": 525, "deepseek": 210, "sol": 630, "other": 420}),
        600: (24, 48, {"local": 600, "deepseek": 240, "sol": 720, "other": 480}),
        1000: (28, 56, {"local": 700, "deepseek": 280, "sol": 840, "other": 560}),
        5000: (30, 60, {"local": 750, "deepseek": 300, "sol": 900, "other": 600}),
    }
    for pages, (rounds, calls, seconds) in expected.items():
        for provider, config in configs.items():
            budget = assistant.bookmark_budget(config, pages)
            assert budget["provider"] == provider
            assert budget["rounds"] == rounds
            assert budget["calls"] == calls
            assert budget["seconds"] == seconds[provider]


def test_shared_agent_uses_budget_rounds_and_provider_timeout(
    paths, db, monkeypatch
):
    from folderocr import bookmark_agent

    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
                budget=assistant.AgentBudget(
                    base_pages=5,
                    base_rounds=1,
                    pages_per_round=1,
                    max_rounds=3,
                    min_calls=4,
                    max_calls=8,
                    local=assistant.ProviderBudget(
                        seconds_per_round=7, max_seconds=30
                    ),
                ),
            )
        ),
    )
    saved = assistant.load(paths)
    records = [page(TITLES[index % len(TITLES)]) for index in range(6)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    calls = []

    def respond(saved, db, job, payload, estimated, *, timeout=None):
        calls.append(timeout)
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"read-{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": "inspect_pages",
                        "arguments": json.dumps({"pages": [1], "images": False}),
                    },
                }
            ],
        }, {"input": 10, "output": 5, "cost": 0, "estimated": False}

    monkeypatch.setattr(assistant, "bookmark_response", respond)
    result = bookmark_agent.explore(
        saved,
        db,
        {"id": "scaled-budget"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    assert len(calls) == 2
    assert all(0 < timeout <= 14 for timeout in calls)
    assert calls[0] > 10
    assert result["status"] == "unavailable"
    assert "turn limit" in result["message"]


def test_shared_agent_enforces_document_deadline_before_provider_call(
    paths, db, monkeypatch
):
    from folderocr import bookmark_agent

    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
            )
        ),
    )
    saved = assistant.load(paths)
    records = [page(title) for title in TITLES]
    features = [{} for _ in TITLES]
    scanned = navigation.scan(records, features)
    calls = []
    monkeypatch.setattr(
        assistant,
        "bookmark_response",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    result = bookmark_agent.explore(
        saved,
        db,
        {"id": "deadline"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
        seconds=0,
    )
    assert not calls
    assert result["status"] == "unavailable"
    assert "time limit" in result["message"]


def test_local_bookmark_request_respects_gpu_busy_guard(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
            )
        ),
    )
    source = make_pdf(paths.input / "busy.pdf")
    job = db.enqueue(source, source.name, fingerprint(source))
    db.update(job["id"], state="processing", actual_device="gpu")
    calls = []
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    records = [page(title) for title in TITLES]
    features = [{} for _ in TITLES]
    result = navigation.assist(
        paths, db, {"id": "gpu-busy"}, records, features, []
    )
    assert not calls
    assert result["status"] == "unavailable"
    assert "GPU busy with OCR" in result["message"]


def test_chat_provider_uses_shared_agent_skip_decision(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
                automatic=True,
                images=False,
            )
        ),
    )
    calls = []

    def mock_request(saved, route, payload):
        assert route == "chat/completions"
        calls.append(payload)
        assert payload["model"] == "qwen3.5:9b"
        assert payload["tools"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision": "skip",
                                "bookmarks": [],
                                "unresolved": [],
                                "reparent": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-skip"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        [],
    )
    assert len(calls) == 1
    assert result["status"] == "skipped"
    assert result["reason"] == "model_skipped"
    assert result["outline"] == []


def test_offline_fallback_skips_weak_scan_and_leaves_note(paths, monkeypatch):
    records = [
        page("Circuit Manual"),
        page("Explanation of Control Operation"),
        page("REDUCES AMPERE TURNS"),
        page("FIGURE 14. INVERTER POWER SUPPLY FOR CURRENT LIMIT CONTROL"),
        page("RUN CAM CONT"),
    ]
    features = [
        {"kind": kind}
        for kind in ("cover", "text", "drawing / mixed", "drawing / mixed", "drawing / mixed")
    ]
    monkeypatch.setattr(
        assistant,
        "load",
        lambda _: {"config": {"mode": "offline", "automatic": True}},
    )
    result = navigation.assist(paths, None, {"id": "offline-skip"}, records, features, [])
    assert result["status"] == "skipped"
    assert result["reason"] == "insufficient_structure"
    assert result["outline"] == []
    work = paths.work / "offline-skip"
    work.mkdir(parents=True, exist_ok=True)
    assistant.investigate(
        paths, None, {"id": "offline-skip"}, records, {"bookmark_review": result}
    )
    note = json.loads((work / "investigation.json").read_text(encoding="utf-8"))
    assert note["content"].startswith("Automatic bookmarks skipped.")


def test_wrapped_heading_with_interleaved_form_number_matches_observation():
    from folderocr import bookmark_agent

    assert bookmark_agent.matches_observation(
        "Detail Explanation of Control Operation for Diagram 227-D-826",
        [
            "DETAIL EXPLANATION OF CONTROL",
            "LB.20797",
            "OPERATION FOR DIAGRAM 227-D-826",
            "The control about to be described in detail",
        ],
    )
    assert not bookmark_agent.matches_observation(
        "Detail Explanation of Control Operation for Diagram 227-D-826",
        ["DETAIL EXPLANATION OF CONTROL", "OPERATION FOR DIAGRAM 760-C-238"],
    )


def test_chat_batches_independent_inspection_calls(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
                automatic=True,
                images=False,
            )
        ),
    )
    calls = []

    def mock_request(saved, route, payload):
        assert route == "chat/completions"
        calls.append(payload)
        if len(calls) == 1:
            assert payload["tools"]
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "read-two",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [2], "images": False}
                                        ),
                                    },
                                },
                                {
                                    "id": "read-three",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [3], "images": False}
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        tool_ids = [
            message.get("tool_call_id")
            for message in payload["messages"]
            if message.get("role") == "tool"
        ]
        assert tool_ids[:2] == ["read-two", "read-three"]
        plan = {
            "decision": "generate",
            "bookmarks": [
                proposal("main", TITLES[1], 2, ["E1"]),
                proposal("sub", TITLES[2], 3, ["E2"], "main"),
            ],
            "unresolved": [],
            "reparent": [],
        }
        return {
            "choices": [{"message": {"content": json.dumps(plan)}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 30},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-batch"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        [],
        overview_for=lambda pages: b"image",
    )
    assert len(calls) == 2
    assert result["status"] == "applied"
    assert result["outline"] == [[1, TITLES[1], 2], [2, TITLES[2], 3]]


def test_local_complete_gate_requires_supported_resolved_hierarchy(monkeypatch):
    from folderocr import indexed_navigation
    from folderocr.indexed_navigation import Entry, IndexedOutline, Target

    records = [page("Cover"), page("Pump Disassembly"), page("Periodic Inspection")]
    records[1]["lines"].append(
        {"text": "Pump Disassembly", "quad": [[70, 100], [280, 100], [280, 116], [70, 116]]}
    )
    records[2]["lines"].append(
        {"text": "Periodic Inspection", "quad": [[70, 100], [280, 100], [280, 116], [70, 116]]}
    )
    features = [{"kind": "cover"}, {"kind": "text"}, {"kind": "text"}]
    row = Entry(1, "1", "Pump Disassembly", ("R1", 2), "")
    other = Entry(1, "2", "Periodic Inspection", ("R1", 3), "")
    target = Target(2, "Pump Disassembly", ("R1", 2), "1", 0.15, 40, True)
    target2 = Target(3, "Periodic Inspection", ("R1", 3), "2", 0.15, 40, True)
    plan = IndexedOutline([row, other], [("cover", "", "Cover", 1)], [[target], [target2]])
    local = [[1, "Cover", 1], [1, "1. Pump Disassembly", 2], [1, "2. Periodic Inspection", 3]]
    scanned = navigation.scan(records, features)
    monkeypatch.setattr(indexed_navigation, "analyze", lambda *_: plan)
    monkeypatch.setattr(navigation, "_unexplained_starts", lambda *_: False)
    assert navigation.local_outline_complete(records, features, local, scanned)
    # A missing row destination is not complete.
    unresolved = IndexedOutline([row, other], [("cover", "", "Cover", 1)], [[target], []])
    monkeypatch.setattr(indexed_navigation, "analyze", lambda *_: unresolved)
    assert not navigation.local_outline_complete(records, features, local, scanned)
    # A destination without a matching page heading is not independently supported.
    unsupported = IndexedOutline(
        [Entry(1, "3", "Missing Heading", ("R1", 2), "")],
        [],
        [[Target(2, "Other Text", ("R1", 2), "", 0.15, 40, True)]],
    )
    monkeypatch.setattr(indexed_navigation, "analyze", lambda *_: unsupported)
    assert not navigation.local_outline_complete(
        records, features, [[1, "3. Missing Heading", 2]], scanned
    )
    # A credible unexplained supplement prevents the model-skip gate.
    monkeypatch.setattr(indexed_navigation, "analyze", lambda *_: plan)
    monkeypatch.setattr(navigation, "_unexplained_starts", lambda *_: True)
    assert not navigation.local_outline_complete(records, features, local, scanned)


def test_assist_skips_agent_only_when_local_outline_is_complete(monkeypatch):
    from folderocr import bookmark_agent

    records = [page("Only Page")]
    features = [{"kind": "text"}]
    local = [[1, "Only Page", 1]]
    monkeypatch.setattr(
        assistant,
        "load",
        lambda _: {
            "config": {
                "mode": "local",
                "automatic": True,
                "url": "http://localhost:11434/v1",
                "model": "qwen3.5:9b",
            }
        },
    )
    monkeypatch.setattr(navigation, "local_outline_complete", lambda *_: True)
    monkeypatch.setattr(
        bookmark_agent,
        "explore",
        lambda *args: pytest.fail("Complete local outline should skip the agent"),
    )
    assert navigation.assist(None, None, {}, records, features, local) is None
    monkeypatch.setattr(navigation, "local_outline_complete", lambda *_: False)
    sentinel = {"status": "checked"}
    calls = []
    monkeypatch.setattr(
        bookmark_agent,
        "explore",
        lambda *args: calls.append(args) or sentinel,
    )
    assert navigation.assist(None, None, {}, records, features, local) is sentinel
    assert len(calls) == 1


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
