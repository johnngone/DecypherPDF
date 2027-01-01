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


def proposal(key, title, n, evidence, parent=None, role="section"):
    return dict(
        id=key,
        parent_id=parent,
        page=n,
        title=title,
        role=role,
        quote=title,
        evidence=evidence,
    )


def dense_page(title="Page", rows=36):
    lines = []
    for index in range(rows):
        text = (
            f"{title} line {index} "
            + "workshop inspection detail " * 12
        ).strip()
        y = 20 + index * 9
        lines.append(
            {
                "text": text,
                "quad": [[20, y], [285, y], [285, y + 7], [20, y + 7]],
            }
        )
    return {"size_pt": [300, 400], "lines": lines}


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
    draft = dict(decision="generate", bookmarks=[good, wrong], unresolved=[], reparent=[])
    final = dict(decision="generate", bookmarks=[good, fixed], unresolved=[], reparent=[])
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
            assistant.ProviderError(
                "Provider rate limit reached (429). Try again shortly.",
                status=429,
                non_billable=True,
            )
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


def test_timed_out_bookmark_request_keeps_spending_reservation(paths, db, monkeypatch):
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
            assistant.ProviderError("Provider unavailable (timed out).")
        ),
    )
    with pytest.raises(ValueError):
        assistant.chat_bookmark_response(
            saved,
            db,
            {"id": "timed-out-request"},
            {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 100,
            },
            1000,
        )
    with db.connection() as con:
        rows = con.execute(
            "SELECT amount FROM spending WHERE job=?", ("timed-out-request",)
        ).fetchall()
    assert [row[0] for row in rows] == [pytest.approx(0.00042)]


def test_local_assistant_request_creates_no_spending_row(paths, db, monkeypatch):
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
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: {
            "choices": [{"message": {"content": "Done."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
    )
    result = assistant.complete(
        paths,
        db,
        {"id": "local-no-ledger"},
        "Summarize this page.",
        tools=False,
    )
    assert result["usage"]["cost"] == 0
    with db.connection() as con:
        table = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='spending'"
        ).fetchone()
    assert table is None


def test_cloud_zero_estimate_reservation_settles_reported_usage(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.deepseek.com",
                model="deepseek-flash",
                input_rate=1,
                output_rate=10,
                per_job=1,
                monthly=10,
            )
        ),
    )
    saved = assistant.load(paths)
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: {
            "choices": [{"message": {"content": "Done."}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        },
    )
    assistant.chat_bookmark_response(
        saved,
        db,
        {"id": "zero-estimate"},
        {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "hello"}],
        },
        0,
    )
    with db.connection() as con:
        rows = con.execute(
            "SELECT amount FROM spending WHERE job=?", ("zero-estimate",)
        ).fetchall()
    assert [row[0] for row in rows] == [pytest.approx(0.002)]


def test_request_classifies_whether_a_failure_may_be_billable(paths, monkeypatch):
    import socket
    import urllib.error

    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.deepseek.com",
                model="deepseek-flash",
            )
        ),
    )
    saved = assistant.load(paths)
    url = "https://api.deepseek.com/chat/completions"
    failures = [
        (urllib.error.HTTPError(url, 401, "unauthorized", {}, None), True, 401),
        (urllib.error.HTTPError(url, 402, "payment", {}, None), True, 402),
        (urllib.error.HTTPError(url, 403, "forbidden", {}, None), True, 403),
        (urllib.error.HTTPError(url, 429, "rate limited", {}, None), True, 429),
        (urllib.error.HTTPError(url, 400, "bad request", {}, None), False, 400),
        (urllib.error.HTTPError(url, 408, "timeout", {}, None), False, 408),
        (urllib.error.HTTPError(url, 409, "conflict", {}, None), False, 409),
        (urllib.error.HTTPError(url, 500, "server error", {}, None), False, 500),
        (urllib.error.URLError(ConnectionRefusedError("refused")), True, None),
        (urllib.error.URLError(socket.gaierror("name unavailable")), True, None),
        (TimeoutError("timed out waiting for reply"), False, None),
    ]

    class FailingOpener:
        def __init__(self, error):
            self.error = error

        def open(self, *args, **kwargs):
            raise self.error

    for failure, non_billable, status in failures:
        monkeypatch.setattr(
            assistant.urllib.request,
            "build_opener",
            lambda *args, failure=failure: FailingOpener(failure),
        )
        with pytest.raises(assistant.ProviderError) as raised:
            assistant.request(saved, "chat/completions", {})
        assert raised.value.non_billable is non_billable
        assert raised.value.status == status


def test_chat_bookmark_response_settles_reported_usage_before_validation(
    paths, db, monkeypatch
):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.deepseek.com",
                model="deepseek-flash",
                input_rate=1,
                output_rate=10,
                per_job=1,
                monthly=10,
            )
        ),
    )
    saved = assistant.load(paths)
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: {
            "choices": [],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        },
    )
    with pytest.raises(ValueError, match="Unexpected provider response"):
        assistant.chat_bookmark_response(
            saved,
            db,
            {"id": "usage-on-failure"},
            {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 100,
            },
            100,
        )
    with db.connection() as con:
        rows = con.execute(
            "SELECT amount FROM spending WHERE job=?", ("usage-on-failure",)
        ).fetchall()
    assert [row[0] for row in rows] == [pytest.approx(0.002)]


def test_assistant_complete_uses_reported_chat_usage(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="cloud",
                url="https://api.deepseek.com",
                model="deepseek-flash",
                input_rate=1,
                output_rate=10,
                per_job=1,
                monthly=10,
            )
        ),
    )
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: {
            "choices": [{"message": {"content": "Done."}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 50},
        },
    )
    result = assistant.complete(
        paths,
        db,
        {"id": "complete-usage"},
        "Summarize this page.",
        tools=False,
    )
    assert result["usage"]["input"] == 500
    assert result["usage"]["output"] == 50
    assert result["usage"]["cost"] == pytest.approx(0.001)
    assert result["usage"]["estimated"] is False
    with db.connection() as con:
        rows = con.execute(
            "SELECT amount FROM spending WHERE job=?", ("complete-usage",)
        ).fetchall()
    assert [row[0] for row in rows] == [pytest.approx(0.001)]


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


def test_shared_bookmark_response_functions_enforce_gpu_busy_guard(paths, db, monkeypatch):
    assistant.configure(
        paths,
        assistant.Setup(
            config=assistant.Assistant(
                mode="local",
                url="http://localhost:11434/v1",
                model="qwen3.5:9b",
                allow_http=True,
                automatic=True,
            )
        ),
    )
    source = make_pdf(paths.input / "shared-busy.pdf")
    busy = db.enqueue(source, source.name, fingerprint(source))
    db.update(busy["id"], state="processing", actual_device="gpu")
    saved = assistant.load(paths)
    calls = []
    monkeypatch.setattr(assistant, "request", lambda *args, **kwargs: calls.append((args, kwargs)))
    chat_payload = {
        "model": "qwen3.5:9b",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
    }
    responses_payload = {"model": "qwen3.5:9b", "input": [], "max_output_tokens": 16}
    with pytest.raises(assistant.LocalGpuBusy, match="GPU busy with OCR"):
        assistant.chat_bookmark_response(saved, db, {"id": "current-verifying"}, chat_payload, 10)
    with pytest.raises(assistant.LocalGpuBusy, match="GPU busy with OCR"):
        assistant.openai_bookmark_response(saved, db, {"id": "current-verifying"}, responses_payload, 10)
    assert calls == []

    cloud_saved = {
        "config": {
            "mode": "cloud",
            "url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "automatic": True,
        },
        "key": "sk-test-key-12345",
    }

    def fake_request(saved_arg, route, payload, timeout=None):
        calls.append((route, payload))
        if route == "chat/completions":
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
        return {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
            ],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }

    monkeypatch.setattr(assistant, "request", fake_request)
    message, _used = assistant.chat_bookmark_response(
        cloud_saved, db, {"id": "cloud-chat-job"}, chat_payload, 10
    )
    assert message["content"] == "ok"
    response, _used = assistant.openai_bookmark_response(
        cloud_saved, db, {"id": "cloud-sol-job"}, responses_payload, 10
    )
    assert response["status"] == "completed"
    assert len(calls) == 2

    # The job itself is verifying, not processing, so local mode is allowed.
    db.update(busy["id"], state="verifying")
    message, _used = assistant.chat_bookmark_response(saved, db, busy, chat_payload, 10)
    assert message["content"] == "ok"
    response, _used = assistant.openai_bookmark_response(
        saved, db, busy, responses_payload, 10
    )
    assert response["status"] == "completed"
    assert len(calls) == 4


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


@pytest.mark.parametrize("code", ["LB.20797", "I.B.20797"])
def test_wrapped_heading_with_interleaved_form_number_matches_observation(code):
    from folderocr import bookmark_agent
    from folderocr.indexed_navigation import Line

    lines = [
        Line("DETAIL EXPLANATION OF CONTROL", 0.10, 0.55, 0.20),
        Line(code, 0.78, 0.93, 0.225),
        Line("OPERATION FOR DIAGRAM 227-D-826", 0.10, 0.65, 0.25),
        Line("The control about to be described in detail", 0.10, 0.85, 0.34),
    ]
    assert bookmark_agent.matches_observation(
        "Detail Explanation of Control Operation for Diagram 227-D-826", lines
    )
    assert not bookmark_agent.matches_observation(
        "Detail Explanation of Control Operation for Diagram 760-C-238", lines
    )


def test_heading_block_rejects_scattered_extra_or_misaligned_lines():
    from folderocr import bookmark_agent
    from folderocr.indexed_navigation import Line

    phrase = "Hydraulic Pressure Monitoring"
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("HYDRAULIC CONTROLS", 0.10, 0.50, 0.20),
            Line("PRESSURE GAUGE", 0.10, 0.50, 0.24),
            Line("MONITORING RECORD", 0.10, 0.50, 0.28),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("HYDRAULIC PRESSURE", 0.10, 0.50, 0.20),
            Line("MONITORING PROCEDURE", 0.10, 0.60, 0.24),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("HYDRAULIC PRESSURE", 0.05, 0.40, 0.20),
            Line("MONITORING", 0.45, 0.65, 0.24),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("HYDRAULIC PRESSURE", 0.10, 0.15, 0.20),
            Line("MONITORING", 0.17, 0.50, 0.24),
        ],
    )


def test_heading_block_only_skips_one_out_of_column_form_code():
    from folderocr import bookmark_agent
    from folderocr.indexed_navigation import Line

    phrase = "Detail Explanation of Control Operation for Diagram 227-D-826"
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("DETAIL EXPLANATION OF CONTROL", 0.10, 0.55, 0.20),
            Line("LB.20797", 0.10, 0.30, 0.23),
            Line("OPERATION FOR DIAGRAM 227-D-826", 0.10, 0.65, 0.26),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("DETAIL EXPLANATION OF CONTROL", 0.10, 0.55, 0.20),
            Line("LB.20797", 0.78, 0.93, 0.22),
            Line("NOTE", 0.70, 0.85, 0.24),
            Line("OPERATION FOR DIAGRAM 227-D-826", 0.10, 0.65, 0.26),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("DETAIL EXPLANATION OF CONTROL", 0.10, 0.55, 0.20),
            Line("LB.20797", 0.10, 0.115, 0.225),
            Line("OPERATION FOR DIAGRAM 227-D-826", 0.10, 0.65, 0.26),
        ],
    )
    assert not bookmark_agent.matches_observation(
        phrase,
        [
            Line("DETAIL EXPLANATION OF CONTROL", 0.10, 0.50, 0.20),
            Line("LB.20797", 0.52, 0.60, 0.225),
            Line("OPERATION FOR DIAGRAM 227-D-826", 0.10, 0.70, 0.26),
        ],
    )


@pytest.mark.parametrize(
    ("pages", "expected", "competitor", "code"),
    [(17, 17, 7, "LB.20797"), (2, 2, 1, "I.B.20797")],
)
def test_heading_block_verifies_only_on_expected_page(
    pages, expected, competitor, code
):
    from folderocr import bookmark_agent

    def compact_page(*rows):
        return {
            "size_pt": [600, 800],
            "lines": [
                {
                    "text": text,
                    "quad": [
                        [x, y],
                        [(x + width), y],
                        [(x + width), y + 16],
                        [x, y + 16],
                    ],
                }
                for text, x, y, width in rows
            ],
        }

    def wrapped_page(drawing):
        return compact_page(
            ("DETAIL EXPLANATION OF CONTROL", 60, 160, 300),
            (code, 480, 180, 90),
            (f"OPERATION FOR DIAGRAM {drawing}", 60, 200, 360),
        )

    records = [page("Body page") for _ in range(pages)]
    records[expected - 1] = wrapped_page("227-D-826")
    records[competitor - 1] = wrapped_page("760-C-238")
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    document = bookmark_agent.Document(records, features, [], scanned, None, None)
    expected_ref = document.observe(
        expected, document.lines[expected - 1], [], None
    )["evidence"]
    competitor_ref = document.observe(
        competitor, document.lines[competitor - 1], [], None
    )["evidence"]
    title = "Detail Explanation of Control Operation for Diagram 227-D-826"
    assert document.supported(expected, title, title, "section", [expected_ref])
    assert not document.supported(
        competitor, title, title, "section", [competitor_ref]
    )


def test_heading_strings_are_hints_not_observation_evidence():
    from folderocr import bookmark_agent

    records = [page("Body text")]
    features = [{}]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    ref = document.observe(
        1, document.lines[0], ["Invented Heading Block"], None
    )["evidence"]
    assert not document.supported(
        1, "Invented Heading Block", "Invented Heading Block", "section", [ref]
    )


def test_ordinary_heading_quote_requires_normalized_title_equivalence():
    from folderocr import bookmark_agent

    record = {
        "size_pt": [600, 800],
        "lines": [
            {
                "text": "DETAIL EXPLANATION",
                "quad": [[60, 160], [360, 160], [360, 176], [60, 176]],
            },
            {
                "text": "OF CONTROL OPERATION",
                "quad": [[60, 190], [390, 190], [390, 206], [60, 206]],
            },
        ],
    }
    records = [record]
    features = [{}]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    ref = document.observe(1, document.lines[0], [], None)["evidence"]
    quote = "Detail Explanation of Control Operation"
    assert document.supported(1, quote, quote, "section", [ref])
    assert not document.supported(
        1, "Detail Explanation of Control", quote, "section", [ref]
    )


def test_content_text_ignores_malformed_parts():
    from folderocr import bookmark_agent

    assert bookmark_agent.message_text(
        {
            "content": [
                {"type": "text", "text": None},
                {"type": "text", "text": "ok"},
                {"type": "text", "text": 2},
                "raw",
                None,
            ]
        }
    ) == "ok"
    assert bookmark_agent.content_text(None) == ""
    assert bookmark_agent.content_text("plain") == "plain"
    assert bookmark_agent.output_text(
        [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": None},
                    {"type": "output_text", "text": "{}"},
                ],
            },
            {"type": "reasoning", "content": "ignored"},
            None,
        ]
    ) == "{}"


def test_chat_provider_retries_once_after_malformed_json(paths, db, monkeypatch):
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
            return {
                "choices": [
                    {"message": {"content": [{"type": "text", "text": None}]}}
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"][-1]["role"] == "user"
        assert "Return only the final bookmark plan" in payload["messages"][-1]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision": "generate",
                                "bookmarks": [],
                                "unresolved": [],
                                "reparent": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 30},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    seeds = [[1, "Maintenance", 2]]
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-invalid-json"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        seeds,
    )
    assert len(calls) == 2
    assert result["status"] == "checked"
    assert result["outline"] == seeds
    assert "message" not in result


def test_sol_provider_retries_once_after_malformed_json(paths, db, monkeypatch):
    settings(paths)
    calls = []

    def mock_request(saved, route, payload):
        assert route == "responses"
        calls.append(payload)
        if len(calls) == 1:
            return response(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": None}],
                }
            )
        assert payload["tool_choice"] == "none"
        assert payload["input"][-1]["role"] == "user"
        assert "Return only the final bookmark plan" in payload["input"][-1]["content"]
        return response(
            reply(
                {
                    "decision": "generate",
                    "bookmarks": [],
                    "unresolved": [],
                    "reparent": [],
                }
            )
        )

    monkeypatch.setattr(assistant, "request", mock_request)
    seeds = [[1, "Maintenance", 2]]
    result = navigation.assist(
        paths,
        db,
        {"id": "sol-invalid-json"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        seeds,
    )
    assert len(calls) == 2
    assert result["status"] == "checked"
    assert result["outline"] == seeds
    assert "message" not in result


def test_invalid_bookmark_plan_is_not_retried_as_invalid_json(paths, db, monkeypatch):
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
        calls.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision": "generate",
                                "bookmarks": "not a list",
                                "unresolved": [],
                                "reparent": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-invalid-plan"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        [],
    )
    assert len(calls) == 1
    assert result["status"] == "unavailable"
    assert "invalid bookmark plan" in result["message"]
    assert "invalid JSON" not in result["message"]


def test_invalid_bookmark_decision_type_is_reported(paths, db, monkeypatch):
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

    def mock_request(saved, route, payload):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision": [],
                                "bookmarks": [],
                                "unresolved": [],
                                "reparent": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-list-decision"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        [],
    )
    assert result["status"] == "unavailable"
    assert "invalid bookmark plan" in result["message"]
    assert "decision" in result["message"]


def test_review_warnings_survive_without_a_kept_outline(paths, db, monkeypatch):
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

    def mock_request(saved, route, payload):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision": "generate",
                                "bookmarks": [
                                    proposal(
                                        "unsupported",
                                        "Unsupported Heading",
                                        2,
                                        ["E1"],
                                    )
                                ],
                                "unresolved": [],
                                "reparent": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = navigation.assist(
        paths,
        db,
        {"id": "qwen-warning-only"},
        [page(title) for title in TITLES],
        [{} for _ in TITLES],
        [],
    )
    assert result["status"] == "review"
    assert result["outline"] == []
    assert result["needs_review"] == [[1, "Unsupported Heading", 2]]
    assert "reason" not in result


def test_invalid_json_retry_respects_call_budget(paths, db, monkeypatch):
    from folderocr import bookmark_agent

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
        calls.append(payload)
        return {
            "choices": [{"message": {"content": "not JSON at all"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    records = [page(title) for title in TITLES]
    features = [{} for _ in TITLES]
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "no-retry-budget"},
        records,
        features,
        [],
        navigation.scan(records, features),
        lambda: None,
        None,
        None,
        calls=1,
    )
    assert len(calls) == 1
    assert result["status"] == "unavailable"
    assert "invalid JSON" in result["message"]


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


def test_completeness_gate_uses_drawing_plan_even_with_partial_indexed_candidate(
    monkeypatch,
):
    from types import SimpleNamespace

    from folderocr import bookmark_drawings, indexed_navigation
    from folderocr.indexed_navigation import Entry, IndexedOutline

    records = [page("Cover"), page("One"), page("Two")]
    features = [{"kind": "cover"}, {}, {}]
    local = [[1, "Cover", 1], [1, "1. One", 2], [1, "2. Two", 3]]
    scanned = navigation.scan(records, features)
    monkeypatch.setattr(
        indexed_navigation,
        "analyze",
        lambda *_: IndexedOutline(
            [Entry(1, "1", "Partial", ("R1", 2), "")], [], [[]]
        ),
    )
    rows = [
        (SimpleNamespace(number=1, title="One"), 2, True, [2]),
        (SimpleNamespace(number=2, title="Two"), 3, True, [3]),
    ]
    plan = ([[1, "Cover", 1]], rows)
    monkeypatch.setattr(bookmark_drawings, "drawing_plan", lambda *_: plan)
    monkeypatch.setattr(navigation, "_unexplained_starts", lambda *_: False)
    assert navigation.local_outline_status(records, features, local, scanned) == (
        navigation.OUTLINE_COMPLETE
    )


def test_drawing_completeness_rejects_dropped_or_unreliable_rows(monkeypatch):
    from types import SimpleNamespace

    from folderocr import bookmark_drawings, bookmark_structure, indexed_navigation

    records = [page("Cover"), page("One"), page("Two")]
    features = [{"kind": "cover"}, {}, {}]
    scanned = navigation.scan(records, features)
    monkeypatch.setattr(navigation, "_unexplained_starts", lambda *_: False)
    monkeypatch.setattr(indexed_navigation, "analyze", lambda *_: None)
    printed_calls = []
    rows = [
        (SimpleNamespace(number=1, title="One"), 2, True, [2]),
        (SimpleNamespace(number=2, title="Two"), 2, True, [2]),
    ]
    plan = ([[1, "Cover", 1]], rows)
    local = bookmark_drawings.drawing_outline(plan)
    monkeypatch.setattr(
        bookmark_structure,
        "printed_structure",
        lambda *_: printed_calls.append(1) or local,
    )
    assert all(reliable for _, _, reliable, _ in rows)
    monkeypatch.setattr(bookmark_drawings, "drawing_plan", lambda *_: plan)
    assert navigation.local_outline_status(records, features, local, scanned) == (
        navigation.OUTLINE_INCOMPLETE
    )

    rows = [
        (SimpleNamespace(number=1, title="One"), 2, True, [2]),
        (SimpleNamespace(number=2, title="Two"), 3, False, [3]),
    ]
    plan = ([[1, "Cover", 1]], rows)
    local = bookmark_drawings.drawing_outline(plan)
    monkeypatch.setattr(bookmark_drawings, "drawing_plan", lambda *_: plan)
    assert navigation.local_outline_status(records, features, local, scanned) == (
        navigation.OUTLINE_INCOMPLETE
    )
    assert printed_calls == []


def test_check_failure_propagates_from_unexplained_starts_and_assist(
    monkeypatch, caplog
):
    import logging

    from folderocr import bookmark_agent, bookmark_structure

    records = [page("Only Page")]
    features = [{"kind": "text"}]
    local = [[1, "Only Page", 1]]
    scanned = navigation.scan(records, features)
    monkeypatch.setattr(navigation, "_indexed_outline_complete", lambda *_: True)
    monkeypatch.setattr(navigation, "_drawing_outline_complete", lambda *_: False)
    monkeypatch.setattr(navigation, "_printed_outline_complete", lambda *_: False)
    monkeypatch.setattr(
        bookmark_structure,
        "heading_outline",
        lambda *_: (_ for _ in ()).throw(
            RuntimeError("parser boom OCR-FRAGMENT-DO-NOT-LOG")
        ),
    )
    with caplog.at_level(logging.WARNING, logger="folderocr.navigation"):
        assert navigation.local_outline_status(
            records, features, local, scanned
        ) == navigation.OUTLINE_CHECK_FAILED
    assert not navigation.local_outline_complete(records, features, local, scanned)
    assert "Bookmark completeness check failed at heading outline" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "parser boom" not in caplog.text
    assert "OCR-FRAGMENT-DO-NOT-LOG" not in caplog.text

    def configured(_):
        return {
            "config": {
                "mode": "local",
                "automatic": True,
                "url": "http://localhost:11434/v1",
                "model": "qwen3.5:9b",
            }
        }

    monkeypatch.setattr(assistant, "load", configured)
    sentinel = {"status": "checked"}
    calls = []
    monkeypatch.setattr(
        bookmark_agent,
        "explore",
        lambda *args: calls.append(args) or sentinel,
    )
    assert navigation.assist(None, None, {}, records, features, local) is sentinel
    assert len(calls) == 1 and calls[0][5] == local

    calls.clear()
    monkeypatch.setattr(
        assistant,
        "load",
        lambda _: {"config": {"mode": "offline", "automatic": True}},
    )
    monkeypatch.setattr(
        bookmark_agent,
        "explore",
        lambda *args: pytest.fail("Offline mode must not call the model"),
    )
    assert navigation.assist(None, None, {}, records, features, local) is None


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
                    decision="generate",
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


def test_bound_tool_result_keeps_structural_fields_and_valid_json():
    from folderocr import bookmark_agent

    data = {
        "pages": [
            {
                "page": 1,
                "evidence": "E1",
                "headings": ["Heading"],
                "ocr": [[0.1, 0.1, "Heading"]]
                + [
                    [0.1, 0.11, f"body line {index} " + "detail " * 30]
                    for index in range(40)
                ],
            }
        ],
        "images": False,
    }
    bounded = bookmark_agent.bound_tool_result("inspect_pages", data, 220)
    assert bookmark_agent._json_tokens(bounded) <= 220
    detail = bounded["pages"][0]
    assert detail["page"] == 1 and detail["evidence"] == "E1"
    assert detail["ocr_truncated"] is True
    assert detail["ocr_total_lines"] == 41
    assert any("Heading" in row[2] for row in detail["ocr"])
    assert json.loads(json.dumps(bounded)) == bounded
    omitted = bookmark_agent.bound_tool_result("inspect_pages", data, 1)
    assert omitted["truncated"] is True
    assert "omitted" in omitted["error"].lower()


def test_bounded_observations_match_the_sent_ocr_and_image_state():
    from folderocr import bookmark_agent

    record = dense_page("Inspection", rows=30)
    records = [record]
    features = [{"kind": "text"}]
    scanned = navigation.scan(records, features)
    document = bookmark_agent.Document(
        records,
        features,
        [],
        scanned,
        lambda pages: b"image",
        None,
    )
    full, image = document.dispatch(
        "inspect_pages", {"pages": [1], "images": True}
    )
    assert image == b"image"
    original = document.observations["E1"]
    assert len(original.lines) == len(full["pages"][0]["ocr"])
    bounded = bookmark_agent.bound_tool_result("inspect_pages", full, 180)
    assert len(bounded["pages"][0]["ocr"]) < len(full["pages"][0]["ocr"])
    document.sync_bound_result(full, bounded, False)
    observation = document.observations["E1"]
    assert observation.image is None
    assert len(observation.lines) == len(full["pages"][0]["ocr"])
    shown = [
        [round(line.x, 2), round(line.y, 2), line.text]
        for line in observation.lines
        if isinstance(line.text, str)
    ]
    assert shown == bounded["pages"][0]["ocr"]
    assert any(line.text is None for line in observation.lines)


def test_evidence_ids_are_monotonic_after_removed_observations():
    from folderocr import bookmark_agent

    records = [page("Page One"), page("Page Two"), page("Page Three")]
    features = [{} for _ in records]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    first = document.dispatch("inspect_pages", {"pages": [1], "images": False})[0]
    second = document.dispatch("inspect_pages", {"pages": [2], "images": False})[0]
    assert first["pages"][0]["evidence"] == "E1"
    assert second["pages"][0]["evidence"] == "E2"
    document.sync_bound_result(
        first, {"error": "omitted", "truncated": True}, False
    )
    assert "E1" not in document.observations
    third = document.dispatch("inspect_pages", {"pages": [3], "images": False})[0]
    assert third["pages"][0]["evidence"] == "E3"
    assert document.observations["E2"].page == 2
    assert document.observations["E3"].page == 3


def test_bounded_hidden_lines_keep_geometry_and_redacted_text_only():
    from folderocr import bookmark_agent

    def record(*rows):
        return {
            "size_pt": [300, 400],
            "lines": [
                {
                    "text": text,
                    "quad": [[30, y], [270, y], [270, y + 7], [30, y + 7]],
                }
                for text, y in rows
            ],
        }

    first = record(("ALPHA", 20), ("MIDDLE", 32), ("BETA", 44))
    document = bookmark_agent.Document(
        [first], [{}], [], navigation.scan([first], [{}]), None, None
    )
    full = document.dispatch("inspect_pages", {"pages": [1], "images": False})[0]
    detail = full["pages"][0]
    bounded = {
        "pages": [
            {
                "page": 1,
                "evidence": "E1",
                "headings": detail["headings"],
                "ocr": [detail["ocr"][0], detail["ocr"][2]],
            }
        ],
        "images": False,
    }
    document.sync_bound_result(full, bounded, False)
    observation = document.observations["E1"]
    assert [line.text for line in observation.lines] == ["ALPHA", None, "BETA"]
    assert not bookmark_agent.matches_observation(
        "ALPHA BETA", observation.lines
    )

    secret = "sk-abcdefghijklmnop"
    redacted = record((secret, 20))
    redacted_doc = bookmark_agent.Document(
        [redacted], [{}], [], navigation.scan([redacted], [{}]), None, None
    )
    redacted_full = redacted_doc.dispatch(
        "inspect_pages", {"pages": [1], "images": False}
    )[0]
    assert redacted_full["pages"][0]["ocr"][0][2] == "[redacted]"
    assert redacted_doc.observations["E1"].lines[0].text == "[redacted]"
    assert not bookmark_agent.matches_observation(
        secret, redacted_doc.observations["E1"].lines
    )
    assert bookmark_agent.matches_observation(
        "[redacted]", redacted_doc.observations["E1"].lines
    )


def test_chat_history_is_append_only_with_bounded_outputs_and_images(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [dense_page(f"Page {index}") for index in range(3)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    snapshots = []
    payloads = []

    def mock_request(saved, route, payload):
        payloads.append(payload)
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            assert payload["tools"]
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [1, 2, 3], "images": True}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "append-only"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        lambda pages: b"image",
        None,
    )
    assert len(snapshots) == 2
    first, second = snapshots
    assert second[: len(first)] == first
    tool_messages = [m for m in second if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    data = json.loads(tool_messages[0]["content"])
    assert [row["page"] for row in data["pages"]] == [1, 2, 3]
    assert [row["evidence"] for row in data["pages"]] == ["E1", "E2", "E3"]
    assert any(row.get("ocr_truncated") for row in data["pages"])
    assert any(
        isinstance(message.get("content"), list)
        and any(
            part.get("type") == "image_url"
            for part in message["content"]
            if isinstance(part, dict)
        )
        for message in second
    )
    assert result["status"] == "skipped"


def test_chat_finalizes_near_context_limit_without_rewriting_prefix(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [page("Small manual")]
    features = [{}]
    scanned = navigation.scan(records, features)
    limits = [10**9]
    snapshots = []
    payloads = []

    def limit_for(config):
        return limits[0]

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        payloads.append(json.loads(json.dumps(payload)))
        if len(snapshots) == 1:
            base = bookmark_agent.estimate_tokens(payload)
            limits[0] = base + 800
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps(
                                            {
                                                "query": "Missing",
                                                "first": 1,
                                                "last": 1,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        assert "tools" not in payload
        assert payload["response_format"] == {"type": "json_object"}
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(bookmark_agent, "_chat_limit_tokens", limit_for)
    monkeypatch.setattr(assistant, "request", mock_request)
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "finalize"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    assert len(payloads) == 2
    assert snapshots[1][: len(snapshots[0])] == snapshots[0]
    assert payloads[1]["messages"][-1]["content"] == bookmark_agent.FINISH_PROMPT
    assert result["status"] == "skipped"


def test_chat_falls_back_preserving_local_outline_when_context_cannot_fit(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [page("Only Page")]
    features = [{}]
    local = [[1, "Only Page", 1]]
    scanned = navigation.scan(records, features)
    monkeypatch.setattr(bookmark_agent, "_chat_limit_tokens", lambda config: 10)
    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: pytest.fail("Context limit must prevent the request"),
    )
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "context-fallback"},
        records,
        features,
        local,
        scanned,
        lambda: None,
        None,
        None,
    )
    assert result["status"] == "unavailable"
    assert result["outline"] == local
    assert "context limit" in result["message"]


def test_search_reports_scanned_range_hits_and_progress_stops():
    from folderocr import bookmark_agent

    records = [page("Target Heading") for _ in range(40)]
    features = [{} for _ in records]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    result = document.search("Target", None, None)
    assert result["first"] == 1 and result["last"] == 40
    assert result["scanned_range"] == [1, 40]
    assert result["scanned_pages"] == 40
    assert result["matches"] == 40
    assert result["returned"] == bookmark_agent.SEARCH_HIT_LIMIT
    assert result["truncated"] is True
    assert len(result["pages"]) == bookmark_agent.SEARCH_HIT_LIMIT

    calls = []

    def progress():
        calls.append(1)
        return len(calls) < 2

    partial = document.search("Target", 1, 40, progress=progress)
    assert partial["scanned_range"] == [1, 16]
    assert partial["scanned_pages"] == 16
    assert partial["stopped"] == "time limit"
    assert partial["truncated"] is True

    def cancel():
        raise RuntimeError("cancel requested")

    with pytest.raises(RuntimeError, match="cancel requested"):
        document.search("Target", 1, 40, progress=cancel)


def test_search_budget_covers_default_ranges_over_256_pages(paths, db, monkeypatch):
    from folderocr import bookmark_agent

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
    records = [page("Target Heading") for _ in range(300)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    snapshots = []

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "search-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps({"query": "Target"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "oversized-search"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    tool_messages = [m for m in snapshots[1] if m.get("role") == "tool"]
    error = json.loads(tool_messages[0]["content"])["error"]
    assert "1-300" in error and "256" in error
    assert "1-256" in error and "257-300" in error
    assert result["status"] == "skipped"


def test_mixed_search_batch_uses_separate_budget_and_marks_hits_truncated(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [page("Target Heading") for _ in range(200)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    snapshots = []

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "inspect-1",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [1, 2], "images": False}
                                        ),
                                    },
                                },
                                {
                                    "id": "search-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps(
                                            {
                                                "query": "Target",
                                                "first": 1,
                                                "last": 150,
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "mixed-search"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    tools = [
        json.loads(message["content"])
        for message in snapshots[1]
        if message.get("role") == "tool"
    ]
    assert [row["page"] for row in tools[0]["pages"]] == [1, 2]
    search = tools[1]
    assert search["first"] == 1 and search["last"] == 150
    assert search["scanned_range"] == [1, 150]
    assert search["scanned_pages"] == 150
    assert search["matches"] == 150
    assert search["returned"] == 16
    assert search["truncated"] is True


def test_batch_search_allowance_is_shared_within_the_turn(paths, db, monkeypatch):
    from folderocr import bookmark_agent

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
    records = [page("Target Heading") for _ in range(200)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    snapshots = []

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "search-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps(
                                            {
                                                "query": "Target",
                                                "first": 1,
                                                "last": 150,
                                            }
                                        ),
                                    },
                                },
                                {
                                    "id": "search-2",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps(
                                            {
                                                "query": "Target",
                                                "first": 1,
                                                "last": 150,
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "batch-search"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    tools = [
        json.loads(message["content"])
        for message in snapshots[1]
        if message.get("role") == "tool"
    ]
    assert tools[0]["scanned_pages"] == 150
    error = tools[1]["error"]
    assert "only 106 pages remain" in error
    assert "Search 1-106" in error and "then 107-150" in error


def test_sparse_outline_keeps_front_cover_and_one_body_section():
    from folderocr import bookmark_agent

    records = [
        {"size_pt": [300, 400], "lines": [{"text": "Manual Cover", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
        {"size_pt": [300, 400], "lines": [{"text": "Bearing Removal", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
        {"size_pt": [300, 400], "lines": [{"text": "Other Page", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
    ]
    features = [{"kind": "cover"}, {}, {}]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    document.observe(1, document.lines[0], [], None)
    document.observe(2, document.lines[1], [], None)
    plan = {
        "decision": "generate",
        "bookmarks": [
            proposal("cover", "Manual Cover", 1, ["E1"], role="cover"),
            proposal("section", "Bearing Removal", 2, ["E2"]),
        ],
        "unresolved": [],
        "reparent": [],
    }
    outline, issues = document.verify(plan)
    assert outline == [
        [1, "Manual Cover", 1],
        [1, "Bearing Removal", 2],
    ]
    assert issues == []


def test_sparse_outline_rejects_weak_or_wrong_role_combinations():
    from folderocr import bookmark_agent

    def document_for(titles, features):
        records = [
            {
                "size_pt": [300, 400],
                "lines": [
                    {
                        "text": title,
                        "quad": [[30, 30], [250, 30], [250, 45], [30, 45]],
                    }
                ],
            }
            for title in titles
        ]
        doc = bookmark_agent.Document(
            records,
            features,
            [],
            navigation.scan(records, features),
            None,
            None,
        )
        for n in range(1, len(records) + 1):
            doc.observe(n, doc.lines[n - 1], [], None)
        return doc

    def plan(rows):
        return {
            "decision": "generate",
            "bookmarks": rows,
            "unresolved": [],
            "reparent": [],
        }

    cover = proposal("cover", "Manual Cover", 1, ["E1"], role="cover")
    subsection_doc = document_for(
        ["Manual Cover", "Subsection Only"], [{"kind": "cover"}, {}]
    )
    assert (
        subsection_doc.verify(
            plan(
                [
                    cover,
                    proposal(
                        "sub", "Subsection Only", 2, ["E2"], role="subsection"
                    ),
                ]
            )
        )[0]
        == []
    )
    group_doc = document_for(
        ["Manual Cover", "Inferred Group"], [{"kind": "cover"}, {}]
    )
    assert (
        group_doc.verify(
            plan(
                [
                    cover,
                    proposal("group", "Inferred Group", 2, ["E2"], role="group"),
                ]
            )
        )[0]
        == []
    )
    back_doc = document_for(
        ["Manual Cover", "Body Section", "Back Cover"],
        [{"kind": "cover"}, {}, {"kind": "cover"}],
    )
    back = proposal("back", "Back Cover", 3, ["E3"], role="cover")
    section = proposal("sec", "Body Section", 2, ["E2"])
    assert back_doc.verify(plan([back, section]))[0] == []

    front_only = document_for(
        ["Manual Cover", "Contents"], [{"kind": "cover"}, {}]
    )
    assert (
        front_only.verify(
            plan(
                [
                    cover,
                    proposal("contents", "Contents", 2, ["E2"], role="contents"),
                ]
            )
        )[0]
        == []
    )


def test_search_pages_omitted_bounds_default_to_document_range(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [page("Brake") for _ in range(3)]
    features = [{} for _ in records]
    scanned = navigation.scan(records, features)
    snapshots = []

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "search-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_pages",
                                        "arguments": json.dumps({"query": "Brake"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "omitted-search-bounds"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    tools = [
        json.loads(message["content"])
        for message in snapshots[1]
        if message.get("role") == "tool"
    ]
    result = tools[0]
    assert "error" not in result
    assert result["first"] == 1 and result["last"] == 3
    assert result["scanned_range"] == [1, 3]
    assert result["scanned_pages"] == 3
    assert result["matches"] == 3
    assert result["returned"] == 3
    assert result["truncated"] is False


def test_same_turn_review_cannot_use_undelivered_evidence(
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
                automatic=True,
                images=False,
            )
        ),
    )
    records = [page("Manual Cover"), page("Heading")]
    features = [{"kind": "cover"}, {}]
    scanned = navigation.scan(records, features)
    plan = {
        "decision": "generate",
        "bookmarks": [
            proposal("cover", "Manual Cover", 1, ["E1"], role="cover"),
            proposal("one", "Heading", 2, ["E2"]),
        ],
        "unresolved": [],
        "reparent": [],
    }
    snapshots = []

    def mock_request(saved, route, payload):
        snapshots.append(json.loads(json.dumps(payload["messages"])))
        if len(snapshots) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "inspect-1",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_pages",
                                        "arguments": json.dumps(
                                            {"pages": [1, 2], "images": False}
                                        ),
                                    },
                                },
                                {
                                    "id": "review-1",
                                    "type": "function",
                                    "function": {
                                        "name": "review_outline",
                                        "arguments": json.dumps(plan),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        if len(snapshots) == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "review-2",
                                    "type": "function",
                                    "function": {
                                        "name": "review_outline",
                                        "arguments": json.dumps(plan),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr(assistant, "request", mock_request)
    result = bookmark_agent.explore(
        assistant.load(paths),
        db,
        {"id": "same-turn-review"},
        records,
        features,
        [],
        scanned,
        lambda: None,
        None,
        None,
    )
    second_turn_tools = [
        json.loads(message["content"])
        for message in snapshots[1]
        if message.get("role") == "tool"
    ]
    same_turn_review = second_turn_tools[1]
    assert same_turn_review["new_links"] == []
    assert same_turn_review["issues"] == [
        [1, "Manual Cover", 1],
        [1, "Heading", 2],
    ]
    third_turn_tools = [
        json.loads(message["content"])
        for message in snapshots[2]
        if message.get("role") == "tool"
    ]
    next_turn_review = third_turn_tools[-1]
    assert next_turn_review["new_links"] == [
        [1, "Manual Cover", 1],
        [1, "Heading", 2],
    ]
    assert next_turn_review["issues"] == []
    assert result["outline"] == [
        [1, "Manual Cover", 1],
        [1, "Heading", 2],
    ]


def test_sparse_outline_preserves_needs_review_warnings():
    from folderocr import bookmark_agent

    records = [
        {"size_pt": [300, 400], "lines": [{"text": "Manual Cover", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
        {"size_pt": [300, 400], "lines": [{"text": "Bearing Removal", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
        {"size_pt": [300, 400], "lines": [{"text": "Unsupported", "quad": [[30, 30], [250, 30], [250, 45], [30, 45]]}]},
    ]
    features = [{"kind": "cover"}, {}, {}]
    document = bookmark_agent.Document(
        records, features, [], navigation.scan(records, features), None, None
    )
    document.observe(1, document.lines[0], [], None)
    document.observe(2, document.lines[1], [], None)
    outline, issues = document.verify(
        {
            "decision": "generate",
            "bookmarks": [
                proposal("cover", "Manual Cover", 1, ["E1"], role="cover"),
                proposal("section", "Bearing Removal", 2, ["E2"]),
                proposal("missing", "Unsupported", 3, ["E99"]),
            ],
            "unresolved": [],
            "reparent": [],
        }
    )
    assert outline == [
        [1, "Manual Cover", 1],
        [1, "Bearing Removal", 2],
    ]
    assert issues == [[1, "Unsupported", 3]]
