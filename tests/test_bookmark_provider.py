"""Synthetic tests for bookmark validation helpers and the provider client."""

import base64
import json
import socket
import threading
import time

import pytest

from folderocr import assistant, bookmark_provider, bookmark_validate as V
from folderocr.bookmark_provider import (
    ProviderClient,
    ProviderStats,
    classify_error,
    extract_json,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"synthetic-image"


def line(text, y0, *, x0=0.1, x1=0.8, y1=None, size=12.0, bold=False):
    return {
        "text": text,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y0 + 0.02 if y1 is None else y1,
        "size": size,
        "bold": bold,
    }


def heading_page(title, *, y0=0.12):
    return [
        line(title, y0, size=18.0, bold=True),
        line("This section explains the removal steps in detail.", 0.3, x1=0.9),
    ]


def local_saved(model="qwen3.5:9b"):
    return {
        "config": {
            "mode": "local",
            "allow_http": True,
            "url": "http://localhost:11434/v1",
            "model": model,
            "automatic": True,
        }
    }


def cloud_saved(url="https://api.deepseek.com/v1", model="deepseek-chat", key="sk-test-secret-key"):
    return {
        "config": {
            "mode": "cloud",
            "url": url,
            "model": model,
            "automatic": True,
        },
        "key": key,
    }


# ---------------------------------------------------------------------------
# validate_page / validate_destination
# ---------------------------------------------------------------------------


def test_validate_page_accepts_heading_and_rejects_body_mention():
    pages = [heading_page("Bearing Removal")]
    ok, ev = V.validate_page(pages[0], "Bearing Removal", strict=True)
    assert ok is True
    assert ev["head_score"] >= 0.9

    body_page = [
        line(
            "The bearing removal procedure requires a puller and careful alignment of the housing.",
            0.12,
            x1=0.95,
        ),
        line("Continue with the reassembly steps after inspection.", 0.4, x1=0.9),
    ]
    ok, ev = V.validate_page(body_page, "Bearing Removal", strict=True)
    assert ok is False
    assert ev["head_score"] < 0.78


def test_validate_page_rejects_unrelated_page():
    page = [line("Traction Motor Maintenance", 0.1, size=16.0, bold=True)]
    ok, _ = V.validate_page(page, "Bearing Removal", strict=True)
    assert ok is False


def test_validate_page_rejects_low_table_label_and_contents_listing():
    # A section-like label near the bottom of the page is a table sub-label,
    # not a section start (doc 46's p69 regression).
    low_label_page = [
        line("Body prose discusses the test setup and results in this section.", 0.15, x1=0.9),
        line("II. Revenue service tests", 0.75, x1=0.45),
    ]
    ok, ev = V.validate_page(low_label_page, "Revenue service test", strict=True)
    assert ok is False
    assert ev["head_score"] >= 0.9  # the text is there, but its position is wrong
    assert V.lenient_destination(low_label_page, "Revenue service test", ev) is False

    # A page containing a real heading plus a large table below must still
    # accept the heading (doc 46's p25 regression).
    table_heavy = [
        line("ENERGY", 0.095, size=11.3, x1=0.2),
        line("Revenue service test", 0.277, size=9.3, x1=0.3),
    ]
    table_heavy += [
        line("Column heading", 0.60 + (i % 30) * 0.008, x0=0.1 + (i // 30) * 0.2, x1=0.25)
        for i in range(120)
    ]
    ok, ev = V.validate_page(table_heavy, "Revenue service test", strict=True)
    assert ok is True
    assert ev["table_like"] is True
    assert ev["head_y"] == pytest.approx(0.277)

    mid_label_table = [
        line("II. Revenue service tests", 0.42, x1=0.5),
    ] + [
        line("Column heading", 0.55 + (i % 30) * 0.008, x0=0.1 + (i // 30) * 0.2, x1=0.25)
        for i in range(120)
    ]
    assert V.validate_page(mid_label_table, "Revenue service test", strict=True)[0] is False

    # Genuine lower-page headings remain valid when the title matches exactly.
    lower_heading = [
        line("Body prose above the heading.", 0.2, x1=0.9),
        line("Report Organization", 0.79, size=9.2, x1=0.4),
    ]
    assert V.validate_page(lower_heading, "Report Organization", strict=True)[0] is True
    lower_numbered = [
        line("Body prose above the heading.", 0.2, x1=0.9),
        line("3. Propulsion auxiliary loads", 0.74, size=9.2, x1=0.5),
    ]
    assert V.validate_page(lower_numbered, "Propulsion auxiliary loads", strict=True)[0] is True

    index_page = [
        line("INDEX", 0.10, size=18.0, bold=True, x1=0.25),
        line("Motor", 0.28, x0=0.15, x1=0.30),
        line("Control", 0.32, x0=0.15, x1=0.32),
    ]
    assert V.validate_page(index_page, "Motor", strict=True)[0] is False
    assert V.validate_page(index_page, "Index", strict=True)[0] is True


def test_validate_page_accepts_runin_numbered_heading_and_ocr_ident():
    runin = [
        line("Some prose before the heading on this page.", 0.2, x1=0.9),
        line(
            "2.4.3.1 High Voltage Divider Network. The high voltage divider network is divided into two networks.",
            0.46,
            x1=0.92,
        ),
        line("The upper divider and lower divider sit in series.", 0.50, x1=0.9),
    ]
    ok, ev = V.validate_page(runin, "2.4.3.1 High Voltage Divider Network", strict=True)
    assert ok is True
    assert ev["any_score"] >= 0.9

    single_word = [
        line(
            "1.5.5 FUSES. The converter contains two fuseholders and a circuit breaker.",
            0.28,
            x1=0.9,
        )
    ]
    assert V.validate_page(single_word, "1.5.5 Fuses", strict=True)[0] is True

    ocr_ident = [
        line(
            "2.4.l.2 Auxiliary Mode. In the auxiliary mode the ac voltage regulator responds.",
            0.62,
            x1=0.9,
        )
    ]
    assert V.validate_page(ocr_ident, "2.4.1.2 Auxiliary Mode", strict=True)[0] is True

    # Mid-page prose that merely starts with the title is not a heading.
    prose = [
        line(
            "Battery charger output is limited by the thermal protection circuit at high ambient temperatures.",
            0.65,
            x1=0.9,
        )
    ]
    assert V.validate_page(prose, "Battery Charger", strict=True)[0] is False

    # A low-page numbered step is not a section heading, even with a dotted-style title.
    low_step = [
        line("1. Remove the top cover. Lift it straight up to clear the housing.", 0.80, x1=0.9)
    ]
    assert V.validate_page(low_step, "Remove the Top Cover", strict=True)[0] is False
    low_dotted_step = [
        line("2.1. Remove the top cover. Lift it straight up to clear the housing.", 0.80, x1=0.9)
    ]
    assert V.validate_page(low_dotted_step, "Remove the Top Cover", strict=True)[0] is False

    # Ordinary words beginning with roman-numeral letters are not identifiers.
    civil = [
        line(
            "Civil Defence Handbook. The handbook covers emergency planning procedures.",
            0.30,
            x1=0.9,
        )
    ]
    assert V.validate_page(civil, "Defence Handbook", strict=True)[0] is False


def test_validate_page_index_rule_is_region_aware_on_spreads():
    lines = [
        line("INDEX", 0.08, size=18.0, bold=True, x0=0.02, x1=0.10),
        line("MAGNET VALVE VOLTAGE", 0.14, x0=0.25, x1=0.6),
        line(
            '"A-1\' TYPE MAGNET VALVES',
            0.09,
            size=16.0,
            bold=True,
            x0=0.54,
            x1=0.80,
        ),
        line("Fig. & No. Pc.No. Parts Name", 0.16, x0=0.55, x1=0.85),
    ]
    for ln in lines:
        ln["_page_size"] = (1224.0, 792.0)
    assert V.validate_page(lines, '"A-1\' TYPE MAGNET VALVES', strict=True)[0] is True
    # An index entry on the left half is still rejected for a left-half title.
    lines.append(line("Motor", 0.30, x0=0.08, x1=0.20))
    assert V.validate_page(lines, "Motor", strict=True)[0] is False

    # Without spread geometry, an INDEX label still covers the whole page even
    # if the entry is far to the right (ordinary single-column or two-column
    # index pages on portrait paper).
    for page_size in (None, (612.0, 792.0)):
        portrait = [
            line("INDEX", 0.08, size=18.0, bold=True, x0=0.05, x1=0.15),
            line("Motor", 0.30, x0=0.45, x1=0.60, size=16.0, bold=True),
        ]
        if page_size:
            for ln in portrait:
                ln["_page_size"] = page_size
        assert V.validate_page(portrait, "Motor", strict=True)[0] is False


def test_validate_destination_accept_reject_rules():
    pages = [
        [
            line("TRACTION MOTOR MANUAL", 0.04, size=10.0),
            line("Cover", 0.3, size=24.0),
        ],
        [
            line("TRACTION MOTOR MANUAL", 0.04, size=10.0),
            line("Bearing Removal", 0.12, size=18.0, bold=True),
            line("Remove the bearing with the approved puller.", 0.3),
        ],
        [
            line("TRACTION MOTOR MANUAL", 0.04, size=10.0),
            line("Reassembly", 0.12, size=18.0, bold=True),
            line("Fit the new bearing and check the clearance.", 0.3),
        ],
    ]
    n = len(pages)
    headers = V.running_header_keys(pages)
    assert "traction motor manual" in headers

    accepted = V.validate_destination("Bearing Removal", 2, n, pages)
    assert accepted["ok"] is True
    assert accepted["rule"] in {"strict_page_evidence", "strict_top_line_evidence"}

    unrelated = V.validate_destination("Wiring Diagram", 3, n, pages)
    assert unrelated["ok"] is False
    assert unrelated["rule"] == "page_evidence_failed"

    out_of_bounds = V.validate_destination("Bearing Removal", 9, n, pages)
    assert out_of_bounds == {"ok": False, "rule": "page_out_of_bounds", "ev": {}}

    toc_only = V.validate_destination("Bearing Removal", 2, n, pages, toc_pages=[2])
    assert toc_only["ok"] is False
    assert toc_only["rule"] == "toc_or_index_listing_page"

    # A repeated top line is a running header, not a real destination.
    header = V.validate_destination(
        "Traction Motor Manual", 2, n, pages, header_keys=headers
    )
    assert header["ok"] is False
    assert header["rule"] == "running_header_match_only"

    cover_page1 = V.validate_destination("Cover", 1, n, pages)
    assert cover_page1["ok"] is True
    assert cover_page1["rule"] == "structural_cover_page1"
    cover_page2 = V.validate_destination("Cover", 2, n, pages)
    assert cover_page2["ok"] is False
    assert cover_page2["rule"] == "cover_must_be_page1"


def test_validate_destination_structural_title_page_and_identifier():
    pages = [
        [line("Some front matter", 0.2)],
        [line("Traction Motor Manual", 0.25, size=22.0)],
    ]
    title_page = V.validate_destination("Title Page", 2, len(pages), pages)
    assert title_page["ok"] is True
    assert title_page["rule"] == "structural_title_page_frontmatter"

    page_lines = [
        line("Chapter 4", 0.02, size=10.0),
        line("Bearing Removal", 0.08, size=18.0, bold=True),
    ]
    assert V.identifier_on_page("Chapter 4 Bearing Removal", page_lines) is True
    assert V.identifier_on_page("Chapter 7 Bearing Removal", page_lines) is False
    assert V.identifier_on_page("Bearing Removal", page_lines) is True


# ---------------------------------------------------------------------------
# cleaned_lines / running headers / structural helpers
# ---------------------------------------------------------------------------


def test_cleaned_lines_drops_junk_and_merges_same_baseline_fragments():
    original = [
        line("...", 0.1, x0=0.1, x1=0.2),
        line("Bearing", 0.2, x0=0.1, x1=0.25, size=12.0),
        line("Removal", 0.205, x0=0.27, x1=0.5, size=18.0, y1=0.23),
        line("Separate", 0.4, x0=0.7, x1=0.9),
        line("-", 0.5, x0=0.1, x1=0.15),
    ]
    snapshot = json.dumps(original, sort_keys=True)
    cleaned = V.cleaned_lines([original])
    assert json.dumps(original, sort_keys=True) == snapshot
    texts = [row["text"] for row in cleaned[0]]
    assert texts == ["Bearing Removal", "Separate"]
    merged = cleaned[0][0]
    assert merged["x1"] == pytest.approx(0.5)
    assert merged["y1"] == pytest.approx(0.23)
    assert merged["size"] == pytest.approx(18.0)


def test_running_header_keys_and_match():
    pages = [
        [line("TRACTION MOTOR MANUAL 12", 0.04), line("Bearing Removal", 0.2)],
        [line("TRACTION MOTOR MANUAL 13", 0.04), line("Reassembly", 0.2)],
        [line("TRACTION MOTOR MANUAL 14", 0.04), line("Parts List", 0.2)],
    ]
    keys = V.running_header_keys(pages)
    assert keys == {"traction motor manual"}
    ev = V.page_evidence(pages[1], "Traction Motor Manual")
    assert V._running_header_match(ev, keys) is True
    assert V._running_header_match({"head_y": 0.2, "head_line": "Traction Motor Manual"}, keys) is False


def test_detect_toc_pages_and_structural_candidates_signature():
    toc_lines = [line("Contents", 0.04, size=16.0, bold=True)]
    for i in range(8):
        toc_lines.append(
            line(f"Section {i + 1} heading ........ {i + 10}", 0.12 + i * 0.08)
        )
    body = [line("Bearing Removal", 0.12, size=18.0, bold=True), line("Body text", 0.3)]
    pages = [toc_lines, body]
    assert V.detect_toc_pages(pages) == [1]
    candidates = V.structural_candidates(0, pages, [{"page": 1}], max_n=5)
    assert isinstance(candidates, list)
    assert all(isinstance(item["page"], int) for item in candidates)


# ---------------------------------------------------------------------------
# ProviderClient: payload, images, stats
# ---------------------------------------------------------------------------


def test_provider_client_chat_success_payload_and_stats(monkeypatch):
    captured = {}

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        captured.update(
            saved=saved,
            db=db,
            job=job,
            payload=payload,
            input_estimate=input_estimate,
            timeout=timeout,
        )
        message = {"role": "assistant", "content": '{"patches": []}'}
        used = {"input": 123, "output": 45, "cost": 0.0, "estimated": False}
        return message, used

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    saved = local_saved()
    db, job = object(), {"id": "job-1"}
    client = ProviderClient(saved, db, job, timeout=30.0, max_retries=1)
    messages = [
        {"role": "system", "content": "Reply with JSON."},
        {"role": "user", "content": "Inspect this page."},
    ]
    result = client.chat(
        messages,
        tag="unit",
        images=[PNG_BYTES],
        fmt="json",
        timeout=12.5,
        num_predict=500,
    )

    assert result["ok"] is True
    assert result["content"] == '{"patches": []}'
    assert result["error"] is None
    assert result["usage"] == {"input": 123, "output": 45, "cost": 0.0, "estimated": False}
    assert result["elapsed"] >= 0

    assert captured["saved"] is saved
    assert captured["db"] is db
    assert captured["job"] is job
    assert captured["timeout"] == 12.5
    assert captured["input_estimate"] > 0
    payload = captured["payload"]
    assert payload["model"] == "qwen3.5:9b"
    assert payload["max_tokens"] == 500
    assert payload["temperature"] == 0
    assert payload["reasoning_effort"] == "none"
    assert payload["response_format"] == {"type": "json_object"}

    sent = payload["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]
    assert sent[1]["content"][0] == {"type": "text", "text": "Inspect this page."}
    image_part = sent[1]["content"][1]
    assert image_part["type"] == "image_url"
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == PNG_BYTES
    # Caller messages are not mutated.
    assert messages[1]["content"] == "Inspect this page."

    assert client.stats.calls == 1
    assert client.stats.ok_calls == 1
    assert client.stats.failed_calls == 0
    assert client.stats.prompt_tokens == 123
    assert client.stats.eval_tokens == 45
    assert client.stats.images_sent == 1
    assert client.stats.timeouts == 0
    summary = client.stats.to_dict()
    assert summary == {
        "calls": 1,
        "ok_calls": 1,
        "failed_calls": 0,
        "prompt_tokens": 123,
        "eval_tokens": 45,
        "seconds": round(client.stats.seconds, 2),
        "timeouts": 0,
        "images_sent": 1,
    }


def test_provider_client_deepseek_defaults_and_path_image(monkeypatch):
    captured = {}

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        captured["payload"] = payload
        return {"content": "featherless"}, {"input": 10, "output": 5, "cost": 0.001, "estimated": False}

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    jpeg_bytes = b"\xff\xd8\xff\xe0" + b"synthetic-jpeg"
    monkeypatch.setattr(bookmark_provider.Path, "read_bytes", lambda self: jpeg_bytes)
    image_path = bookmark_provider.Path("synthetic-page.jpg")
    client = ProviderClient(cloud_saved(), None, {"id": "job-2"})
    result = client.chat(
        [{"role": "user", "content": "Read the page."}],
        images=[image_path],
    )
    assert result["ok"] is True
    payload = captured["payload"]
    assert payload["model"] == "deepseek-chat"
    assert payload["max_tokens"] == 1600
    assert payload["temperature"] == 0
    assert payload["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in payload
    assert "response_format" not in payload
    image_part = payload["messages"][0]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert client.stats.images_sent == 1


def test_provider_client_sol_responses_adapter(monkeypatch):
    captured = {}

    def fake_chat(*args, **kwargs):
        raise AssertionError("chat_bookmark_response must not be used for Sol")

    def fake_responses(saved, db, job, payload, input_estimate, *, timeout=None):
        captured.update(payload=payload, input_estimate=input_estimate, timeout=timeout)
        response = {
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": '{"patches": [1]}'}],
                },
            ],
            "usage": {"input_tokens": 300, "output_tokens": 40},
        }
        used = {"input": 300, "output": 40, "cost": 0.5, "estimated": False}
        return response, used

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    monkeypatch.setattr(assistant, "openai_bookmark_response", fake_responses)
    saved = cloud_saved(url="https://api.openai.com/v1", model=assistant.OPENAI_SOL, key="sk-sol")
    client = ProviderClient(saved, None, {"id": "job-3"}, timeout=60.0)
    result = client.chat(
        [
            {"role": "system", "content": "You extract bookmarks."},
            {"role": "user", "content": "Inspect the page image."},
        ],
        images=[PNG_BYTES],
        fmt="json",
        num_predict=700,
    )

    assert result["ok"] is True
    assert result["content"] == '{"patches": [1]}'
    assert result["usage"] == {"input": 300, "output": 40, "cost": 0.5, "estimated": False}
    payload = captured["payload"]
    assert payload["model"] == assistant.OPENAI_SOL
    assert payload["store"] is False
    assert payload["instructions"] == "You extract bookmarks."
    assert payload["max_output_tokens"] == 700
    assert "tools" not in payload
    assert payload["text"] == {"format": {"type": "json_object"}}
    assert captured["timeout"] == 60.0
    items = payload["input"]
    assert len(items) == 1
    assert items[0]["role"] == "user"
    assert items[0]["content"][0] == {"type": "input_text", "text": "Inspect the page image."}
    image_part = items[0]["content"][1]
    assert image_part["type"] == "input_image"
    assert image_part["image_url"].startswith("data:image/png;base64,")
    assert client.stats.prompt_tokens == 300
    assert client.stats.eval_tokens == 40
    assert client.stats.images_sent == 1


# ---------------------------------------------------------------------------
# ProviderClient: error classification, retries, format fallback, safety
# ---------------------------------------------------------------------------


def make_sequence_fake(responses):
    calls = []

    def fake(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append({"payload": json.loads(json.dumps(payload)), "timeout": timeout})
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item

    return fake, calls


def test_provider_client_retries_transient_then_succeeds(monkeypatch):
    fake, calls = make_sequence_fake(
        [
            assistant.ProviderError(
                "Provider unavailable (connection error). Check the endpoint, key and model.",
                non_billable=True,
            ),
            (
                {"role": "assistant", "content": "recovered"},
                {"input": 20, "output": 10, "cost": 0.0, "estimated": False},
            ),
        ]
    )
    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=1)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is True
    assert result["content"] == "recovered"
    assert len(calls) == 2
    assert client.stats.calls == 2
    assert client.stats.ok_calls == 1
    assert client.stats.failed_calls == 1
    assert client.stats.prompt_tokens == 20
    assert client.stats.eval_tokens == 10
    assert client.stats.timeouts == 0


@pytest.mark.parametrize(
    "error",
    [
        assistant.ProviderError("Provider returned HTTP 500. Check the endpoint and model.", status=500),
        assistant.ProviderError("Provider returned HTTP 503. Check the endpoint and model.", status=503),
        assistant.ProviderError("Provider rate limit reached (429). Try again shortly.", status=429, non_billable=True),
        ConnectionResetError("connection reset by peer"),
    ],
)
def test_provider_client_retries_transient_errors(monkeypatch, error):
    fake, calls = make_sequence_fake(
        [error, ({"content": "ok"}, {"input": 1, "output": 2, "cost": 0.0, "estimated": False})]
    )
    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=1)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is True
    assert len(calls) == 2
    assert client.stats.failed_calls == 1
    assert client.stats.ok_calls == 1


@pytest.mark.parametrize(
    "error",
    [
        assistant.ProviderError("Provider returned HTTP 400. Check the endpoint and model.", status=400),
        assistant.ProviderError("Authentication failed (401). Check the API key for this endpoint.", status=401, non_billable=True),
        assistant.ProviderError("Provider balance is insufficient (402).", status=402, non_billable=True),
        assistant.ProviderError("Provider denied access (403). Check key permissions.", status=403, non_billable=True),
        assistant.SpendingLimit("Assistant budget reached"),
        ValueError("Unexpected provider response"),
    ],
)
def test_provider_client_does_not_retry_permanent_errors(monkeypatch, error):
    fake, calls = make_sequence_fake([error, ({"content": "never"}, {"input": 1, "output": 2})])
    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=1)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is False
    assert result["content"] == ""
    assert result["usage"] == {}
    assert result["error_kind"] == "permanent"
    assert result["error"]
    assert len(calls) == 1
    assert client.stats.calls == 1
    assert client.stats.failed_calls == 1
    assert client.stats.ok_calls == 0


def test_provider_client_timeout_retries_and_counts(monkeypatch):
    fake, calls = make_sequence_fake([TimeoutError("timed out"), TimeoutError("timed out")])
    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=1)
    result = client.chat([{"role": "user", "content": "hello"}], timeout=5.0)
    assert result["ok"] is False
    assert result["error_kind"] == "timeout"
    assert "TimeoutError" in result["error"]
    assert len(calls) == 2
    assert calls[0]["timeout"] == 5.0
    assert client.stats.calls == 2
    assert client.stats.failed_calls == 2
    assert client.stats.ok_calls == 0
    assert client.stats.timeouts == 2


def test_provider_client_wrapped_connection_error_near_timeout_is_timeout(monkeypatch):
    def slow_failure(saved, db, job, payload, input_estimate, *, timeout=None):
        time.sleep(0.03)
        raise assistant.ProviderError(
            "Provider unavailable (connection error). Check the endpoint, key and model.",
            non_billable=True,
        )

    monkeypatch.setattr(assistant, "chat_bookmark_response", slow_failure)
    client = ProviderClient(local_saved(), None, None, timeout=0.02, max_retries=0)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is False
    assert result["error_kind"] == "timeout"
    assert client.stats.calls == 1
    assert client.stats.timeouts == 1
    assert client.stats.failed_calls == 1


def test_provider_client_retries_without_response_format(monkeypatch):
    def fake(saved, db, job, payload, input_estimate, *, timeout=None):
        if "response_format" in payload:
            raise assistant.ProviderError(
                "Provider returned HTTP 400. Check the endpoint and model.", status=400
            )
        return {"content": '{"ok": true}'}, {"input": 5, "output": 3, "cost": 0.0, "estimated": False}

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=0)
    result = client.chat([{"role": "user", "content": "return json"}], fmt="json")
    assert result["ok"] is True
    assert result["content"] == '{"ok": true}'
    assert client.stats.calls == 2
    assert client.stats.failed_calls == 1
    assert client.stats.ok_calls == 1


def test_provider_client_redacts_secrets_and_endpoints(monkeypatch):
    secret = "sk-supersecret12345"

    def failing(saved, db, job, payload, input_estimate, *, timeout=None):
        raise ValueError(f"boom key {secret} at https://private.example/v1")

    monkeypatch.setattr(assistant, "chat_bookmark_response", failing)
    client = ProviderClient(cloud_saved(key=secret), None, None, max_retries=0)
    result = client.chat([{"role": "user", "content": "private document text"}])
    assert result["ok"] is False
    assert secret not in result["error"]
    assert "private.example" not in result["error"]
    assert "private document text" not in result["error"]
    assert "***" in result["error"]
    assert "<endpoint>" in result["error"]


def test_classify_error_kinds():
    assert classify_error(TimeoutError()) == "timeout"
    assert classify_error(RuntimeError("request timed out")) == "timeout"
    assert classify_error(assistant.ProviderError("Provider returned HTTP 408.", status=408)) == "timeout"
    assert classify_error(
        assistant.ProviderError(
            "Provider unavailable (connection error).", non_billable=True
        ),
        elapsed=9.5,
        timeout=10.0,
    ) == "timeout"
    assert classify_error(
        assistant.ProviderError(
            "Provider unavailable (connection error).", non_billable=True
        ),
        elapsed=0.1,
        timeout=10.0,
    ) == "transient"
    assert classify_error(assistant.ProviderError("rate limit", status=429)) == "transient"
    assert classify_error(assistant.ProviderError("server", status=503)) == "transient"
    assert classify_error(assistant.ProviderError("auth", status=401)) == "permanent"
    assert classify_error(assistant.ProviderError("bad request", status=400)) == "permanent"
    assert classify_error(assistant.SpendingLimit("Assistant budget reached")) == "permanent"
    assert classify_error(ValueError("Unexpected provider response")) == "permanent"


class _BusyDB:
    def jobs(self, states=None, limit=200):
        return [{"id": "ocr-job", "state": "processing", "actual_device": "gpu"}]


def test_provider_client_local_gpu_busy_is_permanent_no_retry(monkeypatch):
    calls = []
    monkeypatch.setattr(assistant, "request", lambda *args, **kwargs: calls.append((args, kwargs)))
    client = ProviderClient(local_saved(), _BusyDB(), {"id": "verify-job"}, timeout=10.0, max_retries=2)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is False
    assert result["error_kind"] == "permanent"
    assert "GPU busy" in result["error"]
    assert calls == []
    assert client.stats.calls == 1
    assert client.stats.failed_calls == 1
    assert client.stats.timeouts == 0


def test_gpu_guard_blocks_same_processing_job_and_does_not_use_default_200_limit():
    class DB:
        def jobs(self, states=None, limit=200):
            assert states == {"processing"}
            assert limit > 200
            return [{"id": "same-job", "state": "processing", "actual_device": "gpu"}]

    config = type("Config", (), {"mode": "local"})()
    with pytest.raises(assistant.LocalGpuBusy):
        assistant._ensure_local_gpu_available(config, DB(), {"id": "same-job"})
    cloud = type("Config", (), {"mode": "cloud"})()
    assistant._ensure_local_gpu_available(cloud, DB(), {"id": "same-job"})


def test_classify_error_gpu_busy_is_permanent():
    assert classify_error(assistant.LocalGpuBusy("GPU busy with OCR. Retry after processing.")) == "permanent"
    assert classify_error(ValueError("GPU busy with OCR. Retry after processing.")) == "permanent"


def test_provider_client_uses_remaining_deadline_for_retry(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(bookmark_provider.time, "monotonic", lambda: now[0])
    calls = []

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            now[0] += 5.0
            raise assistant.ProviderError("rate limit", status=429)
        return {"role": "assistant", "content": "ok"}, {"input": 1, "output": 2, "cost": 0.0, "estimated": False}

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    client = ProviderClient(local_saved(), None, None, timeout=10.0, max_retries=1)
    result = client.chat(
        [{"role": "user", "content": "hello"}],
        timeout=10.0,
        deadline=112.0,
    )
    assert result["ok"] is True
    assert result["content"] == "ok"
    assert calls == [10.0, 7.0]


def test_provider_client_no_retry_when_deadline_exhausted(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(bookmark_provider.time, "monotonic", lambda: now[0])
    calls = []

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append(timeout)
        now[0] += 8.0
        raise ConnectionResetError("connection reset by peer")

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    client = ProviderClient(local_saved(), None, None, timeout=10.0, max_retries=2, deadline=108.0)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is False
    assert result["error_kind"] == "timeout"
    assert "deadline" in result["error"]
    assert calls == [8.0]
    assert client.stats.calls == 1
    assert client.stats.failed_calls == 1


def test_provider_client_cancel_propagates_before_retry(monkeypatch):
    calls = []
    cancel_calls = []

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append(timeout)
        raise ConnectionResetError("connection reset by peer")

    def cancel():
        cancel_calls.append(1)
        if len(cancel_calls) >= 2:
            raise assistant.Cancelled("cancelled")

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    client = ProviderClient(local_saved(), None, None, max_retries=2)
    with pytest.raises(assistant.Cancelled, match="cancelled"):
        client.chat([{"role": "user", "content": "hello"}], cancel=cancel)
    assert len(calls) == 1
    assert len(cancel_calls) == 2


def test_provider_client_shared_attempt_limit_caps_retries(monkeypatch):
    calls = []

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    client = ProviderClient(
        local_saved(), None, None, timeout=10.0, max_retries=3, attempt_limit=2
    )
    result = client.chat([{"role": "user", "content": "hello"}], timeout=5.0)
    assert result["ok"] is False
    assert len(calls) == 2
    assert client.stats.calls == 2
    # A later stage using the same shared client cannot start another attempt.
    later = client.chat([{"role": "user", "content": "again"}], timeout=5.0)
    assert later["ok"] is False
    assert later["error"] == "call_limit_exhausted"
    assert len(calls) == 2
    assert client.stats.calls == 2


def test_provider_client_rejects_response_completed_after_deadline(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(bookmark_provider.time, "monotonic", lambda: now[0])

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        now[0] += 6.0
        return {
            "role": "assistant",
            "content": "ok",
        }, {"input": 1, "output": 2, "cost": 0.0, "estimated": False}

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    client = ProviderClient(
        local_saved(), None, None, timeout=10.0, max_retries=1, deadline=105.0
    )
    result = client.chat([{"role": "user", "content": "hello"}], timeout=5.0)
    assert result["ok"] is False
    assert result["error_kind"] == "timeout"
    assert result["content"] == ""
    assert client.stats.ok_calls == 0
    assert client.stats.failed_calls == 1
    assert client.stats.timeouts == 1


def test_request_aborts_slow_trickle_response_after_deadline(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(assistant.time, "monotonic", lambda: now[0])

    class SlowResponse:
        def __init__(self):
            self.chunks = iter([b'{"partial":', b" true}"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def settimeout(self, value):
            self.timeout = value

        def read1(self, size):
            now[0] += 1.0
            return next(self.chunks, b"")

    class Opener:
        def open(self, *args, **kwargs):
            return SlowResponse()

    monkeypatch.setattr(
        assistant.urllib.request,
        "build_opener",
        lambda *args, **kwargs: Opener(),
    )
    saved = local_saved()
    with pytest.raises(assistant.ProviderError, match="timed out"):
        assistant.request(saved, "chat/completions", {"hello": "world"}, timeout=1.5)


def test_request_aborts_slow_trickle_headers_after_deadline():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    stop = threading.Event()

    def serve():
        try:
            conn, _ = listener.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b"HTTP/1.0 200 OK\r\n")
                for i in range(30):
                    if stop.is_set():
                        return
                    conn.sendall(f"X-Slow-{i}: value\r\n".encode())
                    time.sleep(0.1)
                conn.sendall(b"\r\n")
        except Exception:
            pass

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    saved = {
        "config": {
            "mode": "local",
            "allow_http": True,
            "url": f"http://127.0.0.1:{port}/v1",
            "model": "tiny",
        }
    }
    started = time.monotonic()
    try:
        with pytest.raises(assistant.ProviderError, match="timed out"):
            assistant.request(
                saved, "chat/completions", {"hello": "world"}, timeout=0.5
            )
        elapsed = time.monotonic() - started
        assert elapsed < 1.2
    finally:
        stop.set()
        listener.close()
        worker.join(timeout=1.0)


def test_provider_client_preserves_transient_error_kind_after_retries(monkeypatch):
    fake, calls = make_sequence_fake(
        [
            assistant.ProviderError("rate limit", status=429),
            assistant.ProviderError("rate limit", status=429),
        ]
    )
    monkeypatch.setattr(assistant, "chat_bookmark_response", fake)
    client = ProviderClient(local_saved(), None, None, max_retries=1)
    result = client.chat([{"role": "user", "content": "hello"}])
    assert result["ok"] is False
    assert result["error_kind"] == "transient"
    assert len(calls) == 2


def test_provider_stats_defaults_and_to_dict():
    stats = ProviderStats()
    assert stats.to_dict() == {
        "calls": 0,
        "ok_calls": 0,
        "failed_calls": 0,
        "prompt_tokens": 0,
        "eval_tokens": 0,
        "seconds": 0.0,
        "timeouts": 0,
        "images_sent": 0,
    }


def test_estimate_tokens_counts_images_without_base64_bloat():
    text = {"type": "text", "text": "x" * 300}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 100000}}
    assert bookmark_provider.estimate_tokens(text) < 200
    assert bookmark_provider.estimate_tokens(image) == 3600


# ---------------------------------------------------------------------------
# extract_json
# ---------------------------------------------------------------------------


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json("```json\n{\"patches\": [1, 2]}\n```") == {"patches": [1, 2]}
    assert extract_json('Here is the result: {"a": [1, 2]} thanks') == {"a": [1, 2]}
    assert extract_json("prefix [1, 2, 3] trailing") == [1, 2, 3]
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json("") is None
    assert extract_json("   ") is None
    assert extract_json(None) is None
    assert extract_json("no json here") is None
    assert extract_json('{"broken": ') is None
