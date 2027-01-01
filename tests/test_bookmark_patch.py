"""Tests for the provider-agnostic patch-only bookmark editor."""
from __future__ import annotations

import json

import pytest

from folderocr import bookmark_patch as bp

RESULT_KEYS = {
    "outline",
    "seed_outline",
    "stats",
    "rounds",
    "accepted",
    "rejected",
    "stop_reason",
    "budget_exhausted",
    "ok",
    "seconds",
}


# --------------------------------------------------------------------------- synthetic pages
def _ln(text, y0, *, size=10.0, bold=False, x0=0.10, x1=0.85):
    return {
        "text": text,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y0 + 0.03,
        "size": size,
        "bold": bold,
    }


def _heading_page(heading):
    return [
        _ln(heading, 0.10, size=18.0, bold=True),
        _ln("This paragraph explains the procedure in plain prose for the operator.", 0.30),
        _ln("Refer to the diagram before starting any adjustment work.", 0.36),
    ]


def _doc_pages():
    """5 pages: cover, Introduction (p2), Brake Tests (p3), Fuel System (p4), prose only (p5)."""
    return [
        [_ln("COVER", 0.06, size=18.0, bold=True), _ln("MOTOR MAINTENANCE MANUAL", 0.25, size=20.0, bold=True)],
        _heading_page("Introduction"),
        _heading_page("Brake Tests"),
        _heading_page("Fuel System"),
        [
            _ln("This page lists general safety precautions for workshop staff.", 0.30),
            _ln("Wear protective gloves at all times.", 0.36),
        ],
    ]


def _base_seed():
    return [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3]]


# --------------------------------------------------------------------------- fake provider
class _Stats:
    def __init__(self):
        self.calls = 0
        self.ok_calls = 0
        self.failed_calls = 0
        self.timeouts = 0
        self.seconds = 0.0

    def to_dict(self):
        return {
            "calls": self.calls,
            "ok_calls": self.ok_calls,
            "failed_calls": self.failed_calls,
            "timeouts": self.timeouts,
            "seconds": self.seconds,
        }


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.stats = _Stats()

    def chat(self, messages, tag="", fmt="json", timeout=None, **_kwargs):
        self.stats.calls += 1
        self.calls.append({"tag": tag, "fmt": fmt, "timeout": timeout, "messages": messages})
        if not self.responses:
            raise AssertionError(f"unexpected provider call (tag={tag})")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            self.stats.failed_calls += 1
            raise item
        r = dict(item)
        r.setdefault("elapsed", 0.01)
        if r.get("ok"):
            self.stats.ok_calls += 1
        else:
            self.stats.failed_calls += 1
        return r


def _ok_json(obj, *, elapsed=0.02):
    return {
        "ok": True,
        "content": json.dumps(obj),
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "elapsed": elapsed,
        "error": None,
        "raw": {"secret": "do-not-return"},
    }


def _fail(error="provider timeout", kind="timeout"):
    return {"ok": False, "content": "", "error": error, "error_kind": kind, "usage": {}, "elapsed": 1.5, "raw": None}


@pytest.fixture
def install_provider(monkeypatch):
    def _install(responses):
        provider = FakeProvider(responses)
        created = {}

        def factory(saved, db, job, timeout=180.0, max_retries=1):
            created.update(saved=saved, db=db, job=job, timeout=timeout, max_retries=max_retries)
            return provider

        monkeypatch.setattr(bp, "ProviderClient", factory)
        provider.created = created
        return provider

    return _install


def _run(seed, lines, provider, **kwargs):
    params = {
        "seed_outline": seed,
        "lines": lines,
        "pages": len(lines),
        "title": "Motor Maintenance Manual",
        "saved": {"api_key": "sk-test-key12"},
        "db": None,
        "job": {"id": 3},
        "max_calls": 6,
        "max_rounds": 3,
        "timeout": 30.0,
    }
    params.update(kwargs)
    result = bp.run_patch_only(**params)
    assert set(result) == RESULT_KEYS
    return result


# --------------------------------------------------------------------------- (a) no-op / failure
def test_noop_provider_leaves_seed_outline_unchanged(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider([_ok_json({"patches": []}), _ok_json({"patches": []})])
    progress = []
    result = _run(seed, lines, provider, progress=progress.append)

    assert result["outline"] == seed
    assert result["seed_outline"] == seed
    assert result["accepted"] == []
    assert result["rejected"] == []
    assert result["ok"] is True
    assert result["budget_exhausted"] is False
    assert result["stop_reason"] == "no_more_patches+add_scan:ok"
    assert [c["tag"] for c in provider.calls] == ["patch-r00", "add-scan-0"]
    assert all(c["fmt"] == "json" and c["timeout"] == 30.0 for c in provider.calls)
    assert provider.created["max_retries"] == 1
    assert provider.created["timeout"] == 30.0
    assert provider.created["saved"] == {"api_key": "sk-test-key12"}
    assert provider.created["job"] == {"id": 3}
    assert result["stats"]["calls"] == 2
    assert result["stats"]["provider"]["calls"] == 2
    assert result["stats"]["rounds"] == 2
    assert len(result["rounds"]) == 2
    assert [r["phase"] for r in result["rounds"]] == ["patch", "add_scan"]

    # progress strings are short, prompt-free; raw prompts/payloads never leak into the result
    assert progress and all(isinstance(s, str) and len(s) <= 160 for s in progress)
    dumped = json.dumps(result)
    assert "CURRENT OUTLINE + PAGE EVIDENCE" not in dumped
    assert "sk-test-key" not in dumped
    assert "do-not-return" not in dumped


def test_provider_failure_leaves_seed_outline_unchanged(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider([_fail("timeout talking to http://192.0.2.1/api key=abc", "timeout")])
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["seed_outline"] == seed
    assert result["ok"] is True
    assert result["budget_exhausted"] is False
    assert result["stop_reason"] == "provider_error:timeout+add_scan:skipped_provider_error"
    assert len(provider.calls) == 1
    assert result["stats"]["calls"] == 1
    assert result["accepted"] == []
    assert result["rejected"] == []
    assert result["rounds"][0]["ok"] is False
    dumped = json.dumps(result)
    assert "192.0.2.1" not in dumped
    assert "sk-test-key" not in dumped


def test_provider_exception_is_classified_and_leaves_seed_unchanged(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider([RuntimeError("socket closed sk-live-secret12")])
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["ok"] is True
    assert result["stop_reason"] == "provider_error:exception:RuntimeError+add_scan:skipped_provider_error"
    assert len(provider.calls) == 1
    assert "sk-live-secret" not in json.dumps(result)


def test_zero_call_budget_skips_provider_and_keeps_seed(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider([])

    def broken_progress(_text):
        raise RuntimeError("progress sink failed")

    result = _run(seed, lines, provider, max_calls=0, progress=broken_progress)

    assert result["outline"] == seed
    assert result["ok"] is True
    assert result["budget_exhausted"] is True
    assert result["stop_reason"] == "budget_exhausted+add_scan:budget"
    assert provider.calls == []
    assert result["stats"]["calls"] == 0


# --------------------------------------------------------------------------- (b) rename + move
def test_invalid_seed_row_fixed_by_rename_and_move(install_provider):
    lines = _doc_pages()
    seed = [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tosts", 2]]
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        {"op": "rename", "id": 2, "title": "Brake Tests", "reason": "garbled title"},
                        {"op": "move", "id": 2, "page": 3, "reason": "chapter starts on physical p3"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3]]
    assert result["seed_outline"] == seed
    assert result["ok"] is True
    assert result["stats"]["accepted"] == 2
    assert result["stats"]["rejected"] == 0
    assert len(result["accepted"]) == 2
    assert all(a["accepted"] is True and a.get("combined") is True for a in result["accepted"])
    assert result["rejected"] == []
    assert result["stop_reason"] == "accepted_all_rounds+add_scan:ok"
    assert [c["tag"] for c in provider.calls] == ["patch-r00", "add-scan-0"]


def test_rename_move_to_invalid_destination_is_rejected(install_provider):
    lines = _doc_pages()
    seed = [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tosts", 2]]
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        {"op": "rename", "id": 2, "title": "Brake Tests", "reason": "garbled title"},
                        {"op": "move", "id": 2, "page": 5, "reason": "wrong page"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    # combined transition fails; individual rename without move also fails; nothing applied
    assert result["outline"] == seed
    assert result["stats"]["accepted"] == 0
    assert result["stats"]["rejected"] == 2
    assert {r["reason"] for r in result["rejected"]} == {"page_evidence_failed"}
    assert result["stop_reason"] == "empty_patches+add_scan:ok"


def test_combined_transition_failure_falls_back_to_individual_ops(install_provider):
    lines = [
        [_ln("COVER", 0.06, size=18.0, bold=True), _ln("MOTOR MAINTENANCE MANUAL", 0.25, size=20.0, bold=True)],
        _heading_page("Brake Tests"),
        _heading_page("Fuel System"),
    ]
    seed = [[1, "Cover", 1], [1, "Brake Tosts", 2]]
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        {"op": "rename", "id": 1, "title": "Brake Tests", "reason": "garbled title"},
                        {"op": "reparent", "id": 1, "level": 3, "reason": "too deep"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    # combined rename+reparent is rejected by the hierarchy check; the rename alone is then accepted
    assert result["outline"] == [[1, "Cover", 1], [1, "Brake Tests", 2]]
    assert result["stats"]["accepted"] == 1
    assert result["stats"]["rejected"] == 1
    accepted = result["accepted"][0]
    assert accepted["op"] == "rename" and accepted.get("combined") is False
    assert accepted["rule"] == "strict_page_evidence"
    rejected = result["rejected"][0]
    assert rejected["op"] == "reparent" and rejected["reason"] == "hierarchy_invalid"


def test_reparent_to_valid_level_is_accepted(install_provider):
    lines = _doc_pages()
    seed = [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3]]
    provider = install_provider(
        [
            _ok_json({"patches": [{"op": "reparent", "id": 2, "level": 2, "reason": "sub-section"}]}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2], [2, "Brake Tests", 3]]
    assert result["accepted"][0]["rule"] == "level_only"
    assert result["stats"]["accepted"] == 1
    assert result["stats"]["rejected"] == 0


# --------------------------------------------------------------------------- (c) add + rejections
def test_add_missing_validated_heading_but_reject_invalid_and_duplicate(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        {"op": "add", "title": "Fuel System", "level": 1, "page": 4, "reason": "missing chapter"},
                        {"op": "add", "title": "Brake Tests", "level": 1, "page": 3, "reason": "duplicate"},
                        {"op": "add", "title": "Turbocharger Installation", "level": 1, "page": 5, "reason": "not printed"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3], [1, "Fuel System", 4]]
    assert result["stats"]["accepted"] == 1
    assert result["stats"]["rejected"] == 2
    accepted = result["accepted"][0]
    assert accepted["op"] == "add" and accepted["accepted"] is True
    assert accepted["parsed"]["title"] == "Fuel System"
    assert accepted["rule"] == "strict_page_evidence"
    assert [r["reason"] for r in result["rejected"]] == ["duplicate_same_page", "page_evidence_failed"]
    assert all(r["accepted"] is False for r in result["rejected"])
    assert result["stop_reason"] == "empty_patches+add_scan:ok"
    assert [c["tag"] for c in provider.calls] == ["patch-r00", "patch-r01(retry2)", "add-scan-0"]


def test_add_with_invalid_level_jump_is_rejected(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider(
        [
            _ok_json({"patches": [{"op": "add", "title": "Fuel System", "level": 4, "page": 4, "reason": "bad level"}]}),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["stats"]["accepted"] == 0
    assert result["rejected"][0]["reason"] == "hierarchy_invalid"


def test_add_scan_only_allows_add_and_rename(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider(
        [
            _ok_json({"patches": []}),
            _ok_json(
                {
                    "patches": [
                        {"op": "add", "title": "Fuel System", "level": 1, "page": 4, "reason": "missing"},
                        {"op": "delete", "id": 2, "reason": "not allowed in this pass"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3], [1, "Fuel System", 4]]
    assert result["stats"]["accepted"] == 1
    assert [r["reason"] for r in result["rejected"]] == ["not_allowed_in_add_pass"]
    assert result["rejected"][0]["op"] == "delete"
    assert result["stop_reason"] == "no_more_patches+add_scan:ok"
    assert [c["tag"] for c in provider.calls] == ["patch-r00", "add-scan-0", "add-scan-1"]
    retry_prompt = provider.calls[2]["messages"][-1]["content"]
    assert "not_allowed_in_add_pass" in retry_prompt


# --------------------------------------------------------------------------- (d) delete rules
def test_delete_junk_row_but_refuse_validated_and_cover_rows(install_provider):
    lines = _doc_pages()
    seed = [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3], [1, "Index of Part Numbers", 4]]
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        {"op": "delete", "id": 3, "reason": "repeated index listing junk"},
                        {"op": "delete", "id": 2, "reason": "remove chapter"},
                        {"op": "delete", "id": 0, "reason": "remove cover"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2], [1, "Brake Tests", 3]]
    assert result["stats"]["accepted"] == 1
    assert result["stats"]["rejected"] == 2
    accepted = result["accepted"][0]
    assert accepted["op"] == "delete" and accepted["id"] == 3
    assert accepted["rule"] == "junk_title"
    assert [r["reason"] for r in result["rejected"]] == ["validated_entry_preserved", "cover_preserved"]
    assert [r["id"] for r in result["rejected"]] == [2, 0]
    assert result["stop_reason"] == "empty_patches+add_scan:ok"


def test_caption_like_row_may_be_deleted(install_provider):
    lines = _doc_pages()
    seed = [[1, "Cover", 1], [1, "Introduction", 2], [1, "Piping Diagram", 4]]
    provider = install_provider(
        [
            _ok_json({"patches": [{"op": "delete", "id": 2, "reason": "diagram label"}]}),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == [[1, "Cover", 1], [1, "Introduction", 2]]
    assert result["accepted"][0]["rule"] == "caption_like"


# --------------------------------------------------------------------------- misc guards
def test_malformed_patches_are_rejected_safely(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider(
        [
            _ok_json(
                {
                    "patches": [
                        "not-an-object",
                        {"op": "explode", "id": 1},
                        {"op": "rename", "title": "Missing Identifier"},
                        {"op": "rename", "id": 99, "title": "Unknown Row"},
                    ]
                }
            ),
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["stats"]["accepted"] == 0
    assert [r["reason"] for r in result["rejected"]] == ["not_an_object", "unknown_op", "missing_id", "unknown_id"]


def test_unparseable_response_retries_without_state_change(install_provider):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider(
        [
            {"ok": True, "content": "I cannot answer in JSON today.", "usage": {}, "elapsed": 0.1, "error": None},
            _ok_json({"patches": []}),
            _ok_json({"patches": []}),
        ]
    )
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["rounds"][0]["parse_error"] == "response_not_json"
    assert result["stats"]["calls"] == 3
    assert result["stop_reason"] == "empty_patches+add_scan:ok"


def test_internal_error_falls_back_to_seed_outline(install_provider, monkeypatch):
    lines = _doc_pages()
    seed = _base_seed()
    provider = install_provider([_ok_json({"patches": []})])

    def boom(*_args, **_kwargs):
        raise RuntimeError("validator exploded")

    monkeypatch.setattr(bp.V, "validate_destination", boom)
    result = _run(seed, lines, provider)

    assert result["outline"] == seed
    assert result["seed_outline"] == seed
    assert result["ok"] is False
    assert result["stop_reason"] == "internal_error:RuntimeError"
    assert result["accepted"] == []
    assert result["rejected"] == []
    assert result["rounds"] == []


def test_transient_provider_error_stops_with_transient_reason(install_provider):
    provider = install_provider([_fail("rate limit", "transient")])
    seed = _base_seed()
    result = _run(seed, _doc_pages(), provider)
    assert result["outline"] == seed
    assert result["stop_reason"] == "provider_error:transient+add_scan:skipped_provider_error"
    assert len(provider.calls) == 1


def test_cancel_before_call_propagates_without_provider(install_provider):
    from folderocr import assistant

    provider = install_provider([])

    def cancel():
        raise assistant.Cancelled("stop now")

    with pytest.raises(assistant.Cancelled, match="stop now"):
        _run(_base_seed(), _doc_pages(), provider, cancel=cancel)
    assert provider.calls == []


def test_cancel_after_provider_response_propagates_before_apply(install_provider):
    from folderocr import assistant

    provider = install_provider(
        [_ok_json({"patches": [{"op": "add", "title": "Fuel System", "level": 1, "page": 4, "reason": "missing"}]})]
    )
    flag = {"cancel": False}
    original = provider.chat

    def chat(*args, **kwargs):
        result = original(*args, **kwargs)
        flag["cancel"] = True
        return result

    provider.chat = chat

    def cancel():
        if flag["cancel"]:
            raise assistant.Cancelled("cancelled after response")

    with pytest.raises(assistant.Cancelled, match="cancelled after response"):
        _run(_base_seed(), _doc_pages(), provider, cancel=cancel)
    assert len(provider.calls) == 1


def test_progress_exception_is_non_fatal_but_cancel_is_not(install_provider):
    from folderocr import assistant

    provider = install_provider([_ok_json({"patches": []}), _ok_json({"patches": []})])
    seed = _base_seed()

    def noisy_progress(_message):
        raise assistant.Cancelled("progress UI failed")

    result = _run(seed, _doc_pages(), provider, progress=noisy_progress)
    assert result["outline"] == seed
    assert result["ok"] is True


def test_patch_timeout_uses_remaining_wall_clock_budget(install_provider, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(bp.time, "monotonic", lambda: now[0])
    provider = install_provider([_fail("timed out", "timeout")])
    original = provider.chat

    def chat(*args, **kwargs):
        result = original(*args, **kwargs)
        now[0] += 11.0
        return result

    provider.chat = chat
    seed = _base_seed()
    result = _run(seed, _doc_pages(), provider, max_seconds=10.0, timeout=30.0)
    assert result["outline"] == seed
    assert len(provider.calls) == 1
    assert 0 < provider.calls[0]["timeout"] <= 10.0
    assert result["budget_exhausted"] is True


def test_patch_real_provider_no_retry_after_deadline_exhausted(monkeypatch):
    from folderocr import assistant

    now = [100.0]
    monkeypatch.setattr(bp.time, "monotonic", lambda: now[0])
    calls = []

    def fake_chat(saved, db, job, payload, input_estimate, *, timeout=None):
        calls.append(timeout)
        now[0] += 5.0
        raise TimeoutError("timed out")

    monkeypatch.setattr(assistant, "chat_bookmark_response", fake_chat)
    seed = _base_seed()
    result = bp.run_patch_only(
        seed_outline=seed,
        lines=_doc_pages(),
        pages=5,
        title="Motor Maintenance Manual",
        saved={
            "config": {
                "mode": "local",
                "allow_http": True,
                "url": "http://localhost:11434/v1",
                "model": "qwen3.5:9b",
                "automatic": True,
            }
        },
        db=None,
        job={"id": "patch-deadline"},
        max_calls=4,
        max_seconds=5.0,
        max_rounds=2,
        timeout=30.0,
    )
    assert result["outline"] == seed
    assert calls == [5.0]
    assert result["stop_reason"].startswith("provider_error:timeout")


def test_patch_gpu_busy_keeps_seed_outline(monkeypatch):
    from folderocr import assistant

    monkeypatch.setattr(
        assistant,
        "request",
        lambda *args, **kwargs: pytest.fail("GPU busy must not call provider"),
    )

    class BusyDB:
        def jobs(self, states=None, limit=200):
            return [{"id": "ocr", "state": "processing", "actual_device": "gpu"}]

    seed = _base_seed()
    result = bp.run_patch_only(
        seed_outline=seed,
        lines=_doc_pages(),
        pages=5,
        title="Motor Maintenance Manual",
        saved={
            "config": {
                "mode": "local",
                "allow_http": True,
                "url": "http://localhost:11434/v1",
                "model": "qwen3.5:9b",
                "automatic": True,
            }
        },
        db=BusyDB(),
        job={"id": "verify"},
        max_calls=4,
        max_seconds=60.0,
        max_rounds=2,
        timeout=10.0,
    )
    assert result["outline"] == seed
    assert result["stop_reason"].startswith("provider_error:permanent")
    assert result["stats"]["calls"] == 1


def test_normalize_op_aliases_and_fields():
    rename = bp.normalize_op({"op": "retitle", "target_id": "5", "new_title": "  Trouble   Shooting... "})
    assert rename["op"] == "rename"
    assert rename["id"] == 5
    assert rename["title"] == "Trouble Shooting"

    move = bp.normalize_op({"type": "change_page", "id": 3, "to_page": "p7", "title": "Brake Tests"})
    assert move["op"] == "move"
    assert move["page"] == 7
    assert move["also_title"] == "Brake Tests"

    add = bp.normalize_op({"action": "insert", "title": "Chapter 9 - Fuel System", "level": 9, "page": "p12"})
    assert add["op"] == "add"
    assert add["level"] == 6
    assert add["page"] == 12
    assert add["confidence"] == "medium"

    reparent = bp.normalize_op({"op": "level", "id": 4, "level": 0})
    assert reparent["op"] == "reparent"
    assert reparent["level"] == 1

    delete = bp.normalize_op({"op": "drop", "id": 6, "confidence": "HIGH"})
    assert delete["op"] == "delete"
    assert delete["confidence"] == "high"

    unknown = bp.normalize_op({"op": "replace_all", "id": 1})
    assert unknown["op"] == "replace_all"
    assert bp.normalize_op("not a dict")["op"] == ""
