"""Synthetic in-memory tests for the hybrid staged bookmark agent.

No artifacts, fixture files or network access are used: a tiny PyMuPDF
document and matching OCR/text lines are built in memory, and ``ProviderClient``
is replaced with scripted fakes.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pymupdf as fitz
import pytest

from folderocr import bookmark_hybrid as hybrid
from folderocr import bookmark_validate as V

PAGE_W, PAGE_H = 612.0, 792.0

PAGE_SPECS = [
    [
        {"text": "INTRODUCTION", "y0": 0.18, "size": 18.0, "bold": True},
        {"text": "This manual describes the inspection procedure for the unit.", "y0": 0.28},
        {"text": "Keep all guards in place while the machine is running.", "y0": 0.32},
    ],
    [
        {"text": "CONTENTS", "y0": 0.08, "size": 16.0, "bold": True},
        {"text": "INTRODUCTION", "y0": 0.20},
        {"text": "HYDRAULIC PUMP", "y0": 0.24},
        {"text": "MAINTENANCE", "y0": 0.28},
    ],
    [
        {"text": "HYDRAULIC PUMP", "y0": 0.18, "size": 18.0, "bold": True},
        {"text": "Inspect the pump seals and check for leakage every week.", "y0": 0.28},
        {"text": "Replace worn gaskets before reassembly of the unit.", "y0": 0.32},
    ],
]


def _normal_lines(specs):
    out = []
    for spec in specs:
        size = float(spec.get("size", 11.0))
        y0 = float(spec["y0"])
        height = max(0.012, min(0.03, size / PAGE_H * 1.15))
        out.append(
            {
                "text": spec["text"],
                "x0": float(spec.get("x0", 0.12)),
                "y0": y0,
                "x1": float(spec.get("x1", 0.88)),
                "y1": round(y0 + height, 4),
                "size": size,
                "bold": bool(spec.get("bold", False)),
            }
        )
    return out


def _ocr_record(norm_lines):
    lines = []
    for line in norm_lines:
        x0, y0, x1, y1 = line["x0"], line["y0"], line["x1"], line["y1"]
        lines.append(
            {
                "text": line["text"],
                "quad": [
                    [x0 * PAGE_W, y0 * PAGE_H],
                    [x1 * PAGE_W, y0 * PAGE_H],
                    [x1 * PAGE_W, y1 * PAGE_H],
                    [x0 * PAGE_W, y1 * PAGE_H],
                ],
            }
        )
    return {"size_pt": [PAGE_W, PAGE_H], "lines": lines}


def _scenario(page_specs=None):
    """Build (doc, records, features, lines) for a small in-memory document."""
    page_specs = page_specs or PAGE_SPECS
    doc = fitz.open()
    lines, records, features = [], [], []
    for number, specs in enumerate(page_specs, 1):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        for spec in specs:
            size = float(spec.get("size", 11.0))
            page.insert_text(
                (float(spec.get("x0", 0.12)) * PAGE_W, (float(spec["y0"]) + 0.012) * PAGE_H),
                spec["text"],
                fontsize=size,
            )
        norm = _normal_lines(specs)
        lines.append(norm)
        records.append(_ocr_record(norm))
        features.append({"kind": "cover" if number == 1 else "body", "folio": number, "headings": []})
    return doc, records, features, lines


def _stats_stub():
    return SimpleNamespace(
        calls=0, ok_calls=0, failed_calls=0, prompt_tokens=0, eval_tokens=0,
        seconds=0.0, timeouts=0, images_sent=0,
    )


def _result(provider, content, *, ok=True):
    provider.stats.calls += 1
    if ok:
        provider.stats.ok_calls += 1
    return {
        "ok": ok,
        "content": json.dumps(content) if ok else "",
        "usage": {"input": 10, "output": 5} if ok else {},
        "elapsed": 0.01,
        "error": None if ok else "connection refused",
        "raw": {},
    }


class FailingProvider:
    """Every chat call fails like an unreachable provider."""

    def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
        self.stats = _stats_stub()
        self.chats = 0

    def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
        self.chats += 1
        return _result(self, {}, ok=False)


def test_provider_failure_and_zero_budget_keep_seed(monkeypatch):
    doc, records, features, lines = _scenario()
    try:
        seed = [[1, "Introduction", 1], [1, "Hydraulic Pump", 3]]
        seen = []

        class TrackedFailingProvider(FailingProvider):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                seen.append(self)

        monkeypatch.setattr(hybrid, "ProviderClient", TrackedFailingProvider)

        failed = hybrid.run_hybrid(
            records, features, seed, {}, None, {"id": "job-1"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=6, max_seconds=60.0, body_extract=False, review=False,
        )
        assert failed["ok"] is False
        assert failed["method"] == "hybrid_staged"
        assert failed["outline"] == seed
        assert failed["seed_outline"] == seed
        assert failed["budget_exhausted"] is False
        assert failed["verify"]["pages"] == 3
        assert failed["verify"]["ok"] is True
        assert "error" in failed and failed["error"]
        assert seen and seen[0].chats >= 1

        # Zero budget: the provider is never asked to chat and the seed survives.
        zero = hybrid.run_hybrid(
            records, features, seed, {}, None, {"id": "job-1"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=0, max_seconds=60.0, body_extract=False, review=True,
        )
        assert zero["ok"] is False
        assert zero["outline"] == seed
        assert zero["seed_outline"] == seed
        assert zero["budget_exhausted"] is True
        assert seen[-1].chats == 0
        assert zero["stats"].get("calls", 0) == 0
    finally:
        doc.close()


def test_budget_exhaustion_preserves_unresolved_seed_rows(monkeypatch):
    page_two = PAGE_SPECS[1] + [
        # Partial heading: fails strict validation but is moderately supportive.
        {"text": "BOILER FEEDWATER TREATMENT AND AUXILIARY EQUIPMENT", "y0": 0.15},
    ]
    specs = [PAGE_SPECS[0], page_two, PAGE_SPECS[2]]
    doc, records, features, lines = _scenario(specs)
    try:
        seed = [
            [1, "Introduction", 1],
            [1, "Boiler Feedwater Treatment Guidelines", 2],
            [1, "Zzz Nonexistent Section", 3],
        ]
        strict_ok, evidence = V.validate_page(lines[1], seed[1][1], strict=True)
        assert strict_ok is False
        assert evidence["head_score"] >= 0.6  # original evidence supports this row

        class ScoutOnlyProvider:
            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()
                self.chats = 0

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                self.chats += 1
                if tag.startswith("scout"):
                    return _result(self, {"toc_or_index": [], "section_start": [], "figure_or_blank": [], "notes": ""})
                return _result(self, {}, ok=False)

        instances = []

        class TrackedScoutProvider(ScoutOnlyProvider):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                instances.append(self)

        monkeypatch.setattr(hybrid, "ProviderClient", TrackedScoutProvider)

        # One call is spent on the successful scout; adjudication of the two
        # unresolved seed rows then runs out of budget.
        out = hybrid.run_hybrid(
            records, features, seed, {}, None, {"id": "job-2"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=1, max_seconds=60.0, body_extract=False, review=True,
        )
        assert instances and instances[0].chats == 1
        assert instances[0].stats.ok_calls == 1
        assert out["budget_exhausted"] is True
        assert out["outline"] == seed
        assert out["seed_outline"] == seed
        assert out["verify"]["ok"] is True
        # The unsupported row is preserved under budget exhaustion, not deleted.
        assert [1, "Zzz Nonexistent Section", 3] in out["outline"]
        assert [1, "Boiler Feedwater Treatment Guidelines", 2] in out["outline"]
    finally:
        doc.close()


def test_end_to_end_mock_adds_validated_row(monkeypatch):
    doc, records, features, lines = _scenario()
    try:
        seed = [[1, "Introduction", 1]]

        class ScriptedProvider:
            last = None

            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()
                self.calls = []
                ScriptedProvider.last = self

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                self.calls.append(
                    {"tag": tag, "images": list(images or []), "fmt": fmt, "num_predict": num_predict}
                )
                if tag.startswith("scout"):
                    return _result(
                        self,
                        {
                            "toc_or_index": [2],
                            "section_start": [],
                            "figure_or_blank": [],
                            "notes": "contents on page 2",
                        },
                    )
                if tag.startswith("toc-"):
                    return _result(
                        self,
                        {
                            "list_kind": "contents",
                            "rows": [{"level": 1, "title": "Hydraulic Pump", "printed_page": "3"}],
                            "notes": "one entry",
                        },
                    )
                if tag.startswith("patch-review"):
                    return _result(self, {"patches": []})
                return _result(self, {"decisions": [], "patches": []})

        monkeypatch.setattr(hybrid, "ProviderClient", ScriptedProvider)

        out = hybrid.run_hybrid(
            records, features, seed, {"config": {}}, None, {"id": "job-3"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=12, max_seconds=60.0, body_extract=False, review=False,
        )
        assert out["ok"] is True
        assert out["method"] == "hybrid_staged"
        assert out["seed_outline"] == seed
        assert out["outline"] == [[1, "Introduction", 1], [1, "Hydraulic Pump", 3]]
        assert out["verify"]["ok"] is True
        assert out["verify"]["pages"] == 3
        assert out["counts"]["new_accepted_deterministic"] == 1
        assert out["budget_exhausted"] is False
        assert out["stats"]["calls"] >= 2
        assert out["stats"]["ok_calls"] == out["stats"]["calls"]

        provider = ScriptedProvider.last
        assert provider is not None
        tags = [call["tag"] for call in provider.calls]
        assert any(tag.startswith("scout") for tag in tags)
        assert "toc-p0002" in tags
        for call in provider.calls:
            assert call["fmt"] == "json"
            for image in call["images"]:
                assert isinstance(image, (bytes, bytearray)) and len(image) > 0
    finally:
        doc.close()


def test_hybrid_gpu_busy_keeps_seed_without_network(monkeypatch):
    from folderocr import assistant

    doc, records, features, lines = _scenario()
    try:
        seed = [[1, "Introduction", 1], [1, "Hydraulic Pump", 3]]
        monkeypatch.setattr(
            assistant,
            "request",
            lambda *args, **kwargs: pytest.fail("GPU busy must not call provider"),
        )

        class BusyDB:
            def jobs(self, states=None, limit=200):
                return [{"id": "ocr", "state": "processing", "actual_device": "gpu"}]

        saved = {
            "config": {
                "mode": "local",
                "allow_http": True,
                "url": "http://localhost:11434/v1",
                "model": "qwen3.5:9b",
                "automatic": True,
            }
        }
        out = hybrid.run_hybrid(
            records,
            features,
            seed,
            saved,
            BusyDB(),
            {"id": "verify-job"},
            doc,
            lines=lines,
            title="Test Manual",
            seed_method="structured_toc",
            max_calls=6,
            max_seconds=60.0,
            body_extract=False,
            review=False,
        )
        assert out["outline"] == seed
        assert out["seed_outline"] == seed
        assert out["ok"] is False
        assert out["stats"].get("calls", 0) >= 1
    finally:
        doc.close()


def test_hybrid_cancellation_propagates_and_progress_is_non_fatal(monkeypatch):
    from folderocr import assistant

    doc, records, features, lines = _scenario()
    try:
        seed = [[1, "Introduction", 1]]

        def cancel_now():
            raise assistant.Cancelled("cancelled before start")

        with pytest.raises(assistant.Cancelled, match="cancelled before start"):
            hybrid.run_hybrid(
                records, features, seed, {"config": {}}, None, {"id": "cancel-1"}, doc,
                lines=lines, title="Test Manual", seed_method="structured_toc",
                max_calls=12, max_seconds=60.0, body_extract=False, review=False,
                cancel=cancel_now,
            )

        flag = {"cancel": False}

        class CancelAfterResponseProvider:
            instances = []

            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()
                self.chats = 0
                CancelAfterResponseProvider.instances.append(self)

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                self.chats += 1
                result = _result(
                    self,
                    {"toc_or_index": [], "section_start": [], "figure_or_blank": [], "notes": ""},
                )
                flag["cancel"] = True
                return result

        monkeypatch.setattr(hybrid, "ProviderClient", CancelAfterResponseProvider)

        def cancel_after_chat():
            if flag["cancel"]:
                raise assistant.Cancelled("cancelled after provider response")

        with pytest.raises(assistant.Cancelled, match="cancelled after provider response"):
            hybrid.run_hybrid(
                records, features, seed, {}, None, {"id": "cancel-2"}, doc,
                lines=lines, title="Test Manual", seed_method="structured_toc",
                max_calls=12, max_seconds=60.0, body_extract=False, review=False,
                cancel=cancel_after_chat,
            )
        assert CancelAfterResponseProvider.instances[-1].chats == 1

        class FailingProgressProvider(FailingProvider):
            pass

        monkeypatch.setattr(hybrid, "ProviderClient", FailingProgressProvider)

        def broken_progress(_message):
            raise RuntimeError("progress UI failed")

        out = hybrid.run_hybrid(
            records, features, seed, {}, None, {"id": "progress"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=6, max_seconds=60.0, body_extract=False, review=False,
            progress=broken_progress,
        )
        assert out["outline"] == seed
    finally:
        doc.close()


def test_hybrid_budget_uses_wall_clock_remaining_for_calls(monkeypatch):
    doc, records, features, lines = _scenario()
    try:
        now = [100.0]
        monkeypatch.setattr(hybrid.time, "monotonic", lambda: now[0])
        seed = [[1, "Introduction", 1]]
        instances = []

        class SlowScoutProvider:
            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()
                self.calls = []
                self.deadline = None
                self.cancel = None
                instances.append(self)

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                self.calls.append({"tag": tag, "timeout": timeout})
                now[0] += 60.0
                return _result(
                    self,
                    {"toc_or_index": [2], "section_start": [], "figure_or_blank": [], "notes": ""},
                )

        monkeypatch.setattr(hybrid, "ProviderClient", SlowScoutProvider)
        out = hybrid.run_hybrid(
            records, features, seed, {}, None, {"id": "deadline"}, doc,
            lines=lines, title="Test Manual", seed_method="structured_toc",
            max_calls=12, max_seconds=50.0, body_extract=False, review=False,
        )
        provider = instances[0]
        assert len(provider.calls) == 1
        assert 0 < provider.calls[0]["timeout"] <= 50.0
        assert provider.deadline is not None
        assert out["outline"] == seed
        assert out["budget_exhausted"] is True
    finally:
        doc.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
