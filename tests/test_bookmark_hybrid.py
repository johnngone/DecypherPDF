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


def test_page_sorted_fallback_does_not_reapply_printed_indentation(monkeypatch):
    from folderocr import bookmark_deterministic as det

    specs = [
        [{"text": "MANUAL", "y0": 0.12, "size": 20.0, "bold": True}],
        [
            {"text": "TABLE OF CONTENTS", "y0": 0.06, "size": 16.0, "bold": True, "x0": 0.3},
            {"text": "PART ONE", "y0": 0.18, "x0": 0.08},
            {"text": "2", "y0": 0.18, "x0": 0.88, "x1": 0.93},
            {"text": "ALPHA", "y0": 0.22, "x0": 0.12},
            {"text": "2", "y0": 0.22, "x0": 0.88, "x1": 0.93},
            {"text": "BETA", "y0": 0.26, "x0": 0.12},
            {"text": "3", "y0": 0.26, "x0": 0.88, "x1": 0.93},
            {"text": "ONE", "y0": 0.30, "x0": 0.16},
            {"text": "2", "y0": 0.30, "x0": 0.88, "x1": 0.93},
            {"text": "PART TWO", "y0": 0.34, "x0": 0.08},
            {"text": "4", "y0": 0.34, "x0": 0.88, "x1": 0.93},
        ],
        [
            {"text": "PART ONE", "y0": 0.10, "size": 18.0, "bold": True, "x0": 0.1},
            {"text": "ALPHA", "y0": 0.16, "size": 14.0, "bold": True, "x0": 0.1},
            {"text": "ONE", "y0": 0.22, "size": 12.0, "bold": True, "x0": 0.1},
            {"text": "This body text describes the procedure in detail.", "y0": 0.30},
        ],
        [
            {"text": "BETA", "y0": 0.10, "size": 14.0, "bold": True, "x0": 0.1},
            {"text": "More body text for the beta section is here.", "y0": 0.20},
        ],
        [
            {"text": "PART TWO", "y0": 0.10, "size": 18.0, "bold": True, "x0": 0.1},
            {"text": "Second part body text.", "y0": 0.20},
        ],
    ]
    doc, records, features, lines = _scenario(specs)
    features[1]["folio"] = None
    features[2]["folio"] = 2
    features[3]["folio"] = 3
    features[4]["folio"] = 4
    try:
        seed, method, _notes = det.extract_v2(records, features)
        assert method == "structured_toc"
        assert seed == [
            [1, "Cover", 1],
            [1, "PART ONE", 3],
            [1, "ALPHA", 3],
            [1, "ONE", 3],
            [1, "BETA", 4],
            [1, "PART TWO", 5],
        ]

        class FlatteningProvider:
            last = None

            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()
                self.calls = []
                FlatteningProvider.last = self

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                self.calls.append({"tag": tag})
                if tag.startswith("scout"):
                    return _result(
                        self,
                        {
                            "toc_or_index": [2],
                            "section_start": [],
                            "figure_or_blank": [],
                            "notes": "",
                        },
                    )
                if tag.startswith("toc-"):
                    return _result(
                        self,
                        {
                            "list_kind": "contents",
                            "rows": [
                                {"level": 1, "title": "PART ONE", "printed_page": "2"},
                                {"level": 1, "title": "ALPHA", "printed_page": "2"},
                                {"level": 1, "title": "BETA", "printed_page": "3"},
                                {"level": 1, "title": "ONE", "printed_page": "2"},
                                {"level": 1, "title": "PART TWO", "printed_page": "4"},
                            ],
                            "notes": "",
                        },
                    )
                if tag.startswith("patch-review"):
                    # Model tries to flatten every row back to level 1.
                    return _result(
                        self,
                        {
                            "patches": [
                                {"op": "reparent", "id": i, "level": 1}
                                for i in range(1, len(seed))
                            ]
                        },
                    )
                return _result(self, {"decisions": [], "patches": []})

        monkeypatch.setattr(hybrid, "ProviderClient", FlatteningProvider)
        out = hybrid.run_hybrid(
            records,
            features,
            seed,
            {"config": {}},
            None,
            {"id": "hierarchy-lock"},
            doc,
            lines=lines,
            title="Manual",
            seed_method="structured_toc_indented",
            max_calls=16,
            max_seconds=60.0,
            body_extract=False,
            review=True,
        )
        assert out["ok"] is True
        assert out["outline"] == seed
        assert out["diagnostics"]["patch"]["rejected_ops"] >= 3
        assert FlatteningProvider.last is not None
        assert any(c["tag"].startswith("patch-review") for c in FlatteningProvider.last.calls)
    finally:
        doc.close()


def test_printed_lookup_ignores_page_mismatch_and_ambiguous_same_page_rows():
    agent = SimpleNamespace(
        prep={
            "structured": {
                "rows": [
                    {
                        "title": "Introduction",
                        "level": 1,
                        "level_source": "indent",
                        "parent_title": None,
                        "resolved_page": 4,
                        "row_id": 0,
                        "parent_id": None,
                    },
                    {
                        "title": "Introduction",
                        "level": 2,
                        "level_source": "indent",
                        "parent_title": "Other",
                        "resolved_page": 4,
                        "row_id": 1,
                        "parent_id": 0,
                    },
                    {
                        "title": "Overview",
                        "level": 1,
                        "level_source": "indent",
                        "parent_title": None,
                        "resolved_page": 3,
                        "row_id": 2,
                        "parent_id": None,
                    },
                ]
            }
        }
    )
    by_key, by_title = hybrid.HybridAgent._printed_hierarchy_maps(agent)
    token = V.norm_title("Introduction")
    assert (token, 4) in by_key and by_key[(token, 4)] is None
    assert token not in by_title
    agent.printed_by_key = by_key
    agent.printed_by_title = by_title
    overview = hybrid.HybridAgent._printed_entry(agent, "Overview", 3)
    assert overview is not None
    assert overview["row_id"] == 2 and overview["parent_id"] is None
    assert hybrid.HybridAgent._printed_entry(agent, "Overview", 6) is None
    assert hybrid.HybridAgent._printed_entry(agent, "Introduction", 4) is None


def test_trusted_printed_tree_survives_hybrid_with_backward_page_step(monkeypatch):
    from folderocr import bookmark_deterministic as det

    toc_items = [
        ("PART ONE", 0.08, 2),
        ("Alpha", 0.12, 2),
        ("Beta", 0.12, 2),
        ("Gamma", 0.12, 4),
        ("Delta", 0.12, 3),
        ("Epsilon", 0.12, 4),
        ("Zeta", 0.12, 4),
        ("Eta", 0.12, 5),
        ("Theta", 0.12, 5),
        ("Iota", 0.12, 6),
        ("APPENDIX A", 0.08, 7),
    ]
    toc_specs = [{"text": "TABLE OF CONTENTS", "y0": 0.06, "x0": 0.3, "x1": 0.7}]
    y = 0.18
    for title, x, folio in toc_items:
        toc_specs.append({"text": title, "y0": y, "x0": x, "x1": x + 0.4})
        toc_specs.append({"text": str(folio), "y0": y, "x0": 0.88, "x1": 0.93})
        y += 0.045
    per_page = {
        3: ["PART ONE", "Alpha", "Beta"],
        4: ["Delta"],
        5: ["Gamma", "Epsilon", "Zeta"],
        6: ["Eta", "Theta"],
        7: ["Iota"],
        8: ["APPENDIX A"],
    }
    specs = [[{"text": "MANUAL", "y0": 0.12, "size": 20.0, "bold": True}], toc_specs]
    for page in range(3, 9):
        page_specs = []
        for i, title in enumerate(per_page[page]):
            page_specs.append(
                {
                    "text": title if title in {"PART ONE", "APPENDIX A"} else title.upper(),
                    "y0": 0.10 + i * 0.06,
                    "x0": 0.1,
                    "x1": 0.6,
                }
            )
        page_specs.append({"text": "Body text for this section.", "y0": 0.40})
        specs.append(page_specs)
    doc, records, features, lines = _scenario(specs)
    features[1]["folio"] = None
    for i, folio in enumerate(range(2, 8), start=2):
        features[i]["folio"] = folio
    try:
        seed, method, _notes = det.extract_v2(records, features)
        assert method == "structured_toc_indented"
        titles = [row[1] for row in seed]
        assert titles.index("Gamma") < titles.index("Delta")

        class EmptyProvider:
            def __init__(self, saved, db, job, timeout=180.0, max_retries=1):
                self.stats = _stats_stub()

            def chat(self, messages, tag="", images=None, fmt=None, timeout=None, num_predict=None, num_ctx=None):
                if tag.startswith("scout"):
                    return _result(self, {"toc_or_index": [], "section_start": [], "figure_or_blank": [], "notes": ""})
                if tag.startswith("toc-"):
                    return _result(self, {"list_kind": "contents", "rows": [], "notes": ""})
                return _result(self, {"decisions": [], "patches": []})

        monkeypatch.setattr(hybrid, "ProviderClient", EmptyProvider)
        out = hybrid.run_hybrid(
            records,
            features,
            seed,
            {"config": {}},
            None,
            {"id": "trusted-tree"},
            doc,
            lines=lines,
            title="Manual",
            seed_method=method,
            max_calls=20,
            max_seconds=60.0,
            body_extract=False,
            review=False,
        )
        assert out["ok"] is True
        assert out["outline"] == seed
        assert out["verify"]["sorted_by_page"] is False
        out_titles = [row[1] for row in out["outline"]]
        assert out_titles.index("Gamma") < out_titles.index("Delta")
    finally:
        doc.close()


def test_printed_contents_folios_combines_structured_and_model_rows():
    agent = object.__new__(hybrid.HybridAgent)
    agent.prep = {
        "structured": {
            "rows": [
                {"title": "Underfloor temperatures", "folio": "30"},
                {"title": "Signal interference", "folio": "36"},
                {"title": "Power", "folio": "p. 28"},
                {"title": "Integer folio", "folio": 12},
            ]
        }
    }
    agent._cache = {
        "toc_extract": {
            "pages": [
                {
                    "page": 7,
                    "list_kind": "contents",
                    "rows": [
                        {"title": "Underfloor temperatures", "printed_page": "9"},
                        {"title": "Signal interference", "printed_page": "9"},
                        {"title": "Power", "printed_page": "28"},
                    ],
                },
                {
                    "page": 8,
                    "list_kind": "index",
                    "rows": [
                        {"title": "Signal interference", "printed_page": "99"},
                    ],
                },
            ]
        }
    }
    folios = hybrid.HybridAgent._printed_contents_folios(agent)
    assert folios["underfloor temperatures"] == {"30", "9"}
    assert folios["signal interference"] == {"36", "9"}
    assert folios["power"] == {"28"}
    assert folios["integer folio"] == {"12"}
    excluded = hybrid.HybridAgent._printed_contents_folios(
        agent, {("m", 7, 0), ("m", 7, 1)}
    )
    assert excluded["underfloor temperatures"] == {"30"}
    assert excluded["signal interference"] == {"36"}
    occurrences = hybrid.HybridAgent._printed_contents_occurrences(agent)
    assert ("30", ("s", 0)) in occurrences["underfloor temperatures"]
    assert ("9", ("m", 7, 0)) in occurrences["underfloor temperatures"]
    assert ("99", ("m", 8, 0)) not in occurrences.get("signal interference", [])


def test_stage_patch_keeps_repeated_printed_titles_but_rejects_duplicate_pages():
    agent = object.__new__(hybrid.HybridAgent)
    agent.n = 100
    agent.review = False
    agent.budget_exhausted = False
    agent.progress = None
    agent.stage_times = {}
    agent.printed_tree_trusted = True
    agent.printed_by_key = {}
    agent.printed_by_title = {}
    agent.printed_tree_row_ids = [5, 6, 0, 1, 2, 4, 3]
    agent.prep = {
        "v2_outline": [
            [1, "INTRODUCTION", 12],
            [2, "Overview of principal results", 20],
            [1, "TEST DATA REPORT", 25],
            [2, "Energy", 25],
            [2, "Power", 67],
            [2, "Underfloor temperatures", 72],
            [2, "Signal interference", 92],
        ],
        "structured": {
            "rows": [
                {"row_id": 0, "title": "TEST DATA REPORT", "folio": "11"},
                {"row_id": 1, "title": "Energy", "folio": "11"},
                {"row_id": 2, "title": "Power", "folio": "28"},
                {"row_id": 3, "title": "Signal interference", "folio": "36"},
                {"row_id": 4, "title": "Underfloor temperatures", "folio": "30"},
                {"row_id": 5, "title": "INTRODUCTION", "folio": ""},
                {"row_id": 6, "title": "Overview of principal results", "folio": ""},
            ]
        },
    }

    def node(row_id, title, level, parent_id, page, folio):
        return {
            "row_id": row_id,
            "title": title,
            "level": level,
            "parent_id": parent_id,
            "resolved_page": page,
            "folio": folio,
        }

    nodes = [
        node(0, "TEST DATA REPORT", 1, None, 25, "11"),
        node(1, "Energy", 2, 0, 25, "11"),
        node(2, "Power", 2, 0, 67, "28"),
        node(3, "Signal interference", 2, 0, 92, "36"),
        node(4, "Underfloor temperatures", 2, 0, 72, "30"),
        node(5, "INTRODUCTION", 1, None, 12, ""),
        node(6, "Overview of principal results", 2, 5, 20, ""),
    ]
    agent.printed_tree_nodes = {n["row_id"]: n for n in nodes}
    agent._cache = {
        "toc_extract": {
            "pages": [
                {
                    "page": 7,
                    "list_kind": "contents",
                    "rows": [
                        {"title": "Operation on dead third rail", "printed_page": "8"},
                        {"title": "Gyroscopic forces", "printed_page": "9"},
                        {"title": "Signal interference", "printed_page": "9"},
                        {"title": "Underfloor temperatures", "printed_page": "9"},
                        {"title": "Interior and exterior sound levels", "printed_page": "34"},
                        {"title": "Power", "printed_page": "28"},
                        {"title": "Energy", "printed_page": "11"},
                    ],
                }
            ]
        }
    }
    agent._row_heading_ok = lambda row: True
    new_rows = [
        {"title": "Operation on dead third rail", "page": 22, "level": 3, "printed_page": "8", "src_page": 7, "ri": 0, "decision": "deterministic_single"},
        {"title": "Gyroscopic forces", "page": 23, "level": 3, "printed_page": "9", "src_page": 7, "ri": 1, "decision": "deterministic_single"},
        {"title": "Signal interference", "page": 23, "level": 3, "printed_page": "9", "src_page": 7, "ri": 2, "decision": "deterministic_single"},
        {"title": "Underfloor temperatures", "page": 23, "level": 3, "printed_page": "9", "src_page": 7, "ri": 3, "decision": "deterministic_single"},
        {"title": "Interior and exterior sound levels", "page": 90, "level": 2, "printed_page": "34", "src_page": 7, "ri": 4, "decision": "deterministic_single"},
        {"title": "Power", "page": 70, "level": 2, "printed_page": "28", "src_page": 7, "ri": 5, "decision": "deterministic_single"},
        {"title": "Energy", "page": 21, "level": 2, "printed_page": "11", "src_page": 7, "ri": 6, "decision": "deterministic_single"},
    ]
    v2_decisions = [
        {"index": i, "action": "keep", "decision": "validated"} for i in range(7)
    ]
    agent.stage_resolve = lambda: {
        "new_accepted": new_rows,
        "new_rejected": [],
        "v2_decisions": v2_decisions,
    }
    out = hybrid.HybridAgent.stage_patch(agent)
    outline = out["outline"]
    pairs = [(row[1], row[2], row[0]) for row in outline]
    assert ("Operation on dead third rail", 22, 3) in pairs
    assert ("Gyroscopic forces", 23, 3) in pairs
    assert ("Signal interference", 23, 3) in pairs
    assert ("Underfloor temperatures", 23, 3) in pairs
    assert ("Underfloor temperatures", 72, 2) in pairs
    assert ("Signal interference", 92, 2) in pairs
    assert ("Interior and exterior sound levels", 90, 2) in pairs
    assert not any(row[1] == "Power" and row[2] == 70 for row in outline)
    assert not any(row[1] == "Energy" and row[2] == 21 for row in outline)
    assert len(out["conflicts"]) == 2


def _followup_patch_agent(
    *,
    toc_rows,
    new_rows,
    base_title="Underfloor temperatures",
    base_page=72,
    base_folio="30",
    trusted=True,
    row_ok=True,
):
    agent = object.__new__(hybrid.HybridAgent)
    agent.n = 100
    agent.review = False
    agent.budget_exhausted = False
    agent.progress = None
    agent.stage_times = {}
    agent.printed_tree_trusted = trusted
    agent.printed_by_key = {}
    agent.printed_by_title = {}
    agent.printed_tree_row_ids = [0]
    agent.prep = {
        "v2_outline": [[2, base_title, base_page]],
        "structured": {
            "rows": [
                {"row_id": 0, "title": base_title, "folio": base_folio}
            ]
        },
    }
    agent.printed_tree_nodes = {
        0: {
            "row_id": 0,
            "title": base_title,
            "level": 2,
            "parent_id": None,
            "resolved_page": base_page,
            "folio": base_folio,
        }
    }
    agent._cache = {
        "toc_extract": {
            "pages": [
                {
                    "page": 7,
                    "list_kind": "contents",
                    "rows": toc_rows,
                }
            ]
        }
    }
    agent._row_heading_ok = lambda row: row_ok
    agent.stage_resolve = lambda: {
        "new_accepted": new_rows,
        "new_rejected": [],
        "v2_decisions": [{"index": 0, "action": "keep", "decision": "validated"}],
    }
    return agent


def test_stage_patch_requires_verified_heading_and_fresh_folio_for_repeated_title():
    def run(row_ok, toc_folios, new_page=23, base_folio="30", new_folio="9", trusted=True):
        toc_rows = [
            {"title": "Underfloor temperatures", "printed_page": f} for f in toc_folios
        ]
        ri = toc_folios.index(new_folio) if new_folio in toc_folios else 0
        new_rows = [
            {
                "title": "Underfloor temperatures",
                "page": new_page,
                "level": 2,
                "printed_page": new_folio,
                "src_page": 7,
                "ri": ri,
                "decision": "deterministic_single",
            }
        ]
        agent = _followup_patch_agent(
            toc_rows=toc_rows,
            new_rows=new_rows,
            base_folio=base_folio,
            trusted=trusted,
            row_ok=row_ok,
        )
        return hybrid.HybridAgent.stage_patch(agent)

    for out in [
        run(False, ["30", "9"]),
        run(True, ["30"], new_folio="77"),
        run(True, ["30", "9"], new_folio="30"),
        run(True, ["30", "9"], trusted=False),
    ]:
        assert len(out["outline"]) == 1
        assert len(out["conflicts"]) == 1
    # Same-title/same-page candidates are consumed as duplicates before conflicts.
    duplicate_page = run(True, ["30", "9"], new_page=72)
    assert len(duplicate_page["outline"]) == 1
    assert duplicate_page["conflicts"] == []
    accepted = run(True, ["30", "9"])
    assert [(row[1], row[2]) for row in accepted["outline"]] == [
        ("Underfloor temperatures", 23),
        ("Underfloor temperatures", 72),
    ]
    assert accepted["conflicts"] == []


def test_stage_patch_near_title_requires_own_printed_folio_and_distinct_base_folio():
    base_title = "Interior and exterior sound levels Interior vibration"

    def run(row_ok, printed_page, cache_folio):
        toc_rows = [
            {
                "title": "Interior and exterior sound levels",
                "printed_page": cache_folio,
            }
        ]
        new_rows = [
            {
                "title": "Interior and exterior sound levels",
                "page": 90,
                "level": 2,
                "printed_page": printed_page,
                "src_page": 7,
                "ri": 0,
                "decision": "deterministic_single",
            }
        ]
        agent = _followup_patch_agent(
            toc_rows=toc_rows,
            new_rows=new_rows,
            base_title=base_title,
            base_page=91,
            base_folio="35",
            row_ok=row_ok,
        )
        return hybrid.HybridAgent.stage_patch(agent)

    accepted = run(True, "34", "34")
    assert [(row[1], row[2]) for row in accepted["outline"]] == [
        ("Interior and exterior sound levels", 90),
        (base_title, 91),
    ]
    assert accepted["conflicts"] == []
    for out in [
        run(True, "35", "35"),
        run(True, "77", "34"),
        run(False, "34", "34"),
    ]:
        assert len(out["outline"]) == 1
        assert len(out["conflicts"]) == 1


def test_stage_patch_tracks_multiple_repeated_printed_occurrences():
    toc_rows = [
        {"title": "Underfloor temperatures", "printed_page": "30"},
        {"title": "Underfloor temperatures", "printed_page": "9"},
        {"title": "Underfloor temperatures", "printed_page": "40"},
    ]
    new_rows = [
        {
            "title": "Underfloor temperatures",
            "page": page,
            "level": 2,
            "printed_page": folio,
            "src_page": 7,
            "ri": ri,
            "decision": "deterministic_single",
        }
        for page, folio, ri in [
            (23, "9", 1),
            (24, "40", 2),
            (25, "9", 1),
            (26, "40", 2),
        ]
    ]
    agent = _followup_patch_agent(toc_rows=toc_rows, new_rows=new_rows)
    out = hybrid.HybridAgent.stage_patch(agent)
    assert sorted((row[1], row[2]) for row in out["outline"]) == [
        ("Underfloor temperatures", 23),
        ("Underfloor temperatures", 24),
        ("Underfloor temperatures", 72),
    ]
    assert len(out["conflicts"]) == 2


def test_row_heading_ok_accepts_multiline_heading_but_rejects_contents_listing():
    def line(text, y, x=0.1):
        return {
            "text": text,
            "x0": x,
            "x1": x + 0.4,
            "y0": y,
            "y1": y + 0.03,
            "size": 10.0,
            "bold": False,
        }

    agent = object.__new__(hybrid.HybridAgent)
    agent.n = 2
    agent.flines = [
        [line("ENERGY", 0.10), line("REDUCTION", 0.13)],
        [line("CONTENTS", 0.02), line("ENERGY", 0.10), line("REDUCTION", 0.13)],
    ]
    heading = {"title": "Energy reduction", "page": 1}
    assert hybrid.HybridAgent._row_heading_ok(agent, heading) is True
    assert (
        hybrid.HybridAgent._row_heading_ok(agent, {**heading, "page": 2}) is False
    )
    assert hybrid.HybridAgent._row_heading_ok(agent, {**heading, "title": ""}) is False
    assert hybrid.HybridAgent._row_heading_ok(agent, {**heading, "page": 3}) is False


def test_emit_printed_tree_keeps_child_when_same_depth_addition_inserted():
    nodes = {
        0: {"row_id": 0, "parent_id": None},
        1: {"row_id": 1, "parent_id": 0},
        2: {"row_id": 2, "parent_id": 1},
        3: {"row_id": 3, "parent_id": 0},
    }
    outline = [
        [1, "PART", 2],
        [2, "Parent", 2],
        [2, "Inserted", 2],
        [3, "Child", 5],
        [2, "Power", 3],
    ]
    meta = [
        {"printed_id": 0, "printed_parent_id": None},
        {"printed_id": 1, "printed_parent_id": 0},
        {"printed_id": None, "printed_parent_id": None},
        {"printed_id": 2, "printed_parent_id": 1},
        {"printed_id": 3, "printed_parent_id": 0},
    ]
    assert hybrid._emit_printed_tree(outline, meta, nodes) == [
        [1, "PART", 2],
        [2, "Parent", 2],
        [3, "Child", 5],
        [2, "Inserted", 2],
        [2, "Power", 3],
    ]


def test_verify_outline_allows_printed_backward_page_steps():
    outline = [
        [1, "PART", 2],
        [2, "Child", 5],
        [2, "Sibling", 3],
    ]
    strict = hybrid.verify_outline(outline, 10)
    assert strict["ok"] is False
    assert strict["sorted_by_page"] is False
    allowed = hybrid.verify_outline(outline, 10, allow_page_steps=True)
    assert allowed["ok"] is True
    assert allowed["sorted_by_page"] is False


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
