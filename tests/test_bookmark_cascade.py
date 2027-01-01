"""Tests for the deterministic -> patch -> hybrid bookmark cascade."""
from __future__ import annotations

import pytest

from folderocr import assistant, bookmark_cascade as cascade


def _line(text, y0=0.10, *, size=16.0, bold=True, x0=0.10, x1=0.85):
    return {
        "text": text,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y0 + 0.04,
        "size": size,
        "bold": bold,
    }


def _page(*headings):
    lines = []
    y = 0.10
    for heading in headings:
        lines.append(_line(heading, y))
        lines.append(
            _line(
                "This paragraph explains the procedure and gives operating detail for the reader.",
                y + 0.10,
                size=9.0,
                bold=False,
            )
        )
        y += 0.30
    return lines


def _config(mode="local", **extra):
    return {
        "config": {
            "mode": mode,
            "automatic": True,
            "url": "http://localhost:11434/v1",
            "model": "qwen3.5:9b",
            "allow_http": True,
            "images": extra.pop("images", False),
            **extra,
        }
    }


def test_existing_authored_outline_is_preserved_and_machine_outline_is_classified():
    authored = [[1, "Introduction", 2], [1, "Maintenance", 5], [2, "Inspection", 7]]
    assert cascade.classify_existing_outline(authored, 20)["kind"] == "authored"

    machine = [
        [1, "cst6-2011030314145963", 1],
        [1, "cst6-2011030314151223", 2],
        [1, "cst6-2011030314153557", 3],
    ]
    result = cascade.classify_existing_outline(machine, 10)
    assert result["kind"] == "machine"
    assert result["confidence"] == 1.0

    # A single unusual title is not enough to replace an authored outline.
    one_odd = [[1, "Cover", 1], [1, "cst6-2011030314145963", 2], [1, "Operation", 3]]
    assert cascade.classify_existing_outline(one_odd, 10)["kind"] == "authored"


def test_assess_outline_and_trigger_gates():
    lines = [_page("Maintenance"), _page("Reassembly"), _page("Testing")]
    seed = [[1, "Maintenance", 1], [1, "Reassembly", 2]]
    quality = cascade.assess_outline(seed, lines, 3)
    assert quality["valid"] == 2
    assert quality["weak"] is False
    strong = {"outline": seed, "method": "structured_toc", "quality": quality}
    assert cascade.should_try_patch(strong) is False
    assert cascade.should_try_hybrid(strong) is False

    weak_seed = [[1, "Missing Heading", 3], [1, "Reassembly", 2]]
    weak_quality = cascade.assess_outline(weak_seed, lines, 3)
    assert weak_quality["ratio"] == 0.5
    assert weak_quality["weak"] is True
    weak = {"outline": weak_seed, "method": "structured_toc", "quality": weak_quality}
    assert cascade.should_try_patch(weak) is True
    assert cascade.should_try_hybrid(weak) is False

    fragmented = {
        "outline": seed,
        "method": "major_headings_over_fragmented_toc",
        "quality": quality,
    }
    assert cascade.should_try_hybrid(fragmented) is True


def test_offline_or_disabled_or_clean_deterministic_skips_provider(monkeypatch):
    paths = object()
    records = [
        {"size_pt": [300, 400], "lines": []},
        {"size_pt": [300, 400], "lines": []},
    ]
    features = [{}, {}]
    monkeypatch.setattr(assistant, "load", lambda _: _config("offline"))
    assert cascade.assist(paths, None, {}, records, features, []) is None

    monkeypatch.setattr(assistant, "load", lambda _: _config("local", automatic=False))
    assert cascade.assist(paths, None, {}, records, features, []) is None

    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    lines = [_page("Maintenance"), _page("Reassembly")]
    records = [
        {"size_pt": [300, 400], "lines": []},
        {"size_pt": [300, 400], "lines": []},
    ]
    seed = [[1, "Maintenance", 1], [1, "Reassembly", 2]]
    det = {"outline": seed, "method": "structured_toc", "notes": []}
    assert (
        cascade.assist(
            paths, None, {}, records, [], seed, deterministic=det, lines=lines
        )
        is None
    )


def test_weak_seed_runs_patch_only_and_preserves_validated_rows(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    lines = [_page("Maintenance"), _page("Reassembly"), _page("Testing")]
    seed = [[1, "Maintenance", 1], [1, "Missing Heading", 3]]
    det = {"outline": seed, "method": "structured_toc", "notes": []}
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))

    calls = []

    def fake_patch(**kwargs):
        calls.append(kwargs)
        return {
            "outline": [[1, "Maintenance", 1], [1, "Reassembly", 2]],
            "stats": {"calls": 1},
            "stop_reason": "ok",
            "ok": True,
        }

    monkeypatch.setattr("folderocr.bookmark_patch.run_patch_only", fake_patch)
    result = cascade.assist(
        paths,
        None,
        {"id": "patch-1", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        lines=lines,
    )
    assert result["status"] == "applied"
    assert result["method"] == "patch_only"
    assert result["outline"] == [[1, "Maintenance", 1], [1, "Reassembly", 2]]
    assert calls and calls[0]["lines"] is lines

    # A patch that removes a validated seed row is rejected wholesale.
    monkeypatch.setattr(
        "folderocr.bookmark_patch.run_patch_only",
        lambda **kwargs: {
            "outline": [[1, "Reassembly", 2]],
            "stats": {"calls": 1},
            "stop_reason": "ok",
            "ok": True,
        },
    )
    rejected = cascade.assist(
        paths,
        None,
        {"id": "patch-2", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        lines=lines,
    )
    assert rejected["outline"] == seed
    assert rejected["status"] == "checked"


def test_fragmented_seed_runs_hybrid_and_rejects_dropped_seed_rows(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    lines = [_page("PART I - INTRODUCTION"), _page("Maintenance"), _page("Reassembly")]
    seed = [[1, "PART I - INTRODUCTION", 1], [1, "Maintenance", 2]]
    det = {"outline": seed, "method": "major_headings_over_fragmented_toc", "notes": []}
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    doc = object()

    def fake_hybrid(**kwargs):
        assert kwargs["doc"] is doc
        return {
            "outline": [
                [1, "PART I - INTRODUCTION", 1],
                [1, "Maintenance", 2],
                [1, "Reassembly", 3],
            ],
            "ok": True,
            "budget_exhausted": False,
            "counts": {"final_count": 3},
        }

    monkeypatch.setattr("folderocr.bookmark_hybrid.run_hybrid", fake_hybrid)
    result = cascade.assist(
        paths,
        None,
        {"id": "hybrid-1", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=doc,
        lines=lines,
    )
    assert result["status"] == "applied"
    assert result["method"] == "hybrid_staged"
    assert [row[1] for row in result["outline"]] == [
        "PART I - INTRODUCTION",
        "Maintenance",
        "Reassembly",
    ]

    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: {
            "outline": [[1, "PART I - INTRODUCTION", 1], [1, "Reassembly", 3]],
            "ok": True,
            "budget_exhausted": True,
            "counts": {},
        },
    )
    rejected = cascade.assist(
        paths,
        None,
        {"id": "hybrid-2", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=doc,
        lines=lines,
    )
    assert rejected["outline"] == seed
    assert rejected["status"] == "checked"


def test_cloud_image_opt_out_never_runs_hybrid(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(2)]
    lines = [_page("PART I - INTRODUCTION"), _page("Maintenance")]
    seed = [[1, "PART I - INTRODUCTION", 1]]
    det = {"outline": seed, "method": "major_headings_over_fragmented_toc", "notes": []}
    monkeypatch.setattr(
        assistant,
        "load",
        lambda _: {
            "config": {
                "mode": "cloud",
                "automatic": True,
                "url": "https://api.deepseek.com/v1",
                "model": "deepseek-flash",
                "images": False,
            }
        },
    )
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: pytest.fail("cloud images disabled must skip hybrid"),
    )
    result = cascade.assist(
        paths,
        None,
        {"id": "cloud-no-images", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=object(),
        lines=lines,
    )
    assert result is None or result["status"] == "checked"
