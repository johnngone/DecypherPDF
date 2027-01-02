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
    indented = {
        "outline": [[1, "Part", 1], [2, "Sub", 2]],
        "method": "structured_toc_indented",
        "quality": quality,
    }
    assert cascade.should_try_hybrid(indented) is True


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


def test_model_stages_share_configured_calls_time_and_provider(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    lines = [
        _page("PART I - INTRODUCTION"),
        _page("Maintenance"),
        _page("Reassembly"),
    ]
    seed = [[1, "PART I - INTRODUCTION", 1], [1, "Missing Heading", 3]]
    det = {
        "outline": seed,
        "method": "structured_toc",
        "notes": [],
    }
    config = _config("local")
    config["config"]["budget"] = {
        "base_rounds": 1,
        "max_rounds": 1,
        "min_calls": 2,
        "max_calls": 2,
        "local": {"seconds_per_round": 5, "max_seconds": 5},
    }
    monkeypatch.setattr(assistant, "load", lambda _: config)

    patch_kwargs = {}

    def fake_patch(**kwargs):
        patch_kwargs.update(kwargs)
        return {
            "outline": seed,
            "stats": {"calls": 0},
            "stop_reason": "budget_exhausted",
            "ok": False,
        }

    hybrid_kwargs = {}

    def fake_hybrid(**kwargs):
        hybrid_kwargs.update(kwargs)
        return {
            "outline": seed,
            "ok": False,
            "budget_exhausted": True,
            "counts": {},
        }

    monkeypatch.setattr("folderocr.bookmark_patch.run_patch_only", fake_patch)
    monkeypatch.setattr("folderocr.bookmark_hybrid.run_hybrid", fake_hybrid)

    result = cascade.assist(
        paths,
        None,
        {"id": "shared-budget", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=object(),
        lines=lines,
    )

    assert result["outline"] == seed
    assert patch_kwargs["max_calls"] == 2
    assert patch_kwargs["max_seconds"] == pytest.approx(5.0)
    assert hybrid_kwargs["max_calls"] == 2
    assert hybrid_kwargs["max_seconds"] == pytest.approx(5.0)
    assert patch_kwargs["provider"] is hybrid_kwargs["provider"]
    provider = patch_kwargs["provider"]
    assert provider.attempt_limit == 2
    assert 0 < provider.deadline - assistant.time.monotonic() <= 5.0
    assert patch_kwargs["started_at"] == hybrid_kwargs["started_at"]


def test_indented_toc_runs_hybrid_without_body_extract(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    lines = [_page("PART ONE"), _page("Alpha"), _page("Beta")]
    seed = [[1, "PART ONE", 1], [2, "Alpha", 2]]
    det = {"outline": seed, "method": "structured_toc_indented", "notes": []}
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    seen = {}

    def fake_hybrid(**kwargs):
        seen.update(kwargs)
        return {
            "outline": seed + [[2, "Beta", 3]],
            "ok": True,
            "budget_exhausted": False,
            "counts": {"final_count": 3},
        }

    monkeypatch.setattr("folderocr.bookmark_hybrid.run_hybrid", fake_hybrid)
    result = cascade.assist(
        paths,
        None,
        {"id": "indented-routing", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=object(),
        lines=lines,
    )
    assert result["method"] == "hybrid_staged"
    assert seen["body_extract"] is False
    assert seen["seed_outline"] == seed
    assert seen["max_calls"] >= 1
    # Hybrid must not be treated as the source of the printed hierarchy path.
    assert result["outline"] == seed + [[2, "Beta", 3]]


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


def test_hybrid_candidate_prunes_bad_destination_and_keeps_valid_rows(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    low_label = [
        _line("This page contains a table and explanatory prose.", 0.15, size=9.0, bold=False),
        _line("II. Revenue service tests", 0.75, size=9.0, bold=False),
    ]
    lines = [_page("PART I - INTRODUCTION"), _page("Maintenance"), low_label]
    seed = [[1, "PART I - INTRODUCTION", 1]]
    det = {"outline": seed, "method": "major_headings_over_fragmented_toc", "notes": []}
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    doc = object()
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: {
            "outline": [
                [1, "PART I - INTRODUCTION", 1],
                [1, "Maintenance", 2],
                [1, "Revenue service test", 3],
            ],
            "ok": True,
            "budget_exhausted": False,
            "counts": {"final_count": 3},
        },
    )

    result = cascade.assist(
        paths,
        None,
        {"id": "hybrid-bad-page", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=doc,
        lines=lines,
    )

    assert result["outline"] == [[1, "PART I - INTRODUCTION", 1], [1, "Maintenance", 2]]
    assert result["status"] == "applied"
    hybrid_stage = result["stages"][-1]
    assert hybrid_stage["stage"] == "hybrid_staged"
    assert hybrid_stage["quality"]["invalid"] == 0
    assert hybrid_stage["pruned_unverified"] == [
        {"title": "Revenue service test", "page": 3, "reason": "unverified_destination"}
    ]


def test_pruning_holds_children_when_parent_is_unverified():
    lines = [
        _page("Chapter A"),
        _page("Other Topic"),
        _page("Child B"),
        _page("Chapter C"),
    ]
    seed = [[1, "Chapter A", 1]]
    candidate = [
        [1, "Chapter A", 1],
        [1, "Chapter B", 2],
        [2, "Child B", 3],
        [1, "Chapter C", 4],
    ]

    pruned, dropped = cascade._prune_unverified_candidate(
        candidate, seed, lines, 4
    )

    # Child B validates on its own page, but its unverified parent was pruned.
    # It must not silently re-parent under Chapter A.
    assert pruned == [[1, "Chapter A", 1], [1, "Chapter C", 4]]
    assert dropped == [
        {"title": "Chapter B", "page": 2, "reason": "unverified_destination"},
        {
            "title": "Child B",
            "page": 3,
            "reason": "parent_unverified",
            "held_for_review": True,
        },
    ]


def test_pruning_holds_children_after_malformed_parent_row():
    lines = [
        _page("Chapter A"),
        _page("Other Topic"),
        _page("Child C"),
        _page("Chapter D"),
    ]
    seed = [[1, "Chapter A", 1]]
    candidate = [
        [1, "Chapter A", 1],
        [None, "Chapter B", 2],
        [2, "Child C", 3],
        [1, "Chapter D", 4],
    ]

    pruned, dropped = cascade._prune_unverified_candidate(
        candidate, seed, lines, 4
    )

    assert pruned == [[1, "Chapter A", 1], [1, "Chapter D", 4]]
    assert dropped == [
        {
            "title": "Chapter B",
            "page": 2,
            "reason": "malformed_row",
            "held_for_review": True,
        },
        {
            "title": "Child C",
            "page": 3,
            "reason": "parent_malformed",
            "held_for_review": True,
        },
    ]


def test_hybrid_candidate_with_only_bad_additions_is_unchanged(monkeypatch):
    paths = object()
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    low_label = [
        _line("This page contains a table and explanatory prose.", 0.15, size=9.0, bold=False),
        _line("II. Revenue service tests", 0.75, size=9.0, bold=False),
    ]
    lines = [_page("PART I - INTRODUCTION"), _page("Maintenance"), low_label]
    seed = [[1, "PART I - INTRODUCTION", 1]]
    det = {"outline": seed, "method": "major_headings_over_fragmented_toc", "notes": []}
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: {
            "outline": [[1, "PART I - INTRODUCTION", 1], [1, "Revenue service test", 3]],
            "ok": True,
            "budget_exhausted": False,
            "counts": {"final_count": 2},
        },
    )

    result = cascade.assist(
        paths,
        None,
        {"id": "hybrid-all-bad", "relative": "manual.pdf"},
        records,
        [],
        seed,
        deterministic=det,
        document=object(),
        lines=lines,
    )

    assert result["outline"] == seed
    assert result["status"] == "checked"
    assert result["stages"][-1]["rejected"] == "empty_or_unchanged"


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


def test_classify_existing_outline_preserves_mixed_authored_outlines():
    mixed = [
        [1, "Introduction", 1],
        [1, "cst6-2011030314145963", 2],
        [1, "Maintenance", 4],
        [1, "cst6-2011030314151223", 6],
    ]
    assert cascade.classify_existing_outline(mixed, 10)["kind"] == "authored"

    mostly_machine = [
        [1, "cst6-2011030314145963", 1],
        [1, "cst6-2011030314151223", 2],
        [1, "cst6-2011030314153557", 3],
        [1, "Introduction", 4],
    ]
    assert cascade.classify_existing_outline(mostly_machine, 10)["kind"] == "authored"

    two_machine = [
        [1, "cst6-2011030314145963", 1],
        [1, "cst6-2011030314151223", 2],
    ]
    assert cascade.classify_existing_outline(two_machine, 10)["kind"] == "machine"

    # A real scan outline can include one bare prefix alongside all its
    # timestamped rows; it is still machine-generated.
    prefix_scan = [[1, "cst6", 1]] + [
        [1, f"cst6-20110303141459{i:02d}", i + 1] for i in range(7)
    ]
    assert cascade.classify_existing_outline(prefix_scan, 10)["kind"] == "machine"

    three_machine = two_machine + [[1, "cst6-2011030314153557", 3]]
    assert cascade.classify_existing_outline(three_machine, 10)["kind"] == "machine"

    mixed_invalid = [
        [1, "Introduction", 2],
        [1, "Maintenance", 5],
        [1, "Cables", 50],
        [1, "Testing", 60],
    ]
    assert cascade.classify_existing_outline(mixed_invalid, 10)["kind"] == "authored"

    all_invalid = [
        [1, "Introduction", 50],
        [1, "Maintenance", 60],
        [1, "Cables", 70],
    ]
    assert cascade.classify_existing_outline(all_invalid, 10)["kind"] == "machine"

    real = [
        [1, "Contents", 1],
        [1, "Introduction", 2],
        [2, "Safety", 3],
        [1, "Maintenance", 5],
        [1, "Troubleshooting", 8],
    ]
    assert cascade.classify_existing_outline(real, 10)["kind"] == "authored"

    # Six scan-style rows plus one real authored heading is still mixed and
    # must not be discarded wholesale.
    mostly_scan_but_authored = two_machine + [
        [1, "cst6-2011030314153557", 3],
        [1, "cst6-2011030314154880", 4],
        [1, "cst6-2011030314161052", 5],
        [1, "cst6-2011030314163055", 6],
        [1, "Operating Instructions", 8],
    ]
    assert (
        cascade.classify_existing_outline(mostly_scan_but_authored, 10)["kind"]
        == "authored"
    )

    # URI bookmark actions have simple page -1 but are valid non-page actions,
    # not invalid destinations.
    uri_bookmarks = [
        [1, "Manufacturer website", -1, {"kind": 2, "uri": "https://example.com"}],
        [1, "Support portal", -1, {"kind": 2, "uri": "https://example.com/support"}],
    ]
    assert cascade.classify_existing_outline(uri_bookmarks, 10)["kind"] == "authored"
    # Plain -1 page bookmarks without an action really are invalid.
    invalid_simple = [[1, "Website", -1], [1, "Support", -1]]
    assert cascade.classify_existing_outline(invalid_simple, 10)["kind"] == "machine"


def test_tiny_document_without_structure_skips_model_stages(monkeypatch):
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    monkeypatch.setattr(
        "folderocr.bookmark_patch.run_patch_only",
        lambda **kwargs: pytest.fail("tiny document must skip patch"),
    )
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: pytest.fail("tiny document must skip hybrid"),
    )
    for pages in (1, 2):
        prose = "ORDINARY BODY PROSE WITHOUT ANY HEADING"
        records = [
            {
                "size_pt": [300, 400],
                "lines": [
                    {
                        "text": prose,
                        "quad": [[20, 100], [280, 100], [280, 112], [20, 112]],
                    }
                ],
            }
            for _ in range(pages)
        ]
        features = [{} for _ in range(pages)]
        lines = [
            [_line(prose, 0.13, size=9.0, bold=False)]
            for _ in range(pages)
        ]
        result = cascade.assist(
            object(),
            None,
            {"id": f"tiny-{pages}", "relative": "scan.pdf"},
            records,
            features,
            [],
            deterministic={"outline": [], "method": "none", "notes": []},
            document=object(),
            lines=lines,
        )
        assert result["status"] == "checked"
        assert result["outline"] == []
        assert result["stages"][-1]["stage"] == "tiny_document_gate"
        assert result["stages"][-1]["reason"] == "tiny_document_no_structure"
        assert result["note"] == "tiny_document_no_structure"

    # A weak non-empty seed on a tiny document is still returned unchanged.
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(2)]
    seed = [[1, "Scan Page", 2]]
    result = cascade.assist(
        object(),
        None,
        {"id": "tiny-weak", "relative": "scan.pdf"},
        records,
        [{}, {}],
        seed,
        deterministic={"outline": seed, "method": "none", "notes": []},
        document=object(),
        lines=[[], []],
    )
    assert result["outline"] == seed
    assert result["status"] == "checked"
    assert result["note"] == "tiny_document_no_structure"


def test_tiny_document_with_heading_evidence_still_runs_patch(monkeypatch):
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(2)]
    lines = [_page("Maintenance"), _page("Reassembly")]
    seed = [[1, "Missing Heading", 2]]
    det = {"outline": seed, "method": "none", "notes": []}
    calls = []

    def fake_patch(**kwargs):
        calls.append(kwargs)
        return {"outline": seed, "stats": {"calls": 1}, "stop_reason": "ok", "ok": True}

    monkeypatch.setattr("folderocr.bookmark_patch.run_patch_only", fake_patch)
    result = cascade.assist(
        object(),
        None,
        {"id": "tiny-headings", "relative": "leaflet.pdf"},
        records,
        [{}, {}],
        seed,
        deterministic=det,
        lines=lines,
    )
    assert calls
    assert callable(calls[0]["cancel"])
    assert any(stage["stage"] == "patch_only" for stage in result["stages"])
    assert not any(stage.get("reason") == "tiny_document_no_structure" for stage in result["stages"])


def test_multi_page_clean_deterministic_leaflet_skips_model(monkeypatch):
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    monkeypatch.setattr(
        "folderocr.bookmark_patch.run_patch_only",
        lambda **kwargs: pytest.fail("clean leaflet must skip patch"),
    )
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: pytest.fail("clean leaflet must skip hybrid"),
    )
    lines = [_page("Maintenance"), _page("Reassembly"), _page("Testing"), _page("Storage")]
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(4)]
    seed = [
        [1, "Maintenance", 1],
        [1, "Reassembly", 2],
        [1, "Testing", 3],
        [1, "Storage", 4],
    ]
    det = {"outline": seed, "method": "structured_toc", "notes": []}
    assert (
        cascade.assist(
            object(),
            None,
            {"id": "leaflet", "relative": "leaflet.pdf"},
            records,
            [{}, {}, {}, {}],
            seed,
            deterministic=det,
            document=object(),
            lines=lines,
        )
        is None
    )


def test_cascade_propagates_cancellation_from_stages_and_cancel_checkpoint(monkeypatch):
    from folderocr import worker

    assert worker.Cancelled is assistant.Cancelled
    monkeypatch.setattr(assistant, "load", lambda _: _config("local"))
    records = [{"size_pt": [300, 400], "lines": []} for _ in range(3)]
    lines = [_page("Maintenance"), _page("Reassembly"), _page("Testing")]
    seed = [[1, "Maintenance", 1], [1, "Missing Heading", 3]]
    det = {"outline": seed, "method": "structured_toc", "notes": []}

    checks = []
    patched = []

    def cancel_check():
        checks.append(1)
        if len(checks) >= 3:
            raise worker.Cancelled("cancelled by user")

    def fake_patch(**kwargs):
        patched.append(True)
        kwargs["cancel"]()
        return {"outline": seed, "stats": {"calls": 1}, "stop_reason": "ok", "ok": True}

    monkeypatch.setattr("folderocr.bookmark_patch.run_patch_only", fake_patch)
    with pytest.raises(worker.Cancelled, match="cancelled by user"):
        cascade.assist(
            object(),
            None,
            {"id": "cancel-patch", "relative": "manual.pdf"},
            records,
            [],
            seed,
            deterministic=det,
            lines=lines,
            check=cancel_check,
        )
    assert patched

    monkeypatch.setattr(
        "folderocr.bookmark_patch.run_patch_only",
        lambda **kwargs: (_ for _ in ()).throw(worker.Cancelled("stage stopped")),
    )
    with pytest.raises(worker.Cancelled, match="stage stopped"):
        cascade.assist(
            object(),
            None,
            {"id": "cancel-stage", "relative": "manual.pdf"},
            records,
            [],
            seed,
            deterministic=det,
            lines=lines,
        )

    fragmented_lines = [_page("PART I - INTRODUCTION"), _page("Maintenance"), _page("Reassembly")]
    fragmented_seed = [[1, "PART I - INTRODUCTION", 1], [1, "Maintenance", 2]]
    fragmented_det = {
        "outline": fragmented_seed,
        "method": "major_headings_over_fragmented_toc",
        "notes": [],
    }
    # Patch is skipped for fragmented seeds; cancellation from hybrid propagates.
    monkeypatch.setattr(
        "folderocr.bookmark_patch.run_patch_only",
        lambda **kwargs: pytest.fail("fragmented seed must not run patch"),
    )
    monkeypatch.setattr(
        "folderocr.bookmark_hybrid.run_hybrid",
        lambda **kwargs: (_ for _ in ()).throw(worker.Cancelled("hybrid stopped")),
    )
    with pytest.raises(worker.Cancelled, match="hybrid stopped"):
        cascade.assist(
            object(),
            None,
            {"id": "cancel-hybrid", "relative": "manual.pdf"},
            records,
            [],
            fragmented_seed,
            deterministic=fragmented_det,
            document=object(),
            lines=fragmented_lines,
        )
