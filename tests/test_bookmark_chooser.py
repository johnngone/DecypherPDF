from folderocr import assistant, navigation
from folderocr.bookmark_chooser import (
    CHOOSER_SYSTEM,
    choose,
    continuation_title,
    parse_choices,
    same_title,
    verify_selection,
)


def candidate(cid, title, page, role="section", sources=("OCR cue",), y=0.15, h=0.02, **extra):
    return dict(
        id=cid,
        title=title,
        page=page,
        role=role,
        sources=list(sources),
        y=y,
        h=h,
        **extra,
    )


def card(page, *candidates):
    return {"page": page, "kind": None, "candidates": list(candidates)}


def test_parse_choices_accepts_supported_shapes_and_normalizes_ids():
    answer = {
        "bookmarks": [
            {"id": " c1 ", "parent_id": " c0 "},
            {"candidate_id": "c2"},
            "c3",
            ["c4", "c1"],
            {"id": 5},
            {"id": "c6", "parent_id": 4},
        ]
    }
    assert parse_choices(answer) == [
        {"id": "C1", "parent_id": "C0"},
        {"id": "C2", "parent_id": None},
        {"id": "C3", "parent_id": None},
        {"id": "C4", "parent_id": "C1"},
    ]
    assert parse_choices({"selections": [{"id": "c7"}]}) == [
        {"id": "C7", "parent_id": None}
    ]
    assert parse_choices(None) == []
    assert parse_choices({"bookmarks": "bad"}) == []


def test_same_title_and_continuation_guard_codes_and_distinct_words():
    assert same_title("1. Symbols", "SYMBOLS")
    assert same_title("CIRCUIT DESCRIPTIOM", "Circuit Description")
    assert not same_title(
        "Detail Explanation of Control Operation for Diagram 760-C-238",
        "Detail Explanation of Control Operation for Diagram 227-D-826",
    )
    assert not same_title("Main Pump", "Priming Pump")
    assert continuation_title(
        "Detail Explanation of Control Operation", "Detail Explanation"
    )
    assert not continuation_title("Diagram 760-C-238", "Diagram 227-D-826")


def test_verify_selection_keeps_local_and_accepts_supported_additions():
    cards = [
        card(
            2,
            candidate("C1", "SYMBOLS", 2, front_matter=True, y=0.17, h=0.019),
            candidate("C2", "A diagram label", 2, y=0.6, h=0.012),
            candidate("C3", "Another extra heading", 2, y=0.7, h=0.02),
        ),
        card(
            5,
            candidate("C4", "DETAIL OPERATION 760-C-238", 5, y=0.18, h=0.02),
        ),
        card(
            7,
            candidate("C5", "DETAIL OPERATION 760-C-238", 7, sources=("title-block crop",)),
        ),
    ]
    outline, accepted, rejected = verify_selection(
        cards,
        [],
        [{}, {}, {}, {}, {}, {}, {}],
        [
            {"id": "C1", "parent_id": None},
            {"id": "C3", "parent_id": None},
            {"id": "C4", "parent_id": None},
            {"id": "C5", "parent_id": None},
            {"id": "NOPE", "parent_id": None},
        ],
    )
    assert accepted == [[1, "SYMBOLS", 2], [1, "DETAIL OPERATION 760-C-238", 5]]
    assert outline == accepted
    reasons = {row["id"]: row["reason"] for row in rejected}
    assert reasons["NOPE"] == "unknown_id"
    assert reasons["C5"] == "duplicate"
    assert reasons["C3"] == "weak_source"


def test_verify_selection_blocks_generic_display_cues_on_local_outline():
    cards = [
        card(4, candidate("C1", "PUMP REMOVAL", 4, y=0.15, h=0.02)),
        card(
            6,
            candidate("C2", "Introduction", 6, front_matter=True, y=0.2, h=0.02),
        ),
    ]
    outline, accepted, rejected = verify_selection(
        cards,
        [[1, "Existing Section", 1]],
        [{}, {}, {}, {}, {}, {}],
        [{"id": "C1", "parent_id": None}, {"id": "C2", "parent_id": None}],
    )
    assert [row[1] for row in outline] == ["Existing Section", "Introduction"]
    assert [row[1] for row in accepted] == ["Introduction"]
    assert {row["id"]: row["reason"] for row in rejected}["C1"] == "weak_source"


def test_verify_selection_substitutes_cover_and_promotes_toc_row():
    cards = [
        card(
            1,
            candidate("C1", "Cover", 1, role="cover", sources=("group rule",)),
            candidate("C2", "Manual Title Text", 1, sources=("OCR cue",)),
        ),
        card(
            10,
            candidate(
                "T1", "MOTOR CONTROL DIAGRAM", 10, sources=("TOC row",), h=0.01
            ),
        ),
        card(
            12,
            candidate(
                "C3",
                "MOTOR CONTROL DIAGRAM",
                12,
                sources=("title-block crop",),
                h=0.015,
            ),
        ),
    ]
    outline, accepted, rejected = verify_selection(
        cards,
        [],
        [{}] * 12,
        [
            {"id": "C2", "parent_id": None},
            {"id": "C3", "parent_id": "C1"},
        ],
    )
    assert accepted == [[1, "Cover", 1], [1, "MOTOR CONTROL DIAGRAM", 10]]
    reasons = {row["id"]: row["reason"] for row in rejected}
    assert reasons["C2"] == "cover_page"
    assert reasons["C3"] == "promoted_to_toc"


def test_verify_selection_demotes_child_of_missing_parent_and_keeps_order_check():
    cards = [
        card(3, candidate("C1", "Section One", 3, sources=("title-block crop",))),
        card(4, candidate("C4", "Early Subsection", 4, sources=("title-block crop",))),
        card(5, candidate("C2", "Subsection", 5, sources=("title-block crop",))),
        card(7, candidate("C3", "Later Section", 7, sources=("title-block crop",))),
    ]
    outline, accepted, rejected = verify_selection(
        cards,
        [],
        [{}] * 8,
        [
            {"id": "C1", "parent_id": "MISSING"},
            {"id": "C2", "parent_id": "C1"},
            {"id": "C3", "parent_id": "C2"},
            {"id": "C4", "parent_id": "C3"},
        ],
    )
    assert outline == [
        [1, "Section One", 3],
        [2, "Subsection", 5],
        [3, "Later Section", 7],
    ]
    assert [row[1] for row in accepted] == ["Section One", "Subsection", "Later Section"]
    assert {row["id"]: row["reason"] for row in rejected} == {
        "C4": "invalid_parent"
    }


def test_verify_selection_caption_needs_gap_from_previous_bookmark():
    cards = [
        card(1, candidate("C1", "Line Relay Protection", 1, sources=("title-block crop",))),
        card(
            2,
            candidate(
                "C2",
                "2ND MASTER CONTROLLER POSITION",
                2,
                role="caption",
                y=0.88,
                h=None,
            ),
        ),
        card(5, candidate("C5", "Power Overload Protection", 5, sources=("title-block crop",))),
        card(
            6,
            candidate(
                "C3",
                "BRAKE HANDLE OPERATING SEQUENCE",
                6,
                role="caption",
                y=0.88,
                h=None,
            ),
        ),
        card(7, candidate("C6", "Title Duty Schedule", 7, sources=("title-block crop",))),
        card(
            10,
            candidate(
                "C7",
                "INVERTER POWER SUPPLY FOR CURRENT LIMIT CONTROL",
                10,
                role="caption",
                y=0.88,
                h=None,
            ),
        ),
        card(
            11,
            candidate(
                "C8",
                "MOTOR POSITION INDICATOR PANEL",
                11,
                role="caption",
                y=0.88,
                h=None,
            ),
        ),
    ]
    features = [{}] * 12
    outline, accepted, rejected = verify_selection(
        cards,
        [],
        features,
        [
            {"id": key, "parent_id": None}
            for key in ("C1", "C2", "C5", "C3", "C6", "C7", "C8")
        ],
    )
    assert [row[1] for row in outline] == [
        "Line Relay Protection",
        "Power Overload Protection",
        "Title Duty Schedule",
        "INVERTER POWER SUPPLY FOR CURRENT LIMIT CONTROL",
    ]
    reasons = {row["id"]: row["reason"] for row in rejected}
    assert reasons["C2"] == "caption"
    assert reasons["C3"] == "caption"
    assert reasons["C8"] == "caption"


def test_choose_uses_bounded_prompts_and_verifies_model_answers():
    cards = [
        card(
            1,
            candidate(
                "L1", "Existing Cover", 1, role="cover",
                sources=("local anchor", "layout rule"),
            ),
        ),
        card(2, candidate("C1", "Starting Procedure", 2, sources=("title-block crop",))),
    ]
    prompts = []

    def ask(system, prompt):
        prompts.append((system, prompt))
        return {"bookmarks": [{"id": "C1", "parent_id": None}]}

    result = choose(cards, [[1, "Existing Cover", 1]], [{}, {}], ask, calls=4, limit=4000)
    assert len(prompts) == 1
    assert prompts[0][0] == CHOOSER_SYSTEM
    assert '"L1"' not in prompts[0][1]
    assert result["outline"] == [[1, "Existing Cover", 1], [1, "Starting Procedure", 2]]
    assert result["answered"] == 1
    assert result["batches"] == 1
    assert result["accepted"] == [[1, "Starting Procedure", 2]]


def test_assist_routes_configured_provider_to_shared_agent(monkeypatch):
    from folderocr import bookmark_agent

    records = [
        {"size_pt": [400, 500], "lines": []},
        {"size_pt": [400, 500], "lines": []},
        {"size_pt": [400, 500], "lines": []},
        {"size_pt": [400, 500], "lines": []},
        {"size_pt": [400, 500], "lines": []},
        {"size_pt": [400, 500], "lines": []},
    ]
    features = [{}] * len(records)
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
    sentinel = {"status": "checked", "outline": [], "verified": [], "needs_review": []}
    calls = []
    monkeypatch.setattr(
        bookmark_agent,
        "explore",
        lambda *args: calls.append(args) or sentinel,
    )
    result = navigation.assist(
        None, None, {}, records, features, [],
        overview_for=lambda pages: b"image",
    )
    assert result is sentinel
    assert len(calls) == 1
    assert calls[0][0]["config"]["model"] == "qwen3.5:9b"
    assert calls[0][5] == []
