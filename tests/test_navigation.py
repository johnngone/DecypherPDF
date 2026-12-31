import pymupdf as fitz
import pytest

from folderocr import assistant, navigation
from folderocr.config import Paths, Profile, Resources
from folderocr.pages import PageProcessor, needs_rotated_ocr


def line(text, x=90, y=80, end=230):
    return {"text": text, "quad": [[x, y], [end, y], [end, y + 9], [x, y + 9]]}


def record(*lines):
    return {"size_pt": [612, 792], "lines": list(lines)}


def test_contents_requires_destination_evidence_and_ignores_diagram_mentions():
    contents = record(
        line("CONTENTS", y=40),
        line("Preface", y=70),
        line("3", x=510, y=70, end=517),
        line("Brake valve", y=90),
        line("4", x=503, y=90, end=517),
        line("Air compressor", y=110),
        line("5", x=503, y=110, end=517),
    )
    records = [
        contents,
        record(line("Preface")),
        record(line("Equipment")),
        record(line("Air compressor")),
        record(line("BRAKE VALVE")),
    ]
    features = [{"folio": n} for n in (None, 3, 4, 5, None)]
    _, outline = navigation.resolve(records, features)
    assert outline == [[1, "Contents", 1], [1, "Preface", 2], [1, "Air compressor", 4]]


def test_no_outline_from_unlisted_headings():
    records = [record(line("DESCRIPTION OF THE EQUIPMENT")), record(line("COMPRESSOR"))]
    assert navigation.resolve(records, [{}, {}]) == ([], [])


def test_merge_preserves_existing_verified_links():
    local = [[1, "Contents", 2], [1, "Valve Inspection", 9]]
    assisted = [[1, "Contents", 2], [1, "Maintenance", 5], [2, "Reassembly", 12]]
    assert navigation.merge_outline(local, assisted) == [
        [1, "Contents", 2],
        [1, "Maintenance", 5],
        [2, "Valve Inspection", 9],
        [2, "Reassembly", 12],
    ]


@pytest.mark.parametrize("content", [None, 42, ["text"], "", "  \n"])
def test_read_json_response_rejects_missing_or_non_string_content(content):
    with pytest.raises(ValueError, match="JSON content"):
        navigation.read_json_response({"content": content})
    with pytest.raises(ValueError, match="JSON content"):
        navigation.read_json_response({})
    with pytest.raises(ValueError, match="JSON content"):
        navigation.read_json_response(None)


def test_read_json_response_accepts_prose_around_one_fenced_block():
    content = (
        "Here is the final structure.\n"
        "```JSON\n"
        '{"decision":"skip","bookmarks":[],"unresolved":[],"reparent":[]}\n'
        "```\n"
        "No bookmarks were supported."
    )
    assert navigation.read_json_response({"content": content}) == {
        "decision": "skip",
        "bookmarks": [],
        "unresolved": [],
        "reparent": [],
    }
    plain = '{"decision":"partial","bookmarks":[],"unresolved":[],"reparent":[]}'
    assert navigation.read_json_response(
        {"content": f"Plan:\n```\n{plain}\n```"}
    )["decision"] == "partial"


@pytest.mark.parametrize(
    "content",
    [
        "```json\n{\"a\":1}\n```\n```json\n{\"b\":2}\n```",
        "```json\n[{\"a\":1}]\n```",
        "```json\n{\"a\":1",
        "```python\n{\"a\":1}\n```",
        "Here is raw JSON: {\"a\":1}",
        "not json at all",
    ],
)
def test_read_json_response_rejects_ambiguous_or_truncated_json(content):
    with pytest.raises(ValueError):
        navigation.read_json_response({"content": content})


@pytest.mark.parametrize("content", ['[{"a":1}]', '"text"', "123", "null", "true"])
def test_read_json_response_rejects_non_object_json(content):
    with pytest.raises(ValueError, match="Expected a JSON object"):
        navigation.read_json_response({"content": content})


def test_procedure_index_pairs_roman_numerals_by_row_within_procedure():
    index = record(
        line("SUB PROCEDURE INDEX"),
        line("II.", x=90, y=160, end=104),
        line("Cleaning", x=135, y=130),
        line("I.", x=90, y=130, end=102),
        line("Inspection", x=135, y=160),
    )
    pages = [
        record(line("Release notice")),
        index,
        record(line("SECTION: I"), line("Cleaning")),
        record(line("SECTION: II"), line("Inspection")),
        record(line("Release notice")),
        index,
        record(line("SECTION: I"), line("Cleaning")),
        record(line("SECTION: II"), line("Inspection")),
    ]
    entries = list(
        navigation.procedure_sections(pages, [[1, "First", 1], [1, "Second", 5]])
    )
    assert [entry for entry in entries if entry[1] == "I. Cleaning"] == [
        [2, "I. Cleaning", 3],
        [2, "I. Cleaning", 7],
    ]
    assert [entry for entry in entries if entry[1] == "II. Inspection"] == [
        [2, "II. Inspection", 4],
        [2, "II. Inspection", 8],
    ]


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_rotated_ocr_coordinates_remain_in_source_space(tmp_path, monkeypatch, turn):
    import numpy as np

    class Engine:
        metadata = {"device": "test"}

        def recognize(self, _image):
            return [dict(line("Visible heading", x=10, y=20, end=110), origin="ocr")]

    def raster(page, *_args):
        assert page.rotation == turn
        return None, np.eye(3), 0

    source = tmp_path / "input.pdf"
    with fitz.open() as pdf:
        pdf.new_page(width=260, height=400)
        pdf.save(source)
    monkeypatch.setattr("folderocr.pdf.raster_for_ocr", raster)
    processor = PageProcessor(
        source,
        Profile(name="rotated-ocr-test").model_dump(),
        Resources().model_dump(),
        Paths(tmp_path),
        "cpu",
        lambda *_: Engine(),
    )
    try:
        original = processor.process((1, 0, turn))
        page = processor.doc[0]
        assert page.rotation == 0
        page.set_rotation(turn)
        restored = [
            list(fitz.Point(p) * page.rotation_matrix)
            for p in original["added_lines"][0]["quad"]
        ]
        assert restored == line("", x=10, y=20, end=110)["quad"]
        assert not needs_rotated_ocr(original, turn)
        reversed_line = original["added_lines"][0]
        reversed_line["quad"] = reversed_line["quad"][2:] + reversed_line["quad"][:2]
        assert needs_rotated_ocr(original, turn)
    finally:
        processor.close()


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
