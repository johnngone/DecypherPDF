from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
import pymupdf as fitz
from PIL import Image, ImageDraw
from conftest import FakeEngine, make_pdf
from folderocr.web import create_app
from folderocr.worker import process_job
from folderocr.files import sha256
from folderocr import archives


@pytest.fixture
def studio(paths):
    app = create_app(paths, background=False)
    db = app.state.service.db
    settings = db.settings()
    settings.resources.ocr_workers = 1
    db.save_settings(settings)
    with TestClient(app) as client:
        yield client, db


def ingest(paths, studio, combine=False):
    client, db = studio
    data = make_pdf(paths.data / "sheet.pdf", image=True, pages=2).read_bytes()
    files = [("files", ("sheet.pdf", data))]
    info = {"profile": "smart", "profile_options": json.dumps(db.profiles()["smart"])}
    if combine:
        files.append(("files", ("sheet.pdf", data)))
        info["name"] = "binder"
    result = client.post(
        "/api/v1/combine" if combine else "/api/upload", files=files, data=info
    )
    assert result.status_code == 200, result.text
    key = result.json()["jobs"][0]["id"]
    process_job(key, paths, engine_factory=FakeEngine)
    job = db.get(key)
    return job, "/api/v1/documents/" + key


def test_status_reports_current_package_version(studio):
    from folderocr import __version__

    client, _ = studio
    assert client.get("/api/status").json()["version"] == __version__
    assert client.app.version == __version__
    assert f"v{__version__}" in client.get("/").text
    assert "0.7.4" not in client.get("/static/app.js").text


def test_bookmark_setting_disables_generation_and_keeps_authored(
    paths, studio, monkeypatch
):
    from folderocr import bookmark_cascade, navigation

    client, db = studio

    def unexpected(*args, **kwargs):
        raise AssertionError("Bookmark processing should be disabled")

    monkeypatch.setattr(navigation, "resolve", unexpected)
    monkeypatch.setattr(bookmark_cascade, "extract_deterministic", unexpected)
    monkeypatch.setattr(bookmark_cascade, "assist", unexpected)
    profile = {**db.profiles()["smart"], "auto_layout": False, "bookmarks": False}

    def scan(name, authored=False):
        source = make_pdf(paths.data / name, pages=2)
        if authored:
            with fitz.open(source) as doc:
                doc.set_toc([[1, "CONTROL PARTS", 2]])
                doc.saveIncr()
        response = client.post(
            "/api/upload",
            files=[("files", (name, source.read_bytes(), "application/pdf"))],
            data={"profile": "smart", "profile_options": json.dumps(profile)},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["jobs"][0]["id"]
        process_job(job_id, paths, engine_factory=FakeEngine)
        job = db.get(job_id)
        assert job["state"] == "completed", job["error"]
        assert job["profile"]["bookmarks"] is False
        with fitz.open(job["outputs"]["pdf"]) as doc:
            return doc.get_toc()

    assert scan("plain.pdf") == []
    assert scan("authored.pdf", authored=True) == [[1, "CONTROL PARTS", 2]]


def test_smart_edits(paths, studio):
    client, db = studio
    job, url = ingest(paths, studio)
    original = Path(job["archive"])
    assert original.name == "sheet.original.7z"
    archives.verify(original, job["source_hash"])
    pdf = Path(job["outputs"]["pdf"])
    published = sha256(pdf)
    state = client.get(url).json()
    assert len(state["pages"]) == 2

    def edit(action, **args):
        nonlocal state
        r = client.post(
            url + "/edit",
            json={
                "op": {"action": action, **args},
                "rev": state["rev"],
                "confirmed": True,
            },
        )
        assert r.status_code == 200, r.text
        state = r.json()

    lines = client.get(url + "/pages/1/lines").json()
    assert lines[0]["text"] == "RAILWAY TEST 12345"
    edit("note", page=1, text="Check caption", rect=[0.2, 0.2, 0.4, 0.4])
    edit("correct", page=1, line=0, before=lines[0]["text"], text="NEW CAPTION")
    edit("bookmark", page=1, text="Caption")
    edit("move", page=1, to=2)
    assert state["notes"][0]["page"] == 2
    assert state["outline"][0][2] == 2
    edit("rotate", page=2, angle=180)
    assert sha256(pdf) == published
    assert (
        client.post(
            url + "/edit", json={"rev": 0, "op": {"action": "undo"}}
        ).status_code
        == 409
    )
    edit("undo")
    assert state["pages"][1]["turn"] == 0
    edit("redo")
    edit("publish")
    assert sha256(pdf) != published
    with fitz.open(pdf) as doc:
        assert doc[1].rotation == 180
        assert "NEW CAPTION" in doc[1].get_text()
        assert doc.get_toc()[0][2] == 2
    edit("crop", page=1, rect=[0, 0, 0.9, 0.9])
    edit("split", page=1)
    assert len(state["pages"]) == 3
    edit("discard")
    assert len(state["pages"]) == 2
    edit("restore", version=0)
    edit("publish")
    with fitz.open(pdf) as doc:
        assert "RAILWAY" in doc[0].get_text()
    for op in ("rename", "trash", "restore_file"):
        response = client.post(
            url + "/manage", json={"action": op, "confirmed": True, "text": "Volume"}
        )
        assert response.status_code == 200, response.text
    assert (paths.output / "Volume.pdf").exists()
    assert (paths.originals / "Volume.original.7z").exists()


def test_combined(paths, studio):
    client, db = studio
    job, url = ingest(paths, studio, True)
    assert job["state"] == "completed"
    assert len(client.get(url).json()["pages"]) == 4
    assert client.get(url + "/pages/3/source").content.startswith(b"\x89PNG")
    archives.verify_set(Path(job["archive"]), job["bundle"])
    state = client.post(
        url + "/edit",
        json={
            "rev": 0,
            "confirmed": True,
            "op": {"action": "remove", "page": 1, "end": 2},
        },
    ).json()
    state = client.post(
        url + "/edit", json={"rev": state["rev"], "op": {"action": "publish"}}
    ).json()
    assert len(state["pages"]) == 2
    archives.verify_set(Path(job["archive"]), job["bundle"][1:])
    assert Path(job["bundle"][0]["path"]).exists()


def test_rescan_compare_replace_and_publish(paths, studio, monkeypatch):
    from folderocr import editions, engine, rescans, smart
    from folderocr.pages import PageProcessor

    client, db = studio
    original = paths.data / "manual.pdf"
    rescan = paths.data / "rescan.pdf"
    with fitz.open() as doc:
        for n, title in enumerate(("DRIVE GEAR", "CONTROL PARTS")):
            page = doc.new_page(width=300, height=400)
            page.insert_text((55, 40), title)
            for k in range(12):
                x = 35 + 15 * k
                y = 70 + (18 if n else 11) * k
                page.draw_rect(fitz.Rect(x, y, x + (9 if n else 58), y + 12))
                page.insert_text((x, y + 10), str(15 + k), fontsize=8)
            page.insert_text((45, 328), "COMPONENTS AND ADJUSTMENT")
        doc.set_toc([[1, "CONTROL PARTS", 2]])
        doc.save(original)
        with fitz.open() as replacement:
            replacement.insert_pdf(doc, from_page=1, to_page=1)
            replacement[0].set_rotation(180)
            replacement.save(rescan)

    resp = client.post("/api/upload", files=[("files", ("manual.pdf", original.read_bytes()))],
                       data={"profile": "smart"})
    job_id = resp.json()["jobs"][0]["id"]
    process_job(job_id, paths, engine_factory=FakeEngine)
    job = db.get(job_id)
    output = Path(job["outputs"]["pdf"])
    original_output = sha256(output)
    url = "/api/v1/documents/" + job_id
    initial = client.get(url).json()
    response = client.post(url + "/rescan", files={"file": ("rescan.pdf", rescan.read_bytes())},
                           data={"rev": initial["rev"]})
    assert response.status_code == 200, response.text
    preview = response.json()
    match = preview["matches"][0]["candidates"][0]
    assert match["page"] == 2 and match["turn"] == 180
    original_signature = rescans.page_signature
    calls = []

    def counted(image):
        calls.append(1)
        return original_signature(image)

    with monkeypatch.context() as patch:
        patch.setattr(rescans, "page_signature", counted)
        response = client.post(url + "/rescan", files={"file": ("rescan.pdf", rescan.read_bytes())},
                               data={"rev": initial["rev"]})
        assert response.status_code == 200, response.text
        assert len(calls) == 1
        preview = response.json()
    target = url + "/rescan/" + preview["token"]
    assert client.get(target + "/1", params={"rev": initial["rev"], "turn": 180}).content.startswith(b"\x89PNG")
    assert client.post(target + "/apply", data={"rev": initial["rev"]+1, "at": 2,
                                                "scan_page": 1, "turn": 180}).status_code == 409
    monkeypatch.setattr(engine, "Engine", FakeEngine)
    rotations_at_ocr = []
    process = PageProcessor.process

    def observe_rotation(processor, item):
        rotations_at_ocr.append(processor.doc[item[0] - 1].rotation)
        return process(processor, item)

    monkeypatch.setattr(PageProcessor, "process", observe_rotation)
    response = client.post(target + "/apply", data={"rev": initial["rev"], "at": 2,
                                                   "scan_page": 1, "turn": 180})
    assert response.status_code == 200, response.text
    assert rotations_at_ocr == [0]
    draft = response.json()
    assert draft["pages"][1]["id"] == initial["pages"][1]["id"]
    assert draft["pages"][1]["source"] == "rescan.pdf"
    assert draft["outline"] == initial["outline"]
    assert sha256(output) == original_output

    def edit(state, action):
        response = client.post(url + "/edit", json={"rev": state["rev"], "op": {"action": action}})
        assert response.status_code == 200, response.text
        return response.json()

    undone = edit(draft, "undo")
    assert undone["pages"][1]["source"] == "manual.pdf"
    draft = edit(undone, "redo")
    draft = edit(draft, "recheck")
    with monkeypatch.context() as patch:
        def unexpected(*_):
            pytest.fail("Recheck rendered a page whose geometry was already cached")
        patch.setattr(smart, "classify", unexpected)
        draft = edit(draft, "recheck")
    edit(draft, "publish")
    assert sha256(output) != original_output
    with fitz.open(output) as pdf:
        assert pdf.get_toc() == [[1, "CONTROL PARTS", 2]]
        assert "CONTROL PARTS" in pdf[1].get_text()
    saved = editions.read(paths.data / "library" / job_id / "state.json")
    archives.verify_set(Path(job["archive"]), [saved["members"][k] for k in saved["archived"]])
    assert [saved["members"][k]["sha256"] for k in saved["archived"]] == [sha256(original), sha256(rescan)]


def test_password_and_offline(paths, studio):
    client, db = studio
    url = "/api/v1/assistant"
    assert client.get(url).json()["config"]["mode"] == "offline"
    resp = client.put(
        url,
        json={
            "config": {"mode": "offline"},
            "key": "synthetic-test-secret",
            "password": "test-pass",
        },
    )
    assert resp.status_code == 200
    assert "synthetic-test-secret" not in resp.text
    assert client.get("/api/jobs").status_code == 401
    assert client.post("/login", data={"password": "test-pass"}).status_code == 200
    assert "synthetic-test-secret" not in client.get("/api/config/export").text
    assert client.get("/api/v1/models").status_code == 422


def test_page_analysis():
    from folderocr.smart import audit

    f = dict(headings=[], kind="text", ink=0.1, edge=False, rotation=0)
    findings, toc = audit(
        [{"lines": [{"text": "sample"}]}] * 4,
        [dict(f, folio=i, fingerprint=f"{k:03x}") for k, i in enumerate([9, 12, 1, 2])],
        [],
    )
    assert len(findings) == 1 and "10–11" in findings[0]["message"]

    findings, _ = audit(
        [{"lines": [{"text": "sample"}]}] * 4,
        [
            dict(f, folio=i, fingerprint=f"{k:03x}")
            for k, i in enumerate([9, 11, 10, 12])
        ],
        [],
    )
    assert [finding["code"] for finding in findings] == ["order"]
    assert "printed 11 then 10" in findings[0]["message"]


def test_sheet_title_block_ignores_circuit_numbers():
    from folderocr.smart import sheet_title_block

    def line(text, quad):
        return dict(text=text, quad=quad, origin="ocr", confidence=0.98)

    marker = line("SH.NO.", [[529, 122], [528, 52], [548, 52], [549, 122]])
    sheet = line("3", [[529, 31], [548, 31], [548, 45], [529, 45]])
    circuit = line("9", [[155, 12], [166, 12], [166, 26], [155, 26]])
    assert sheet_title_block([marker, sheet, circuit], 612, 792) == (90, 3)
    assert sheet_title_block([marker, circuit], 612, 792) == (90, None)


def test_contents_columns_link_to_matching_title():
    from folderocr.smart import audit

    def line(text, x, y, end):
        return dict(text=text, quad=[[x, y], [end, y], [end, y+8], [x, y+8]])

    feature = dict(headings=[], kind="text", ink=0.1, edge=False, rotation=0, folio=None)
    contents = [line("TABLE OF CONTENTS", 190, 40, 350)]
    for n, name in enumerate(["Brake Equipment", "Door Controls", "Electrical Diagrams"], 1):
        contents += [line(name, 160, 80 + n*20, 300), line(str(n), 475, 80+n*20, 484)]
    records = [
        dict(lines=contents, size_pt=[612, 792]),
        dict(lines=[line("BRAKE EQUIPMENT", 150, 60, 280)], size_pt=[612, 792]),
    ]
    findings, toc = audit(records, [
        dict(feature, fingerprint="1"), dict(feature, fingerprint="2", folio=1)
    ], [])
    assert not findings
    assert toc == [[1, "Contents", 1], [1, "Brake Equipment", 2]]


def test_orientation_inherits_only_with_support_from_matching_sheets():
    from folderocr.smart import orient_sequence

    def sheet(turn, votes, size=(612, 792)):
        return dict(rotation=turn, possible_rotation=0, orientation_votes=votes, size=size)

    upside_down = [0, 0, 6, 0]
    ambiguous = sheet(0, [0, 0, 1, 0])
    upright = sheet(0, [4, 0, 0, 0])
    wide_plate = sheet(0, [0, 0, 0, 0], (1008, 612))
    sheets = [sheet(180, upside_down), ambiguous, sheet(180, upside_down), upright, wide_plate]
    orient_sequence(sheets)
    assert [p["rotation"] for p in sheets] == [180, 180, 180, 0, 0]
    assert ambiguous["rotation_from_sequence"]


def test_bundle_navigation_keeps_authored_bookmarks():
    from folderocr.smart import bundle_navigation

    members = [
        dict(name="Document_261221_174200.pdf", count=3),
        dict(name="User title.pdf", count=2),
    ]
    authored = [2, "Authored bookmark", 5, {"kind": 1}]
    source = [[1, "Document_261221_174200", 1], [1, "User title", 4], authored]
    suggestions = [[1, "Brake equipment", 1], [1, "Parts list", 2], [1, "Ignore", 5]]
    outline, verify = bundle_navigation(source, suggestions, members, [{}] * 5, [{}] * 5)
    assert outline == [[1, "Brake equipment", 1], [2, "Parts list", 2], source[1], authored]
    assert verify == {"Brake equipment", "Parts list"}


def test_crop_maps_scanner_backing_into_a_rotated_preview():
    import numpy as np
    from folderocr.assembly import trim_surround

    raster = np.full((300, 400), 255, dtype=np.uint8)
    raster[:, 80:] = 200
    record = {
        "lines": [{"text": "Text", "quad": [[110, 30], [185, 30], [185, 45], [110, 45]]}],
        "added_lines": [],
        "source_to_output": np.eye(3).tolist(),
    }
    with fitz.open() as scans, fitz.open() as output:
        p = scans.new_page(width=400, height=300)
        p.insert_image(p.rect, pixmap=fitz.Pixmap(fitz.csGRAY, 400, 300, raster.tobytes(), False))
        output.insert_pdf(scans)
        page = output[0]
        page.set_rotation(90)
        region, revised = trim_surround(page, p, record, light=True)
        assert region[0] == 0 and 0.17 < region[1] <= 0.20
        assert page.rotation == 90 and page.rect.width == 300
        assert revised["source_to_output"][0][2] < -68


def test_missing_source_placeholder_is_flagged_instead_of_duplicate():
    from folderocr.smart import audit

    feature = dict(headings=[], kind="text", ink=0.1, edge=False, rotation=0,
                   folio=None, fingerprint="a")
    records = [
        {"lines": [{"text": "Missing source page"}, {"text": "1-B-1"}]}
    ] * 2
    findings, _ = audit(records, [feature] * 2, [])
    assert [item["code"] for item in findings] == ["source_placeholder"] * 2
    assert all("printed page 1-B-1" in item["message"] for item in findings)


def test_verified_assembly_keeps_bookmarks_and_source_map():
    from folderocr.assembly import assemble_verified

    with fitz.open() as output, fitz.open() as original:
        records = []
        for n in (9, 11, 10, 12):
            for doc in (output, original):
                doc.new_page().insert_text((50, 70), str(n))
            records.append({"lines": [{"text": str(n)}]})
        output.set_toc([[1, "Printed page 11", 2]])
        analysis = {
            "features": [
                {"folio_confidence": 0.98, "publication": "GEI-85184"} for _ in records
            ],
            "findings": [
                {"page": 2, "paired_page": 3, "suggested_swap": True, "code": "order"}
            ],
        }
        results = assemble_verified(
            output, original, records, analysis, lambda **kw: None, lambda: None
        )
        assert [p.get_text().strip() for p in output] == ["9", "10", "11", "12"]
        assert output.get_toc() == [[1, "Printed page 11", 3]]
        assert analysis["source_groups"] == [[1], [3], [2], [4]]
        assert [r["lines"][0]["text"] for r in results] == ["9", "10", "11", "12"]


def test_assistant_scope_and_local_commands():
    from folderocr.assistant import (
        READ_ACTIONS,
        allowed_actions,
        retry_page_request,
        simple_edit,
        tool_spec,
    )

    assert simple_edit("Please rotate page 8 by 90 degrees counterclockwise.", 1) == {
        "action": "rotate",
        "page": 8,
        "angle": 270,
    }
    assert simple_edit("Swap PDF pages 5 and 4", 1) == {
        "action": "move",
        "page": 5,
        "to": 4,
    }
    assert simple_edit("Do not rotate page 8 by 90 degrees", 1) is None
    assert allowed_actions("How do I delete PDF page 3?") == READ_ACTIONS
    cover = "Compare both covers and pick the better one to serve as the 1st page."
    assert retry_page_request("try now", [
        {"role": "user", "content": cover},
        {"role": "user", "content": "Yes"},
        {"role": "assistant", "content": "Use page 1."},
    ]) == cover
    assert retry_page_request("try now", [
        {"role": "user", "content": "Trash the file"},
    ]) == "try now"
    assert (
        "trash"
        not in tool_spec(allowed_actions("Add a bookmark on page 4"))["function"][
            "parameters"
        ]["properties"]["action"]["enum"]
    )


def test_direct_hosted_assistant_requires_cloud_mode(studio, monkeypatch):
    from folderocr import assistant

    client, _ = studio
    calls = []

    def provider(_candidate, route, payload=None):
        calls.append(route)
        return {"data": [{"id": "test-model"}]} if route == "models" else {}

    monkeypatch.setattr(assistant, "request", provider)
    setup = "/api/v1/assistant"
    test = "/api/v1/models/test"
    config = {
        "model": "test-model", "mode": "local", "url": "http://ollama:11434/v1",
        "allow_http": True,
    }
    assert client.put(setup, json={"config": config}).status_code == 200
    assert client.post(test, json={"config": config}).status_code == 200
    calls.clear()

    for host in ("api.deepseek.com", "api.openai.com", "OpenRouter.AI.", "ollama.com"):
        config["url"] = f"https://{host}/v1"
        payload = {"config": config, "key": "synthetic-key-never-returned"}
        for response in (client.put(setup, json=payload), client.post(test, json=payload)):
            assert response.status_code == 422, response.text
            assert response.json()["detail"] == assistant.HOSTED_MODE_MESSAGE
            assert payload["key"] not in response.text
    assert not calls

    config["mode"] = "cloud"
    assert client.put(setup, json={"config": config}).status_code == 200
    assert client.post(test, json={"config": config}).status_code == 200
    assert calls == ["models", "chat/completions"]


def test_assistant_enable_switch_and_http_opt_in(studio, monkeypatch):
    from folderocr import assistant

    client, _ = studio
    calls = []

    def provider(candidate, route, payload=None):
        calls.append((candidate["config"]["mode"], route))
        return {"data": [{"id": "test-model"}]} if route == "models" else {}

    monkeypatch.setattr(assistant, "request", provider)
    setup = "/api/v1/assistant"
    test = "/api/v1/models/test"
    config = {"url": "http://ollama:11434/v1", "model": "test-model"}
    payload = {"enabled": True, "config": config}
    for response in (client.put(setup, json=payload), client.post(test, json=payload)):
        assert response.status_code == 422
        assert "Allow insecure HTTP" in response.json()["detail"]
    assert not calls

    config["allow_http"] = True
    assert client.put(setup, json=payload).json()["config"]["mode"] == "local"
    assert client.post(test, json=payload).status_code == 200
    assert calls == [("local", "models"), ("local", "chat/completions")]

    payload["enabled"] = False
    saved = client.put(setup, json=payload).json()["config"]
    assert saved["mode"] == "offline" and saved["url"] == config["url"]
    assert saved["allow_http"] is True

    payload["enabled"] = True
    config["url"] = "http://api.deepseek.com"
    assert client.put(setup, json=payload).status_code == 422
    config["url"] = "https://api.deepseek.com"
    assert client.put(setup, json=payload).json()["config"]["mode"] == "cloud"

    # A LAN address can be a hosted-provider relay with cloud policies enabled.
    config.update(url="https://relay.local/v1", mode="cloud")
    assert client.put(setup, json={"config": config}).status_code == 200
    payload["enabled"] = False
    assert client.put(setup, json=payload).json()["config"]["mode"] == "offline"
    payload["enabled"] = True
    assert client.put(setup, json=payload).json()["config"]["mode"] == "cloud"


def test_legacy_local_http_config_is_preserved(paths):
    from folderocr.assistant import Assistant, load

    file = paths.data / "assistant.secret"
    config = dict(mode="local", url="http://ollama:11434/v1", model="test-model")
    file.write_text(json.dumps({"config": config}), encoding="utf-8")
    saved = load(paths)["config"]
    assert Assistant.model_validate(saved).allow_http
    assert saved["budget"]["base_pages"] == 50
    assert saved["budget"]["local"]["seconds_per_round"] == 25


def test_assistant_agent_budget_settings_round_trip(studio):
    from folderocr import assistant

    client, _ = studio
    budget = assistant.AgentBudget(
        base_pages=30,
        base_rounds=12,
        pages_per_round=80,
        max_rounds=24,
        min_calls=20,
        max_calls=48,
        local=assistant.ProviderBudget(seconds_per_round=35, max_seconds=1200),
        deepseek=assistant.ProviderBudget(seconds_per_round=12, max_seconds=420),
        sol=assistant.ProviderBudget(seconds_per_round=40, max_seconds=1000),
        other=assistant.ProviderBudget(seconds_per_round=22, max_seconds=700),
    )
    config = assistant.Assistant(
        mode="local",
        url="http://localhost:11434/v1",
        model="qwen3.5:9b",
        allow_http=True,
        budget=budget,
    ).model_dump()
    response = client.put("/api/v1/assistant", json={"config": config})
    assert response.status_code == 200, response.text
    saved = response.json()["config"]["budget"]
    assert saved == budget.model_dump()
    assert client.get("/api/v1/assistant").json()["config"]["budget"] == saved
    invalid = {**config, "budget": {**config["budget"], "max_rounds": 2}}
    assert client.put("/api/v1/assistant", json={"config": invalid}).status_code == 422


def test_smart_text_image():
    from folderocr.smart import candidate
    from folderocr.config import Profile
    import pikepdf

    source = Image.new("RGB", (1200, 1600), "white")
    draw = ImageDraw.Draw(source)
    for y in range(100, 1500, 65):
        draw.text(
            (50, y), "Mechanical specification ABC 123", fill="black", font_size=39
        )
    with pikepdf.new() as pdf:
        obj = pdf.make_stream(source.tobytes())
        obj.Type = pikepdf.Name.XObject
        obj.Subtype = pikepdf.Name.Image
        info = dict(kind="text", color=False)
        candidate(pdf, obj, source, info, Profile(name="Synthetic"), 0.5)
        assert obj.Width == 600 and obj.Filter == pikepdf.Name.CCITTFaxDecode


def test_reprocess_pairs_and_recheck(paths, studio):
    client, db = studio
    job, url = ingest(paths, studio, True)
    state = client.get(url).json()
    finding = next(f for f in state["findings"] if f["code"] == "repeat")
    for op in (
        {"action": "finding", "id": finding["id"], "status": "intentional"},
        {"action": "recheck"},
    ):
        result = client.post(url + "/edit", json={"rev": state["rev"], "op": op})
        assert result.status_code == 200, result.text
        state = result.json()
    assert any(f.get("status") == "intentional" for f in state["findings"])
    result = client.post(
        "/api/jobs/" + job["id"] + "/reprocess", json={"profile": "smart"}
    )
    assert result.status_code == 200, result.text
    fork = result.json()
    process_job(fork["id"], paths, engine_factory=FakeEngine)
    fork = db.get(fork["id"])
    assert fork["state"] == "completed", fork["error"]
    assert (
        fork["outputs"]["pdf"] != job["outputs"]["pdf"]
        and fork["archive"] != job["archive"]
    )
    assert fork["bundle"][0]["path"] != job["bundle"][0]["path"]
    archives.verify_set(Path(fork["archive"]), fork["bundle"])


def test_assistant_scope_and_budget(paths, studio, monkeypatch):
    from folderocr import assistant

    client, db = studio
    job, url = ingest(paths, studio)
    atlas = client.get(url + "/overview?first=1&rev=0")
    assert atlas.status_code == 200 and atlas.headers["content-type"] == "image/png"

    def provider(a, route, payload):
        assert route == "chat/completions"
        assert "RAILWAY" in str(payload)
        assert "image_url" not in str(payload)
        assert str(paths.data) not in str(payload)
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "document",
                                    "arguments": json.dumps(
                                        {"action": "rotate", "page": 1, "angle": 180}
                                    ),
                                }
                            }
                        ]
                    }
                }
            ]
        }

    monkeypatch.setattr(assistant, "request", provider)
    setup = {"mode": "cloud", "model": "dummy", "url": "https://example.invalid/v1"}
    assert client.put("/api/v1/assistant", json={"config": setup}).status_code == 200
    prompt = {
        "page": 1,
        "rev": 0,
        "scope": "page",
        "message": "Rotate the pictured inspection sheet so it faces upright",
    }
    result = client.post(url + "/chat", json=prompt)
    assert result.status_code == 200, result.text
    state = result.json()
    assert state["pages"][0]["turn"] == 0
    op = state["messages"][-1]["operation"]
    result = client.post(
        url + "/edit", json={"rev": state["rev"], "op": op, "assistant": True}
    )
    assert result.status_code == 200, result.text
    state = result.json()
    assert state["pages"][0]["turn"] == 180
    assert state["messages"][-1]["applied"]
    setup["per_job"] = 0
    client.put("/api/v1/assistant", json={"config": setup})
    prompt["rev"] = state["rev"]
    assert client.post(url + "/chat", json=prompt).status_code == 422
    assert (
        client.post(
            url + "/edit",
            json={"rev": state["rev"], "op": {"action": "remove", "page": 1}},
        ).status_code
        == 422
    )


def test_chat_cover_proposal_and_yes(paths, studio, monkeypatch):
    from folderocr import assistant

    client, _ = studio
    job, url = ingest(paths, studio)
    original = sha256(Path(job["outputs"]["pdf"]))
    calls = []

    def complete(*args, allowed, **kwargs):
        calls.append(allowed)
        assert "remove" in allowed and not (allowed & assistant.FILE_ACTIONS)
        return dict(role="assistant", content="Remove duplicate cover on page 2.",
                    operation={"action": "remove", "page": 2})

    monkeypatch.setattr(assistant, "complete", complete)
    body = dict(page=1, rev=0, message="Compare both covers and pick the better one to serve as the 1st page.")
    response = client.post(url + "/chat", json=body)
    assert response.status_code == 200, response.text
    proposal = response.json()
    assert len(proposal["pages"]) == 2
    response = client.post(url + "/chat", json={**body, "rev": proposal["rev"], "message": "Yes"})
    assert response.status_code == 200, response.text
    draft = response.json()
    assert len(draft["pages"]) == 1 and draft["messages"][-2]["role"] == "user"
    assert sha256(Path(job["outputs"]["pdf"])) == original
    assert len(calls) == 1
    response = client.post(url + "/chat", json={**body, "rev": draft["rev"], "message": "Yes"})
    assert response.status_code == 200
    assert len(response.json()["pages"]) == 1 and len(calls) == 1


def test_local_cover_comparison_requires_matching_scans():
    from folderocr.layout import first_cover_is_preferred

    with fitz.open() as pdf:
        for heading in ("AMUE", "Different manual", "AMUE"):
            page = pdf.new_page(width=400, height=500)
            page.insert_text((34, 140), heading, fontsize=40)
            if heading == "AMUE":
                page.draw_rect(fitz.Rect(35, 180, 365, 350), fill=(0, 0, 0))
        source = pdf.tobytes()

    def open_page(number):
        document = fitz.open(stream=source, filetype="pdf")
        return document, document[number - 1]

    assert first_cover_is_preferred(open_page, 3)
    assert not first_cover_is_preferred(open_page, 2)


def test_stitch_matches_only_shared_edge():
    from folderocr.editions import stitch
    import numpy as np

    generator = np.random.default_rng(42)
    plate = Image.new("RGB", (1600, 600), "white")
    draw = ImageDraw.Draw(plate)
    for x, y in generator.integers((0, 0), (1540, 560), size=(330, 2)):
        draw.text(
            (int(x), int(y)), str(generator.integers(2000)), fill="black", font_size=16
        )
    left, right = plate.crop((0, 0, 960, 600)), plate.crop((640, 0, 1600, 600))
    joined = stitch(left, right)
    assert joined.size == plate.size and joined.tobytes() == plate.tobytes()
    rotated = stitch(left, right.rotate(180))
    assert all(abs(a - b) <= 3 for a, b in zip(rotated.size, plate.size))
    with pytest.raises(ValueError):
        stitch(left, left)
