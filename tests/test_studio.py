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
        "message": "Rotate this page 180 degrees",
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
    with pytest.raises(ValueError):
        stitch(left, left)
