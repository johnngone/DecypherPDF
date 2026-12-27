"""DecypherPDF's document API. State transitions are revision-checked on the server."""

import hmac
import json
import math
import shutil
import tempfile
from pathlib import Path

from fastapi import Body, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from . import assistant as ai
from . import editions as ed
from .config import Profile
from .files import SUPPORTED, contained, fingerprint, sha256
from .naming import safe_value

PREFIX = "/api/v1"
DOC = PREFIX + "/documents/{job_id}"


def raster_info(page):
    """Measure embedded pixels against their placed size in PDF points."""
    densities = set()
    modes = set()
    for image in page.get_image_info():
        a, b, c, d, _, _ = image["transform"]
        width, height = math.hypot(a, b), math.hypot(c, d)
        if not width or not height:
            continue
        densities.add(
            (round(72 * image["width"] / width), round(72 * image["height"] / height))
        )
        name = image.get("cs-name") or ""
        if image["colorspace"] == 1 and "indexed" not in name.lower():
            modes.add("B&W" if image["bpc"] == 1 else "Grayscale")
        elif image["colorspace"]:
            modes.add("Color")
    return {"dpi": sorted(densities), "modes": sorted(modes)}


def store(upload, root, limit):
    name = upload.filename or ""
    if (
        safe_value(name) != name
        or name.startswith(".")
        or Path(name).suffix.lower() not in SUPPORTED
    ):
        raise ValueError("Choose a PDF or supported image with a plain filename")
    file = root / (ed.uid() + Path(name).suffix.lower())
    with file.open("xb") as out:
        for chunk in iter(lambda: upload.file.read(1024 * 1024), b""):
            if out.tell() + len(chunk) > limit * 1048576:
                raise ValueError("Upload exceeds configured limit")
            out.write(chunk)
    return dict(name=name, path=str(file), sha256=sha256(file))


def install(app, service, get_job, original, lock):
    paths = service.paths
    db = service.db
    for receipt in (paths.data / "library").glob("*/publish.json"):
        try:
            ed.finalize(paths, db, receipt.parent)
        except Exception:
            db.update(
                receipt.parent.name,
                publication_error="Pending publication needs attention.",
            )

    @app.get("/login")
    def login_page():
        return HTMLResponse(
            '<title>DecypherPDF</title><form method=post style="margin:18vh auto;width:310px;font:16px system-ui"><h1>DecypherPDF</h1><input style="padding:12px" type=password name=password autofocus required> <button style="padding:12px">Sign in</button></form>'
        )

    @app.post("/login")
    def login(password: str = Form(...)):
        a = ai.load(paths)
        if not a.get("password"):
            return RedirectResponse("/", 303)
        if not hmac.compare_digest(ai.digest(password, a["salt"]), a["password"]):
            raise HTTPException(401, "Incorrect password")
        r = RedirectResponse("/", 303)
        r.set_cookie(
            "scribe", a["session"], httponly=True, samesite="strict", max_age=2592000
        )
        return r

    @app.post("/logout")
    def logout():
        r = RedirectResponse("/login", 303)
        r.delete_cookie("scribe")
        return r

    @app.get(PREFIX + "/assistant")
    def prefs():
        return ai.public(paths)

    @app.put(PREFIX + "/assistant")
    async def configure(request: Request):
        try:
            value = ai.Setup.model_validate(await request.json())
        except ValidationError:
            raise ValueError(
                "Check provider settings and URL. Cloud providers require HTTPS."
            ) from None
        ai.configure(paths, value)
        return ai.public(paths)

    @app.get(PREFIX + "/models")
    def models():
        a = ai.load(paths)
        if a["config"]["mode"] == "offline":
            raise ValueError("Offline mode")
        return [i["id"] for i in ai.request(a, "models").get("data", [])]

    @app.post(PREFIX + "/models/test")
    def test_connection(value: ai.Setup):
        candidate = ai.connection(paths, value)
        config = value.config
        if config.mode == "offline":
            raise ValueError("Select Local or Cloud first")
        models = [row["id"] for row in ai.request(candidate, "models").get("data", [])]
        if models and config.model not in models:
            return {
                "models": models,
                "message": "Connected. Choose an available model.",
            }
        payload = dict(
            model=config.model, messages=[dict(role="user", content="Reply OK.")]
        )
        host = ai.urlsplit(config.url).hostname
        payload[
            "max_completion_tokens" if host == "api.openai.com" else "max_tokens"
        ] = 32
        if host == "api.deepseek.com":
            payload["thinking"] = {"type": "disabled"}
        ai.request(candidate, "chat/completions", payload)
        return {"models": models, "message": "Connection and model verified."}

    @app.get(PREFIX + "/folders")
    def folders(mount: str, sub: str = "", test: bool = False):
        if mount not in ("input", "output", "originals"):
            raise ValueError("Unknown storage location")
        root = getattr(paths, mount)
        folder = contained(root, sub) if sub else root
        if not folder.is_dir():
            raise ValueError("Directory unavailable")
        if test:
            with tempfile.TemporaryFile(dir=folder):
                pass
        return dict(
            entries=sorted(
                d.name
                for d in folder.iterdir()
                if not d.is_symlink() and d.is_dir() and not d.name.startswith(".")
            )
        )

    @app.post(PREFIX + "/thumbnail")
    def thumbnail(file: UploadFile):
        with tempfile.TemporaryDirectory(dir=paths.data / "previews") as tmp:
            member = store(file, Path(tmp), db.settings().max_upload_mb)
            with lock, ed.fitz.open(ed.normalize(member["path"])) as doc:
                if not len(doc) or doc.needs_pass:
                    raise ValueError("Cannot read source")
                p = doc[0]
                z = 110 / max(p.rect.width, p.rect.height)
                return Response(
                    p.get_pixmap(matrix=ed.fitz.Matrix(z, z)).tobytes("png"),
                    media_type="image/png",
                )

    @app.post(PREFIX + "/combine")
    def combine(
        files: list[UploadFile], name: str = Form(...), profile_options: str = Form(...)
    ):
        profile = Profile.model_validate_json(profile_options)
        if (
            not profile.smart
            or not profile.files.originals
            or not profile.files.originals.compress_7z
        ):
            raise ValueError("Combine requires Smart scan with archiving")
        name = name.removesuffix(".pdf")
        if not name or name != safe_value(name) or name.startswith("."):
            raise ValueError("Invalid document name")
        root = paths.data / "bundles" / ed.uid()
        root.mkdir(parents=True)
        target = root / "input.pdf"
        try:
            members = [store(f, root, db.settings().max_upload_mb) for f in files]
            with lock:
                ed.assemble(members, target)
            j = db.enqueue(
                target,
                name + ".pdf",
                fingerprint(target),
                "smart",
                profile_snapshot=profile.model_dump(),
                bundle=members,
            )
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise
        return {"jobs": [j], "errors": []}

    def opened(job_id, rev=None):
        job = get_job(job_id)
        if job["state"] != "completed" or job.get("trashed"):
            raise HTTPException(409, "Document unavailable")
        root = paths.data / "library" / job_id
        if (root / "publish.json").exists():
            ed.finalize(paths, db, root)
            job = get_job(job_id)
        doc = ed.init(paths, job, original)
        if rev is not None and rev != doc["rev"]:
            raise HTTPException(409, "Document has changed. Reopen before editing.")
        return root, job, doc

    def row_at(state, page):
        rows = ed.current(state)["rows"]
        if page < 1 or page > len(rows):
            raise ValueError("Page outside document")
        return rows[page - 1]

    @app.get(DOC)
    def view(job_id: str):
        with lock:
            return ed.describe(opened(job_id)[2])

    @app.get(DOC + "/pages/{page}/{kind}")
    def render(
        job_id: str,
        page: int,
        kind: str,
        dpi: int = 125,
        rev: int | None = None,
        jpeg: bool = False,
        info: bool = False,
        overlay: bool = False,
    ):
        with lock:
            root, job, state = opened(job_id, rev)
            row = row_at(state, page)
            if kind in ("raw", "right"):
                if kind == "right":
                    if "right_scan" not in row:
                        raise ValueError("No second scan")
                    src, num = row["right_scan"]
                    row = dict(row, source=src, number=num)
                doc = ed.fitz.open(ed.origin(state, row))
                p = doc[row["number"]]
            else:
                doc, p = ed.page_pdf(root, state, job, row, kind == "source")
            with doc:
                if kind == "lines":
                    return ed.lines_for(p)
                if kind not in ("source", "output", "raw", "right"):
                    raise ValueError("Invalid view")
                if info:
                    return raster_info(p)
                dpi = min(
                    400,
                    max(36, dpi),
                    int(72 * (22e6 / max(1, p.rect.width * p.rect.height)) ** 0.5),
                )
                pixmap = (
                    ed.overlay_pixmap(p, max(1, dpi))
                    if overlay and kind == "output"
                    else p.get_pixmap(dpi=max(1, dpi), alpha=False)
                )
                return Response(
                    pixmap.tobytes("jpeg" if jpeg else "png", jpg_quality=88),
                    media_type="image/jpeg" if jpeg else "image/png",
                    headers={"Cache-Control": "private, max-age=300"},
                )

    @app.post(DOC + "/attach")
    def attach(
        job_id: str,
        file: UploadFile,
        at: int = Form(...),
        replace: bool = Form(False),
        rev: int = Form(...),
    ):
        with lock:
            root, job, state = opened(job_id, rev)
            member = store(file, root, db.settings().max_upload_mb)
            ed.attach(paths, root, state, job, member, at, replace)
            ed.save(root, state, db)
            return ed.describe(state)

    @app.post(DOC + "/edit")
    def edit(job_id: str, body: dict = Body(...)):
        with lock:
            root, job, state = opened(job_id, body.get("rev", -1))
            op = body["op"]
            name = op["action"]
            if body.get("assistant"):
                if (
                    not state["messages"]
                    or state["messages"][-1].get("applied")
                    or state["messages"][-1].get("revision") != state["rev"]
                    or state["messages"][-1].get("operation") != op
                ):
                    raise ValueError("Assistant suggestion is stale")
                state["messages"][-1].update(
                    applied=True, content="Applied to draft. Undo is available."
                )
            if name == "publish":
                ed.publish(paths, root, state, job, db)
                return ed.describe(ed.read(root / "state.json"))
            if name == "note":
                key = op.get("id")
                if key:
                    for n in state["notes"]:
                        if n["id"] == key:
                            if op.get("delete"):
                                state["notes"].remove(n)
                            elif "text" in op:
                                n["text"] = str(op["text"])
                            else:
                                n["resolved"] = not n.get("resolved")
                            break
                else:
                    row = row_at(state, int(op["page"]))
                    box = ed.valid_rect(op["rect"]) if op.get("rect") else None
                    if box:
                        box = ed.rotate_rect(
                            ed.source_rect(row, box), -row.get("source_turn", 0)
                        )
                    state["notes"].append(
                        dict(id=ed.uid(), row=row["id"], text=str(op["text"]), rect=box)
                    )
            elif name == "finding":
                for f in state["findings"]:
                    if f["id"] == op["id"]:
                        f["status"] = op["status"]
            elif name == "recheck":
                ed.recheck(root, state, job)
            else:
                if name not in ("undo", "redo", "restore", "discard"):
                    op = ai.Action.model_validate(op).model_dump(exclude_none=True)
                    if name in ("search", "inspect", "trash", "rename", "move_file"):
                        raise ValueError("Unsupported document operation")
                    if (
                        name in ("remove", "stitch")
                        or op.get("end", op["page"]) != op["page"]
                    ) and not body.get("confirmed"):
                        raise ValueError("Confirm this operation first")
                try:
                    ed.edit(paths, root, state, job, op)
                except (KeyError, TypeError, IndexError):
                    raise ValueError("Action requires more information") from None
            ed.save(root, state, db)
            return ed.describe(state)

    @app.post(DOC + "/chat")
    def chat(job_id: str, body: dict = Body(...)):
        with lock:
            root, job, s = opened(job_id, body.get("rev", -1))
            n = int(body["page"])
            row = row_at(s, n)
            v = ed.current(s)
            question = str(body["message"])[:5000]
            context = ed.describe(s)
            history = [
                dict(role=m["role"], content=m["content"]) for m in s["messages"][-6:]
            ]
            info = {k: context[k] for k in ("outline", "notes", "findings")}
            if body.get("scope") != "document":
                info = {
                    "notes": [m for m in info["notes"] if m["page"] == n],
                    "findings": [m for m in info["findings"] if m["page"] == n],
                }
            image = None
            if body.get("image"):
                d, p = ed.page_pdf(root, s, job, row, True)
                with d:
                    clip = (
                        ed.rect(p, ed.source_rect(row, ed.valid_rect(body["rect"])))
                        if body.get("rect")
                        else ed.rect(p, row["region"])
                    )
                    image = p.get_pixmap(
                        matrix=ed.fitz.Matrix(
                            1500 / max(clip.width, clip.height),
                            1500 / max(clip.width, clip.height),
                        ),
                        clip=clip,
                    ).tobytes("png")

            def excerpt(i):
                d, p = ed.page_pdf(root, s, job, row_at(s, i))
                with d:
                    text = [
                        line["text"]
                        for line in ed.lines_for(p)
                        if line["origin"] != "native"
                    ]
                    return dict(
                        page=i,
                        hidden=list(enumerate(text))[:100],
                        text=p.get_text()[:2500] if not text else "",
                    )

            prompt = (
                f"PDF page {n} of {len(v['rows'])}. Scope {body.get('scope', 'page')}. Selected rectangle {body.get('rect')}. User request: {question}\nDocument data: "
                + json.dumps(info)[:5500]
                + json.dumps(excerpt(n))[:6500]
            )
            if body.get("scope") == "document":
                prompt += json.dumps(
                    [
                        (i, f["headings"][:2])
                        for i, r in enumerate(context["pages"], 1)
                        if (f := r["info"]).get("headings")
                    ]
                )[:6000]
        reply = ai.complete(paths, db, job, prompt, history, image)
        op = reply.get("operation") or {}
        if op.get("action") in ("search", "inspect"):
            with lock:
                if op["action"] == "inspect":
                    data = excerpt(op["page"])
                else:
                    query = (op.get("text") or "").casefold()
                    data = []
                    for i in range(1, len(v["rows"]) + 1):
                        e = excerpt(i)
                        t = json.dumps(e, ensure_ascii=False)
                        where = t.casefold().find(query)
                        if where >= 0:
                            data.append([i, t[max(0, where - 120) : where + 260]])
                        if len(data) >= 20:
                            break
            reply = ai.complete(
                paths,
                db,
                job,
                prompt
                + "\nTool evidence: "
                + json.dumps(data)[:8000]
                + "\nFinish the original request now. You can propose the requested edit, or answer from the evidence. Do not call search or inspect again.",
                history,
                tools=True,
            )
        if (reply.get("operation") or {}).get("action") in ("search", "inspect"):
            reply["operation"] = None
            if not reply["content"]:
                reply["content"] = (
                    "I need a more specific page or search phrase to continue."
                )
        with lock:
            root, job, s = opened(job_id, body["rev"])
            if reply.get("operation"):
                reply["revision"] = s["rev"] + 1
            s["messages"].extend([dict(role="user", content=question, page=n), reply])
            ed.save(root, s, db)
            return ed.describe(s)

    @app.post(DOC + "/manage")
    def manage(job_id: str, body: dict = Body(...)):
        if not body.get("confirmed"):
            raise ValueError("Confirm the file operation first")
        with lock, service.queue_lock:
            job = get_job(job_id)
            if job["state"] != "completed":
                raise ValueError("Wait for processing")
            action = body["action"]
            if action not in ("rename", "move_file", "trash", "restore_file"):
                raise ValueError("Invalid operation")
            if bool(job.get("trashed")) != (action == "restore_file"):
                raise ValueError("File state changed")
            if (paths.data / "library" / job_id / "publish.json").exists():
                raise ValueError("Complete pending publication first")
            name = (
                body["text"] if action == "rename" else Path(job["outputs"]["pdf"]).stem
            )
            ed.relocate(
                paths,
                db,
                job,
                name,
                body["text"] if action == "move_file" else None,
                action == "trash",
                action == "restore_file",
            )
            return {"ok": True}

    @app.post(PREFIX + "/cleanup")
    def cleanup(kind: str, confirmed: bool = False):
        if kind not in ("logs", "previews"):
            raise ValueError("Unknown location")
        with lock, service.queue_lock:
            active = {
                j["id"]
                for j in db.jobs()
                if j["state"] not in {"failed", "completed", "cancelled", "superseded"}
            }
            folder = paths.data / kind
            files = [
                f
                for f in folder.rglob("*")
                if not f.is_symlink()
                and f.is_file()
                and f.stem not in active
                and f.resolve().is_relative_to(folder.resolve())
            ]
            size = sum(f.stat().st_size for f in files)
            if confirmed:
                for f in files:
                    f.unlink(missing_ok=True)
            return dict(size=size, count=len(files))
