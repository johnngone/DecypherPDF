"""DecypherPDF's document API. State transitions are revision-checked on the server."""

import hmac
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import Body, Depends, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from . import assistant as ai
from . import editions as ed
from .config import Profile
from .files import SUPPORTED, contained, fingerprint, publish as move_path, sha256
from .layout import contact_sheet, evidence, first_cover_is_preferred
from .naming import safe_value

PREFIX = "/api/v1"
DOC = PREFIX + "/documents/{job_id}"


def park_source(paths, job):
    """Move a cancelled or failed job's input file into the hidden input Trash."""
    source = Path(job["source"])
    try:
        relative = source.relative_to(paths.input)
    except ValueError:
        return None
    if not source.is_file() or any(part.startswith(".") for part in relative.parts):
        return None
    parked = paths.input / ".trash" / job["id"] / relative.name
    if parked.exists():
        raise FileExistsError("The source is already in the Trash folder")
    move_path(source, parked)
    return str(relative)


def restore_source(paths, job):
    """Restore a parked input file without replacing an existing file."""
    relative = job.get("trashed_source")
    if not relative:
        return
    source = contained(paths.input, relative)
    parked = paths.input / ".trash" / job["id"] / source.name
    if not parked.exists():
        return
    if source.exists():
        raise FileExistsError("The original input path is occupied")
    source.parent.mkdir(parents=True, exist_ok=True)
    move_path(parked, source)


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
    try:
        with file.open("xb") as out:
            for chunk in iter(lambda: upload.file.read(1024 * 1024), b""):
                if out.tell() + len(chunk) > limit * 1048576:
                    raise ValueError("Upload exceeds configured limit")
                out.write(chunk)
    except BaseException:
        file.unlink(missing_ok=True)
        raise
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

    async def read_assistant_setup(request: Request):
        body = await request.json()
        if isinstance(body, dict) and "enabled" in body:
            enabled = body.pop("enabled")
            config = body.get("config")
            if not isinstance(enabled, bool) or not isinstance(config, dict):
                raise ValueError("Check the AI toggle and provider settings.")
            config["mode"] = (
                ai.mode_for_endpoint(config.get("url"), ai.load(paths))
                if enabled
                else "offline"
            )
        try:
            return ai.Setup.model_validate(body)
        except ValidationError as error:
            for item in error.errors(include_input=False):
                if item["type"] in {
                    "hosted_endpoint_requires_cloud",
                    "cloud_endpoint_requires_https",
                    "http_endpoint_requires_opt_in",
                }:
                    raise ValueError(item["msg"]) from None
            raise ValueError(
                "Check provider settings and URL. Cloud providers require HTTPS."
            ) from None

    @app.put(PREFIX + "/assistant")
    async def configure(request: Request):
        ai.configure(paths, await read_assistant_setup(request))
        return ai.public(paths)

    @app.get(PREFIX + "/models")
    def models():
        a = ai.load(paths)
        if a["config"]["mode"] == "offline":
            raise ValueError("Offline mode")
        return [i["id"] for i in ai.request(a, "models").get("data", [])]

    @app.post(PREFIX + "/models/test")
    def test_connection(value: ai.Setup = Depends(read_assistant_setup)):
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
        if ai.uses_openai_sol(candidate["config"]):
            response = ai.request(candidate, "responses", dict(
                model=config.model, input="Reply OK.", reasoning={"effort": "low"},
                max_output_tokens=256, store=False,
            ))
            if response.get("status") != "completed":
                raise ValueError("OpenAI did not complete the Responses API connection test.")
            return {"models": models, "message": "Connection and model verified."}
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

    @app.get(DOC + "/overview")
    def overview(job_id: str, first: int = 1, rev: int | None = None):
        with lock:
            root, job, state = opened(job_id, rev)
            rows = ed.current(state)["rows"]
            if not 1 <= first <= len(rows):
                raise ValueError("Page outside document")
            numbers = range(first, min(first + 24, len(rows) + 1))
            png = contact_sheet(
                lambda n: ed.page_pdf(root, state, job, rows[n - 1]), numbers
            )
        return Response(
            png,
            media_type="image/png",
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

    def pending_rescan(root, token, rev):
        pending = ed.read(root / "pending-rescan.json")
        if not pending or pending["token"] != token or pending["rev"] != rev:
            raise HTTPException(409, "Rescan preview expired. Reopen it for this revision.")
        return pending

    def delete_pending(root, pending, state):
        if pending:
            path = Path(pending["member"]["path"])
            if path.parent == root and not any(m["path"] == str(path) for m in state["members"]):
                path.unlink(missing_ok=True)
                if path.suffix != ".pdf":
                    path.with_suffix(".normalized.pdf").unlink(missing_ok=True)
        (root / "pending-rescan.json").unlink(missing_ok=True)

    @app.post(DOC + "/rescan")
    def match_rescan(job_id: str, file: UploadFile, rev: int = Form(...)):
        from .rescans import suggest

        with lock:
            root, job, state = opened(job_id, rev)
            receipt = root / "pending-rescan.json"
            delete_pending(root, ed.read(receipt), state)
            member = store(file, root, db.settings().max_upload_mb)
            pending = dict(token=ed.uid(), rev=rev, member=member)
            try:
                matches = suggest(root, state, job, ed.normalize(member["path"]))
                ed.atomic_json(receipt, pending)
            except BaseException:
                delete_pending(root, pending, state)
                raise
            return dict(token=pending["token"], rev=rev, matches=matches)

    @app.get(DOC + "/rescan/{token}/{scan_page}")
    def preview_rescan(job_id: str, token: str, scan_page: int, rev: int, turn: int = 0):
        with lock:
            root, _, _ = opened(job_id, rev)
            member = pending_rescan(root, token, rev)["member"]
            with ed.fitz.open(ed.normalize(member["path"])) as scan:
                if not 1 <= scan_page <= len(scan) or turn not in (0, 90, 180, 270):
                    raise ValueError("Invalid rescan preview")
                page = scan[scan_page - 1]
                page.set_rotation((page.rotation + turn) % 360)
                zoom = min(2, 1500 / max(page.rect.width, page.rect.height))
                image = page.get_pixmap(matrix=ed.fitz.Matrix(zoom, zoom), alpha=False)
                return Response(image.tobytes("png"), media_type="image/png")

    @app.post(DOC + "/rescan/{token}/apply")
    def apply_rescan(
        job_id: str, token: str, rev: int = Form(...), at: int = Form(...),
        scan_page: int = Form(...), turn: int = Form(0),
    ):
        with lock:
            root, job, state = opened(job_id, rev)
            member = pending_rescan(root, token, rev)["member"]
            if turn not in (0, 90, 180, 270) or sha256(Path(member["path"])) != member["sha256"]:
                raise ValueError("Rescan has changed or the selected rotation is invalid.")
            ed.attach(paths, root, state, job, member, at, True, scan_page, turn)
            ed.save(root, state, db)
            (root / "pending-rescan.json").unlink(missing_ok=True)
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
            previous = s["messages"][-1] if s["messages"] else {}
            if ai.is_approval(question):
                approved = ai.approved_page_change(previous, s["rev"])
                content = "There’s no current edit proposal. Give me the page number and the change you want."
                if previous.get("operation") and previous.get("revision") == s["rev"] and not previous.get("applied"):
                    content = "Use Review change above to approve this operation."
                if approved:
                    op = ai.Action.model_validate(approved).model_dump(exclude_none=True)
                    ed.edit(paths, root, s, job, op)
                    previous["applied"] = True
                    content = "Applied the page change to the draft. Undo is available."
                s["messages"].extend([
                    dict(role="user", content=question, page=n),
                    dict(role="assistant", content=content),
                ])
                ed.save(root, s, db)
                return ed.describe(s)
            context = ed.describe(s)
            history = [
                dict(role=m["role"], content=m["content"]) for m in s["messages"][-6:]
            ]
            request = ai.retry_page_request(question, s["messages"])
            wording = request.casefold()
            words = {word.strip(".,!?") for word in wording.split()}
            if (
                len(v["rows"]) >= 3
                and {"compare", "cover", "last"} <= words
                and words & {"pick", "choose", "select"}
                and words & {"first", "1st"}
                and "remove" in ai.allowed_actions(request)
                and not any(
                    phrase in wording
                    for phrase in ("keep both", "do not delete", "do not remove", "don't delete", "don't remove")
                )
                and first_cover_is_preferred(
                    lambda i: ed.page_pdf(root, s, job, row_at(s, i)), len(v["rows"])
                )
            ):
                last = len(v["rows"])
                s["messages"].extend([
                    dict(role="user", content=question, page=n),
                    dict(
                        role="assistant",
                        content=f"The first and last cover scans closely match. Page 1 is at least as sharp in the visual comparison. I suggest keeping page 1 and removing page {last} from the draft. Reply Yes to apply it.",
                        operation=dict(action="remove", page=last),
                        revision=s["rev"] + 1,
                    ),
                ])
                ed.save(root, s, db)
                return ed.describe(s)
            info = {k: context[k] for k in ("outline", "notes", "findings")}
            whole = body.get("scope") == "document"
            if not whole:
                info = {
                    "notes": [m for m in info["notes"] if m["page"] == n],
                    "findings": [m for m in info["findings"] if m["page"] == n],
                }
            image = None
            image_pages = None
            if body.get("image"):
                if whole:
                    first = max(1, min(n - 5, len(v["rows"]) - 11))
                    image_pages = list(
                        range(first, min(first + 12, len(v["rows"]) + 1))
                    )
                    image = contact_sheet(
                        lambda i: ed.page_pdf(root, s, job, row_at(s, i)),
                        image_pages,
                        small=True,
                    )
                else:
                    d, p = ed.page_pdf(root, s, job, row, True)
                    with d:
                        clip = (
                            ed.rect(p, ed.source_rect(row, ed.valid_rect(body["rect"])))
                            if body.get("rect")
                            else ed.rect(p, row["region"])
                        )
                        zoom = 1500 / max(clip.width, clip.height)
                        image = p.get_pixmap(
                            matrix=ed.fitz.Matrix(zoom, zoom), clip=clip
                        ).tobytes("png")

            def excerpt(i):
                d, p = ed.page_pdf(root, s, job, row_at(s, i))
                with d:
                    visible = ed.lines_for(p)
                    text = [
                        line["text"] for line in visible if line["origin"] != "native"
                    ]
                    return dict(
                        page=i,
                        hidden=list(enumerate(text))[:100],
                        text=p.get_text()[:2500] if not text else "",
                        layout=next(iter(evidence([(i, context["pages"][i - 1])]))),
                    )

            prompt = (
                f"PDF page {n} of {len(v['rows'])}. Scope {body.get('scope', 'page')}. Selected rectangle {body.get('rect')}. User request: {request}\nDocument data: "
                + json.dumps(info)[:5500]
                + json.dumps(excerpt(n))[:6500]
            )
            if whole:
                count = len(context["pages"])
                # Include both ends, the current neighborhood and evenly spaced samples.
                picks = {1, count, *range(max(1, n - 4), min(n + 4, count) + 1)}
                picks.update(round(1 + i * (count - 1) / 19) for i in range(20))
                prompt += (
                    "\nLayout map sample (page coordinates in percent): "
                    + json.dumps(
                        evidence(
                            [(i, context["pages"][i - 1]) for i in sorted(picks)],
                            headings_limit=1,
                        )
                    )
                )
                if image_pages:
                    prompt += f"\nAttached contact sheet contains PDF pages {image_pages[0]} to {image_pages[-1]} only."
        allowed = ai.allowed_actions(request)
        direct = ai.simple_edit(request, n) if not image and request == question else None
        reply = (
            dict(
                role="assistant",
                content="Ready to apply this edit to the draft.",
                operation=direct,
            )
            if direct
            else ai.complete(paths, db, job, prompt, history, image, allowed=allowed)
        )
        exchanges = []
        for step in range(2):
            op = reply.get("operation") or {}
            if op.get("action") not in ai.READ_ACTIONS:
                break
            with lock:
                opened(job_id, body["rev"])
                if op["action"] == "inspect":
                    data = (
                        excerpt(op["page"])
                        if 1 <= op["page"] <= len(v["rows"])
                        else {
                            "error": f"Choose a PDF page between 1 and {len(v['rows'])}."
                        }
                    )
                else:
                    query = " ".join((op.get("text") or "").split()).casefold()
                    data = []
                    if query:
                        documents = {}
                        from contextlib import ExitStack

                        with ExitStack() as stack:
                            for i, row in enumerate(v["rows"], 1):
                                file = ed.asset(root, job, row)
                                if file not in documents:
                                    documents[file] = stack.enter_context(
                                        ed.fitz.open(file)
                                    )
                                text = " ".join(
                                    documents[file][row["index"]].get_text().split()
                                )
                                where = text.casefold().find(query)
                                if where >= 0:
                                    data.append(
                                        [i, text[max(0, where - 120) : where + 260]]
                                    )
                                if len(data) >= 16:
                                    break
            protocol = reply.pop("_protocol", None)
            if protocol:
                exchanges.extend(
                    [
                        protocol,
                        dict(
                            role="tool",
                            tool_call_id=protocol["tool_calls"][0]["id"],
                            content=json.dumps(data, ensure_ascii=False)[:8000],
                        ),
                    ]
                )
            else:
                prompt += "\nRead-only tool evidence: " + json.dumps(data)[:8000]
            remaining = allowed if step == 0 else allowed - ai.READ_ACTIONS
            reply = ai.complete(
                paths,
                db,
                job,
                prompt,
                history,
                image,
                tools=bool(remaining),
                allowed=remaining,
                continuation=exchanges,
            )
        reply.pop("_protocol", None)
        if (reply.get("operation") or {}).get("action") in ("search", "inspect"):
            reply["operation"] = None
            if not reply["content"]:
                reply["content"] = (
                    "I need a more specific page or search phrase to continue."
                )
        with lock:
            root, job, s = opened(job_id, body["rev"])
            if op := reply.get("operation"):
                destinations = [
                    op[name] for name in ("page", "end", "to") if name in op
                ]
                if any(not 1 <= page <= len(v["rows"]) for page in destinations):
                    raise ValueError(
                        f"Choose a PDF page between 1 and {len(v['rows'])}."
                    )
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
            action = body["action"]
            if action == "delete":
                if not job.get("trashed"):
                    raise ValueError("Move the item to Trash first")
                # Remove only the list record. Files on disk stay permanently.
                db.delete_job(job_id)
                return {"ok": True}
            if action not in ("rename", "move_file", "trash", "restore_file"):
                raise ValueError("Invalid operation")
            if job["state"] != "completed":
                if job["state"] not in {"failed", "cancelled", "superseded"}:
                    raise ValueError("Wait for processing")
                if action not in ("trash", "restore_file"):
                    raise ValueError("Wait for processing")
                if bool(job.get("trashed")) != (action == "restore_file"):
                    raise ValueError("File state changed")
                if action == "trash":
                    shared = any(
                        other["id"] != job_id
                        and other.get("source") == job.get("source")
                        and not other.get("trashed")
                        for other in db.jobs(limit=2**31 - 1)
                    )
                    source = None if shared else park_source(paths, job)
                    db.update(
                        job_id,
                        trashed=True,
                        trashed_at=time.time(),
                        trashed_source=source,
                    )
                else:
                    restore_source(paths, job)
                    db.update(
                        job_id, trashed=None, trashed_at=None, trashed_source=None
                    )
                return {"ok": True}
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

    @app.post(PREFIX + "/trash/empty")
    def empty_trash(body: dict = Body(...)):
        if not body.get("confirmed"):
            raise ValueError("Confirm the Trash operation first")
        with lock, service.queue_lock:
            removed = 0
            for job in db.jobs(limit=2**31 - 1):
                if job.get("trashed"):
                    # Remove only list records. Files on disk stay permanently.
                    db.delete_job(job["id"])
                    removed += 1
            return {"removed": removed}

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
