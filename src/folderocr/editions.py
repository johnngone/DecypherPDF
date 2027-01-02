"""Non-destructive page edits, revision trees and verified publication."""

import copy
import io
import json
import os
import re
import time
import uuid
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pymupdf as fitz
from PIL import Image

from . import archives
from .files import atomic_json, contained, sha256, sync_dir, verified_copy
from .naming import validate_job_paths
from .pdf import (
    add_text,
    alphanumeric_font,
    image_to_pdf,
    is_app_text_font,
    native_lines,
    strip_invisible_text,
)


def uid():
    return uuid.uuid4().hex


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else default


def normalize(source):
    source = Path(source)
    if source.suffix.lower() == ".pdf":
        return source
    pdf = source.with_suffix(".normalized.pdf")
    if not pdf.exists():
        image_to_pdf(source, pdf, 300)
    return pdf


def assemble(members, destination):
    outline = []
    with fitz.open() as doc:
        for member in members:
            with fitz.open(normalize(member["path"])) as part:
                if part.needs_pass or len(part) == 0:
                    raise ValueError("Unreadable or encrypted source")
                offset = len(doc)
                member["count"] = len(part)
                outline.append([1, Path(member["name"]).stem, offset + 1])
                outline.extend(
                    [depth + 1, title, num + offset]
                    for depth, title, num in part.get_toc()
                    if num > 0
                )
                doc.insert_pdf(part)
        doc.set_toc(outline)
        doc.save(destination, garbage=3)


def fork_sources(paths, db, state, job, options):
    """Re-run the published source set as a new, independently movable pair."""
    import shutil
    from .files import fingerprint
    from .config import Profile

    profile = Profile.model_validate(options or db.profiles()["smart"])
    if (
        not profile.smart
        or not profile.files.originals
        or not profile.files.originals.compress_7z
    ):
        raise ValueError("Use Smart scan with archiving")
    root = paths.data / "bundles" / uid()
    root.mkdir(parents=True)
    try:
        members = [dict(state["members"][i]) for i in state["archived"]]
        for m in members:
            src = Path(m["path"])
            clone = root / (uid() + src.suffix)
            verified_copy(src, clone, m["sha256"])
            m["path"] = str(clone)
        if len(members) == 1:
            source = Path(members[0]["path"])
            relative = members[0]["name"]
            members = None
        else:
            source = root / "input.pdf"
            relative = Path(job["outputs"]["pdf"]).name
            assemble(members, source)
        return db.enqueue(
            source,
            relative,
            fingerprint(source),
            "smart",
            profile_snapshot=profile.model_dump(),
            bundle=members,
        )
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise


def current(doc):
    return doc["versions"][doc["cursor"]]


def init(paths, job, original):
    root = paths.data / "library" / job["id"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "state.json").is_file():
        return read(root / "state.json")
    work = paths.work / job["id"]
    analysis = read(work / "analysis.json", {})
    members = job.get("bundle")
    if not members:
        source = original(job)
        if sha256(source) != job["source_hash"]:
            raise ValueError("Original does not match its stored hash")
        dest = root / ("original" + source.suffix)
        verified_copy(source, dest, job["source_hash"])
        members = [
            dict(
                name=Path(job["relative"]).name,
                sha256=job["source_hash"],
                path=str(dest),
                count=sum(map(len, analysis["source_groups"]))
                if analysis.get("source_groups")
                else job["total_pages"],
            )
        ]
    rows = []
    for k, member in enumerate(members):
        for i in range(member["count"]):
            rows.append(
                dict(
                    id=uid(),
                    source=k,
                    number=i,
                    asset="base",
                    index=len(rows),
                    turn=0,
                    original=len(rows) + 1,
                    region=[0, 0, 1, 1],
                )
            )
    source_rows = rows
    source_groups = analysis.get("source_groups")
    if source_groups:
        if sorted(n for group in source_groups for n in group) != list(
            range(1, len(source_rows) + 1)
        ):
            raise ValueError("Invalid assembly source map")
        rows = []
        source_turns = analysis.get("source_turns", {})
        for index, group in enumerate(source_groups):
            primary = group[0] - 1
            row = dict(
                source_rows[primary],
                index=index,
                original=index + 1,
                source_turn=source_turns.get(str(primary), 0),
            )
            if regions := analysis.get("source_regions"):
                row["region"] = regions[index]
            if len(group) == 2:
                other = source_rows[group[1] - 1]
                row.update(
                    stitched=True,
                    right_scan=[other["source"], other["number"]],
                    more=[other["source"]],
                )
            rows.append(row)
    with fitz.open(job["outputs"]["pdf"]) as pdf:
        if len(rows) != len(pdf):
            raise ValueError("Source and output page counts differ")
        toc = [
            [d, t, rows[n - 1]["id"]] for d, t, n in pdf.get_toc() if 0 < n <= len(rows)
        ]
        for row, page in zip(rows, pdf):
            row["turn"] = page.rotation
            row.setdefault("source_turn", page.rotation)
            row["size"] = [page.rect.width, page.rect.height]
        base = dict(
            rows=rows,
            outline=toc,
            metadata={
                k: v
                for k, v in pdf.metadata.items()
                if k in ("title", "author", "keywords", "subject") and v
            },
            label="Initial scan",
            when=time.time(),
            parent=None,
        )
    issues = analysis.get("findings", [])
    for issue in issues:
        issue.update(id=uid(), row=rows[issue["page"] - 1]["id"])
        if paired := issue.pop("paired_page", None):
            issue["peer"] = rows[paired - 1]["id"]
    state = dict(
        versions=[base],
        cursor=0,
        published=0,
        redo=[],
        members=members,
        features=analysis.get("features", []),
        findings=issues,
        notes=[],
        messages=[read(work / "investigation.json")]
        if (work / "investigation.json").exists()
        else [],
        rev=0,
        archived=list(range(len(members))),
    )
    atomic_json(root / "state.json", state)
    return state


def save(root, state, db):
    state["rev"] += 1
    atomic_json(root / "state.json", state)
    ids = {r["id"] for r in current(state)["rows"]}
    updates = dict(
        draft=state["cursor"] != state["published"],
        revision=state["rev"],
        note_count=sum(not n.get("resolved") for n in state["notes"]),
    )
    if not updates["draft"]:
        updates["finding_count"] = sum(
            1
            for i in state["findings"]
            if not i.get("status") and i["row"] in ids and i.get("level") == "warning"
        )
    db.update(root.name, **updates)


def describe(state):
    v = current(state)
    ids = {r["id"]: i for i, r in enumerate(v["rows"], 1)}
    return dict(
        rev=state["rev"],
        stale=state.get("checked", 0) != state["cursor"],
        cursor=state["cursor"],
        published=state["published"],
        undo=v["parent"] is not None,
        redo=bool(state["redo"]),
        versions=[dict(label=x["label"], when=x["when"]) for x in state["versions"]],
        pages=[
            dict(
                id=r["id"],
                size=r["size"],
                region=r["region"],
                turn=r["turn"],
                source=state["members"][r["source"]]["name"],
                number=r["number"] + 1,
                right=(
                    [
                        state["members"][r["right_scan"][0]]["name"],
                        r["right_scan"][1] + 1,
                    ]
                    if "right_scan" in r
                    else None
                ),
                info=r.get("analysis")
                or (
                    state["features"][r["original"] - 1]
                    if r.get("original") and state["features"] and r["asset"] == "base"
                    else {}
                ),
            )
            for r in v["rows"]
        ],
        outline=[[d, t, ids[key]] for d, t, key in v["outline"] if key in ids],
        notes=[
            dict(
                n,
                page=ids.get(n["row"]),
                rect=adjust_note(n, v["rows"][ids[n["row"]] - 1])
                if n["row"] in ids
                else None,
            )
            for n in state["notes"]
        ],
        findings=[
            dict(f, page=ids[f["row"]])
            for f in state["findings"]
            if f["row"] in ids
            and (not f.get("peer") or ids.get(f["peer"]) == ids[f["row"]] + 1)
        ],
        messages=state["messages"],
        metadata=v["metadata"],
    )


def asset(root, job, row):
    if row["asset"] == "base":
        base = root / "base.pdf"
        return base if base.exists() else Path(job["outputs"]["pdf"])
    return root / (row["asset"] + ".pdf")


def origin(state, row):
    return normalize(state["members"][row["source"]]["path"])


def page_pdf(root, state, job, row, source=False):
    doc = fitz.open(origin(state, row) if source else asset(root, job, row))
    page = doc[row["number"] if source else row["index"]]
    if source:
        page.remove_rotation()
        page.set_rotation(row.get("source_turn", 0))
    else:
        page.set_rotation(row["turn"])
    return doc, page


def lines_for(page):
    records = native_lines(page, include_hidden=True, include_authored=True)
    for line in records:
        line["quad"] = [
            list(fitz.Point(*p) * page.rotation_matrix) for p in line["quad"]
        ]
    return records


def strip_authored_text(pdf, page, font_aliases):
    """Remove visible text painted with the app's text fonts, retaining OCR."""
    font, mode = None, 0
    saved = []
    content = []
    for instruction in pikepdf.parse_content_stream(page):
        operands, operator = instruction
        command = str(operator)
        if command == "q":
            saved.append((font, mode))
        elif command == "Q" and saved:
            font, mode = saved.pop()
        elif command == "Tf":
            font = str(operands[0])
        elif command == "Tr":
            mode = int(operands[0])
        if command in ("TJ", "Tj") and font in font_aliases and mode == 0:
            continue
        content.append(instruction)
    page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(content))


def authored_aliases(page):
    return {
        "/" + alias
        for _, _, _, name, alias, *_ in page.get_fonts()
        if is_app_text_font(alias)
        and alphanumeric_font(name).endswith("notosansregular")
    }


def overlay_pixmap(page, dpi):
    """Render the background without the visible text drawn by the interactive layer."""
    aliases = authored_aliases(page)
    if not aliases or not any(
        line["origin"] == "authored"
        for line in native_lines(page, include_authored=True)
    ):
        return page.get_pixmap(dpi=dpi, alpha=False)
    with pikepdf.open(page.parent.name) as source, pikepdf.new() as copy:
        copy.pages.append(source.pages[page.number])
        strip_authored_text(copy, copy.pages[0], aliases)
        data = io.BytesIO()
        copy.save(data)
    with fitz.open(stream=data.getvalue(), filetype="pdf") as doc:
        doc[0].set_rotation(page.rotation)
        return doc[0].get_pixmap(dpi=dpi, alpha=False)


def rotate_rect(coords, angle):
    x, y, r, b = coords
    for _ in range((angle % 360) // 90):
        x, y, r, b = 1 - b, x, 1 - y, r
    return [x, y, r, b]


def source_rect(row, box):
    a, b, c, d = row["region"]
    x, y, r, s = box
    return [a + x * (c - a), b + y * (d - b), a + r * (c - a), b + s * (d - b)]


def adjust_note(note, row):
    if not note.get("rect"):
        return None
    x, y, r, b = rotate_rect(note["rect"], row.get("source_turn", 0))
    a, c, h, k = row["region"]
    rect = [
        max(0, (x - a) / (h - a)),
        max(0, (y - c) / (k - c)),
        min(1, (r - a) / (h - a)),
        min(1, (b - c) / (k - c)),
    ]
    return rect if rect[0] < rect[2] and rect[1] < rect[3] else None


def valid_rect(coords):
    if (
        len(coords) != 4
        or not all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in coords)
        or coords[2] - coords[0] < 0.01
        or coords[3] - coords[1] < 0.01
    ):
        raise ValueError("Select a rectangle inside the page")
    return coords


def rect(page, coords):
    x, y, r, b = valid_rect(coords)
    return fitz.Rect(
        x * page.rect.width,
        y * page.rect.height,
        r * page.rect.width,
        b * page.rect.height,
    )


def read_scan(page, dpi=600, clip=None):
    infos = page.get_image_info()
    if infos:
        density = max(
            72
            * max(
                im["width"] / max(1, fitz.Rect(im["bbox"]).width),
                im["height"] / max(1, fitz.Rect(im["bbox"]).height),
            )
            for im in infos
        )
        dpi = min(dpi, max(1, round(density)))
    area = clip or page.rect
    if area.width * area.height * (dpi / 72) ** 2 > 110e6:
        raise ValueError("Scan exceeds edit memory limit. Crop a smaller region.")
    pix = page.get_pixmap(dpi=dpi, clip=area, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples), dpi


def stitch(first, second):
    from .plates import registered_plate

    try:
        return stitch_translated(first, second)
    except ValueError:
        return registered_plate(first, second)


def stitch_translated(first, second):
    """Estimate translation from a shared scan edge. Reject weak or ambiguous pairs."""
    if first.height > first.width * 4:
        raise ValueError("Rotate both scans for horizontal overlap first")
    factor = min(1, 1900 / max(first.width, second.width, first.height, second.height))

    def thumb(im):
        return np.asarray(
            im.convert("L").resize((int(im.width * factor), int(im.height * factor)))
        )

    a, b = thumb(first), thumb(second)
    detector = cv2.SIFT_create(nfeatures=4500)
    ka, da = detector.detectAndCompute(a, None)
    kb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or len(db) < 2:
        raise ValueError("No usable overlap features")
    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(da, db, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(db, da)}
    pairs = [
        (ka[m.queryIdx].pt, kb[m.trainIdx].pt)
        for m, n in matches
        if m.distance < n.distance * 0.68 and reverse.get(m.trainIdx) == m.queryIdx
    ]
    if len(pairs) < 15:
        raise ValueError("Insufficient matching marks")
    offsets = np.array([np.subtract(x, y) for x, y in pairs])
    # Repeated labels create many isolated matches even on a perfect overlap.
    # Require a single dominant translation with support across the height.
    from collections import Counter

    bins = Counter(map(tuple, np.rint(offsets / 4).astype(int)))
    peak = np.asarray(bins.most_common(1)[0][0]) * 4
    support = np.linalg.norm(offsets - peak, axis=1) < 5
    center = np.median(offsets[support], axis=0)
    good = np.linalg.norm(offsets - center, axis=1) < 2
    rival = max(
        (
            votes
            for pos, votes in bins.items()
            if np.linalg.norm(np.asarray(pos) * 4 - center) > 8
        ),
        default=0,
    )
    if (
        good.sum() < max(15, len(pairs) * 0.45, rival * 4)
        or np.ptp(np.array([p[0][1] for p in pairs])[good]) < a.shape[0] * 0.22
    ):
        raise ValueError("Ambiguous seam or mismatched rotation. Check the pair.")
    x, y = np.rint(np.median(offsets[good], axis=0) / factor).astype(int)
    if x < first.width * 0.15 or x > first.width * 0.97 or abs(y) > first.height * 0.18:
        raise ValueError("Expected a left and right scan with a shared edge")
    canvas = Image.new(
        "RGB",
        (
            max(first.width, x + second.width),
            max(first.height, y + second.height) - min(y, 0),
        ),
        "white",
    )
    canvas.paste(first, (0, max(0, -y)))
    cut = (first.width - x) // 2
    canvas.paste(
        second.crop((cut, 0, second.width, second.height)), (x + cut, max(0, y))
    )
    return canvas


def reocr(paths, job, path, idx, target, rotation=None):
    from .pages import PageProcessor

    profile = {**job["profile"], "existing_text": "replace", "deskew": "off"}
    tmp = target.with_suffix(".work.pdf")
    try:
        with pikepdf.open(path) as pdf, pikepdf.new() as one:
            one.pages.append(pdf.pages[idx])
            if rotation is not None:
                one.pages[0].obj.Rotate = rotation % 360
            strip_invisible_text(one, one.pages[0])
            one.save(tmp)
        with closing(
            PageProcessor(tmp, profile, job["resources"], paths, "cpu")
        ) as proc:
            record = proc.process((1, 0))
        with fitz.open(tmp) as doc:
            doc[0].remove_rotation()
            add_text(doc[0], record["added_lines"])
            doc.subset_fonts()
            doc.save(target, garbage=4, deflate=True)
    finally:
        tmp.unlink(missing_ok=True)


def transform(paths, root, state, job, row, op, other=None):
    action = op["action"]
    key = uid()
    target = root / (key + ".pdf")
    old = asset(root, job, row)
    if action == "ocr":
        reocr(paths, job, old, row["index"], target, rotation=row["turn"])
        row["turn"] = 0
    elif action == "add_text":
        text = str(op.get("text", "")).strip()
        if not text or len(text) > 500 or "\n" in text or "\r" in text:
            raise ValueError("Enter one line of text, up to 500 characters.")
        with fitz.open(old) as src, fitz.open() as doc:
            doc.insert_pdf(src, from_page=row["index"], to_page=row["index"])
            page = doc[0]
            page.set_rotation(row["turn"])
            box = rect(page, op["rect"])
            corners = (box.tl, box.tr, box.br, box.bl)
            quad = [list(point * page.derotation_matrix) for point in corners]
            add_text(
                page, [{"text": text, "quad": quad}], invisible=not op.get("visible")
            )
            doc.subset_fonts()
            doc.save(target, deflate=True, garbage=4)
    elif action == "correct":
        with fitz.open(old) as doc:
            original_page = doc[row["index"]]
            aliases = authored_aliases(original_page)
            lines = [
                line
                for line in native_lines(original_page, True, include_authored=True)
                if line["origin"] != "native"
            ]
        n = int(op["line"])
        if not 0 <= n < len(lines) or lines[n]["text"] != op["before"]:
            raise ValueError("Text changed. Inspect the line again.")
        origin = lines[n]["origin"]
        lines[n]["text"] = op["text"]
        if (quad := op.get("quad")) is not None:
            if len(quad) != 4:
                raise ValueError("A text line needs four corners.")
            with fitz.open(old) as doc:
                page = doc[row["index"]]
                page.set_rotation(row["turn"])
                points = [fitz.Point(*corner) for corner in quad]
                if any(not page.rect.contains(point) for point in points):
                    raise ValueError("Keep the text line inside the page.")
                along, down = points[1] - points[0], points[3] - points[0]
                if (
                    min(abs(along), abs(down)) < 1
                    or abs(points[0] + along + down - points[2]) > 0.01
                    or along.x * down.y - along.y * down.x < 0.2
                ):
                    raise ValueError("Invalid text line shape.")
                lines[n]["quad"] = [
                    list(point * page.derotation_matrix) for point in points
                ]
        with pikepdf.open(old) as src, pikepdf.new() as one:
            one.pages.append(src.pages[row["index"]])
            if origin == "authored":
                strip_authored_text(one, one.pages[0], aliases)
            else:
                strip_invisible_text(one, one.pages[0])
            data = io.BytesIO()
            one.save(data)
        with fitz.open(stream=data.getvalue(), filetype="pdf") as doc:
            add_text(
                doc[0],
                [line for line in lines if line["origin"] == origin],
                invisible=origin != "authored",
            )
            doc.subset_fonts()
            doc.save(target, deflate=True, garbage=4)
    elif action == "annotate":
        with fitz.open(old) as src, fitz.open() as doc:
            doc.insert_pdf(src, from_page=row["index"], to_page=row["index"])
            p = doc[0]
            p.set_rotation(row["turn"])
            box = (
                rect(p, op.get("rect", [0.05, 0.85, 0.95, 0.97])) * p.derotation_matrix
            )
            if (
                p.insert_textbox(
                    box, op["text"], fontsize=10, color=(0.85, 0, 0), rotate=p.rotation
                )
                < 0
            ):
                raise ValueError("Annotation does not fit. Select a larger area.")
            doc.save(target, deflate=True)
    else:
        original = action in ("restore_color", "recompress")
        doc, p = page_pdf(root, state, job, row, original)
        with doc:
            if original and row.get("stitched"):
                raise ValueError("Recompress the source halves before stitching.")
            region = (
                op.get("rect", [0, 0, 1, 1])
                if action == "crop"
                else row["region"]
                if original
                else [0, 0, 1, 1]
            )
            clip = rect(p, region)
            image, dpi = read_scan(p, int(op.get("dpi", 600)), clip)
            width, height = clip.width, clip.height
            if action == "crop":
                a, b, c, d = row["region"]
                x, y, r, s = region
                row["region"] = [
                    a + x * (c - a),
                    b + y * (d - b),
                    a + r * (c - a),
                    b + s * (d - b),
                ]
            if action == "stitch":
                if row.get("stitched") or other.get("stitched"):
                    raise ValueError("Stitch one left and right pair at a time.")
                row["right_scan"] = [other["source"], other["number"]]
                d, q = page_pdf(root, state, job, other)
                with d:
                    second, res = read_scan(q, dpi)
                if res != dpi:
                    raise ValueError("Choose plates with matching resolution")
                image = stitch(image, second)
                row["stitched"] = True
                width, height = image.width * 72 / dpi, image.height * 72 / dpi
                row["more"] = list(
                    dict.fromkeys(
                        row.get("more", []) + [other["source"]] + other.get("more", [])
                    )
                )
            data = io.BytesIO()
            if action == "recompress":
                if op.get("color") == "gray":
                    image = image.convert("L")
                image.save(data, format="JPEG", quality=int(op.get("quality", 92)))
            else:
                image.save(data, format="PNG")
            with fitz.open() as result:
                out = result.new_page(width=width, height=height)
                out.insert_image(out.rect, stream=data.getvalue())
                if action == "stitch":
                    tmp = target.with_suffix(".scan.pdf")
                    result.save(tmp)
                    try:
                        reocr(paths, job, tmp, 0, target)
                    finally:
                        tmp.unlink(missing_ok=True)
                else:
                    with fitz.open(old) as text_doc:
                        tp = text_doc[row["index"]]
                        tp.set_rotation(row["turn"])
                        lines = []
                        for line in lines_for(tp):
                            quad = [fitz.Point(*pt) for pt in line["quad"]]
                            local = clip if not original else tp.rect
                            if not all(pt in local for pt in quad):
                                continue
                            line["quad"] = [
                                [
                                    (pt.x - local.x0) * width / local.width,
                                    (pt.y - local.y0) * height / local.height,
                                ]
                                for pt in quad
                            ]
                            lines.append(line)
                        add_text(out, lines)
                        result.subset_fonts()
                    result.save(target, deflate=True, garbage=4)
        row["turn"] = 0
    with fitz.open(target) as test:
        test[0].set_rotation(row["turn"])
        row.pop("analysis", None)
        row.update(asset=key, index=0, size=[test[0].rect.width, test[0].rect.height])


def record(state, v, label):
    ids = {r["id"] for r in v["rows"]}
    v["outline"] = [t for t in v["outline"] if t[2] in ids]
    v.update(label=label, when=time.time(), parent=state["cursor"])
    state["versions"].append(v)
    state.update(cursor=len(state["versions"]) - 1, redo=[])


def edit(paths, root, state, job, op):
    v = copy.deepcopy(current(state))
    rows = v["rows"]
    name = op["action"]
    i = int(op.get("page", 1)) - 1
    j = int(op.get("end", i + 1))
    if not 0 <= i < j <= len(rows):
        raise ValueError("Invalid page range")
    r = rows[i]
    if name == "undo" and v["parent"] is not None:
        state["redo"].append(state["cursor"])
        state["cursor"] = v["parent"]
        return
    if name == "redo" and state["redo"]:
        state["cursor"] = state["redo"].pop()
        return
    if name == "discard":
        state.update(cursor=state["published"], redo=[])
        return
    if name == "restore":
        idx = int(op["version"])
        if not 0 <= idx < len(state["versions"]):
            raise ValueError("Unknown revision")
        v = copy.deepcopy(state["versions"][idx])
    elif name == "rotate":
        a = int(op.get("angle", 90))
        if a not in (90, -90, 180, 270):
            raise ValueError("Invalid rotation")
        for row in rows[i:j]:
            row["turn"] = (row["turn"] + a) % 360
            row["source_turn"] = (row.get("source_turn", 0) + a) % 360
            row["region"] = rotate_rect(row["region"], a)
            if a % 180:
                row["size"].reverse()
    elif name == "move":
        n = int(op["to"]) - 1
        if not 0 <= n <= len(rows) - (j - i):
            raise ValueError("Invalid destination")
        sub = rows[i:j]
        del rows[i:j]
        rows[n:n] = sub
    elif name == "duplicate":
        rows[j:j] = [dict(row, id=uid()) for row in rows[i:j]]
    elif name == "remove":
        if j - i == len(rows):
            raise ValueError("Cannot remove every page")
        del rows[i:j]
    elif name == "bookmark":
        if "index" in op:
            idx = int(op["index"])
            if not 0 <= idx < len(v["outline"]):
                raise ValueError("Unknown bookmark")
            v["outline"].pop(idx)
        if op.get("text"):
            v["outline"].append([1, op["text"], r["id"]])
            order = {row["id"]: k for k, row in enumerate(rows)}
            v["outline"].sort(key=lambda t: order[t[2]])
    elif name == "metadata":
        v["metadata"].update(
            {k: op[k] for k in ("title", "author", "subject", "keywords") if k in op}
        )
    elif name == "split":
        right = dict(r, id=uid())
        for item, area in [(right, [0.5, 0, 1, 1]), (r, [0, 0, 0.5, 1])]:
            transform(paths, root, state, job, item, dict(action="crop", rect=area))
        rows.insert(i + 1, right)
    elif name == "stitch":
        if i + 1 >= len(rows):
            raise ValueError("Select the first of two plates")
        transform(paths, root, state, job, r, op, rows.pop(i + 1))
    elif name in (
        "crop",
        "recompress",
        "restore_color",
        "ocr",
        "correct",
        "annotate",
        "add_text",
    ):
        for row in rows[i:j]:
            transform(paths, root, state, job, row, op)
    else:
        raise ValueError("Operation unavailable")
    record(
        state,
        v,
        f"{name.replace('_', ' ').title()} · p. {i + 1}"
        + (f"–{j}" if j > i + 1 else ""),
    )


def attach(paths, root, state, job, member, at, replace, scan_page=None, turn=0):
    v = copy.deepcopy(current(state))
    rows = v["rows"]
    if not 1 <= at <= len(rows) + (not replace):
        raise ValueError("Invalid insertion point")
    source = normalize(member["path"])
    added = []
    with fitz.open(source) as doc:
        member["count"] = len(doc)
        if scan_page is not None and not 1 <= scan_page <= len(doc):
            raise ValueError("Rescan page outside document")
        numbers = range(len(doc)) if scan_page is None else [scan_page - 1]
        for n in numbers:
            page = doc[n]
            key = uid()
            target = root / (key + ".pdf")
            reocr(paths, job, source, n, target, rotation=page.rotation + turn)
            added.append(
                dict(
                    id=uid(),
                    source=len(state["members"]),
                    number=n,
                    asset=key,
                    index=0,
                    turn=0,
                    source_turn=turn,
                    size=[page.rect.height, page.rect.width] if turn % 180
                    else [page.rect.width, page.rect.height],
                    region=[0, 0, 1, 1],
                )
            )
    if not added:
        raise ValueError("Empty attachment")
    if replace:
        added[0]["id"] = rows[at - 1]["id"]
    rows[at - 1 : at - 1 + int(replace)] = added
    state["members"].append(member)
    record(state, v, f"{'Replace' if replace else 'Insert'} at page {at}")


def assemble_draft(root, job, v, target):
    ids = {}
    with fitz.open(asset(root, job, {"asset": "base"})) as doc:
        chosen = []
        for i, r in enumerate(v["rows"], 1):
            if r["asset"] == "base":
                chosen.append(r["index"])
            else:
                with fitz.open(asset(root, job, r)) as part:
                    chosen.append(len(doc))
                    doc.insert_pdf(part, from_page=r["index"], to_page=r["index"])
            ids[r["id"]] = i
        # select() shares references for repeated indices. Duplicates must rotate independently.
        seen = set()
        for i, number in enumerate(chosen):
            if number in seen:
                chosen[i] = len(doc)
                doc.fullcopy_page(number)
            seen.add(number)
        doc.select(chosen)
        for page, r in zip(doc, v["rows"]):
            page.set_rotation(r["turn"])
        toc = []
        for depth, title, key in v["outline"]:
            if key in ids:
                toc.append([min(depth, toc[-1][0] + 1 if toc else 1), title, ids[key]])
        doc.set_toc(toc)
        doc.set_metadata({**doc.metadata, **v["metadata"]})
        doc.save(target, garbage=4, deflate=True, use_objstms=1)
    with fitz.open(target) as verify:
        if len(verify) != len(chosen) or verify.get_toc() != toc:
            raise ValueError("Draft verification failed")
        for page in verify:
            page.get_pixmap(dpi=36)


def recheck(root, state, job):
    """Recompute sequence and geometry against the current draft in reading order."""
    from .smart import audit, classify, heading_key, problem
    from contextlib import ExitStack

    version = current(state)
    rows = version["rows"]
    records, features = [], []
    cache = root / "review-cache"
    cache.mkdir(exist_ok=True)
    with ExitStack() as stack:
        docs = {}
        stamps = {}
        for i, row in enumerate(rows):
            path = asset(root, job, row)
            if path not in stamps:
                stat = path.stat()
                stamps[path] = f"{stat.st_size}-{stat.st_mtime_ns}"
            cover = len(rows) > 1 and i in (0, len(rows) - 1)
            check = cache / f"1-{row['asset']}-{row['index']}-{row['turn']}-{int(cover)}-{stamps[path]}.json"
            try:
                saved = read(check)
            except (OSError, ValueError):
                saved = None
            if saved is None:
                if path not in docs:
                    docs[path] = stack.enter_context(fitz.open(path))
                page = docs[path][row["index"]]
                page.set_rotation(row["turn"])
                record = {"lines": lines_for(page), "size_pt": [page.rect.width, page.rect.height]}
                saved = [record, classify(page, record, cover)]
                atomic_json(check, saved)
            records.append(saved[0])
            features.append(saved[1])
    found, _ = audit(
        records,
        features,
        version["outline"],
        bookmarks=job.get("profile", {}).get("bookmarks", True),
    )
    positions = {r["id"]: n for n, r in enumerate(rows, 1)}
    inherited = {(title, key) for _, title, key in state["versions"][0]["outline"]}
    for _, title, key in version["outline"]:
        n = positions[key]
        # Existing bookmarks can describe a page or point at an illustration.
        if (title, key) in inherited and rows[n - 1]["asset"] == "base":
            continue
        if re.fullmatch(r"(?i)(front cover|back cover|title page|sheet \d+|document[_ -]\d+[_ -]\d+)", title):
            continue
        text = heading_key(" ".join(line["text"] for line in records[n - 1]["lines"]))
        if f" {heading_key(title)} " not in f" {text} ":
            found.append(problem(n, "bookmark", f"Check bookmark destination: {title}"))
    old = {(f["row"], f["code"], f["message"]): f for f in state["findings"]}
    for row, feature in zip(rows, features):
        feature["encoding"] = "Edited page"
        if row["asset"] == "base" and state["features"]:
            feature["encoding"] = state["features"][row["original"] - 1]["encoding"]
        row["analysis"] = feature
    state["findings"] = []
    recomputed = set()
    for f in found:
        key = rows[f["page"] - 1]["id"]
        if paired := f.pop("paired_page", None):
            f["peer"] = rows[paired - 1]["id"]
        previous = old.get((key, f["code"], f["message"]), {})
        recomputed.add((key, f["code"], f["message"]))
        state["findings"].append(
            dict(
                f,
                row=key,
                id=previous.get("id") or uid(),
                status=previous.get("status"),
            )
        )
    for (key, code, message), f in old.items():
        if (key, code, message) in recomputed:
            continue
        if (
            code == "plate_pair"
            and key in positions
            and positions.get(f.get("peer")) == positions[key] + 1
            and all(
                row["asset"] == "base"
                for row in rows[positions[key] - 1 : positions[key] + 1]
            )
        ):
            state["findings"].append(f)
        if (
            code
            in ("recognition", "rotation", "detail", "mask", "images", "codec", "size")
            and key in positions
            and rows[positions[key] - 1]["asset"] == "base"
        ):
            state["findings"].append(f)
    state["checked"] = state["cursor"]


def finalize(paths, db, root):
    receipt = root / "publish.json"
    tx = read(receipt)
    if not tx:
        return
    job = db.get(root.name)
    validate_job_paths(job, paths)
    for item in tx["files"]:
        dest = Path(item["dest"])
        if str(dest) not in (job["archive"], job["outputs"]["pdf"]):
            raise ValueError("Destination changed")
        if dest.is_file() and sha256(dest) == item["digest"]:
            continue
        if not dest.is_file() or sha256(dest) != item["old"]:
            raise ValueError(
                "Published file changed externally. Resolve before publishing."
            )
        temp = Path(item["temp"])
        if temp.parent != dest.parent or sha256(temp) != item["digest"]:
            raise ValueError("Invalid staged document")
        os.replace(temp, dest)
        sync_dir(dest.parent)
    state = read(root / "state.json")
    if "review" in tx:
        state.update(tx["review"])
        for row, info in zip(current(state)["rows"], tx["analysis"]):
            row["analysis"] = info
    state.update(published=tx["version"], archived=tx["archived"])
    state["rev"] = tx["rev"] + 1
    atomic_json(root / "state.json", state)
    pdf = Path(job["outputs"]["pdf"])
    db.update(
        root.name,
        published_hashes={"pdf": sha256(pdf)},
        archive_hash=sha256(Path(job["archive"])),
        revision=state["rev"],
        draft=False,
        finding_count=sum(
            not f.get("status") and f.get("level") == "warning"
            for f in describe(state)["findings"]
        ),
        total_pages=len(current(state)["rows"]),
        output_bytes=pdf.stat().st_size,
    )
    receipt.unlink()


def publish(paths, root, state, job, db):
    validate_job_paths(job, paths)
    v = current(state)
    chosen = list(
        dict.fromkeys(k for r in v["rows"] for k in [r["source"], *r.get("more", [])])
    )
    pdf = Path(job["outputs"]["pdf"])
    archive = Path(job["archive"])
    if (
        not job["profile"].get("smart")
        or set(job["outputs"]) != {"pdf"}
        or archive.suffix != ".7z"
    ):
        raise ValueError("Only smart PDF and archive pairs can be published.")
    if (
        sha256(pdf) != job["published_hashes"]["pdf"]
        or sha256(archive) != job["archive_hash"]
    ):
        raise ValueError("Outputs changed outside DecypherPDF")
    base = root / "base.pdf"
    if not base.exists():
        verified_copy(pdf, base, job["published_hashes"]["pdf"])
    tx = dict(version=state["cursor"], rev=state["rev"], archived=chosen, files=[])
    if state.get("checked", 0) != state["cursor"]:
        recheck(root, state, job)
        tx["review"] = {k: state[k] for k in ("checked", "findings")}
        tx["analysis"] = [r["analysis"] for r in v["rows"]]
    for dest in [pdf] + ([archive] if chosen != state["archived"] else []):
        tmp = dest.parent / (".draft-" + uid() + dest.suffix)
        try:
            if dest == pdf:
                assemble_draft(root, job, v, tmp)
            else:
                archives.bundle_archive([state["members"][k] for k in chosen], tmp)
            tx["files"].append(
                dict(
                    dest=str(dest),
                    temp=str(tmp),
                    digest=sha256(tmp),
                    old=job["published_hashes"]["pdf"]
                    if dest == pdf
                    else job["archive_hash"],
                )
            )
        except BaseException:
            tmp.unlink(missing_ok=True)
            for item in tx["files"]:
                Path(item["temp"]).unlink(missing_ok=True)
            raise
    atomic_json(root / "publish.json", tx)
    finalize(paths, db, root)


def relocate(paths, db, job, name, subfolder, trash=False, restore=False):
    from .files import publish as move_new
    from .naming import safe_value

    validate_job_paths(job, paths)
    if not name or safe_value(name) != name or name.startswith("."):
        raise ValueError("Invalid name")
    old = [Path(job["outputs"]["pdf"]), Path(job["archive"])]
    if len(job["outputs"]) != 1 or old[1].suffix != ".7z":
        raise ValueError("Only smart output pairs can be moved")
    if trash:
        dest = [p.parent / ".trash" / job["id"] / p.name for p in old]
    elif restore:
        dest = [Path(x) for x in job["trashed"]]
    else:
        dest = [
            p.with_name(name + ext)
            if subfolder is None
            else contained(
                paths.output if p.is_relative_to(paths.output) else paths.originals,
                str(Path(subfolder) / (name + ext)),
            )
            for p, ext in zip(old, [".pdf", ".original.7z"])
        ]
    validate_job_paths(dict(outputs={"pdf": str(dest[0])}, archive=str(dest[1])), paths)
    if any(a.exists() and a != b for a, b in zip(dest, old)):
        raise ValueError("A destination already exists")
    if (
        sha256(old[0]) != job["published_hashes"]["pdf"]
        or sha256(old[1]) != job["archive_hash"]
    ):
        raise ValueError("File modified outside DecypherPDF")
    changed = []
    try:
        for a, b in zip(old, dest):
            if a == b:
                continue
            move_new(a, b)
            changed.append((a, b))
        with db.connection(True) as con:
            con.execute("DELETE FROM artifact_paths WHERE job_id=?", (job["id"],))
            for p in dest:
                con.execute(
                    "INSERT INTO artifact_paths(path,job_id) VALUES(?,?)",
                    (str(p.absolute()).casefold(), job["id"]),
                )
            job.update(
                outputs={"pdf": str(dest[0])},
                archive=str(dest[1]),
                trashed=[str(p) for p in old] if trash else None,
                trashed_at=time.time() if trash else None,
                display=dest[0].name,
            )
            con.execute(
                "UPDATE jobs SET body=? WHERE id=?", (json.dumps(job), job["id"])
            )
    except Exception:
        for a, b in reversed(changed):
            move_new(b, a)
        raise
    db.update(job["id"], display=dest[0].name)
