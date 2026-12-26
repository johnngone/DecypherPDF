"""Conservative page analysis and adaptive compression. No network access."""

import math
import re
from collections import Counter
from difflib import SequenceMatcher

import cv2
import numpy as np
import pikepdf
import pymupdf as fitz
from PIL import Image

from .pdf import _image_scales, _replace_image, image_processing_plan


def classify(page, record, cover):
    z = min(1.4, 2400 / max(1, page.rect.width, page.rect.height))
    pic = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    rgb = np.frombuffer(pic.samples, np.uint8).reshape(pic.height, pic.width, 3)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    paper = np.median(rgb[::10, ::10], axis=(0, 1)).astype(np.int16)
    ink = gray < min(218, np.median(paper) - 24)
    chroma = np.ptp(rgb.astype(np.int16) - paper, axis=2)
    color = np.count_nonzero((chroma > 38) & (np.ptp(rgb, axis=2) > 28)) > 15
    edges = np.concatenate(
        [ink[:3].ravel(), ink[-3:].ravel(), ink[:, :3].ravel(), ink[:, -3:].ravel()]
    )
    rest = ink.astype("uint8")
    votes = []
    margins = []
    headings = []
    small = False
    for line in record["lines"]:
        q = np.array(line["quad"]) * [w / page.rect.width, h / page.rect.height]
        x, y = q.mean(axis=0)
        text = line["text"].strip()
        conf = line.get("confidence") or 1
        height = np.linalg.norm(q[3] - q[0])
        if y < h * 0.13 or y > h * 0.88:
            m = re.fullmatch(
                r"(?i)[\s—–-]*(?:(?:page|sheet)\s*)?(\d{1,3})(?:\s*of\s*\d+)?[\s—–-]*",
                text,
            )
            if m and conf > 0.72:
                margins.append(int(m[1]))
        if (
            4 <= len(text) <= 90
            and not re.search(r"\.{3}|^\d+$", text)
            and (height >= 24 or (text.isupper() and y < h * 0.42))
        ):
            headings.append(text)
        if conf > 0.75 and len(text) > 3 and line.get("origin") == "ocr":
            v = q[1] - q[0]
            angle = math.degrees(math.atan2(v[1], v[0]))
            votes.append((-round(angle / 90) * 90) % 360)
        if height < 12 and len(text) > 2:
            small = True
        cv2.fillConvexPoly(rest, q.astype("int32"), 0)
    long_lines = any(
        cv2.countNonZero(
            cv2.morphologyEx(ink.astype("uint8"), cv2.MORPH_OPEN, np.ones(s, np.uint8))
        )
        > 60
        for s in [(1, 55), (55, 1)]
    )
    blank = (
        ink.sum() < max(30, ink.size * 0.00012) and not record["lines"] and not color
    )
    text = (
        not long_lines
        and not small
        and len(record["lines"]) >= 5
        and rest.sum() < max(35, ink.sum() * 0.04)
        and max(page.rect.width, page.rect.height) < 900
    )
    kind = (
        "blank"
        if blank
        else "cover"
        if cover
        else "text"
        if text
        else "drawing / mixed"
        if long_lines
        else "uncertain"
    )
    rotation = 0
    if votes:
        direction, n = Counter(votes).most_common(1)[0]
        if n >= 4 and n >= len(votes) * 0.95:
            rotation = direction
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return dict(
        kind=kind,
        color=bool(color or cover),
        edge=bool(edges.sum() > 16),
        rotation=rotation,
        folio=margins[0] if len(set(margins)) == 1 else None,
        headings=headings[:6],
        fingerprint=np.packbits(thumb < 220).tobytes().hex(),
        encoding="Source",
        ink=round(float(ink.mean()), 5),
    )


def problem(p, code, message, level="warning"):
    return dict(page=p, code=code, message=message, level=level)


def audit(records, features, existing):
    issues = []
    titles = Counter(t for f in features for t in f["headings"])
    toc = []
    refs = []
    last = None
    seen = {}
    for n, (r, f) in enumerate(zip(records, features), 1):
        lines = r["lines"]
        txt = " ".join(line["text"] for line in lines)
        if f["edge"]:
            issues.append(
                problem(n, "edge", "Ink reaches the scan edge. Check for clipping.")
            )
        if not lines and f["kind"] != "blank":
            issues.append(problem(n, "ocr", "Visible content without recognized text."))
        if any(
            (line.get("confidence") or 1) < 0.65 or line.get("warning")
            for line in lines
        ):
            issues.append(
                problem(n, "recognition", "Low-confidence text. Compare the OCR layer.")
            )
        if f["rotation"]:
            issues.append(
                problem(
                    n,
                    "rotation",
                    f"Automatically rotated {f['rotation']} degrees.",
                    "info",
                )
            )
        sig = f["fingerprint"]
        if f["kind"] != "blank" and f["ink"] > 0.002 and int(sig, 16):
            if sig in seen:
                prev, other = seen[sig]
                if txt == other or (
                    re.findall(r"\d+", txt) == re.findall(r"\d+", other)
                    and SequenceMatcher(None, txt[:800], other[:800]).ratio() > 0.94
                ):
                    issues.append(
                        problem(
                            n,
                            "repeat",
                            f"Similar to PDF page {prev}. Both scans retained.",
                        )
                    )
            seen[sig] = (n, txt)
        num = f["folio"]
        if (
            re.search(r"(?i)\b(?:GEI|GEK|T)-?\d{4,}", txt[:160])
            and num in (None, 1)
            and f["headings"]
        ):
            last = None
        if num:
            if last and num > 1:
                j, i = last
                if 1 < num - i <= 20:
                    missing = str(i + 1) if num - i == 2 else f"{i + 1}–{num - 1}"
                    message = f"Printed pages {i} to {num} (PDF {j} to {n}). Check for {missing}."
                    if n - j > 1:
                        message += (
                            " An intervening blank or plate may account for the gap."
                        )
                    issues.append(problem(n, "gap", message))
                elif 0 <= i - num <= 5:
                    issues.append(
                        problem(
                            n,
                            "order",
                            f"Printed page {num} follows {i}. Check sequence or section restart.",
                        )
                    )
            last = n, num
        if re.search(r"\b(?:CONTENTS|INDEX)\b", txt[:320], re.IGNORECASE):
            for line in lines:
                m = re.match(
                    r"(.{4,80}?)(?:\s*\.{2,}\s*|\s{2,})(\d{1,3})$", line["text"]
                )
                if m:
                    refs.append((n, m[1].strip(), int(m[2])))
            continue
        if not existing:
            for t in f["headings"]:
                if titles[t] == 1 and (
                    t.isupper() or re.match(r"(?i)^(chapter|section|figure|part)\b", t)
                ):
                    toc.append([1, t, n])
                    break
    for n, title, num in refs:
        matches = [
            i
            for i, r in enumerate(records, 1)
            if i != n
            and features[i - 1]["folio"] in (None, num)
            and title.casefold()
            in " ".join(line["text"] for line in r["lines"][:20]).casefold()
        ]
        if len(matches) == 1:
            if not existing:
                toc = [t for t in toc if t[2] != matches[0]] + [[1, title, matches[0]]]
        else:
            issues.append(
                problem(
                    n, "toc", f"Unresolved contents entry: {title} (printed {num})."
                )
            )
    return issues, sorted(toc, key=lambda t: t[2])


def candidate(pdf, obj, scan, rule, profile, scale):
    """Test the decoded candidate against small, high-contrast details before accepting."""
    if (
        scan.mode not in ("L", "RGB", "1")
        or obj.get("/Decode")
        or scan.mode == "1"
        or rule["kind"] == "blank"
    ):
        return
    if scan.mode == "RGB" and profile.color_policy == "preserve":
        return
    colored = profile.color_policy != "mono" and rule["color"] and scan.mode == "RGB"
    scale = scale if rule["kind"] == "text" and not colored else 1
    source = scan.convert("L")
    image = scan if colored else source
    if scale < 0.999:
        image = image.resize(
            tuple(math.ceil(i * scale) for i in image.size), Image.Resampling.LANCZOS
        )
    gray = np.asarray(image.convert("L"))
    mid = np.count_nonzero((gray[::4, ::4] > 65) & (gray[::4, ::4] < 191)) / max(
        1, gray[::4, ::4].size
    )
    binary = not colored and mid < 0.045 and rule["kind"] in ("text", "drawing / mixed")
    if binary:
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        adjusted = cv2.divide(gray, np.maximum(bg, 1), scale=255)
        cleaned = np.minimum(gray.astype("uint16") + 20, adjusted).astype("uint8")
        image = Image.fromarray(cleaned)
    opts = profile.model_copy(
        update=dict(
            color="bilevel" if binary else "preserve",
            codec="g4" if binary else "jpeg",
            threshold=184,
            jpeg_quality=93,
        )
    )
    with pikepdf.new() as tmp:
        trial = tmp.make_stream(b"")
        trial.Type = pikepdf.Name.XObject
        trial.Subtype = pikepdf.Name.Image
        _replace_image(tmp, trial, image, opts)
        raw = trial.read_raw_bytes()
        if len(raw) >= len(obj.read_raw_bytes()) and profile.color_policy != "mono":
            return
        decoded = pikepdf.PdfImage(trial).as_pil_image().convert("L")
        for y in range(0, source.height, 512):
            hi = min(source.height, y + 512)
            a = np.asarray(source.crop((0, y, source.width, hi)))
            b = np.asarray(
                decoded.crop(
                    (
                        0,
                        round(y * decoded.height / source.height),
                        decoded.width,
                        round(hi * decoded.height / source.height),
                    )
                ).resize((source.width, hi - y))
            )
            lost = (a < 150) & (cv2.erode(b, np.ones((3, 3), np.uint8)) > 202)
            if lost.sum() > max(2, (a < 150).sum() * 0.001):
                rule["encoding"] = "Source · detail protected"
                return
        trial = pdf.copy_foreign(trial)
        for k in list(obj.keys()):
            if k not in ["/Length", "/Filter", "/DecodeParms"]:
                del obj[k]
        for k, v in trial.items():
            if k not in ["/Length", "/Filter", "/DecodeParms"]:
                obj[k] = v
        obj.write(raw, filter=trial.Filter, decode_parms=trial.get("/DecodeParms"))
        rule["encoding"] = (
            "Group 4" if binary else "JPEG color" if colored else "JPEG gray"
        ) + (" · 300 dpi" if scale < 0.999 else " · native")


def process(draft, output, records, profile, update, check, work, resources):
    from .files import atomic_json
    from .resources import require_memory

    features = []
    with fitz.open(draft) as doc:
        for idx, page in enumerate(doc):
            check()
            if idx % 5 == 0:
                update(stage=f"Analyzing page {idx + 1}/{len(doc)}")
            features.append(classify(page, records[idx], idx in (0, len(doc) - 1)))
        issues, toc = audit(records, features, doc.get_toc())
    if profile.image_mode == "custom":
        trial = profile.model_copy(update={"output_dpi": 300})
        uses = {}
        try:
            scales = _image_scales(draft, trial, uses)
            _, protected, warnings = image_processing_plan(draft, trial)
            issues.extend(problem(1, "mask", w) for w in warnings)
        except ValueError:
            uses = {}
            issues.append(
                problem(1, "images", "Unsupported image layout. Kept source streams.")
            )
        update(
            stage="Adaptive compression",
            compression_state="processing",
            total_images=len(uses),
        )
        with pikepdf.open(draft) as pdf:
            for count, (xref, pages) in enumerate(uses.items(), 1):
                check()
                if count % 4 == 1:
                    update(
                        compressed_images=count - 1,
                        stage=f"Compressing image {count}/{len(uses)}",
                    )
                if xref in protected or len(pages) != 1:
                    continue
                n = next(iter(pages))
                obj = pdf.get_object((xref, 0))
                if obj.get("/ImageMask") or obj.get("/BitsPerComponent") != 8:
                    continue
                if min(int(obj.Width), int(obj.Height)) < 256:
                    continue
                require_memory(
                    max(64, int(obj.Width) * int(obj.Height) * 22 / 1048576), resources
                )
                try:
                    candidate(
                        pdf,
                        obj,
                        pikepdf.PdfImage(obj).as_pil_image(),
                        features[n - 1],
                        profile,
                        scales.get(xref, 1),
                    )
                except (
                    pikepdf.PdfError,
                    ValueError,
                    NotImplementedError,
                    OSError,
                ) as exc:
                    issues.append(
                        problem(
                            n,
                            "codec",
                            f"Source retained after encoding check ({type(exc).__name__}).",
                        )
                    )
            pdf.save(
                output,
                compress_streams=True,
                object_stream_mode=pikepdf.ObjectStreamMode.generate,
            )
        update(compression_state="completed", compressed_images=len(uses))
    else:
        import shutil

        shutil.copyfile(draft, output)
    for i, f in enumerate(features, 1):
        if "protected" in f["encoding"]:
            issues.append(
                problem(
                    i,
                    "detail",
                    "Compression candidate lost detail. Original retained.",
                    "info",
                )
            )
    analysis = dict(features=features, findings=issues, toc=toc)
    atomic_json(work / "analysis.json", analysis)
    return analysis
