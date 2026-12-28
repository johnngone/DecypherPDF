"""Apply reversible, source-mapped layout corrections to a Smart output."""

from collections import Counter
import io
import math
import re

import cv2
import fitz
import numpy as np
from PIL import Image

from .pdf import add_text
from .plates import compose, joined_bounds, register


def scan_resolution(page):
    images = page.get_image_info()
    if len(images) != 1 or page.first_annot or page.first_widget or page.get_links():
        raise ValueError("Page is not a plain single-image scan")
    im = images[0]
    a, b, c, d, *_ = im["transform"]
    width, height = math.hypot(a, b), math.hypot(c, d)
    if not width or not height or width * height < page.rect.get_area() * 0.91:
        raise ValueError("Scan does not cover the page")
    dpi = round(min(im["width"] / width, im["height"] / height) * 72)
    if dpi < 150 or dpi > 600:
        raise ValueError("Resolution is outside the automatic assembly range")
    return dpi, im["colorspace"] == 1


def plate_lines(first, second, matrix, left_size, right_size, dpi):
    low, _, _ = joined_bounds(left_size, right_size, matrix)
    projected = []
    for i, record in enumerate((first, second)):
        for line in record["lines"]:
            quad = np.asarray(line["quad"]) * (dpi / 72)
            if i:
                quad = cv2.transform(quad[None, :, :], matrix)[0]
            quad = (quad - low) * (72 / dpi)
            token = "".join(c.casefold() for c in line["text"] if c.isalnum())
            if not token:
                continue
            projected.append((token, quad, line))
    result = []
    seen = {}
    for word, quad, line in sorted(
        projected, key=lambda p: -(p[2].get("confidence") or 0)
    ):
        center = quad.mean(axis=0)
        if any(np.linalg.norm(center - old) < 10 for old in seen.get(word, [])):
            continue
        seen.setdefault(word, []).append(center)
        result.append(dict(line, quad=quad.tolist()))
    return result


def plate_turn(lines, width, height):
    votes = Counter()
    headers = set()
    for line in lines:
        if (line.get("confidence") or 0) < 0.88:
            continue
        a, b, *_ = line["quad"]
        turn = (
            -round(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) / 90) * 90
        ) % 360
        if sum(c.isalpha() for c in line["text"]) >= 5:
            votes[turn] += 1
        if re.search(r"(?i)\b(?:GE[I1LK]|IP|T)[\s-]*\d{4,}", line["text"]):
            x, y = (a[0] + b[0]) / (2 * width), (a[1] + b[1]) / (2 * height)
            margin = {0: y, 90: x, 180: 1 - y, 270: 1 - x}[turn]
            if margin < 0.13:
                headers.add(turn)
    if len(headers) == 1:
        return next(iter(headers))
    if votes:
        turn, count = votes.most_common(1)[0]
        if count >= 5 and count >= sum(votes.values()) * 0.83:
            return turn
    return 0


def retains_plate_detail(source, candidate):
    kernel = np.ones((3, 3), np.uint8)
    for y in range(0, source.height, 384):
        crop = (0, y, source.width, min(y + 384, source.height))
        gray = np.asarray(source.crop(crop).convert("L"))
        after = np.asarray(candidate.crop(crop).convert("L"))
        dark = gray < 150
        lost = dark & (cv2.erode(after, kernel) > 202)
        if lost.sum() > max(3, dark.sum() * 0.001):
            return False
    return True


def encode_plate(image, dpi):
    """Compress at native sampling, with a stricter eligibility test for bilevel."""
    if image.mode == "L":
        sample = np.asarray(image)[::5, ::5]
        if np.mean((sample >= 65) & (sample <= 190)) < 0.035:
            binary = image.point(lambda value: 255 if value > 184 else 0, mode="1")
            if retains_plate_detail(image, binary):
                import img2pdf

                data = io.BytesIO()
                binary.save(data, "TIFF", compression="group4", dpi=(dpi, dpi))
                return "pdf", img2pdf.convert(
                    data.getvalue(),
                    layout_fun=img2pdf.get_fixed_dpi_layout_fun((dpi, dpi)),
                )
    for quality in (88, 94):
        data = io.BytesIO()
        image.save(data, "JPEG", quality=quality, subsampling=0, optimize=True)
        with Image.open(data) as decoded:
            if retains_plate_detail(image, decoded):
                return "image", data.getvalue()
    data = io.BytesIO()
    image.save(data, "PNG", compress_level=3)
    return "image", data.getvalue()


def create_plate(doc, first, second, left_record, right_record):
    a, gray_a = scan_resolution(first)
    b, gray_b = scan_resolution(second)
    if abs(a - b) > 2:
        raise ValueError("Scan resolutions differ")
    dpi = min(a, b)
    color = fitz.csGRAY if gray_a and gray_b else fitz.csRGB
    mode = "L" if color == fitz.csGRAY else "RGB"
    scans = []
    for page in (first, second):
        if page.rect.get_area() * (dpi / 72) ** 2 > 95_000_000:
            raise ValueError("Scan exceeds the assembly memory budget")
        pix = page.get_pixmap(dpi=dpi, colorspace=color, alpha=False)
        scans.append(Image.frombytes(mode, (pix.width, pix.height), pix.samples))
    matrix = register(*scans, min_agreement=0.82)
    merged = compose(*scans, matrix)
    width, height = (n * 72 / dpi for n in merged.size)
    lines = plate_lines(
        left_record, right_record, matrix, scans[0].size, scans[1].size, dpi
    )
    if not lines and (left_record["lines"] or right_record["lines"]):
        raise ValueError("Stitch would lose the searchable layer")
    kind, image = encode_plate(merged, dpi)
    if kind == "pdf":
        with fitz.open(stream=image, filetype="pdf") as encoded:
            doc.insert_pdf(encoded)
        out = doc[-1]
    else:
        out = doc.new_page(width=width, height=height)
        out.insert_image(out.rect, stream=image)
    add_text(out, lines)
    turn = plate_turn(lines, width, height)
    out.set_rotation(turn)
    return (
        out.number,
        dict(left_record, lines=lines, added_lines=lines, size_pt=[width, height]),
        turn,
    )


def paper_boundary(samples):
    """Return a conservative cut at a sharp transition out of blank scanner backing."""
    span, length = samples.shape
    if length < 170:
        return 0
    core = samples[span // 8 : span - span // 8]
    axis = np.median(core, axis=0)
    step = max(4, length // 150)
    for boundary in range(int(length * 0.07), int(length * 0.29)):
        if axis[boundary-step] < 247 or axis[boundary+step] > 224:
            continue
        outer = axis[:boundary-step]
        inner = axis[boundary+step:boundary+3*step]
        if (
            np.percentile(outer, 5) >= 247
            and np.percentile(inner, 80) <= 224
            and np.mean(samples[:, :boundary-step] < 175) < 0.0015
        ):
            return boundary - step
    return 0


def trim_surround(page, scan, record, light=False, template=None):
    """Crop scanner backing after verifying the paper edge and OCR clearance."""
    if (
        page.first_annot
        or page.first_widget
        or page.get_links()
        or scan.rotation
    ):
        return None
    pix = scan.get_pixmap(dpi=72, colorspace=fitz.csGRAY, alpha=False)
    h, w = pix.height, pix.width
    if min(w, h) < 100:
        return None
    pixels = np.frombuffer(pix.samples, np.uint8).reshape(h, w)
    dark = pixels < 72
    rows = dark[:, w // 9 : w - w // 9].mean(axis=1)
    cols = dark[h // 9 : h - h // 9, :].mean(axis=0)

    def border(axis):
        limit = int(len(axis) * 0.16)
        starts = np.flatnonzero(axis[:5] > 0.90)
        if not starts.size:
            return 0
        start = end = int(starts[0])
        while end < limit and axis[end] > 0.78:
            end += 1
        if end == limit or end - start < 4 or axis[end : end + 8].mean() > 0.24:
            return 0
        return end - 1

    ww, hh = page.cropbox.width, page.cropbox.height
    cuts = [border(cols), border(rows), border(cols[::-1]), border(rows[::-1])]
    if light:
        bright = [paper_boundary(pixels), paper_boundary(pixels.T),
                  paper_boundary(pixels[:, ::-1]), paper_boundary(pixels.T[:, ::-1])]
        cuts = [max(a,b) for a,b in zip(cuts,bright)]
    if template:
        proposed = [round(template[0]*w), round(template[1]*h),
                    round((1-template[2])*w), round((1-template[3])*h)]
        for i, (backing, cut) in enumerate(zip(
            (pixels, pixels.T, pixels[:, ::-1], pixels.T[:, ::-1]), proposed
        )):
            if cut <= cuts[i]:
                continue
            zone = backing[:, :cut]
            if np.mean(zone >= 242) >= 0.97 and np.count_nonzero(zone < 160) <= 4:
                cuts[i] = cut
    left, top, right, bottom = [
        cuts[0] * ww / w,
        cuts[1] * hh / h,
        ww - cuts[2] * ww / w,
        hh - cuts[3] * hh / h,
    ]
    lines = [
        np.asarray(line["quad"])
        for line in record["lines"]
        if (line.get("confidence") or 1) >= 0.70 and len(line["text"].strip()) >= 3
    ]
    if not lines and not template:
        return None
    if lines:
        points = np.concatenate(lines)
        left = left if points[:, 0].min() > left + 3 else 0
        top = top if points[:, 1].min() > top + 3 else 0
        right = right if points[:, 0].max() < right - 3 else ww
        bottom = bottom if points[:, 1].max() < bottom - 3 else hh
    if left == top == 0 and right == ww and bottom == hh:
        return None
    crop = page.cropbox
    page.set_cropbox(
        fitz.Rect(crop.x0 + left, crop.y0 + top, crop.x0 + right, crop.y0 + bottom)
    )
    revised = dict(record, size_pt=[right - left, bottom - top])
    if "source_to_output" in record:
        matrix = np.asarray(record["source_to_output"], dtype=float).copy()
        matrix[:2, 2] -= [left, top]
        revised["source_to_output"] = matrix.tolist()
    for field in ("lines", "added_lines"):
        revised[field] = [
            dict(line, quad=[[x - left, y - top] for x, y in line["quad"]])
            for line in record[field]
        ]
    from .editions import rotate_rect

    return rotate_rect([left / ww, top / hh, right / ww, bottom / hh], page.rotation), revised


def assemble_verified(doc, scans, records, analysis, update, check):
    """Apply only four-folio swaps and pixel-verified pairs. Keep every source page in the map."""
    count = len(records)
    if len(doc) != count or len(scans) != count:
        return records
    order = list(range(count))
    groups = {n: [n] for n in order}
    features = {n: dict(f) for n, f in enumerate(analysis["features"])}
    mapped_records = dict(enumerate(records))
    annotations = []
    regions = {}
    consumed = set()
    source_turns = {n: doc[n].rotation for n in order}
    fixed = set()
    for finding in analysis["findings"]:
        a, b = finding["page"] - 1, finding.get("paired_page", 0) - 1
        if not 0 <= a < b < count or b != a + 1 or {a, b} & consumed:
            continue
        if finding.get("suggested_swap"):
            window = [features[n] for n in range(max(0, a - 1), min(b + 2, count))]
            publications = [f["publication"] for f in window if f.get("publication")]
            if (
                len(window) != 4
                or min(f.get("folio_confidence", 0) for f in window) < 0.88
                or len(publications) < 3
                or len(set(publications)) != 1
            ):
                continue
            order[a], order[b] = order[b], order[a]
            annotations.append({"action": "swap", "sources": [a + 1, b + 1]})
            fixed.add(id(finding))
            consumed.update((a, b))
        elif finding["code"] == "plate_pair":
            check()
            update(stage=f"Verifying plate overlap on source pages {a + 1} and {b + 1}")
            prior_count = len(doc)
            try:
                index, merged, turn = create_plate(
                    doc, scans[a], scans[b], records[a], records[b]
                )
            except (ValueError, RuntimeError, cv2.error, OSError):
                while len(doc) > prior_count:
                    doc.delete_page(-1)
                continue
            groups[index] = [a, b]
            mapped_records[index] = merged
            features[index] = dict(
                features[a],
                kind="stitched plate",
                rotation=turn,
                encoding="Stitched at matched source resolution",
            )
            order[a], order[b] = index, None
            annotations.append({"action": "stitch", "sources": [a + 1, b + 1]})
            fixed.add(id(finding))
            consumed.update((a, b))
    spread_templates = {}
    for n in range(count):
        check()
        light = features[n].get("wide_spread_run") or (
            n in (0, count - 1)
            and any(features[i].get("wide_spread_run") for i in range(max(0, n - 2), min(count, n + 3)))
        )
        if n in consumed or not (features[n].get("edge") or light):
            continue
        shape = tuple(features[n].get("size", ()))
        template = spread_templates.get(shape) if features[n].get("wide_spread_run") else None
        trimmed = trim_surround(doc[n], scans[n], records[n], light=light, template=template)
        if trimmed:
            regions[n], mapped_records[n] = trimmed
            if features[n].get("wide_spread_run") and shape not in spread_templates:
                from .editions import rotate_rect

                spread_templates[shape] = rotate_rect(regions[n], -doc[n].rotation)
            features[n]["encoding"] += " · scanner surround trimmed"
            annotations.append({"action": "crop", "sources": [n + 1]})
            fixed.update(
                id(f)
                for f in analysis["findings"]
                if f["page"] == n + 1 and f["code"] == "edge" and f["level"] == "info"
            )
    if not annotations:
        return records
    order = [n for n in order if n is not None]
    mapped = {s + 1: i for i, n in enumerate(order, 1) for s in groups[n]}
    if sorted(mapped) != list(range(1, count + 1)):
        raise OSError("Verified assembly lost a source page")
    outline = doc.get_toc()
    doc.select(order)
    doc.set_toc(
        [[d, t, mapped[p]] if p in mapped else [d, t, p] for d, t, p in outline]
    )
    doc.subset_fonts()
    analysis["toc"] = doc.get_toc()
    if navigation := analysis.get("bookmark_review"):
        for key in ("outline", "verified", "needs_review"):
            navigation[key] = [
                [depth, title, mapped[page]]
                for depth, title, page in navigation.get(key, ())
                if page in mapped
            ]
    adjusted = []
    oriented = {
        mapped[groups[n][0] + 1]
        for n in order
        if len(groups[n]) == 2 and features[n]["rotation"]
    }
    for finding in analysis["findings"]:
        if id(finding) in fixed:
            continue
        f = dict(finding, page=mapped[finding["page"]])
        if f["page"] in oriented and f["code"] in ("rotation", "orientation_review"):
            continue
        if (paired := f.get("paired_page")) is not None:
            f["paired_page"] = mapped[paired]
        adjusted.append(f)
    for item in annotations:
        first = item["sources"][0]
        description = (
            f"Scanner surround trimmed on source page {first}. The original scan is retained."
            if item["action"] == "crop"
            else f"Verified {item['action']} of source pages {first} and {item['sources'][1]}. The original archive retains both scans."
        )
        adjusted.append(
            dict(
                page=min(mapped[n] for n in item["sources"]),
                code="assembled",
                level="info",
                message=description,
            )
        )
    analysis.update(
        findings=adjusted,
        features=[features[n] for n in order],
        source_groups=[[s + 1 for s in groups[n]] for n in order],
        source_turns=source_turns,
        source_regions=[regions.get(n, [0, 0, 1, 1]) for n in order],
        assembly=annotations,
    )
    return [dict(mapped_records[n], page=i) for i, n in enumerate(order, 1)]
