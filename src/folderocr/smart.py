"""Conservative page analysis and adaptive compression. No network access."""

import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pymupdf as fitz
from PIL import Image

from .ocr_quality import suspect_prose_lines
from .pdf import _image_scales, _replace_image, image_processing_plan


SHEET_LABEL = re.compile(r"(?i)\b(?:sh\.?|sheet)\s*(?:no\.?|#)\s*(\d{1,3})?\s*$")


def sheet_title_block(lines, width, height):
    """Find a sheet number beside its printed label, away from the circuit."""
    for line in lines:
        if line.get("origin") != "ocr" or (line.get("confidence") or 0) < 0.9:
            continue
        match = SHEET_LABEL.search(line["text"])
        if not match:
            continue
        quad = np.asarray(line["quad"])
        start, end = quad[:2]
        dx, dy = end - start
        if abs(dy) < 2 * abs(dx) or abs(dy) < 14:
            continue
        if not (end[0] < width * 0.19 or end[0] > width * 0.81):
            continue
        if not (end[1] < height * 0.26 or end[1] > height * 0.74):
            continue
        turn = 90 if dy < 0 else 270
        if match[1]:
            return turn, int(match[1])
        unit = (end - start) / np.linalg.norm(end - start)
        digits = set()
        for candidate in lines:
            number = candidate["text"].strip()
            if not re.fullmatch(r"\d{1,3}", number) or (candidate.get("confidence") or 0) < 0.9:
                continue
            delta = np.asarray(candidate["quad"]).mean(axis=0) - end
            advance = float(delta @ unit)
            offset = abs(float(delta @ np.array([-unit[1], unit[0]])))
            if 1 < advance < min(42, height * 0.06) and offset <= 22:
                digits.add(int(number))
        return turn, next(iter(digits)) if len(digits) == 1 else None
    return 0, None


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
    diagram_votes = []
    margins = []
    peripheral_folios = set()
    explicit_folios = set()
    folio_scores = {}
    publications = set()
    edge_text = 0
    margin_directions = {"folio": set(), "publication": set()}
    captions = set()
    headings = []
    title_regions = []
    upright_section = set()
    upright_page = set()
    masthead = False
    masthead_subtitles = 0
    small = False
    for line in record["lines"]:
        q = np.array(line["quad"]) * [w / page.rect.width, h / page.rect.height]
        x, y = q.mean(axis=0)
        text = line["text"].strip()
        conf = line.get("confidence") or 1
        height = np.linalg.norm(q[3] - q[0])
        if conf >= 0.78 and len(re.findall(r"[A-Za-z]", text)) >= 5:
            if (
                q[:, 0].min() <= 2
                or q[:, 0].max() >= w - 2
                or q[:, 1].min() <= 2
                or q[:, 1].max() >= h - 2
            ):
                edge_text += 1
        direction = q[1] - q[0]
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        turn = (-round(angle / 90) * 90) % 360
        if conf >= 0.86 and re.match(r"(?i)^f[il1]g(?:ure)?[. :]+\d", text):
            bottom = {0: y/h, 90: x/w, 180: 1-y/h, 270: 1-x/w}[turn]
            if bottom >= 0.66:
                captions.add(turn)
        if turn == 0 and conf >= 0.92 and y < h * 0.23:
            key = heading_key(text)
            if y < h * 0.13 and re.fullmatch(r"section [ivxlcdm\d]+(?: page \d+)?", key):
                upright_section.add(round(y / h, 2))
            if y < h * 0.13 and (m := re.search(r"(?:^| )page (\d{1,3})$", key)):
                upright_page.add((round(y / h, 2), int(m[1])))
            masthead |= height >= h * 0.024 and text.isupper() and len(key.split()) >= 2
            masthead_subtitles += height >= h * 0.01 and len(key.split()) >= 4
        if y < h * 0.17 or y > h * 0.83:
            m = re.fullmatch(
                r"(?i)[\s—–-]*(?:(?:page|sheet)[\s.:#]*)?(\d{1,3})(?:\s*of\s*\d+)?[\s—–-]*",
                text,
            )
            if m and conf > 0.72:
                margins.append(int(m[1]))
                if y < h * 0.10 or y > h * 0.90 or not text.isdecimal():
                    peripheral_folios.add(int(m[1]))
                folio_scores[int(m[1])] = max(conf, folio_scores.get(int(m[1]), 0))
                if re.search(r"(?i)\b(?:page|sheet)\b", text):
                    explicit_folios.add(int(m[1]))
                if conf >= 0.88:
                    margin_directions["folio"].add(turn)
        publication = re.search(r"(?i)\b(GE[I1LK]|IP|T)[\s-]*(\d{4,}[A-Z]?)\b", text)
        if conf >= 0.88 and publication and (y < h * 0.12 or y > h * 0.9):
            margin_directions["publication"].add(turn)
            family = publication[1].upper()
            publications.add(
                ("GEI" if family in ("GEI", "GE1", "GEL") else family)
                + "-"
                + publication[2].upper()
            )
        if (
            4 <= len(text) <= 90
            and not re.search(r"\.{3}|^\d+$", text)
            and (height >= 24 or (text.isupper() and y < h * 0.42))
        ):
            headings.append(text)
            title_regions.append(
                {"text": text, "x_pct": round(x * 100 / w), "y_pct": round(y * 100 / h)}
            )
        if conf > 0.75 and len(text) > 3 and line.get("origin") == "ocr":
            votes.append(turn)
            if conf >= 0.88 and len(re.findall(r"[A-Za-z]", text)) >= 5:
                diagram_votes.append(turn)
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
    faint_blank = False
    if not blank and not record["lines"]:
        core = gray[h // 10 : h - h // 10, w // 12 : w - w // 12]
        background = cv2.morphologyEx(
            core, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8)
        )
        contrast = cv2.subtract(background, core)
        faint_blank = np.count_nonzero(contrast > 36) < max(
            8, core.size * 0.0003
        ) and np.count_nonzero(contrast > 22) < max(20, core.size * 0.002)
        if not faint_blank and not color and ink.mean() < 0.0006:
            # Isolated dirt on the back of a sheet can be sharp on a nearly
            # empty scan. Keep the page and check for locally concentrated ink.
            tiles = cv2.resize((contrast > 27).astype(np.float32), (12, 16),
                               interpolation=cv2.INTER_AREA)
            faint_blank = tiles.max() < 0.011 and np.count_nonzero(tiles > 0.005) <= 3
    text = (
        not long_lines
        and not small
        and len(record["lines"]) >= 5
        and rest.sum() < max(35, ink.sum() * 0.04)
        and max(page.rect.width, page.rect.height) < 900
    )
    kind = (
        "blank"
        if blank or faint_blank
        else "cover"
        if cover
        else "text"
        if text
        else "drawing / mixed"
        if long_lines
        else "uncertain"
    )
    rotation = 0
    possible_rotation = 0
    if votes:
        direction, n = Counter(votes).most_common(1)[0]
        if n >= 4 and n >= len(votes) * 0.95:
            rotation = direction
        elif direction and n >= 5 and n >= len(votes) * 0.65:
            possible_rotation = direction
    if (
        not rotation
        and max(page.rect.width, page.rect.height) >= 950
        and len(diagram_votes) >= 8
    ):
        direction, n = Counter(diagram_votes).most_common(1)[0]
        if n >= 8 and n >= len(diagram_votes) * 0.85:
            rotation = direction
    if not rotation and long_lines and diagram_votes:
        direction, n = Counter(diagram_votes).most_common(1)[0]
        upright_labels = diagram_votes.count(0)
        if not upright_labels and direction and (
            direction in captions and len(captions) == 1 and n >= 5 and n >= 0.78 * len(diagram_votes)
            or direction == 180 and n >= 12 and n >= 0.87 * len(diagram_votes)
        ):
            rotation, possible_rotation = direction, 0
    margin_turns = margin_directions["folio"] & margin_directions["publication"]
    folio = margins[0] if len(set(margins)) == 1 else None
    if long_lines and folio not in peripheral_folios:
        folio = None
    if (
        max(page.rect.width, page.rect.height) >= 950
        and not margin_turns
        and len(explicit_folios) != 1
    ):
        folio = None
    if (
        len(set(margins)) == 1
        and len(margin_turns) == 1
        and all(len(candidates) == 1 for candidates in margin_directions.values())
        and any(line.get("origin") == "ocr" for line in record["lines"])
    ):
        rotation = next(iter(margin_turns))
        possible_rotation = 0
    sheet_turn, sheet = sheet_title_block(
        record["lines"], page.rect.width, page.rect.height
    )
    if sheet_turn and (
        (long_lines and votes.count(sheet_turn) >= 3)
        or (votes and votes.count(sheet_turn) / len(votes) >= 0.55)
    ):
        rotation, possible_rotation, folio = sheet_turn, 0, sheet
        if sheet is not None:
            folio_scores[sheet] = max(folio_scores.get(sheet, 0), 0.9)
    sections = {
        number for y, number in upright_page
        if any(abs(y - row) <= 0.015 for row in upright_section)
    }
    if len(sections) == 1 and not sheet_turn:
        rotation = possible_rotation = 0
        folio = next(iter(sections))
    elif not sheet_turn and masthead and masthead_subtitles >= 2:
        rotation = possible_rotation = 0
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    nonempty_x = np.flatnonzero(ink.sum(axis=0) >= max(2, h // 160))
    nonempty_y = np.flatnonzero(ink.sum(axis=1) >= max(2, w // 160))
    ink_box = (
        [round(100 * x / w) for x in (nonempty_x[0], nonempty_x[-1])]
        + [round(100 * y / h) for y in (nonempty_y[0], nonempty_y[-1])]
        if nonempty_x.size and nonempty_y.size
        else None
    )
    return dict(
        kind=kind,
        color=bool(color or cover),
        edge=bool(edges.sum() > 16),
        faint_blank=bool(faint_blank),
        rotation=rotation,
        possible_rotation=possible_rotation,
        orientation_votes=[diagram_votes.count(turn) for turn in (0, 90, 180, 270)],
        sideways_labels=round(
            sum(turn in (90, 270) for turn in votes) / max(1, len(votes)), 2
        ),
        edge_text=edge_text,
        folio=folio,
        sheet=sheet if sheet_turn and rotation == sheet_turn else None,
        folio_confidence=folio_scores.get(folio, 0),
        publication=next(iter(publications)) if len(publications) == 1 else None,
        headings=headings[:6],
        title_regions=title_regions[:6],
        ink_box=[ink_box[0], ink_box[2], ink_box[1], ink_box[3]] if ink_box else None,
        size=[round(page.rect.width), round(page.rect.height)],
        fingerprint=np.packbits(thumb < 220).tobytes().hex(),
        encoding="Source",
        ink=round(float(ink.mean()), 5),
    )


def problem(p, code, message, level="warning"):
    return dict(page=p, code=code, message=message, level=level)


def prose_ocr_finding(page, lines, rotation=0):
    if suspect_prose_lines(lines, include_reversed=True, rotation=rotation):
        return problem(
            page, "recognition",
            "At least one OCR line looks incomplete or runs backwards compared with nearby prose. Review in Overlay or rerun OCR.",
        )


def orient_sequence(features):
    """Use nearby portrait sheets to orient a locally ambiguous upside-down scan."""
    evidence = [
        (f.get("orientation_votes", [0] * 4), f["rotation"], f["size"])
        for f in features
    ]
    for i, feature in enumerate(features):
        own, current, (width, height) = evidence[i]
        if (
            current or feature["possible_rotation"] in (90, 270)
            or height < width or max(width, height) >= 950
        ):
            continue
        if own[0] or own[1] or own[3]:
            continue
        preceding, following = [], []
        opposed = []
        for j in range(max(0, i - 6), min(i + 7, len(evidence))):
            if i == j:
                continue
            votes, turn, (neighbor_w, neighbor_h) = evidence[j]
            if abs(neighbor_w - width) > 22 or abs(neighbor_h - height) > 22:
                continue
            publication = feature.get("publication")
            if publication and features[j].get("publication") not in (None, publication):
                continue
            if votes[0] >= 3 and votes[0] > votes[2]:
                opposed.append(j)
                continue
            if turn == 180 and votes[2] >= 3 and votes[2] >= 0.75 * sum(votes):
                (preceding if j < i else following).append(j)
        bracketed = preceding and following and i-preceding[-1] <= 4 and following[0]-i <= 4
        supported = own[2] and len(preceding) + len(following) >= 2
        bound = min(i,len(evidence)-1-i) <= 1
        terminal = bound and len(preceding)+len(following) >= 3 and not opposed
        if not any(abs(i-j)==1 for j in opposed) and (bracketed or supported or terminal):
            feature.update(rotation=180, possible_rotation=0, rotation_from_sequence=True)


def orient_spreads(features):
    """Fill a gap in a run of same-size, consistently turned oversized spreads."""
    for size, group in groupby(features, key=lambda f: tuple(f["size"])):
        width, height = size
        if width >= height or height < 950:
            continue
        run = list(group)
        turns = Counter(f["rotation"] for f in run if f["rotation"] in (90, 270))
        if len(turns) != 1:
            continue
        turn, count = turns.most_common(1)[0]
        if count < 4 or count < len(run) * 0.7:
            continue
        anchors = [i for i, f in enumerate(run) if f["rotation"] == turn and f.get("ink_box")]
        if len(anchors) < 4:
            continue
        footprint = np.median([run[i]["ink_box"] for i in anchors], axis=0)
        for i, feature in enumerate(run):
            box = feature.get("ink_box")
            votes = feature["orientation_votes"]
            if box and max(abs(np.asarray(box) - footprint)) <= 9:
                feature["wide_spread_run"] = True
            if (
                feature["rotation"] or not feature.get("wide_spread_run")
                or min(abs(i-j) for j in anchors) > 2
                or votes[0] >= 3
                or votes[turn // 90] < max(votes)
                or feature["possible_rotation"] not in (0, turn)
            ):
                continue
            feature.update(rotation=turn, possible_rotation=0, rotation_from_sequence=True)


def recognize_bleed_through(doc, records, features):
    """Identify unreadable mirror impressions by comparing adjacent scanned faces."""
    views = {}

    def impression(index):
        if index not in views:
            page = doc[index]
            zoom = min(1, 560 / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
            gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
            h, w = gray.shape
            core = gray[h // 10 : h - h // 10, w // 8 : w - w // 8]
            residual = cv2.subtract(cv2.GaussianBlur(core, (0, 0), 4), core)
            detail = float((residual > 30).mean())
            thumbnail = cv2.resize(residual.astype(np.float32), (80, 100))
            views[index] = detail, thumbnail
        return views[index]

    for i, record in enumerate(records):
        feature = features[i]
        if record["lines"] or feature["kind"] == "blank" or feature["color"] or max(feature["size"]) >= 950:
            continue
        density, back = impression(i)
        if density > 0.014 or back.std() < 0.2:
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(records) or features[j]["size"] != feature["size"]:
                continue
            if features[j]["orientation_votes"][0] + features[j]["orientation_votes"][2] < 3:
                continue
            front_density, front = impression(j)
            relative = (feature["rotation"] - features[j]["rotation"]) % 360
            if relative not in (0, 180) or front_density < max(0.006, density * 5.5):
                continue
            aligned = front if relative == 0 else front[::-1, ::-1]
            mirrored = np.corrcoef(back.ravel(), aligned[:, ::-1].ravel())[0, 1]
            same = np.corrcoef(back.ravel(), aligned.ravel())[0, 1]
            if mirrored >= 0.45 and mirrored - same >= 0.16:
                feature.update(kind="blank", faint_blank=True, bleed_through_from=j + 1)
                break


def reading_records(records, features):
    """Return reading geometry without changing the boxes used for embedding."""
    for record, feature in zip(records, features):
        rotation = feature["rotation"]
        if not rotation:
            yield record
            continue
        w, h = record.get("size_pt") or feature["size"]
        transform = {
            90: fitz.Matrix(0, 1, -1, 0, h, 0),
            180: fitz.Matrix(-1, 0, 0, -1, w, h),
            270: fitz.Matrix(0, -1, 1, 0, 0, w),
        }[rotation]
        lines = [
            dict(line, quad=[list(fitz.Point(point) * transform) for point in line["quad"]])
            for line in record["lines"]
        ]
        lines.sort(key=lambda line: (
            round(sum(point[1] for point in line["quad"]) / 24),
            sum(point[0] for point in line["quad"]),
        ))
        yield dict(record, lines=lines, size_pt=[w, h] if rotation == 180 else [h, w])


def heading_key(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def bundle_navigation(source, generated, members, records, features):
    """Keep authored branches and remove empty upload filename anchors."""
    starts = {}
    cursor = 1
    for member in members:
        count = member.get("count", 0)
        if count < 1:
            return source, set()
        starts[cursor] = (member, cursor + count)
        cursor += count
    if cursor != len(records) + 1 or not starts:
        return source, set()
    empty_anchors = set()
    for i, (depth, title, page, *_) in enumerate(source):
        member = starts.get(page)
        if (depth == 1 and member and title == Path(member[0]["name"]).stem
                and not (i + 1 < len(source) and source[i + 1][0] > 1)):
            empty_anchors.add(i)
    if len(empty_anchors) == len(source):
        return generated, {title for _, title, _ in generated}
    output, verify = [], set()
    for i, entry in enumerate(source):
        if i not in empty_anchors:
            output.append(entry)
            continue
        page = entry[2]
        end = starts[page][1]
        entries = [item for item in generated if page <= item[2] < end]
        if entries:
            anchored = entries[0][2] == page and all(item[0] == 1 for item in entries)
            for index, (depth, title, dest) in enumerate(entries):
                output.append([1 if index == 0 else (2 if anchored else depth), title, dest])
                verify.add(title)
    return output, verify


def contents_column(record):
    """Collect reference numbers at a shared x position on a contents page."""
    width = record.get("size_pt", [0])[0]
    if not width:
        return None, []
    bins = Counter()
    candidates = []
    for line in record["lines"]:
        match = re.fullmatch(r"[.·…]*\s*(\d{1,3})\*?", line["text"].strip())
        if not match or not line.get("quad"):
            continue
        box = np.asarray(line["quad"])
        x, y = box[:, 0].max(), box[:, 1].mean()
        if x > width * 0.57:
            bins[round(40 * x / width)] += 1
            candidates.append((x, y, int(match[1])))
    if not bins:
        return None, []
    col = max(bins, key=lambda k: bins[k - 1] + bins[k] + bins[k + 1])
    rows = [(x, y, number) for x, y, number in candidates if abs(40*x/width-col) <= 1.5]
    return col, rows


def split_contents_refs(lines, rows):
    """Pair the title and a separately OCR'd number only on a verified contents page."""
    titles = []
    slopes = []
    for line in lines:
        text = line["text"].strip()
        if not line.get("quad") or not re.search(r"[A-Za-z]{3}", text):
            continue
        q = np.asarray(line["quad"])
        lead, tail = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
        width = tail[0] - lead[0]
        if width <= 0:
            continue
        titles.append((tail, text))
        if width >= 50 and abs(tail[1] - lead[1]) <= width * 0.08:
            slopes.append((tail[1] - lead[1]) / width)
    slope = float(np.median(slopes)) if slopes else 0
    for x, y, number in rows:
        matches = []
        for tail, text in titles:
            if not 5 < x - tail[0] < 520:
                continue
            row_y = tail[1] + (x - tail[0]) * slope
            if abs(y - row_y) <= 5:
                matches.append((abs(y - row_y), -tail[0], text))
        if matches:
            yield min(matches)[2], number


def audit(records, features, existing, bookmarks=True):
    issues = []
    last = None
    seen = {}
    folios = [feature["folio"] for feature in features]
    swaps = {}
    for k in range(1, len(folios) - 2):
        before, first, second, after = folios[k - 1 : k + 3]
        if before and [first, second, after] == [before + 2, before + 1, before + 3]:
            swaps[k + 1] = (first, second)
    for n, (r, f) in enumerate(zip(records, features), 1):
        lines = r["lines"]
        txt = " ".join(line["text"] for line in lines)
        placeholder = (
            len(lines) <= 10
            and any(
                re.fullmatch(r"(?:missing source page|source page not scanned)", heading_key(line["text"]))
                for line in lines[:4]
            )
        )
        if placeholder:
            label = lines[1]["text"].strip() if len(lines) > 1 else ""
            detail = f" for printed page {label}" if re.fullmatch(r"[A-Za-z0-9-]{1,12}", label) else ""
            issues.append(problem(
                n, "source_placeholder",
                f"The input contains a missing-page placeholder{detail}.",
            ))
        if f.get("faint_blank"):
            issues.append(
                problem(
                    n,
                    "blank_retained",
                    f"Kept this reverse side. The faint marks mirror source page {f['bleed_through_from']}."
                    if f.get("bleed_through_from")
                    else "No text was found and the interior has very little contrasting detail. Kept the likely blank or bleed-through page.",
                    "info",
                )
            )
        if f["edge"] and not f.get("faint_blank"):
            issues.append(
                problem(
                    n,
                    "edge",
                    "Recognized text reaches the scan edge. Check for clipping."
                    if f.get("edge_text")
                    else "Marks touch the scan edge. The source border was retained.",
                    "warning" if f.get("edge_text") else "info",
                )
            )
        if not lines and f["kind"] != "blank":
            issues.append(problem(n, "ocr", "Visible content without recognized text."))
        if finding := prose_ocr_finding(n, lines):
            issues.append(finding)
        low = [
            line
            for line in lines
            if (line.get("confidence") or 1) < 0.65 or line.get("warning")
        ]
        if low:

            def words(line):
                return len(re.findall(r"\b[A-Za-z]{3,}\b", line["text"]))

            weak_words = sum(map(words, low))
            all_words = sum(map(words, lines))
            material = weak_words >= 6 and (
                weak_words >= 18 or weak_words / max(1, all_words) >= 0.14
            )
            issues.append(
                problem(
                    n,
                    "recognition",
                    f"{len(low)} of {len(lines)} OCR lines contain low-confidence text.",
                    "warning" if material else "info",
                )
            )
        if f["rotation"]:
            issues.append(
                problem(
                    n,
                    "rotation",
                    f"Automatically rotated {f['rotation']} degrees."
                    if not f.get("rotation_from_sequence")
                    else f"Rotated {f['rotation']} degrees to match nearby sheets with consistent orientation.",
                    "info",
                )
            )
        elif f.get("possible_rotation"):
            issues.append(
                dict(problem(
                    n,
                    "orientation_review",
                    f"Some text suggests a {f['possible_rotation']}° rotation, but the page contains mixed orientations. Compare the page in the overview.",
                ), suggested_rotation=f["possible_rotation"])
            )
        sig = f["fingerprint"]
        if not placeholder and f["kind"] != "blank" and f["ink"] > 0.002 and int(sig, 16):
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
        if n in swaps:
            first, second = swaps[n]
            issues.append(
                dict(
                    problem(
                        n,
                        "order",
                        f"PDF pages {n} and {n + 1} appear swapped: printed {first} then {second}. Adjacent folios support reversing this pair.",
                    ),
                    paired_page=n + 1,
                    suggested_swap=True,
                )
            )
            num = second
        elif n - 1 in swaps:
            num = swaps[n - 1][0]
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
                    intervening = features[j : n - 1]
                    covered = (
                        len(intervening) == num - i - 1
                        and all(item["kind"] != "blank" for item in intervening)
                    )
                    if covered:
                        message = (
                            f"Printed pages {i} and {num} bracket {len(intervening)} "
                            "scanned pages without confirmed numbers."
                        )
                    elif intervening:
                        message += (
                            " An intervening blank or plate may account for the gap."
                        )
                    issues.append(problem(n, "gap", message, "info" if covered else "warning"))
                elif 0 <= i - num <= 5:
                    issues.append(
                        problem(
                            n,
                            "order",
                            f"Printed page {num} follows {i}. Check sequence or section restart.",
                        )
                    )
            last = n, num
    if not bookmarks:
        return issues, []
    from .navigation import resolve

    navigation_issues, toc = resolve(records, features, existing)
    return issues + navigation_issues, toc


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


def process(draft, output, records, profile, update, check, work, resources, retry_rotated=None, members=()):
    from .files import atomic_json
    from .resources import require_memory

    features = []
    with fitz.open(draft) as doc:
        for idx, page in enumerate(doc):
            check()
            if idx % 5 == 0:
                update(stage=f"Analyzing page {idx + 1}/{len(doc)}")
            features.append(classify(page, records[idx], idx in (0, len(doc) - 1)))
        orient_sequence(features)
        orient_spreads(features)
        if retry_rotated:
            retry_rotated(features)
        recognize_bleed_through(doc, records, features)
        existing = doc.get_toc() if profile.bookmarks else []
        if existing and members:
            authored, _ = bundle_navigation(existing, [], members, records, features)
            if len(authored) < len(existing):
                existing = []
        issues, toc = audit(
            list(reading_records(records, features)),
            features,
            existing,
            bookmarks=profile.bookmarks,
        )
        issues.extend(plate_findings(doc, features, check))
    if profile.image_mode == "custom":
        trial = profile.model_copy(update={"output_dpi": 300})
        uses = {}
        try:
            scales = _image_scales(draft, trial, uses)
            _, protected, warnings = image_processing_plan(draft, trial)
            if warnings:
                issues.append(
                    problem(
                        1,
                        "mask",
                        f"Preserved protected or shared image content ({len(warnings)} checks).",
                        "info",
                    )
                )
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


def plate_findings(doc, features, check):
    """Suggest only neighboring oversized sheets that pass visual registration."""
    from .plates import register

    candidates = [
        i
        for i in range(len(doc) - 1)
        if all(
            max(f.get("size", (0, 0))) >= 950 and f["kind"] != "blank"
            for f in features[i : i + 2]
        )
    ]
    findings, covered = [], set()
    checked = 0
    for i in candidates:
        if i in covered:
            continue
        if checked == 32:
            findings.append(
                problem(
                    i + 1,
                    "plate_review",
                    "More oversized scan pairs remain. Check the page overview for additional foldouts.",
                    "info",
                )
            )
            break
        check()
        checked += 1
        images = []
        for number in (i, i + 1):
            page = doc[number]
            pix = page.get_pixmap(dpi=72, colorspace=fitz.csGRAY, alpha=False)
            images.append(Image.frombytes("L", (pix.width, pix.height), pix.samples))
        try:
            register(*images)
        except ValueError:
            continue
        findings.append(
            dict(
                problem(
                    i + 1,
                    "plate_pair",
                    "This page and the following page share matching image detail and extend beyond each other. Review the pair before stitching.",
                ),
                paired_page=i + 2,
            )
        )
        covered.add(i + 1)
    return findings
