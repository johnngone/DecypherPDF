"""Locate drawing sections using their printed title blocks and sheet numbers."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

from .bookmark_structure import clean, key
from .indexed_navigation import lines_for


SHEET = re.compile(
    r"\bs\.?heet\s*(?:n(?:o|[º°9e])?\.?\s*)?([0-9ISOL]{1,3})?\s*[-–.]?\s*(\d{1,2})?\s*$",
    re.I,
)
PAIR = re.compile(
    r"(?i)^(?:n[oº°.2]*\s*)?([0-9IOSL]{1,3})[.\s]*[-–][.\s]*(\d{1,2})\s*[.]?$"
)
IGNORE = {
    "and",
    "of",
    "to",
    "the",
    "in",
    "no",
    "for",
    "diagram",
    "schematic",
    "circuit",
}


@dataclass(frozen=True)
class Drawing:
    number: int
    title: str
    removed: bool


def drawing_contents(page):
    lines = lines_for(page)
    marker = next(
        (
            line
            for line in lines
            if key(line.text) in {"section no", "section number", "section"}
            and line.y < 0.25
        ),
        None,
    )
    title = next(
        (line for line in lines if key(line.text) == "title" and line.y < 0.25), None
    )
    if not marker or not title or title.x <= marker.x + 0.15:
        return []
    entries = []
    for line in lines:
        body = clean(line.text)
        if (
            not marker.y + 0.018 <= line.y <= 0.91
            or line.x < marker.right + 0.012
            or len(body) < 4
        ):
            continue
        if not body.isupper() or sum(c.isalpha() for c in body) < 4:
            continue
        hints = [
            int(m[1])
            for label in lines
            if abs(label.y - line.y) < 0.009
            and label.x <= marker.right + 0.018
            and (m := re.match(r"^(\d{1,3})(?:\s|[.]|$)", label.text))
        ]
        expect = entries[-1].number + 1 if entries else 1
        number = hints[0] if len(hints) == 1 else expect
        if not hints and line.x > title.x + 0.13 and entries:
            prev = entries.pop()
            entries.append(Drawing(prev.number, f"{prev.title} {body}", prev.removed))
        elif number >= expect:
            entries.append(
                Drawing(
                    number,
                    body,
                    bool(re.search(r"\b(?:removed|deleted|omitted)\b", body, re.I)),
                )
            )
    # Fractions and footer clutter cannot resemble a long consecutive
    # section-number list with an actual TITLE column.
    return entries if len(entries) >= 7 else []


def oriented_point(turn, x, y):
    return ((x, y), (y, 1 - x), (1 - x, 1 - y), (1 - y, x))[turn]


def diagram_blocks(record):
    """Get edge text in each line's reading direction, excluding interior wire labels."""
    width, height = record.get("size_pt") or (0, 0)
    if not width or not height:
        return []
    blocks = []
    for line in record["lines"]:
        quad = line.get("quad")
        if not quad:
            continue
        a, b = quad[:2]
        turn = round(math.atan2(b[1] - a[1], b[0] - a[0]) / (math.pi / 2)) % 4
        x = sum(p[0] for p in quad) / (4 * width)
        y = sum(p[1] for p in quad) / (4 * height)
        x, y = oriented_point(turn, x, y)
        if x >= 0.48 and y >= 0.72:
            blocks.append((turn, x, y, line["text"].strip()))
    return blocks


def sheet_numbers(blocks, available):
    result = set()
    for turn, x, y, text in blocks:
        if not (m := SHEET.search(text)) or text.lower().startswith(("see ", "on ")):
            continue
        values = [m.groups()] if m[1] else []
        if not values:
            values = [
                a.groups()
                for other, xx, yy, label in blocks
                if turn == other
                and 0 <= xx - x < 0.25
                and abs(y - yy) < 0.024
                and (a := PAIR.fullmatch(label))
            ]
        for number, suffix in values:
            section = int(number.upper().translate(str.maketrans("IOSL", "1051")))
            if section in available and (suffix or section >= 100):
                result.add((section, int(suffix or "1")))
    return result


@lru_cache(maxsize=32768)
def term_match(word, token):
    if len(token) < 4:
        return 0
    if word.startswith(token) or token.startswith(word):
        return 0.74
    return (
        0.68
        if abs(len(word) - len(token)) <= 2
        and SequenceMatcher(None, word, token).ratio() >= 0.76
        else 0
    )


def token_matches(word, seen):
    if word in seen:
        return 1
    if len(word) < 4:
        return 0
    return max((term_match(word, token) for token in seen), default=0)


def crop_rotations(records, pages):
    result = {}
    for n in pages:
        page = records[n - 1]
        all_text = Counter()
        for line in page["lines"]:
            if not line.get("quad") or not re.search(r"[A-Za-z]{5}", line["text"]):
                continue
            a, b = line["quad"][:2]
            turn = round(math.atan2(b[1] - a[1], b[0] - a[0]) / (math.pi / 2)) % 4
            all_text[turn] += 1
        if all_text:
            best, count = all_text.most_common(1)[0]
            if count >= 8 and count >= 0.88 * all_text.total():
                result[n] = best
                continue
        nearby = range(max(1, n - 2), min(len(records), n + 2) + 1)
        weights = Counter()
        for k in nearby:
            for turn, _, _, line in diagram_blocks(records[k - 1]):
                weights[turn] += (3 if k == n else 1) * int(len(line) >= 6)
        result[n] = weights.most_common(1)[0][0] if weights else 0
    return result


def drawing_plan(records, features):
    declared = next(
        (
            (n, rows)
            for n, record in enumerate(records[:12], 1)
            if (rows := drawing_contents(record))
        ),
        None,
    )
    if not declared:
        return None
    index_page, all_rows = declared
    rows = [row for row in all_rows if not row.removed]
    index_run = []
    for n in range(index_page + 1, min(index_page + 13, len(records) + 1)):
        if any(key(line["text"]) == "index" for line in records[n - 1]["lines"]):
            index_run.append(n)
        elif index_run:
            break
    first = (index_run[-1] if index_run else index_page) + 1
    if len(records) - first + 1 < len(rows):
        return None
    available = {row.number for row in rows}
    edge = {
        n: diagram_blocks(record) for n, record in enumerate(records, 1) if n >= first
    }
    recognized = {n: sheet_numbers(data, available) for n, data in edge.items()}
    if sum(bool(value) for value in recognized.values()) < 5:
        return None
    words = [{w for w in key(row.title).split() if w not in IGNORE} for row in rows]
    frequency = {
        word: sum(word in row for row in words) for word in set().union(*words)
    }
    page_words = {
        n: set(key(" ".join(line[3] for line in blocks)).split())
        for n, blocks in edge.items()
    }
    emission = {}
    for n, seen in page_words.items():
        for i, row in enumerate(rows):
            weight = sum(1 / frequency[word] for word in words[i])
            coverage = sum(
                token_matches(word, seen) / frequency[word] for word in words[i]
            ) / max(1, weight)
            matches = recognized[n]
            right_sheet = any(group == row.number for group, _ in matches)
            first_sheet = (row.number, 1) in matches
            contradicts = bool(matches and not right_sheet)
            emission[n, i] = (
                7.5 * coverage + 17 * right_sheet - 18 * contradicts,
                13 * first_sheet - 11 * (right_sheet and not first_sheet),
                coverage,
            )
    # Align the ordered table to the drawing run. A section may span several
    # pages. This prevents an isolated misread from swapping the section order.
    states = {0: (0.0, (first,))}
    for n in range(first, len(records) + 1):
        current = {}
        for i in range(len(rows)):
            regular, boundary, _ = emission[n, i]
            prev = states.get(i)
            switch = states.get(i - 1) if n > first else None
            if prev:
                current[i] = (
                    prev[0] + regular + (boundary if n == first else 0),
                    prev[1],
                )
            if switch:
                candidate = (switch[0] + regular + boundary, (*switch[1], n))
                if i not in current or candidate[0] > current[i][0]:
                    current[i] = candidate
        states = current
    if len(rows) - 1 not in states:
        return None
    starts = states[len(rows) - 1][1]
    candidates = []
    for i, (row, n) in enumerate(zip(rows, starts)):
        end = starts[i + 1] if i + 1 < len(starts) else len(records) + 1
        prior = starts[i - 1] + 1 if i else first
        regular, boundary, coverage = emission[n, i]
        # A nearby positive sheet anchor or several consistent subsequent
        # sheets can authenticate a weak title-block OCR result.
        nearby = any(
            (row.number, n2 - n + 1) in recognized[n2]
            for n2 in range(n, min(end, n + 3))
        )
        confidence = boundary > 0 or nearby or regular >= 4.6 and coverage >= 0.60
        options = list(range(max(prior, n - 2), min(end, n + 3)))
        candidates.append((row, n, confidence, options))
    anchors = [[1, "Table of Contents", index_page]]
    if index_page > 1 and features[0].get("kind") == "cover":
        anchors.insert(0, [1, "Cover", 1])
    if index_run:
        anchors.append([1, "Drawing Index", index_run[0]])
    return anchors, candidates


def drawing_outline(plan, selected=None):
    selected = selected or {}
    anchors, rows = plan
    outline = list(anchors)
    previous = anchors[-1][2] if anchors else 0
    for i, (entry, page, reliable, _) in enumerate(rows):
        next_page = rows[i + 1][1] if i + 1 < len(rows) else float("inf")
        proposed = selected.get(entry.number)
        if proposed is not None and previous < proposed < next_page:
            page = proposed
        elif not reliable or page <= previous:
            continue
        outline.append([1, f"{entry.number}. {entry.title}", page])
        previous = page
    return sorted(outline, key=lambda item: item[2])
