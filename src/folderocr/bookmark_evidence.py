"""Evidence and prompt packing for automatic bookmark discovery."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

from .bookmark_visual import numbered_openers, page_cues
from .indexed_navigation import lines_for
from .smart import heading_key


PIECE = re.compile(
    r"\b(?:PIECE\s+LIST|P\s*\.\s*L\s*\.)\s*([A-Z]{1,4}\s*[-= ]\s*\d+(?:\s*[-=]\s*\d+)*)\b",
    re.I,
)
PIECE_START = re.compile(r"^\s*PIECE\s+LIST\b", re.I)
SHEET = re.compile(r"(?i)^(?:SHEET|SHEOT)\s*(?:NO\.?\s*)?#?\s*(\d{1,2})\s*$")
SHEET_MARK = re.compile(r"(?i)^(?:SHEET|SHEOT)\s*(?:NO\.?)?\s*$")
SHEET_SUFFIX = re.compile(
    r"\s*\bSHEET\s*(?:NO\.?|N[º°o])?\s*#?\s*\d+(?:\s*[-–]\s*\d+)?\b.*$",
    re.I,
)
FIELD_SUFFIX = re.compile(
    r"\s+W\.?\s*E\.?\s*&?\s*M\.?\s*C\.?\s*O\.?\s*(?:CO\.?\s*)?TYPE\b.*$",
    re.I,
)
SHEET_REF = re.compile(
    r"(?i)\bSHEET\s*(?:NO\.?|N[º°o])?\s*#?\s*(\d{1,4})(?:\s*[-–]\s*(\d{1,2}))?"
)
TITLE_STOP = {
    "and", "the", "of", "for", "to", "in", "a", "an", "no", "on", "with", "by", "or",
}
DRAWING = re.compile(r"^[A-Z]{1,3}\s*[- ]\s*\d{4,8}$", re.I)
CAPTION = re.compile(r"^(?:fig(?:ure)?\.?\s+(?:[A-Z]|\d+[A-Z]?)\b|see\b)", re.I)
FIGURE_CAPTION = re.compile(r"^(?:FIGURE|FIG\.?)\s+\d+[A-Z]?\.?\s+(.{8,120})$", re.I)
METADATA = re.compile(
    r"(?i)^(?:DATE|DRAWN\s+BY|CH[KD]{1,2}\.?\s+BY|CHECKED\s+BY|REVISED\s+BY|"
    r"APPROVED\s+BY|SCALE|W\.?\s*E\.?\s*&?\s*M\.?\s*CO\.?\s*TYPE)\b"
)
SERIES_EXCLUDE = re.compile(
    r"(?i)\b(?:PIECE\s+LIST|P\.?\s*L\.?|SHEET|WESTINGHOUSE|COMPANY|DIVISION|"
    r"COUPLER|SUCCESSOR|THE\s+BUSINESS|TRACTION\s+BRAKE)\b"
)
CHAPTER = re.compile(
    r"(?i)^(?:chapter|section|part)\s+(?:\d+[a-z]?|[ivxlcdm]+|one|two|three|four|five|"
    r"six|seven|eight|nine|ten)\b"
)
CHOOSER = (
    "Candidate cards are ordered best-first per page. Select supported bookmark "
    "IDs and parent IDs from the supplied cards. Return JSON only."
)
SOURCE_RANK = {
    "local anchor": 6,
    "group rule": 5,
    "title-block crop": 5,
    "layout rule": 4,
    "blind crop read": 4,
    "TOC row": 4,
    "OCR cue": 2,
}


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip(" .;,")


def title_key(title):
    """A deduplication key that ignores printed list numbering."""
    return heading_key(re.sub(r"^\d{1,3}\.\s+", "", title))


def read_lines(text):
    """Split a crop read into cleaned title lines, dropping title-block boilerplate."""
    lines = []
    for raw in str(text).replace("\r", "\n").split("\n"):
        value = clean_text(raw.replace("�", " "))
        if not value:
            continue
        if SHEET.fullmatch(value):
            continue
        value = clean_text(FIELD_SUFFIX.sub("", value))
        value = clean_text(SHEET_SUFFIX.sub("", value))
        if not value or METADATA.match(value) or len(value) > 120:
            continue
        if not re.search(r"[A-Za-z]{2,}", value):
            continue
        if re.fullmatch(r"(?i)selected\s+detail|pdf\s*\d+.*", value):
            continue
        lines.append(value)
    return lines


def read_candidates(text):
    """Turn one raw multi-line read into matchable title candidates."""
    lines = read_lines(text)
    result = []

    def push(value):
        value = clean_text(value)
        if (
            len(value) >= 3
            and len(re.findall(r"[A-Za-z]{2,}", value)) >= 1
            and value not in result
        ):
            result.append(value)

    for value in lines:
        push(value)
    for i, first in enumerate(lines):
        joined = first
        push(joined)
        for other in lines[i + 1:i + 3]:
            if len(joined) + len(other) > 110:
                break
            # Stop a title join at a subtitle that starts with a preposition.
            if re.match(r"(?i)^(?:for|with)\b", other):
                break
            joined = f"{joined} {other}"
            push(joined)
    return result


def read_sheet_numbers(reads):
    """Extract plain sheet numbers such as ``Sheet #6`` supplied by a crop read."""
    sheets = defaultdict(list)
    for read in reads:
        for raw in str(read.text).replace("\r", "\n").split("\n"):
            value = clean_text(raw.replace("�", " "))
            if match := SHEET.fullmatch(value):
                number = int(match[1])
                if number and number not in sheets[read.page]:
                    sheets[read.page].append(number)
    return sheets


def _title_words(title):
    folded = str(title).replace("º", "o").replace("°", "o").replace("ª", "a")
    return Counter(
        word
        for word in heading_key(folded).split()
        if len(word) > 1 and word not in TITLE_STOP
    )


def read_title_block_sheets(reads):
    """Plain sheet/section numbers printed in a first-sheet title block."""
    sheets = defaultdict(set)
    for read in reads:
        for line in str(read.text).replace("\r", "\n").split("\n"):
            for match in SHEET_REF.finditer(line):
                number = int(match[1])
                part = int(match[2]) if match[2] else None
                if number > 0 and part in (None, 1):
                    sheets[read.page].add(number)
    return sheets


def toc_numbered_rows(records, contents):
    """Rows with a numeric section cell and its adjacent title, without page numbers."""
    result = []
    for page in contents:
        if not 1 <= page <= len(records):
            continue
        lines = [
            line
            for line in lines_for(records[page - 1])
            if line.y > 0.09 and line.y < 0.88
        ]
        for line in lines:
            text = line.text.strip()
            if not re.fullmatch(r"\d{1,3}", text):
                continue
            title = next(
                (
                    other
                    for other in lines
                    if other.x > line.right
                    and abs(other.y - line.y) <= 0.012
                    and sum(char.isalpha() for char in other.text) >= 4
                    and len(other.text) <= 105
                ),
                None,
            )
            if title is not None:
                result.append((clean_text(title.text), int(text), page))
    return result


def page_lines(records):
    return {n: lines_for(record) for n, record in enumerate(records, 1)}


def page_geometry(records):
    """Measured line height and center per page, used only to rank candidates."""
    result = {}
    for n, record in enumerate(records, 1):
        width, height = record.get("size_pt") or (0, 0)
        rows = []
        if width and height:
            for line in record.get("lines", ()):
                quad, text = line.get("quad"), clean_text(line.get("text", ""))
                if not text or not quad or quad[1][0] <= quad[0][0]:
                    continue
                xs = [point[0] for point in quad]
                ys = [point[1] for point in quad]
                edge = ((quad[0][0] - quad[3][0]) ** 2 + (quad[0][1] - quad[3][1]) ** 2) ** 0.5
                rows.append(
                    dict(
                        key=title_key(text),
                        y=sum(ys) / (4 * height),
                        h=edge / height,
                        cx=(min(xs) + max(xs)) / (2 * width),
                    )
                )
            rows.sort(key=lambda row: row["y"])
        result[n] = rows
    return result


def _geometry_for(title, rows):
    key = title_key(title)
    if not key or not rows:
        return None
    exact = [row for row in rows if row["key"] == key]
    if exact:
        return max(exact, key=lambda row: row["h"])
    # Reassemble a wrapped or joined title from adjacent lines, skipping noise
    # lines (folio numbers, margins) that are not part of its text.
    compact = key.replace(" ", "")
    pieces, total = [], 0
    for row in rows:
        piece = row["key"].replace(" ", "")
        if len(piece) < 2 or piece not in compact:
            continue
        if pieces and row["y"] - pieces[-1]["y"] > 0.05:
            continue
        pieces.append(row)
        total += len(piece)
        if total >= len(compact):
            break
    if len(pieces) < 2 or total < max(4, 0.85 * len(compact)):
        return None
    return dict(
        y=sum(row["y"] for row in pieces) / len(pieces),
        h=max(row["h"] for row in pieces),
        cx=sum(row["cx"] for row in pieces) / len(pieces),
    )


def sheet_groups(lines, extra_sheets=None, features=None):
    """Group consecutive piece-list sheets and numbered drawing sheets."""
    extra_sheets = extra_sheets or {}
    blank = {
        n
        for n, feature in enumerate(features or [], 1)
        if feature.get("kind") == "blank"
    }
    groups = defaultdict(list)
    for page, rows in lines.items():
        text = [line.text.strip() for line in rows]
        sheets = [int(match[1]) for item in text if (match := SHEET.fullmatch(item))]
        for number in extra_sheets.get(page, ()):
            if number not in sheets:
                sheets.append(number)
        pieces = [match[1] for item in text if (match := PIECE.search(item))]
        if pieces:
            code = re.sub(r"\s+", "", pieces[0]).replace("=", "-").upper()
            start = any(PIECE_START.match(item) for item in text)
            if sheets or start:
                groups[("Piece List", code)].append((page, sheets[0] if sheets else 1))
        elif len(sheets) == 1 or any(SHEET_MARK.fullmatch(item) for item in text):
            for code in dict.fromkeys(
                item.upper() for item in text if DRAWING.fullmatch(item)
            ):
                groups[("Drawing", code)].append(
                    (page, sheets[0] if sheets else None)
                )
    for (kind, code), entries in groups.items():
        run = []

        def interrupted(page):
            return any(
                lines.get(other) and other not in blank
                for other in range(run[-1][0] + 1, page)
            )

        for page, number in entries:
            if number is None:
                number = run[-1][1] + 1 if run else 1
            if run and (
                number != run[-1][1] + 1
                or page - run[-1][0] > 2
                or interrupted(page)
            ):
                if len(run) >= 2:
                    yield kind, code, run
                run = []
            if run or number == 1:
                run.append((page, number))
        if len(run) >= 2:
            yield kind, code, run


def visible_series_title(lines):
    """Find a repeated product/series title suitable for naming a drawing set."""
    seen = defaultdict(lambda: [0, ""])
    for rows in lines.values():
        for text in {
            clean_text(line.text)
            for line in rows
            if line.y < 0.32
        }:
            words = re.findall(r"[A-Za-z]{2,}", text)
            if (
                not 8 <= len(text) <= 70
                or len(words) < 2
                or not text.isupper()
                or SERIES_EXCLUDE.search(text)
                or CAPTION.match(text)
            ):
                continue
            key = heading_key(text)
            if not key:
                continue
            seen[key][0] += 1
            if len(text) > len(seen[key][1]):
                seen[key][1] = text
    common = [(count, text) for count, text in seen.values() if count >= 2]
    return max(common, key=lambda item: (item[0], len(item[1])))[1] if common else ""


def prose_page(rows):
    """True when a page looks like running text rather than a drawing or title block."""
    sentences = 0
    for line in rows:
        words = re.findall(r"[A-Za-z]+", line.text)
        if len(words) >= 5 and sum(word.islower() for word in words) >= 0.6 * len(words):
            sentences += 1
    return sentences >= 2


def _repeated_titles(lines):
    """Find fuzzy repeated top-band running headers across pages.

    OCR often varies a masthead slightly from page to page, so exact key counts
    miss it.  Small fuzzy clusters within a shared first-word bucket identify the
    repeated furniture without treating one-off headings as headers.
    """
    top = []
    buckets = defaultdict(list)
    for page, rows in lines.items():
        for line in rows:
            if line.y >= 0.22:
                continue
            text = clean_text(line.text)
            key = heading_key(text)
            words = key.split()
            if key and 3 <= len(words) <= 9 and len(key) >= 12:
                bucket = re.sub(r"[^a-z]", "", words[0])[:4]
                top.append((page, key))
                buckets[bucket].append((page, key))
    counts = {}
    for entries in buckets.values():
        unique = list(dict.fromkeys(key for _, key in entries))
        for left in unique:
            pages = set()
            for right in unique:
                if abs(len(left) - len(right)) > 0.35 * max(len(left), len(right)):
                    continue
                if left == right or SequenceMatcher(
                    None, left, right, autojunk=False
                ).ratio() >= 0.86:
                    pages.update(page for page, key in entries if key == right)
            counts[left] = len(pages)
    masthead = {page for page, key in top if counts.get(key, 0) >= 3}
    return counts, masthead


BODY_STOP = {
    "after", "when", "before", "until", "while", "if", "as", "is", "are",
    "was", "were", "be", "being", "been", "from", "at", "into", "onto",
    "that", "this", "these", "those", "its", "their", "but", "not", "used",
}


FRONT_MATTER = {
    "foreword",
    "preface",
    "acknowledgements",
    "acknowledgments",
    "introduction",
    "dedication",
    "prologue",
    "epilogue",
    "afterword",
    "appendix",
    "glossary",
    "bibliography",
    "index",
    "symbols",
    "abbreviations",
    "contents",
    "table of contents",
}


def _front_matter_title(title):
    return heading_key(str(title).replace("&", " and ")) in FRONT_MATTER


def _figure_title(title):
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", title)
    letters = [char for char in title if char.isalpha()]
    return (
        len(title) >= 20
        and len(words) >= 4
        and bool(letters)
        and sum(char.isupper() for char in letters) >= 0.75 * len(letters)
    )


def _body_heading(title, rows, y, height, counts, masthead):
    """A clean all-caps section heading in scanned running text.

    These are deliberately narrow: a short letter-only heading on an exact
    single OCR line, sized like body headings, that either sits at the top of a
    diagram/schematic page with content words or is followed by explanatory prose
    in the same column.  Repeated mastheads and loose diagram call-outs on a
    masthead page stay excluded.
    """
    if not isinstance(y, (int, float)) or not isinstance(height, (int, float)):
        return False
    if (
        not re.fullmatch(r"[A-Z]+(?: [A-Z]+){1,4}", title)
        or not 0.012 <= height <= 0.024
        or not 0.14 <= y <= 0.80
    ):
        return False
    words = title.split()
    if (
        not 2 <= len(words) <= 5
        or any(len(word) < 2 for word in words)
        or len(title.replace(" ", "")) < 8
        or CAPTION.match(title)
        or counts.get(title_key(title), 0) >= 3
        or masthead and y > 0.25
    ):
        return False
    hit = next((row for row in rows if clean_text(row.text) == title), None)
    if hit is None:
        return False
    if y <= 0.25:
        return (
            height >= 0.0135
            and 3 <= len(words) <= 5
            and all(
                len(word) >= 3
                and word.lower() not in TITLE_STOP
                and word.lower() not in BODY_STOP
                for word in words
            )
        )
    followers = [
        row
        for row in rows
        if 0 < row.y - hit.y <= 0.045
        and min(row.right, hit.right) - max(row.x, hit.x) > 0.04
    ]
    if not followers:
        return False
    following = clean_text(min(followers, key=lambda row: row.y).text)
    tokens = re.findall(r"[A-Za-z]+", following)
    return len(tokens) >= 4 and sum(word.islower() for word in tokens) >= 0.55 * len(tokens)


def series_drawing_group(lines, features, groups):
    """Name a drawing run from the repeated series title visible on its pages."""
    first_piece = min(
        (run[0][0] for kind, _, run in groups if kind == "Piece List"),
        default=None,
    )
    if first_piece is None or first_piece <= 2:
        return None
    series = visible_series_title(lines)
    if not series:
        return None
    pages = []
    for page in range(2, first_piece):
        rows = lines.get(page, ())
        feature = features[page - 1] if features and page <= len(features) else {}
        if (
            rows
            and feature.get("kind") not in {"cover", "contents", "blank"}
            and not prose_page(rows)
        ):
            pages.append(page)
    if len(pages) < 2:
        return None
    if any(kind == "Drawing" for kind, _, _ in groups):
        return None
    return [1, f"{series} Drawings", pages[0]], [], {
        "series": series,
        "pages": pages,
    }


def group_links(lines, reads=(), features=None):
    extra = read_sheet_numbers(reads)
    groups = list(sheet_groups(lines, extra, features))
    series = visible_series_title(lines)
    for kind, code, sheets in groups:
        start = sheets[0][0]
        if kind == "Drawing":
            title = f"{series} Drawings" if series else f"Drawing {code} Set"
            children = [
                [2, f"Drawing {code} - Sheet {number}", page]
                for page, number in sheets
            ]
        else:
            title = f"Piece List {code}"
            children = [[2, f"Sheet {number}", page] for page, number in sheets[1:]]
        yield [1, title, start], children, {"document_id": code, "sheets": sheets}
    if parent_group := series_drawing_group(lines, features, groups):
        yield parent_group


def recover_outline(records, features):
    lines = page_lines(records)
    outline = [[1, item.title, item.page] for item in numbered_openers(lines)]
    if not outline:
        for parent, children, _ in group_links(lines, features=features):
            outline.extend([parent, *children])
    if (
        outline
        and features
        and features[0].get("kind") == "cover"
        and min(row[2] for row in outline) > 1
    ):
        outline.append([1, "Cover", 1])
    return sorted(outline, key=lambda row: row[2])


@dataclass(frozen=True)
class CropRead:
    page: int
    crop_id: str
    text: str
    source: str = "blind crop read"


def _caption_candidates(rows, existing):
    captions = []
    for line in rows:
        if line.y < 0.80:
            continue
        match = FIGURE_CAPTION.fullmatch(clean_text(line.text))
        if not match:
            continue
        title = clean_text(match[1])
        if (
            title not in existing
            and len(title) >= 12
            and title.isupper()
        ):
            captions.append((line.y, title))
    return captions[:2]


def _ocr_heading_candidates(rows, frequency, existing):
    """Surface headings dropped by the narrow cue selector, plus wrapped joins."""
    eligible = []
    for line in rows:
        if not 0.024 < line.y < 0.34:
            continue
        text = clean_text(line.text)
        if not text or len(text) > 120 or len(text) < 3:
            continue
        words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", text)
        if not words or len(words) > 14 or text.endswith((".", ",", ";")):
            continue
        if CAPTION.match(text) or FIGURE_CAPTION.match(text):
            continue
        key = heading_key(text)
        if frequency.get(key, 0) >= 4 and not CHAPTER.match(text):
            continue
        letters = [char for char in text if char.isalpha()]
        upper = sum(char.isupper() for char in letters) / max(1, len(letters))
        titleish = (
            text.isupper()
            or text.istitle()
            or upper >= 0.75
            or (words and words[0][0].isupper() and len(words) <= 8)
        )
        if not titleish:
            continue
        if len(words) == 1 and not (len(words[0]) >= 4 and line.y < 0.30):
            continue
        score = (
            4 * (len(words) >= 2)
            + 3 * text.isupper()
            + 2 * (line.y < 0.14)
            + 2 * (line.y < 0.24)
            + 2 * (len(words) == 1)
        )
        eligible.append((score, line, text, words))
    eligible.sort(key=lambda item: (-item[0], item[1].y))
    added = []
    for _, line, text, _ in eligible:
        if text in existing or text in added:
            continue
        added.append(text)
        if len(added) >= 5:
            break
    joined = []
    ordered = sorted(
        (line for line in rows if 0.024 < line.y < 0.34),
        key=lambda line: line.y,
    )
    for i, first in enumerate(ordered):
        first_text = clean_text(first.text)
        if not first_text or len(first_text) > 80 or len(first_text) < 3:
            continue
        for second in ordered[i + 1:i + 4]:
            if not 0 < second.y - first.y <= 0.038:
                continue
            second_text = clean_text(second.text)
            if not second_text or len(second_text) > 80:
                continue
            left = max(first.x, second.x)
            right = min(first.right, second.right)
            if right - left < 0.05:
                continue
            # Ignore a drawing number printed in a separate margin column.
            if abs((first.x + first.right) / 2 - (second.x + second.right) / 2) > 0.22:
                continue
            if (
                CAPTION.match(first_text)
                or CAPTION.match(second_text)
                or first_text.endswith((".", ",", ";"))
                or second_text.endswith((".", ",", ";"))
            ):
                continue
            words = len(re.findall(r"[A-Za-z]{2,}", first_text + " " + second_text))
            if not 3 <= words <= 18:
                continue
            title = f"{first_text} {second_text}"
            if (
                title not in existing
                and title not in added
                and title not in joined
                and not any(title == item for item in added)
            ):
                joined.append(title)
            break
    return added, joined[:3]


def _add_structural_covers(cards, lines, features, add):
    if not cards:
        return
    first_rows = lines.get(1, [])
    second_rows = lines.get(2, [])
    first_kind = features[0].get("kind") if features else None
    second_blank = (
        features
        and len(features) > 1
        and features[1].get("kind") == "blank"
    ) or not second_rows
    if first_kind == "cover" or (
        0 < len(first_rows) <= 12 and second_blank
    ):
        add(1, "Cover", "layout rule", "cover")
    last = cards[max(cards)]["page"]
    if last > 1 and not lines.get(last):
        add(last, "Back Cover", "layout rule", "cover")


def build_pool(records, features, local, scanned, reads=()):
    from .navigation import excerpt, title_match

    contents, refs, _, folios = scanned
    lines = page_lines(records)
    geometry = page_geometry(records)
    repeat_counts, masthead_pages = _repeated_titles(lines)
    frequency = Counter(
        key
        for rows in lines.values()
        for key in {heading_key(row.text) for row in rows}
    )
    cards = {
        n: dict(
            page=n,
            folio=folios.get(n),
            kind=features[n - 1].get("kind"),
            candidates=[],
            neighbors=[p for p in (n - 1, n + 1) if p in lines],
        )
        for n in lines
    }
    nodes = {}
    audit = []

    def add(n, title, source, role="section", y=None, evidence=None):
        title = excerpt(title)
        key = (n, title_key(title))
        if not key[1] or CAPTION.match(title) and source != "title-block crop":
            audit.append(
                dict(page=n, title=title, status="rejected", reason="caption_or_empty")
            )
            return
        if key in nodes:
            node = nodes[key]
            if source not in node["sources"]:
                node["sources"].append(source)
            if evidence and evidence not in node["evidence"]:
                node["evidence"].append(evidence)
            if role in {"group", "cover", "contents"} and node["role"] not in {
                "group",
                "cover",
                "contents",
            }:
                node["role"] = role
            audit.append(
                dict(page=n, title=title, status="rejected", reason="deduplicated")
            )
            return
        measured = _geometry_for(title, geometry.get(n, ()))
        node = dict(
            id=f"C{len(nodes) + 1}",
            title=title,
            role=role,
            y=round(y, 3) if isinstance(y, (int, float)) else (
                round(measured["y"], 3) if measured else None
            ),
            sources=[source],
            evidence=[evidence] if evidence else [],
            page=n,
        )
        if measured:
            node["h"] = round(measured["h"], 4)
            node["cx"] = round(measured["cx"], 3)
        if "OCR cue" in node["sources"] and role == "section" and _body_heading(
            title,
            lines.get(n, ()),
            node.get("y"),
            node.get("h"),
            repeat_counts,
            n in masthead_pages,
        ):
            node["body_heading"] = True
        if role == "caption" and _figure_title(title):
            node["figure_title"] = True
        if role not in ("cover", "local") and _front_matter_title(title):
            node["front_matter"] = True
        nodes[key] = node
        cards[n]["candidates"].append(node)

    for depth, title, n in local:
        add(n, title, "local anchor", evidence={"depth": depth})
    _add_structural_covers(cards, lines, features, add)
    for item in numbered_openers(lines):
        add(item.page, item.title, "OCR cue", evidence={"numbered_heading": True})
    for (_, title, n), children, proof in group_links(lines, reads, features):
        add(n, title, "group rule", "group", evidence=proof)
        parent = nodes.get((n, title_key(excerpt(title))))
        for _, child, page in children:
            add(
                page,
                child,
                "group rule",
                evidence={**proof, "parent_id": parent["id"] if parent else None},
            )
    for n, rows in lines.items():
        cues = page_cues(rows, frequency)
        cue_titles = set(dict.fromkeys(text for _, text in cues))
        for y, title in cues:
            add(n, title, "OCR cue", y=y)
        added, joined = _ocr_heading_candidates(rows, frequency, cue_titles)
        for title in [*added, *joined]:
            add(n, title, "OCR cue")
        for y, title in _caption_candidates(rows, cue_titles | set(added) | set(joined)):
            add(n, title, "OCR cue", "caption", y=y)
        if marker := contents.get(n):
            add(n, marker, "TOC row", "contents")
    for source_page, title, printed, _ in refs:
        for n, number in folios.items():
            if (
                n != source_page
                and number == printed
                and any(title_match(title, line.text, True) for line in lines[n])
            ):
                add(n, title, "TOC row", evidence={"contents_page": source_page})
    linked_words = defaultdict(list)
    sheet_pages = read_title_block_sheets(reads) if reads else {}
    read_words = defaultdict(list)
    for read in reads:
        if read.page in cards and read.text.strip():
            read_words[read.page].extend(
                _title_words(title) for title in read_candidates(read.text)
            )
    if reads and contents:
        for title, number, source_page in toc_numbered_rows(records, contents):
            target = _title_words(title)
            by_sheet = {
                n for n, numbers in sheet_pages.items() if number in numbers
            }
            by_read = {
                n
                for n, wordlists in read_words.items()
                if any(words == target for words in wordlists)
            }
            # A printed sheet number is decisive; otherwise accept a unique
            # read-title match so a misread sheet digit does not lose the row.
            targets = by_sheet if by_sheet else by_read if len(by_read) == 1 else set()
            for n in targets:
                if n in cards and n != source_page:
                    add(
                        n,
                        title,
                        "TOC row",
                        evidence={"contents_page": source_page, "sheet": number},
                    )
                    linked_words[n].append(target)
    for read in reads:
        if read.page in cards and read.text.strip():
            for title in read_candidates(read.text):
                words = _title_words(title)
                if any(
                    words and not (words - expected)
                    for expected in linked_words.get(read.page, ())
                ):
                    continue
                add(
                    read.page,
                    title,
                    read.source,
                    evidence={"crop_id": read.crop_id},
                )
    # A page with several clean all-caps headings is usually a schematic or
    # sidebar layout rather than a sequence of automatic section starts.
    for card in cards.values():
        marked = [
            candidate
            for candidate in card["candidates"]
            if candidate.get("body_heading")
        ]
        if len(marked) > 1:
            for candidate in marked:
                candidate.pop("body_heading", None)
    return list(cards.values()), audit


def structure_candidates(cards, features):
    """Find evidence of navigation structure, separate from plausible OCR labels."""
    result = {}
    for card in cards:
        kind = card.get("kind")
        sheet = features[card["page"] - 1].get("sheet")
        for candidate in card["candidates"]:
            if candidate["role"] not in {"section", "group"} or candidate.get("front_matter"):
                continue
            sources = candidate["sources"]
            evidence = candidate.get("evidence", ())
            if "group rule" in sources:
                basis = "drawing group"
            elif any(isinstance(proof, dict) and proof.get("contents_page") for proof in evidence):
                basis = "indexed destination"
            elif any(isinstance(proof, dict) and proof.get("numbered_heading") for proof in evidence):
                basis = "numbered heading series"
            elif sheet is not None and candidate.get("h") and kind != "cover":
                basis = "numbered sheet"
            elif kind in {None, "text", "uncertain"} and (
                candidate.get("body_heading")
                or (
                    candidate.get("y") is not None
                    and candidate["y"] <= 0.30
                    and candidate.get("h", 0) >= 0.016
                )
            ):
                basis = "section heading"
            else:
                continue
            result[candidate["id"]] = dict(candidate, structure=basis)
    return result


def supports_outline(candidates):
    """An isolated display heading or sheet label does not establish an outline."""
    candidates = list(candidates)
    return any(
        item.get("structure") in {"drawing group", "indexed destination", "numbered heading series"}
        for item in candidates
    ) or (
        len({item["page"] for item in candidates}) >= 2
        and len({title_key(item["title"]) for item in candidates}) >= 2
    )


def estimated_tokens(text):
    return (len(text.encode("utf8")) + 2) // 3


def _is_drawing_like(rows, feature):
    if feature.get("kind") == "drawing":
        return True
    if any(SHEET.fullmatch(clean_text(line.text)) for line in rows):
        return True
    if any(DRAWING.fullmatch(clean_text(line.text)) for line in rows):
        return True
    return bool(rows) and not prose_page(rows) and len(rows) <= 80


def inspection_targets(records, features, cards, limit=8):
    """Prioritize unresolved indexed sheets, then sparse non-blank pages.

    The second item is True when the page should be read from its drawing
    title block instead of the top heading band.
    """
    from .bookmark_drawings import drawing_plan

    pending = {}
    if plan := drawing_plan(records, features):
        for _, _, reliable, choices in plan[1]:
            if not reliable:
                pending.update(dict.fromkeys(choices))
    sparse = sorted(
        (
            card
            for card in cards
            if card["kind"] != "blank"
            and card["page"] in page_lines(records)
            and len(records[card["page"] - 1].get("lines", ())) > 0
        ),
        key=lambda card: (
            bool(card["candidates"]),
            len(card["candidates"]),
            card["page"],
        ),
    )
    pending_pages = list(pending)
    limit = max(limit, len(pending_pages)) if len(pending_pages) <= 16 else limit
    pages = dict.fromkeys([*pending_pages, *(card["page"] for card in sparse)])
    result = []
    for page in list(pages)[:limit]:
        rows = lines_for(records[page - 1])
        feature = features[page - 1] if page <= len(features) else {}
        title_block = page in pending or _is_drawing_like(rows, feature)
        result.append((page, title_block))
    return result


def _candidate_rank(node):
    """Prefer structural entries and complete printed headings over prose labels."""
    title = node.get("title", "")
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", title)
    letters = [char for char in title if char.isalpha()]
    upper = sum(char.isupper() for char in letters) / max(1, len(letters))
    lower = sum(word.islower() for word in words) / max(1, len(words))
    source = max(
        (SOURCE_RANK.get(item, 0) for item in node.get("sources", ())),
        default=0,
    )
    score = 3 * source + (12 if source >= 4 else 0)
    score += {
        "group": 20,
        "cover": 20,
        "contents": 20,
        "caption": 6,
    }.get(node.get("role"), 4)
    if upper >= 0.85 and words:
        score += 11
    elif upper >= 0.6:
        score += 4
    elif words and words[0][0].isupper() and lower <= 0.5:
        score += 2
    if title and title[0].islower():
        score -= 10
    if title.endswith((".", ",", ";", ":", "-")):
        score -= 7
    if len(words) > 10:
        score -= 9
    if lower > 0.55:
        score -= 9
    if title.startswith("("):
        score -= 5
    if sum(char.isdigit() for char in title) > 0.3 * max(1, len(title)):
        score -= 4
    if upper >= 0.85 and 2 <= len(words) <= 9:
        score += min(len(title), 60) / 12
    if len(words) == 1 and not (upper >= 0.85 and len(title) >= 4):
        if not (title[:1].isupper() and len(title) >= 6):
            score -= 2
    if node.get("role") == "caption" and not (upper >= 0.85 and len(words) >= 3):
        score -= 3
    if node.get("body_heading"):
        score += 30
    if node.get("front_matter"):
        score += 16
    y = node.get("y")
    height = node.get("h")
    if isinstance(height, (int, float)):
        if height >= 0.022:
            score += 10
        elif height >= 0.018:
            score += 5
    if (
        isinstance(y, (int, float))
        and y <= 0.2
        and isinstance(height, (int, float))
        and height >= 0.018
        and 1 <= len(words) <= 8
    ):
        score += 4
    return (
        -score,
        y if isinstance(y, (int, float)) else 0.5,
        len(title),
        node.get("id", ""),
    )


def pack_chooser(cards, limit=4000, calls=32, per_page=None):
    """Pack ranked candidates nested under page cards within a call budget.

    Returns ``(prompt, flat_entries)`` pairs for compatibility with the
    evidence report; the prompt itself repeats page metadata only once.
    """
    def render(items):
        return (
            CHOOSER
            + "\n"
            + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        )

    def flat(items):
        return [
            {key: value for key, value in card.items() if key != "candidates"}
            | {"candidate": candidate}
            for card in items
            for candidate in card["candidates"]
        ]

    messages, batch = [], []

    def flush():
        nonlocal batch
        if batch:
            messages.append((render(batch), flat(batch)))
            batch = []

    for card in cards:
        candidates = sorted(card["candidates"], key=_candidate_rank)
        if per_page is not None:
            candidates = candidates[:per_page]
        if not candidates:
            continue
        metadata = {key: value for key, value in card.items() if key != "candidates"}
        page_card = dict(metadata, candidates=candidates)
        single = render([page_card])
        if estimated_tokens(single) > limit:
            for candidate in candidates:
                card_one = dict(metadata, candidates=[candidate])
                if batch and estimated_tokens(render([*batch, card_one])) > limit:
                    flush()
                if len(messages) >= calls:
                    return messages
                if estimated_tokens(render([card_one])) <= limit:
                    batch.append(card_one)
            continue
        if batch and estimated_tokens(render([*batch, page_card])) > limit:
            flush()
        if len(messages) >= calls:
            return messages
        batch.append(page_card)
    if len(messages) < calls:
        flush()
    return messages
