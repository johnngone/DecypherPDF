"""Build an outline from printed procedure indexes and their destination evidence."""

import re
from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from .smart import heading_key


PROCEDURE = re.compile(
    r"^(\d{1,3}\s*[-–]\s*[A-Z0]{1,4})(?=\s|[.:)]|$)[.:)]?\s*(.*)", re.I
)
NUMBERED = re.compile(r"^(\d{1,2}(?:\s*\.\s*\d{1,3}){0,3})([.)]|\s|$)\s*(.*)")
ATTACHMENT = re.compile(r"^attachment\s+(\d{1,2}\s*\.\s*\d{1,3})\b", re.I)
FOLIO = re.compile(r"([A-Z]{0,4}\s*\d{1,4})\s*[-–]\s*(\d{1,3}(?:\.\d)?)", re.I)
CONTINUED = re.compile(r"\b(?:continued|cont['’]?\s*d)\b", re.I)


@dataclass(frozen=True)
class Line:
    text: str
    x: float
    right: float
    y: float


@dataclass(frozen=True)
class Entry:
    source: int
    key: str
    title: str
    folio: tuple[str, int] | None
    parent: str = ""
    scope: str = ""
    label: str = ""
    handle: str = ""


@dataclass(frozen=True)
class Target:
    page: int
    heading: str
    folio: tuple[str, int] | None
    identifier: str
    y: float
    score: int
    verified: bool


def lines_for(record):
    width, height = record.get("size_pt") or (0, 0)
    if not width or not height:
        return []
    lines = []
    for line in record["lines"]:
        quad = line.get("quad")
        text = line["text"].strip()
        if not text or not quad or quad[1][0] <= quad[0][0]:
            continue
        xs, ys = zip(*quad)
        lines.append(
            Line(text, min(xs) / width, max(xs) / width, sum(ys) / (4 * height))
        )
    return sorted(lines, key=lambda line: (line.y, line.x))


def identifier(text, lettered):
    match = (PROCEDURE if lettered else NUMBERED).match(text)
    if not match:
        return None
    if lettered:
        prefix, _, suffix = (
            re.sub(r"\s+", "", match[1].upper()).replace("–", "-").partition("-")
        )
        return f"{prefix}-{suffix.replace('0', 'O')}", match[2]
    key = re.sub(r"\s+", "", match[1])
    if "." not in key and match[2] not in (".", ")"):
        return None
    return key, match[3]


def folio(text):
    match = FOLIO.fullmatch(text.strip(" .·…*"))
    if match:
        return re.sub(r"\s+", "", match[1].upper()), int(match[2].replace(".", ""))
    return None


def footer(lines):
    values = {num for line in lines if line.y >= 0.87 if (num := folio(line.text))}
    return next(iter(values)) if len(values) == 1 else None


def clean_title(lines):
    return " ".join(line.strip(" .·…") for line in lines if line.strip(" .·…"))


def printed_rows(lines, page, lettered):
    """Use the left identifier column and the right folio column, including wraps."""
    anchors = [
        (line, parsed)
        for line in lines
        if 0.045 < line.y < 0.90
        and line.x < 0.37
        and (parsed := identifier(line.text, lettered))
    ]
    result = []
    for i, (anchor, (key, first)) in enumerate(anchors):
        if not lettered and key.count(".") > 2:
            continue
        bottom = (
            min(anchor.y + 0.069, anchors[i + 1][0].y - 0.009)
            if i + 1 < len(anchors)
            else min(anchor.y + 0.055, 0.90)
        )
        references = [
            (line, num)
            for line in lines
            if anchor.y - 0.009 <= line.y <= bottom
            and line.x > 0.65
            and (num := folio(line.text))
            and (not lettered or num[0].isdigit() and num[1] > 0)
        ]
        reference = min(
            references, key=lambda pair: abs(pair[0].y - anchor.y), default=None
        )
        if lettered and reference is None:
            continue
        if lettered and reference:
            prefix, suffix = key.split("-", 1)
            if reference[1][0] != prefix:
                # Correct a noisy identifier digit only when the rest of this
                # page agrees on the same document prefix.
                if (
                    sum(
                        other.split("-")[0] == reference[1][0]
                        for _, (other, _) in anchors
                    )
                    < 2
                ):
                    continue
                key = f"{reference[1][0]}-{suffix}"
        wrap = [
            line
            for line in lines
            if line is not anchor
            and anchor.y - 0.009 <= line.y <= bottom
            and anchor.x + 0.024
            < line.x
            < (reference[0].x - 0.03 if reference else 0.65)
            and folio(line.text) is None
            and (
                reference is None
                and line.y <= anchor.y + 0.009
                or reference is not None
                and line.y <= reference[0].y + 0.017
            )
            and not re.match(
                r'(?i)^(?:["“][RH]["”]\s+inspection|troubleshooting$|make adjustments|same as)',
                line.text,
            )
        ]
        title = clean_title([first, *(line.text for line in wrap)])
        if not re.search(r"[A-Za-z]{3}", title) or len(title) > 150:
            continue
        parent = key.partition("-")[0] if lettered else key.rpartition(".")[0]
        if (
            not lettered
            and "." in key
            and key.endswith(".1")
            and parent not in {row.key for row in result}
        ):
            # A section number occasionally drops out of the index OCR. Its
            # aligned title can still be confirmed against a real divider.
            prev = anchors[i - 1][0].y if i else 0.07
            titles = [
                line.text
                for line in lines
                if prev + 0.018 <= line.y <= anchor.y - 0.014
                and anchor.x - 0.025 <= line.x <= anchor.x + 0.025
                and line.text.isupper()
                and re.search(r"[A-Z]{3}", line.text)
            ]
            if len(titles) == 1:
                result.append(Entry(page, parent, titles[0], None))
        result.append(
            Entry(page, key, title, reference[1] if reference else None, parent)
        )
    return result


def title_strength(title, heading):
    a, b = heading_key(title), heading_key(heading)
    b = re.split(r"\brefer to (?:figures?|pages?)\b", b, maxsplit=1)[0].strip()
    if a and a == b:
        return 3
    if min(len(a), len(b)) < 8:
        return 0
    if a.replace(" ", "") == b.replace(" ", ""):
        return 3
    if (
        len(a.split()) >= 2
        and a in b
        and b.startswith(a)
        and len(b.split()) <= len(a.split()) + 6
    ):
        return 2
    if len(b.split()) >= 3 and a.startswith(b) and len(a.split()) <= len(b.split()) + 6:
        return 2
    return 2 if SequenceMatcher(None, a, b).ratio() >= 0.87 else 0


def adjacent_titles(line, lines, same_row=0.009, wrap=0.026):
    same = [
        text.text
        for text in sorted(lines, key=lambda item: item.x)
        if text.x > line.x + 0.02
        and abs(text.y - line.y) <= same_row
        and folio(text.text) is None
    ]
    extra = next(
        (
            text.text
            for text in lines
            if same_row < text.y - line.y <= wrap
            and line.x + 0.02 < text.x < line.x + 0.21
            and not identifier(text.text, False)
            and not identifier(text.text, True)
        ),
        "",
    )
    return clean_title(same), extra


def destination_lines(lines, lettered):
    results = []
    continuation_rows = [
        line.y for line in lines if line.x < 0.75 and CONTINUED.search(line.text)
    ]
    for line in lines:
        if line.y >= 0.87 or any(abs(y - line.y) < 0.016 for y in continuation_rows):
            continue
        attachment = ATTACHMENT.match(line.text) if not lettered else None
        if attachment and line.y < 0.20:
            results.append((re.sub(r"\s+", "", attachment[1]), line.text, line.y, True))
        parsed = identifier(line.text, lettered)
        if parsed and line.x < 0.55:
            key, title = parsed
            same, extra = adjacent_titles(
                line, lines, same_row=0.016 if lettered else 0.009
            )
            title = title or same
            if title and not CONTINUED.search(title):
                results.append((key, title, line.y, False))
                if extra:
                    results.append((key, clean_title([title, extra]), line.y, False))
        if len(heading_key(line.text).split()) <= 23:
            results.append(("", line.text, line.y, False))
    return results


def article_start(lines, page, printed, prefix):
    if printed != (prefix, 1):
        return None
    for line in lines:
        if line.y >= 0.32:
            break
        match = re.match(r"^(\d{1,3})\s*[-–]\s*(.+)", line.text)
        if match and match[1] == prefix and re.search(r"[A-Za-z]{3}", match[2]):
            return (page, clean_title([match[2]]))
    return None


class IndexedOutline:
    def __init__(self, rows, anchors, choices):
        self.rows = rows
        self.anchors = anchors
        self.choices = choices

    def outline(self, selected=None):
        selected = selected or {}
        linked = {
            key: (parent, title, page) for key, parent, title, page in self.anchors
        }
        for i, row in enumerate(self.rows):
            target = selected.get(i)
            if target is None:
                continue
            prefix = row.key + (" " if "-" in row.key or "." in row.key else ". ")
            parent = row.scope + row.parent if row.parent else ""
            key = row.handle or row.scope + row.key
            linked[key] = (parent, row.label or prefix + row.title, target)

        children = {}
        for key, (parent, title, page) in linked.items():
            children.setdefault(parent, []).append((key, title, page))

        def visit(parent, depth, first, end):
            nodes = sorted(
                (node for node in children.get(parent, ()) if first <= node[2] < end),
                key=lambda node: node[2],
            )
            for i, (key, title, page) in enumerate(nodes):
                yield [depth, title, page]
                next_page = next(
                    (node[2] for node in nodes[i + 1 :] if node[2] > page), end
                )
                yield from visit(key, depth + 1, page, next_page)

        return list(visit("", 1, 1, float("inf")))

    def local(self):
        selected = {}
        for i, (row, options) in enumerate(zip(self.rows, self.choices)):
            if not options or not options[0].verified:
                continue
            best = [target for target in options if target.score == options[0].score]
            if len(best) == 1 or (
                row.folio
                and all(
                    target.folio == row.folio and target.identifier == row.key
                    for target in best
                )
            ):
                selected[i] = best[0].page
        return selected


def rank_targets(row, data, lettered):
    options = []
    offsets = Counter(
        n - printed[1]
        for n, printed, _, _ in data
        if row.folio
        and printed
        and printed[0] == row.folio[0]
        and abs(printed[1] - row.folio[1]) <= 6
    )
    for n, printed, headings, divider in data:
        if n <= row.source:
            continue
        same_folio = row.folio is not None and printed == row.folio
        inferred = (
            printed is None and row.folio is not None and offsets[n - row.folio[1]] >= 2
        )
        if row.folio and printed and printed[0] != row.folio[0]:
            continue
        best = None
        for key, text, y, attachment in headings:
            same_key = key == row.key
            if not same_key and (
                y > 0.38
                and not divider
                and not (lettered and same_folio)
                or lettered
                and not same_folio
            ):
                continue
            strength = title_strength(row.title, text)
            if not (same_key or strength):
                continue
            is_divider = divider and not row.parent and bool(strength)
            if not strength and not (same_key and same_folio):
                continue
            verified = (
                is_divider
                or same_key
                and strength >= 2
                and (not lettered or same_folio or inferred)
                or same_folio
                and (strength >= 2 or attachment and same_key)
            )
            if (
                lettered
                and key
                and not same_key
                and printed == row.folio
                and strength == 3
            ):
                verified = True
            score = (
                int(is_divider) * 20
                + int(same_folio) * 8
                + int(same_key) * 5
                + int(inferred) * 3
                + strength * 2
                + int(verified) * 20
            )
            choice = Target(n, text, printed, key, y, score, verified)
            if best is None or choice.score > best.score:
                best = choice
        if best:
            options.append(best)
    return sorted(options, key=lambda target: (-target.score, target.page))[:4]


def equipment_groups(pages, region, ranked, start, end):
    index_pages = sorted({row.source for row in region})
    if len(index_pages) < 4 or index_pages[-1] - index_pages[0] >= 2 * len(index_pages):
        return []
    candidates = []
    for page in index_pages:
        for line in pages[page - 1]:
            words = heading_key(line.text).split()
            if (
                0.25 < line.x < 0.65
                and 0.19 < line.y < 0.83
                and 1 <= len(words) <= 8
                and len(line.text) >= 7
                and line.text.isupper()
                and not re.match(
                    r"(?i)^(?:do not|refer to|all safety|safety|caution|warning|and|figure)\b",
                    line.text,
                )
            ):
                candidates.append(line.text)
    result = {}
    for title in candidates:
        text = heading_key(title)
        matches = []
        for page in range(max(start, index_pages[-1] + 1), end):
            for line in pages[page - 1]:
                if not (
                    0.13 < line.x < 0.68
                    and 0.12 < line.y < 0.37
                    and line.text.isupper()
                ):
                    continue
                strength = title_strength(title, line.text)
                if not strength and re.fullmatch(
                    rf"job aid {re.escape(text)} chart", heading_key(line.text)
                ):
                    strength = 2
                if (
                    not strength
                    and SequenceMatcher(None, text, heading_key(line.text)).ratio()
                    >= 0.79
                ):
                    strength = 1
                if strength:
                    matches.append((strength, page, line.text))
        if matches:
            strength = max(match[0] for match in matches)
            best = [
                (page, label) for score, page, label in matches if score == strength
            ]
            if len({page for page, _ in best}) == 1:
                page, label = best[0]
                if label.startswith("JOB AID ") or any(
                    options and options[0].page == page and options[0].verified
                    for options in ranked
                ):
                    if page not in result or strength > result[page][0]:
                        result[page] = (strength, clean_title([label]))
    return (
        [(page, title) for page, (_, title) in sorted(result.items())]
        if len(result) >= 3
        else []
    )


def analyze(records, features):
    from .navigation_survey import chapter_starts, inspection_outline

    lines = [lines_for(record) for record in records]
    footer_by_page = [footer(page) for page in lines]
    groups, lettered, index_pages = [], [], {}
    current = []
    last_numbered = 0
    last_lettered = 0
    previous_letters = set()
    for n, page in enumerate(lines, 1):
        keys = {heading_key(line.text) for line in page}
        title = bool(keys & {"contents", "table of contents"})
        explicit_continuation = any(
            key.startswith(("table of contents cont", "contents cont")) for key in keys
        )
        continuation = current and n == last_numbered + 1
        rows = printed_rows(page, n, False) if title or continuation else []
        if sum(row.folio is not None for row in rows) >= 2 and (
            title
            or continuation
            and (
                explicit_continuation
                or {row.folio[0] for row in rows if row.folio}
                <= {row.folio[0] for row in current if row.folio}
            )
        ):
            if title:
                current = []
                groups.append((n, current))
            current.extend(rows)
            last_numbered = n
            index_pages[n] = "Contents" if title else ""
            continue
        page_label = any(re.fullmatch(r"page(?: no| number)?", key) for key in keys)
        if page_label or n == last_lettered + 1:
            rows = printed_rows(page, n, True)
            families = {row.parent for row in rows}
            if len({row.key for row in rows}) >= 2 and (
                page_label or families <= previous_letters
            ):
                lettered.extend(rows)
                index_pages[n] = "Procedure Index"
                previous_letters = families
                last_lettered = n
    if not (groups or lettered):
        return inspection_outline(lines, features)
    rows, anchors, pools = [], [], []
    excluded = set(index_pages) | {
        n
        for n, page in enumerate(lines, 1)
        if any(
            line.y < 0.25
            and heading_key(line.text).startswith(
                ("table of contents cont", "contents cont")
            )
            for line in page
        )
    }
    chapters = chapter_starts(lines, footer_by_page, excluded) if groups else []
    if groups:
        data = destination_data(lines, footer_by_page, excluded, False)
        ends = [page for page, _ in groups[1:]] + [len(lines) + 1]
        for (n, section), end in zip(groups, ends):
            anchors.append((f"index:{n}", "", "Table of Contents", n))
            section_data = [item for item in data if n < item[0] < end]
            unique = {row.key: row for row in reversed(section)}
            section = [
                replace(row, scope=f"section:{n}:") for row in reversed(unique.values())
            ]
            local_chapters = [
                (number, start, title)
                for number, start, title in chapters
                if n < start < end
            ]
            if not local_chapters:
                rows.extend(section)
                pools.extend(rank_targets(row, section_data, False) for row in section)
                continue
            chapter_bounds = [start for _, start, _ in local_chapters[1:]] + [end]
            for (number, start, title), stop in zip(local_chapters, chapter_bounds):
                anchors.append(
                    (f"section:{n}:{number}", "", f"{number}. {title}", start)
                )
                branch = [item for item in section_data if start <= item[0] < stop]
                children = [row for row in section if row.parent == number]
                rows.extend(children)
                pools.extend(rank_targets(row, branch, False) for row in children)
                table_headings = set()
                for page in range(start, stop):
                    raw = lines[page - 1]
                    table = next(
                        (
                            line
                            for line in raw
                            if "indication" in heading_key(line.text)
                            and any(
                                abs(other.y - line.y) < 0.016
                                and "corrective action" in heading_key(other.text)
                                for other in raw
                            )
                        ),
                        None,
                    )
                    if table is None:
                        continue
                    titles = [
                        line.text
                        for line in raw
                        if 0.06 < line.y < table.y - 0.012
                        and 0.18 < line.x < 0.7
                        and re.fullmatch(r"[A-Z][A-Z /,&-]{6,}", line.text)
                        and not CONTINUED.search(line.text)
                    ]
                    if titles and titles[-1] not in table_headings:
                        table_headings.add(titles[-1])
                        anchors.append(
                            (
                                f"table:{page}",
                                f"section:{n}:{number}",
                                clean_title(titles[-1:]),
                                page,
                            )
                        )
    if lettered:
        by_document = {}
        for row in lettered:
            by_document.setdefault(row.parent, []).append(row)
        candidates = {}
        for n, (page, printed) in enumerate(zip(lines, footer_by_page), 1):
            if printed is None or printed[1] != 1:
                continue
            prefix = printed[0]
            region = by_document.get(prefix)
            if region and n < region[0].source:
                if start := article_start(page, n, printed, prefix):
                    candidates.setdefault(prefix, []).append(start)
        starts = {
            prefix: options[0]
            for prefix, options in candidates.items()
            if len(options) == 1
        }
        for prefix, (start, title) in sorted(
            starts.items(), key=lambda item: item[1][0]
        ):
            region = by_document[prefix]
            end = min(
                (n for n, _ in starts.values() if n > start), default=len(lines) + 1
            )
            anchors.extend(
                [
                    (prefix, "", f"{prefix}. {title}", start),
                    (
                        f"index:{prefix}",
                        prefix,
                        "Procedure Index",
                        min(row.source for row in region),
                    ),
                ]
            )
            for n in range(max(1, start - 3), start):
                text = heading_key(
                    " ".join(line.text for line in lines[n - 1] if line.y < 0.35)
                )
                if re.search(rf"\bno {prefix}\b", text) and (
                    "document release notice" in text
                    or all(
                        key in text
                        for key in (
                            "document number",
                            "applicable car class",
                            "distributed by",
                        )
                    )
                ):
                    anchors.append(
                        (
                            f"release:{prefix}",
                            "",
                            f"Document {prefix} Release Notice",
                            n,
                        )
                    )
                    excluded.add(n)
                    break
            data = [
                item
                for item in destination_data(lines, footer_by_page, excluded, True)
                if start < item[0] < end
            ]
            region, ranked = normalize_procedures(region, data)
            groups = equipment_groups(lines, region, ranked, start, end)
            for page, title in groups:
                anchors.append((f"equipment:{page}", prefix, title, page))
            if groups:
                region = [
                    replace(row, parent=f"equipment:{group}")
                    if options
                    and (
                        group := next(
                            (n for n, _ in reversed(groups) if n <= options[0].page),
                            None,
                        )
                    )
                    else row
                    for row, options in zip(region, ranked)
                ]
            rows.extend(region)
            pools.extend(ranked)
    if not rows:
        return (
            IndexedOutline([], anchors, [])
            if chapters
            else inspection_outline(lines, features)
        )
    first_index = min(index_pages)
    if features and features[0].get("kind") == "cover":
        anchors.append(("cover", "", "Cover", 1))
    for n in range(1, chapters[0][1] if chapters else first_index):
        strings = {heading_key(line["text"]) for line in records[n - 1]["lines"]}
        if "preface" in strings and any(
            line.y < 0.22 and heading_key(line.text) == "preface"
            for line in lines[n - 1]
        ):
            anchors.append(("preface", "", "Preface", n))
        if (
            "scheduled maintenance system" in strings
            and {"inspection function", "inspection schedule"} <= strings
        ):
            anchors.append(("schedule", "", "Scheduled Maintenance System Index", n))
        if (
            chapters
            and n not in excluded
            and any(
                line.y < 0.23
                and line.x >= 0.33
                and heading_key(line.text) == "general table of contents"
                for line in lines[n - 1]
            )
        ):
            anchors.append(("general-contents", "", "General Table of Contents", n))
        if chapters and n not in excluded:
            for title in (
                "List of Effective Pages",
                "Foreword",
                "List of Illustrations",
                "List of Abbreviations",
            ):
                key = heading_key(title)
                if not any(anchor[0] == key for anchor in anchors) and any(
                    line.y < 0.23
                    and 0.33 < line.x < 0.7
                    and heading_key(line.text) == key
                    for line in lines[n - 1]
                ):
                    anchors.append((key, "", title, n))
    return IndexedOutline(rows, anchors, pools)


def normalize_procedures(rows, data):
    """Use a matching printed heading to correct OCR on an index identifier."""
    identifiers = {row.key for row in rows}
    normalized, candidates = [], []
    for row in rows:
        options = rank_targets(row, data, True)
        best = options[0] if options else None
        if (
            best
            and best.identifier
            and best.identifier != row.key
            and best.identifier not in identifiers
            and best.folio == row.folio
            and title_strength(row.title, best.heading) >= 2
            and best.identifier.split("-")[0] == row.parent
        ):
            row = replace(row, key=best.identifier)
            identifiers.add(row.key)
            options = rank_targets(row, data, True)
        normalized.append(row)
        candidates.append(options)
    return normalized, candidates


def destination_data(lines, footers, excluded, lettered):
    data = []
    for n, page in enumerate(lines, 1):
        if n in excluded or not page:
            continue
        divider = len(page) <= 8 and all(0.25 < line.y < 0.72 for line in page)
        data.append((n, footers[n - 1], destination_lines(page, lettered), divider))
    return data
