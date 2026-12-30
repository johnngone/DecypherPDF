"""Deterministic bookmark recovery for documents with weak printed structure.

The printed-TOC resolver in :mod:`folderocr.navigation` only understands pages
whose contents table parses cleanly.  Scanned manuals also hide structure in
numbered section openers, repeated sheet headings, two-page spreads with a
printed contents column, and pages that need to be read in a different
orientation.  These helpers assemble those anchors before a model is asked to
choose anything.
"""

import re
from collections import Counter

from .bookmark_drawings import crop_rotations
from .bookmark_visual import numbered_openers, page_cues
from .indexed_navigation import lines_for
from .smart import heading_key, reading_records


PRINTED_ID = re.compile(
    r"(?i)\b(?:chapter|section|sheet|piece list|part catalog|work manual|procedure|"
    r"appendix|list of|table of contents)\b"
)
CONTENTS = re.compile(r"(?:general )?(?:table of )?contents(?: cont d)?")
ENTRY = re.compile(r"^(\d{1,3})(?:\s+(.{4,100}))?$")
ROW_LABEL = re.compile(r"(?i)^(?:chapter|section)\s+[\divxlcdm]+[a-z]?\.?$")
CAPTION = re.compile(r"(?i)^(?:fig(?:ure)?\.?\s*\d|note\b|warning\b|continued\b|see\b)")
FRONT_MATTER = {
    "table of contents",
    "general table of contents",
    "list of illustrations",
    "list of abbreviations",
    "list of effective pages",
    "foreword",
    "acknowledgements",
    "dedication",
    "scope",
}


def roughly_same(a, b):
    from .navigation import title_match

    return title_match(a, b, True) or title_match(b, a, True)


def physical_pages(records, features):
    """OCR lines in reading orientation for every page."""
    turns = crop_rotations(records, range(1, len(records) + 1))
    reading = list(
        reading_records(
            records,
            [
                {
                    "rotation": (-90 * turns[n]) % 360,
                    "size": features[n - 1].get("size", (0, 0)),
                }
                for n in range(1, len(records) + 1)
            ],
        )
    )
    return {n: lines_for(reading[n - 1]) for n in range(1, len(records) + 1)}


def page_map(pages, features, raw_headings, folios, contents):
    """A compact per-page heading map used by the grouping and TOC passes."""
    from . import navigation

    frequency = Counter(
        key for rows in pages.values() for key in {heading_key(line.text) for line in rows}
    )
    mapped = {}
    for n, lines in pages.items():
        cues = page_cues(lines, frequency)
        likely = [
            line
            for line in lines
            if .026 < line.y < .42
            and PRINTED_ID.search(line.text)
            and not navigation.PROCESS_ID.fullmatch(line.text)
            and len(line.text) <= 100
        ]
        headings = dict.fromkeys(
            [
                *(tuple(item) for item in cues[:6]),
                *((round(line.y, 2), line.text) for line in likely[:3]),
            ]
        )
        plain = [
            line
            for line in raw_headings.get(n, ())
            if len(re.findall(r"[A-Za-z]{3,}", line)) >= 2
        ][:5]
        mapped[n] = dict(
            kind=features[n - 1].get("kind"),
            headings=list(headings),
            plain=plain,
            folio=folios.get(n),
            lines=len(lines),
            marker=contents.get(n),
        )
    return mapped


def _merge_outline(local, additions):
    from .navigation import merge_outline

    return merge_outline(local, additions)


def anchor_outline(local, pages, grid, features):
    """Numbered section openers, cover and front-matter headings."""
    additions = []
    numbered = numbered_openers(pages)
    skips = set()
    if numbered and features[0].get("kind") == "cover":
        additions.append([1, "Cover", 1])
    for item in numbered:
        additions.append([1, item.title, item.page])
        skips.update(
            (page, heading_key(name))
            for _, name, page in local
            if page == item.page and roughly_same(name, item.heading)
        )
    if numbered:
        first = min(item.page for item in numbered)
        numbered_pages = {item.page for item in numbered}
        for n in range(1, min(first, 27)):
            for _, text in grid[n]["headings"]:
                key = heading_key(text)
                if key in FRONT_MATTER:
                    if n not in numbered_pages and not any(
                        name.casefold() == key for _, name, _ in additions
                    ):
                        additions.append([1, text.title(), n])
                    break
    if not additions:
        return local
    kept = [row for row in local if (row[2], heading_key(row[1])) not in skips]
    if not kept:
        return sorted(additions, key=lambda row: row[2])
    return _merge_outline(kept, sorted(additions, key=lambda row: row[2]))


def repeated_groups(grid):
    """Groups whose uppercase heading repeats at the top of a denser next page."""
    matches = []
    markers = Counter()
    for n, row in grid.items():
        for key in {heading_key(text) for y, text in row["headings"] if y < .23}:
            markers[key] += 1
        after = grid.get(n + 1)
        if not after or after["lines"] < max(35, 2 * row["lines"]):
            continue
        following = {heading_key(text) for y, text in after["headings"] if y < .24}
        for y, text in row["headings"]:
            key = heading_key(text)
            if (
                y < .23
                and len(key.split()) >= 3
                and text.isupper()
                and key in following
                and not CAPTION.match(text)
            ):
                matches.append((key, [1, text, n]))
                break
    groups = [row for key, row in matches if markers[key] == 2]
    return groups if len(groups) >= 2 else []


def assemble(anchors, additions):
    if not additions:
        return anchors
    when_empty = sorted(additions, key=lambda row: row[2])
    rows = _merge_outline(anchors, additions) if anchors else when_empty
    result = []
    for depth, title, page in rows:
        if any(number == page and roughly_same(name, title) for _, name, number in result):
            continue
        result.append([min(depth, result[-1][0] + 1) if result else 1, title, page])
    return result


def contents_destinations(grid, refs, pages_count):
    """Resolve printed contents rows using a consistent page-to-folio offset."""
    pairs = []
    offsets = Counter()
    seen = set()
    for table, name, printed, _ in refs:
        key = heading_key(name)
        if (
            table > min(25, pages_count // 2)
            or len(key) < 8
            or CAPTION.match(name)
            or (key, printed) in seen
            or key in {"contents", "table of contents", "description"}
        ):
            continue
        seen.add((key, printed))
        found = [
            n
            for n, row in grid.items()
            if n > table
            and any(
                roughly_same(name, value)
                for value in [title for _, title in row["headings"]] + row["plain"]
            )
        ]
        if len(found) == 1:
            offsets[found[0] - printed] += 1
        pairs.append((name, printed, found))
    shifts = {offset for offset, hits in offsets.items() if hits >= 3}
    result = []
    for name, printed, found in pairs:
        choices = [
            page
            for page in found
            if page - printed in shifts or grid[page]["folio"] in {printed, str(printed)}
        ]
        if len(choices) == 1:
            depth = 2 if re.match(r"^\d+\.\d+\s", name) else 1
            result.append([depth, name, choices[0]])
    return sorted(result, key=lambda row: row[2])


def spread_toc(records, features):
    """Contents columns printed on two-page landscape spreads."""
    possible = [
        (i, record)
        for i, record in enumerate(records, 1)
        if record.get("size_pt")
        and record["size_pt"][0] > 1.23 * record["size_pt"][1]
    ]
    if len(possible) < max(4, len(records) // 2):
        return []
    pages = {i: lines_for(record) for i, record in possible}
    observations = {}
    votes = Counter()
    for page, lines in pages.items():
        edges = [
            int(line.text.strip())
            for line in lines
            if .885 <= line.y <= .98
            and (line.x < .22 or line.right > .78)
            and re.fullmatch(r"\d{1,3}", line.text.strip())
        ]
        for printed in set(edges):
            if printed >= 1:
                votes[page - printed // 2] += 1
                observations[printed] = page
    if not votes:
        return []
    offset, hits = votes.most_common(1)[0]
    if hits < 5 or hits < .65 * votes.total():
        return []
    printed = {n: page for n, page in observations.items() if page - n // 2 == offset}
    for index, lines in pages.items():
        if index > min(16, len(records) // 3):
            break
        legend = next(
            (
                line
                for line in lines
                if .034 < line.y < .24 and CONTENTS.fullmatch(heading_key(line.text))
            ),
            None,
        )
        if legend is None:
            continue
        rows = _contents_rows(lines, legend)
        destinations = []
        for number, name in rows:
            expected = printed.get(number, number // 2 + offset)
            if not index <= expected <= len(records):
                continue
            reference = heading_key(name)
            nearby = range(max(index, expected - 1), min(len(records), expected + 1) + 1)
            candidates = [
                n
                for n in nearby
                if any(
                    roughly_same(name, line.text)
                    or len(reference) >= 15 and heading_key(line.text).startswith(reference)
                    for line in pages.get(n, ())
                    if line.y < .78
                )
            ]
            if expected in candidates:
                destinations.append([1, name, expected])
            elif len(candidates) == 1 and number not in printed:
                destinations.append([1, name, candidates[0]])
        if len(destinations) >= 3:
            front = [[1, "Cover", 1]] if features[0].get("kind") == "cover" else []
            for line in lines:
                key = heading_key(line.text)
                opposite = (line.x >= .5) != (legend.x >= .5)
                if opposite and line.y < .22 and key in {"dedication", "preface", "foreword"}:
                    front.append([1, line.text.title(), index])
            return front + sorted(destinations, key=lambda row: row[2])
    return []


def _contents_rows(lines, legend):
    """Pair printed folio numbers with their subject in the legend's column."""
    after = [
        line
        for line in lines
        if line.y > legend.y + .015
        and line.y < .83
        and (line.x >= .51 if legend.x >= .5 else line.x < .49)
    ]
    rows = []
    for line in after:
        match = ENTRY.fullmatch(line.text.strip(" ."))
        if not match:
            continue
        number, embedded = int(match[1]), match[2]
        if number < 1:
            continue
        if embedded and len(heading_key(embedded).split()) >= 2:
            rows.append((line, number, line.x + .019, embedded))
            continue
        neighbors = []
        for other in after:
            if (
                abs(line.y - other.y) <= .012
                and len(heading_key(other.text)) >= 6
                and not ROW_LABEL.fullmatch(other.text)
                and not ENTRY.fullmatch(other.text)
            ):
                if line.right <= other.x and other.x - line.right < .13:
                    neighbors.append((other.x - line.right, other.x, other.text))
                elif other.right <= line.x and line.x - other.right < .13:
                    neighbors.append((line.x - other.right + .025, other.x, other.text))
        if neighbors:
            _, x, title = min(neighbors)
            rows.append((line, number, x, title))
    columns = []
    for row in sorted(rows, key=lambda item: item[0].x):
        if not columns or row[0].x - columns[-1][0][0].x > .035:
            columns.append([])
        columns[-1].append(row)
    result = []
    for column in columns:
        column.sort(key=lambda item: item[0].y)
        numbers = [row[1] for row in column]
        if len(numbers) < 3 or any(a >= b for a, b in zip(numbers, numbers[1:])):
            continue
        for position, (number_line, number, x, title) in enumerate(column):
            stop = column[position + 1][0].y if position + 1 < len(column) else 1
            extension = next(
                (
                    other.text
                    for other in after
                    if abs(x - other.x) < .012
                    and .009 < other.y - number_line.y < .024
                    and other.y < stop - .008
                    and not ROW_LABEL.fullmatch(other.text)
                    and not ENTRY.fullmatch(other.text)
                ),
                "",
            )
            result.append((number, f"{title} {extension}".strip()))
    return result


def recover(records, features, scanned, local):
    """Extend a thin outline with deterministic anchors.

    Runs only when no printed TOC resolved into destinations; a structured
    outline or a resolved contents table is left untouched.
    """
    if not records:
        return local
    contents, refs, raw_headings, folios = scanned
    # Keep a printed outline that already has a real hierarchy or a contents table.
    if len(local) >= 5 and (contents or sum(depth > 1 for depth, _, _ in local) >= 3):
        return local
    pages = physical_pages(records, features)
    grid = page_map(pages, features, raw_headings, folios, contents)
    anchors = anchor_outline(local, pages, grid, features)
    grouped = assemble(anchors, repeated_groups(grid))
    destinations = contents_destinations(grid, refs, len(records))
    outline = assemble(grouped, destinations)
    spread = spread_toc(records, features)
    if spread:
        outline = assemble(outline, spread)
    return outline
