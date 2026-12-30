"""Find bookmark destinations from contents rows and the layout of printed pages."""

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

from .indexed_navigation import lines_for
from .smart import heading_key


CONTENTS = re.compile(
    r"^(?:(?:general )?(?:table of )?contents?(?: cont(?:inued| d)?)?|index to .+)$"
)
SECTION = re.compile(r"^section ([a-z]|[ivxlcdm]+|\d{1,2})$")
PLATE = re.compile(
    r"(?i)^(?:p[l1][a-z]{2,4}\s*(?:no[.,]?\s*)?|f[i1]g(?:s|ure)?[.\s]+)\s*\d"
)
MAIN = re.compile(
    r"^(?:instructions? (?:on|to|for)\b|parts of (?:the )?equipment$|description of (?:the )?parts$"
    r"|operation of (?:the )?equipment$|introduction$|purpose$|general repairs$|schedule of\b"
    r"|rules for operating\b|inspection maintenance and lubrication$|practical car tests$"
    r"|hints to (?:car )?operators$)"
)


@lru_cache(maxsize=8192)
def key(text):
    text = re.sub(r"^\s*(?:\d{1,2}|[a-z])\s*[.)]\s+", "", text)
    norm = heading_key(text.replace("&", " and "))
    norm = re.sub(r"^type (?=[a-z]{1,2} control$)", "", norm)
    return norm


def clean(text):
    return " ".join(text.split()).strip(" .:;_-")


def mostly_upper(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters and sum(c.isupper() for c in letters) >= len(letters) * 0.92)


def similar(a, b, partial=False):
    a_key, b_key = key(a), key(b)
    a, b = a_key.replace(" ", ""), b_key.replace(" ", "")
    if not a or not b:
        return False
    if a == b:
        return True
    if partial and len(a) >= 5 and b.endswith(a) and len(b) - len(a) <= 14:
        return True
    if re.match(r"^\d+ ", a_key):
        suffix = a_key.partition(" ")[2].replace(" ", "")
        if len(suffix) >= 15 and b.endswith(suffix):
            return True
    if min(len(a), len(b)) < 9 or abs(len(a) - len(b)) > max(len(a), len(b)) * 0.20:
        return False
    if a[:3] != b[:3] and a[-4:] != b[-4:]:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.89


def labeled_contents(pages):
    """Track the leading contents run and explicitly marked continuation pages."""
    result = []
    for i, lines in enumerate(pages, 1):
        title = next(
            (
                line
                for line in lines
                if line.y < 0.25 and CONTENTS.fullmatch(key(line.text))
            ),
            None,
        )
        continuation = (
            result
            and i == result[-1] + 1
            and any(line.y < 0.24 and key(line.text) == "page" for line in lines)
            and sum(
                line.x > 0.55
                and re.fullmatch(r"[.\s]*\d{1,3}(?:[-–]\d{1,3})?", line.text)
                is not None
                for line in lines
            )
            >= 5
            and len(lines) < 72
        )
        if (title or continuation) and (i <= 12 or result and i == result[-1] + 1):
            result.append(i)
    return result


def printed_number(lines, guess):
    explicit = {
        int(m[1])
        for line in lines
        if line.y < 0.13 or line.y > 0.87
        if (m := re.fullmatch(r"(?i)page\s+(\d{1,3})", line.text))
    }
    if len(explicit) == 1:
        return next(iter(explicit))
    possible = {
        int(m[1])
        for line in lines
        if (
            line.y < 0.10
            and (line.x < 0.15 or line.x > 0.70)
            or line.y < 0.18
            and 0.41 < (line.x + line.right) / 2 < 0.59
            and line.right - line.x < 0.10
            or line.y >= 0.87
        )
        and (m := re.fullmatch(r"[\s–-]*(\d{1,3})[\s–-]*", line.text))
    }
    if len(possible) == 1:
        return next(iter(possible))
    return guess if guess in possible else None


@dataclass
class ContentsRow:
    source: int
    title: str
    x: float
    y: float
    number: int | None
    leader: bool


def table_rows(pages, table):
    result = []
    for n in table:
        lines = pages[n - 1]
        top = min(
            (
                line.y
                for line in lines
                if line.y < 0.25 and CONTENTS.fullmatch(key(line.text))
            ),
            default=0.075,
        )
        numbers = [
            (line, int(m[1]))
            for line in lines
            if line.y > top + 0.018
            and line.x > 0.60
            and (m := re.fullmatch(r"[.\s]*(\d{1,3})(?:\s*[-–]\s*\d{1,3})?", line.text))
        ]
        for line in lines:
            if not top + 0.016 < line.y < 0.875 or not 0.04 < line.x < 0.63:
                continue
            trailing = re.fullmatch(r"(.{4,100}?)[.·… ]{3,}(\d{1,3})", line.text)
            title = clean(trailing[1] if trailing else line.text)
            if (
                len(title) > 105
                or sum(c.isalpha() for c in title) < 4
                or title.endswith("/")
            ):
                continue
            near = min(
                (
                    (abs(line.y - num.y), v)
                    for num, v in numbers
                    if num.x - line.right >= -0.008
                ),
                default=(1, None),
            )
            printed = (
                int(trailing[2]) if trailing else near[1] if near[0] <= 0.009 else None
            )
            result.append(
                ContentsRow(
                    n, title, line.x, line.y, printed, bool(trailing or printed)
                )
            )
    return result


def source_titles(lines):
    titles = [
        line
        for line in lines
        if 0.03 <= line.y <= 0.87 and len(key(line.text)) >= 4 and len(line.text) < 125
    ]
    combined = []
    for a, b in zip(titles, titles[1:]):
        if (
            a.text.isupper()
            and b.text.isupper()
            and 0 < b.y - a.y < 0.030
            and abs((a.x + a.right) / 2 - (b.x + b.right) / 2) < 0.09
            and 12 <= len(a.text) < 68
            and len(a.text + b.text) < 120
        ):
            combined.append(
                type(a)(f"{a.text} {b.text}", min(a.x, b.x), max(a.right, b.right), a.y)
            )
    return titles + combined


def section_mastheads(pages, first):
    """Find an excerpt's printed section and its page-one opening."""
    occurrences = {}
    for i in range(first, len(pages) + 1):
        lines = pages[i - 1]
        code = next(
            (
                m[1]
                for line in lines
                if line.y < 0.1 and (m := SECTION.fullmatch(key(line.text)))
            ),
            None,
        )
        if not code or not any(
            line.y < 0.13 and re.fullmatch(r"(?i)page\s*\d+", line.text)
            for line in lines
        ):
            continue
        occurrences.setdefault(code, []).append(i)
    return [
        (code, pages[marked[0] - 1], marked)
        for code, marked in occurrences.items()
        if len(marked) >= 6 and printed_number(pages[marked[0] - 1], None) == 1
    ]


def excerpt_outline(pages, table, rows):
    sections = section_mastheads(pages, table[-1] + 1)
    if not sections:
        return []
    output = [[1, "Contents", table[0]]]
    for code, opening, marked in sections:
        marker = next(
            (
                row
                for row in rows
                if re.search(rf"\bsection\s+{re.escape(code)}\b", row.title, re.I)
            ),
            None,
        )
        if marker is None:
            continue
        label = clean(
            re.sub(
                r"\s+(?:section\s*)?\(section [^)]+\).*", "", marker.title, flags=re.I
            )
        )
        if not label:
            label = next(
                (
                    clean(line.text)
                    for line in opening
                    if line.y < 0.07 and 0.28 < line.x < 0.60 and line.text.isupper()
                ),
                "",
            )
        if not label:
            continue
        output.append([1, f"{label} (Section {code.upper()})", marked[0]])
        seen = set()
        for n in range(marked[0], marked[-1] + 1):
            raw = pages[n - 1]
            printed = printed_number(raw, None)
            if n not in marked and printed != n - marked[0] + 1:
                continue
            for line in pages[n - 1]:
                if not (
                    0.055 <= line.y < 0.36
                    and 0.20 < line.x < 0.63
                    and mostly_upper(line.text)
                ):
                    continue
                title = clean(line.text)
                norm = key(title)
                if (
                    norm in seen
                    or not 4 <= len(norm) <= 130
                    or SECTION.fullmatch(norm)
                    or norm
                    in {
                        key(label),
                        "description",
                        "operation",
                        "maintenance",
                        "function",
                        "adjusting",
                        "assembly",
                    }
                    or re.match(r"(?i)^(?:\(?refer\b|plate\b|page\b|\d+\.)", line.text)
                ):
                    continue
                wrap = [
                    next_line.text
                    for next_line in raw
                    if 0 < next_line.y - line.y < 0.036
                    and 0.20 < next_line.x < 0.63
                    and next_line.text.isupper()
                    and not re.match(r"(?i)^\(?refer\b", next_line.text)
                ]
                if wrap and heading_key(wrap[0]) == "and" and len(wrap) == 2:
                    title = " ".join([title, *wrap])
                # A literal named subsection in the contents or a masthead
                # set apart from the first paragraph is better than a caption.
                index_label = next(
                    (
                        row.title
                        for row in rows
                        if similar(row.title, title)
                        or similar(re.sub(r"^type ", "", row.title, flags=re.I), title)
                    ),
                    None,
                )
                if (
                    not index_label
                    and not (
                        line.y < 0.115
                        and re.fullmatch(r"[A-Z][A-Z -]{3,55}", title)
                        and any(
                            x.y > line.y and x.y < line.y + 0.07 and len(x.text) > 28
                            for x in pages[n - 1]
                        )
                    )
                    and not (
                        wrap
                        and title.endswith(wrap[-1])
                        and len(title) > len(line.text)
                    )
                ):
                    continue
                if line.y > 0.21 and not (index_label and printed is not None):
                    continue
                seen.add(norm)
                output.append([2, title, n])
                break
    return output if len(output) >= 6 else []


def best_row_destination(row, body, offsets, printed, begin, end=None):
    expected = (
        {row.number + offset for offset in offsets} if row.number is not None else set()
    )
    end = min(end or len(body), len(body))

    def matches(numbers):
        hits = []
        for n in numbers:
            for line in body[n - 1]:
                if not similar(row.title, line.text, partial=n in expected):
                    continue
                score = (
                    8 * (n in expected)
                    + 5 * (row.number is not None and printed[n - 1] == row.number)
                    + 4 * (key(row.title) == key(line.text))
                    + 2 * (0.07 <= line.y < 0.53)
                    + 3 * int(line.text.isupper())
                )
                hits.append((score, -n, clean(line.text)))
        return hits

    hits = matches(n for n in expected if begin <= n <= end)
    if not hits:
        hits = matches(range(begin, end + 1))
    if not hits:
        return None
    top = max(hits)
    pages = {n for score, n, _ in hits if score == top[0]}
    if len(pages) > 1 and -top[1] not in expected:
        return None
    return -top[1], top[2]


def standard_contents(pages, features, table, rows):
    if sum(row.number is not None for row in rows) < 6:
        return []
    start = table[-1] + 1
    body = [
        source_titles(lines) if i >= start else [] for i, lines in enumerate(pages, 1)
    ]
    printed = [
        printed_number(page, feature.get("folio"))
        for page, feature in zip(pages, features)
    ]
    shifts = Counter(
        i - n
        for i, n in enumerate(printed, 1)
        if n and i >= start and abs(i - n) < len(pages) / 2
    )
    offsets = {
        offset
        for offset, count in shifts.items()
        if count >= 5 and count >= shifts.most_common(1)[0][1] * 0.48
    }
    if not offsets:
        return []
    left = {
        n: min(
            (row.x for row in rows if row.source == n and row.number is not None),
            default=0.12,
        )
        for n in table
    }
    indent = {}
    for n in table:
        bands = Counter(
            round((row.x - left[n]) * 100) for row in rows if row.source == n
        )
        indent[n] = (
            min(
                (band for band, count in bands.items() if band >= 2 and count >= 3),
                default=3,
            )
            / 100
            + 0.023
        )
    short_numbered = any(
        re.match(r"^\d{1,2}\.\s+", row.title) and row.x - left[row.source] >= 0.007
        for row in rows
    )
    hierarchy = []
    previous = start
    in_group = False
    appendix = None
    pinned = {}
    for i, row in enumerate(rows):
        if row.number is None:
            continue
        confirmed = [
            row.number + shift
            for shift in offsets
            if start <= row.number + shift <= len(pages)
            and any(
                similar(row.title, line.text, partial=True)
                for line in body[row.number + shift - 1]
            )
        ]
        if len(confirmed) == 1:
            pinned[i] = confirmed[0]
    for i, row in enumerate(rows):
        normalized = key(row.title)
        if normalized in {"figures", "illustrations", "list of figures"} or re.match(
            r"^figure \d", normalized
        ):
            break
        if (
            CONTENTS.fullmatch(normalized)
            or normalized == "index"
            or re.match(r"^\d+[ .-]*$", normalized)
        ):
            continue
        limit = next(
            (p for j, p in pinned.items() if j > i and p >= previous), len(body)
        )
        hit = best_row_destination(
            row, body, offsets, printed, max(start, previous - 1), limit
        )
        if hit is None:
            continue
        n, response_title = hit
        if n < previous:
            continue
        if (
            hierarchy
            and hierarchy[-1][2] == n
            and not short_numbered
            and len(key(response_title)) > 12
            and key(hierarchy[-1][1]).endswith(" " + key(response_title))
        ):
            continue
        delta = row.x - left[row.source]
        if MAIN.match(key(response_title)):
            longer = next(
                (
                    clean(line.text)
                    for line in body[n - 1]
                    if key(line.text).startswith(key(response_title) + " ")
                    and len(line.text) < len(response_title) + 30
                ),
                None,
            )
            response_title = longer or response_title
        major = bool(
            MAIN.match(key(response_title))
            or re.fullmatch(r"maintenance|references|appendix [a-z]", normalized)
        )
        if major:
            depth = 1
            in_group = True
        elif short_numbered:
            depth = (
                2
                if in_group and (re.match(r"^\d{1,2}\.\s+", row.title) or delta > 0.033)
                else 1
            )
        else:
            depth = 2 if in_group else 1
        if not short_numbered and delta > indent[row.source] and in_group:
            # The usual heading and subheading are both useful, but nested
            # checklists and individual steps are often too granular.
            continue
        if re.fullmatch(r"appendix [a-z]", normalized):
            appendix = (len(hierarchy), n)
        elif appendix and n == appendix[1] and depth == 2:
            hierarchy[appendix[0]][1] += f" - {response_title}"
            appendix = None
            continue
        elif appendix:
            appendix = None
        hierarchy.append([depth, response_title, n])
        previous = n
    if len(hierarchy) < 6:
        return []
    omitted = {}
    # A wrapped or poorly scanned contents line can vanish entirely. Fill
    # gaps only where a subordinate page masthead is actually visible.
    if any("schedule of" in key(title) for _, title, _ in hierarchy):
        for start_index, (depth, title, first) in enumerate(hierarchy):
            if depth != 1 or not MAIN.match(key(title)):
                continue
            end = next(
                (n for d, _, n in hierarchy[start_index + 1 :] if d == 1 and n > first),
                len(pages) + 1,
            )
            masthead = key(title).removeprefix("schedule of ")
            found = set()
            for n in range(first + 1, end):
                marker = next(
                    (
                        line
                        for line in pages[n - 1]
                        if key(line.text) in {masthead, "general overhauling"}
                    ),
                    None,
                )
                same = [
                    line
                    for line in pages[n - 1]
                    if marker
                    and abs(line.y - marker.y) <= 0.019
                    and line is not marker
                    and line.text.isupper()
                    and 4 < len(key(line.text)) < 62
                    and not PLATE.match(line.text)
                ]
                if not same:
                    continue
                name = clean(same[0].text)
                if key(name) not in found:
                    omitted.setdefault(n, []).append([2, name, n])
                    found.add(key(name))
    for n, candidates in omitted.items():
        for depth, name, page in candidates:
            if not any(
                abs(dest - n) <= 1 and similar(title, name)
                for _, title, dest in hierarchy
            ):
                hierarchy.append([depth, name, page])
    for row in rows:
        if row.number is None or len(key(row.title)) < 18 or not row.leader:
            continue
        for offset in offsets:
            n = row.number + offset
            if not start <= n <= len(pages):
                continue
            text = next(
                (
                    clean(line.text)
                    for line in pages[n - 1]
                    if line.y < 0.35
                    and line.text.isupper()
                    and similar(row.title, line.text, partial=True)
                ),
                None,
            )
            if text and not any(
                dest == n and similar(name, text) for _, name, dest in hierarchy
            ):
                root = max(
                    (p for depth, _, p in hierarchy if depth == 1 and p <= n), default=0
                )
                if root and root != n:
                    hierarchy.append([2, text, n])
    front = (
        [[1, "Cover", 1]] if table[0] > 1 and features[0].get("kind") == "cover" else []
    )
    for n in range(2, table[0]):
        for line in source_titles(pages[n - 1]):
            if key(line.text) in {"foreword", "preface", "purpose"}:
                front.append([1, clean(line.text), n])
                break
    backs = [
        [1, "Index", n]
        for n in range(max(start, len(pages) - 8), len(pages) + 1)
        if any(line.y < 0.3 and key(line.text) == "index" for line in pages[n - 1])
    ]
    first_is_index = any(
        key(line.text).startswith("index to ") for line in pages[table[0] - 1]
    )
    supplements = []
    if first_is_index:
        label = next(
            (i for i, row in enumerate(rows) if key(row.title) == "illustrations"), None
        )
        if label is not None and len(offsets) == 1:
            shift = next(iter(offsets))
            numbered = [
                row.number
                for row in rows[label + 1 :]
                if row.number and row.number + shift > previous
            ]
            if len(numbered) >= 3 and min(numbered) + shift <= len(pages):
                supplements.append([1, "Illustrations", min(numbered) + shift])
        for n in range(previous + 1, len(pages)):
            if not any(
                key(line.text).startswith("part catalog no") for line in pages[n - 1]
            ):
                continue
            heading = next(
                (
                    clean(line.text)
                    for line in pages[n]
                    if 0.1 < line.y < 0.28
                    and line.text.isupper()
                    and 15 < len(line.text) < 85
                ),
                None,
            )
            if heading:
                supplements.append([1, heading, n])
    return [
        *front,
        [1, "Index" if first_is_index else "Table of Contents", table[0]],
        *sorted(hierarchy + supplements, key=lambda row: row[2]),
        *backs,
    ]


def printed_structure(records, features):
    pages = [lines_for(record) for record in records]
    table = labeled_contents(pages)
    if not table:
        return []
    rows = table_rows(pages, table)
    return excerpt_outline(pages, table, rows) or standard_contents(
        pages, features, table, rows
    )


@dataclass(frozen=True)
class Heading:
    page: int
    text: str
    y: float
    kind: str


def spaced(text):
    """Repair common missing spaces at identifier and short connective boundaries."""
    text = re.sub(r"(?<=[\d])(?=[A-Z]{3,})", " ", text)
    text = re.sub(r"\bOF(?=THE\b)", "OF ", text)
    return clean(text)


def centered_lines(lines, spread):
    centers = (0.25, 0.75) if spread else (0.5,)
    for line in lines:
        center = (line.x + line.right) / 2
        text = key(line.text)
        if (
            not 0.07 <= line.y < 0.90
            or not line.text.isupper()
            or not 6 <= len(text) <= 95
            or not any(
                abs(mid - center) < (0.069 if spread else 0.115) for mid in centers
            )
            or not 0.08 < line.right - line.x < (0.40 if spread else 0.75)
            or PLATE.search(line.text)
            or re.fullmatch(r"section (?:[a-z] )+[a-z]", text)
            or re.search(
                r"(?i)^(?:no[.]?\s*\d+\s*$|warning|note\b|see\b|\d+[.)])", line.text
            )
        ):
            continue
        yield line, center


def spread_title(text, follow):
    if re.match(r"(?i)^instructions? on ", text):
        return text
    if re.match(r"(?i)^instructions? to ", text):
        combined = " ".join([text, *follow])
        if "," in text:
            subtitle = combined.partition(",")[2].strip().split(",")[0]
            return text.partition(",")[0] + (f" - {subtitle}" if subtitle else "")
        return combined
    return (
        " ".join([text, *follow]) if text.endswith(("FAILURE", "THE", "FOR")) else text
    )


def heading_survey(records, features):
    """Retain full-document heading candidates without assuming a printed TOC."""
    pages = [lines_for(record) for record in records]
    spread_count = sum(
        record.get("size_pt", [0, 1])[0] > record.get("size_pt", [0, 1])[1] * 1.12
        for record in records
    )
    spread = spread_count >= max(4, len(records) // 3)
    headings = []
    strong = []
    for n, lines in enumerate(pages, 1):
        recognized = list(centered_lines(lines, spread))
        used = set()
        for i, (line, center) in enumerate(recognized):
            if i in used:
                continue
            text = spaced(line.text)
            folded = key(text)
            if not folded:
                continue
            around = [z for z in lines if abs((z.x + z.right) / 2 - center) < 0.22]
            if any(
                0 < line.y - other.y < 0.045
                and other.text.isupper()
                and other.text.endswith("-")
                for other in around
            ):
                continue
            has_figure = any(
                0 < other.y - line.y <= 0.024
                and PLATE.match(other.text)
                and abs((other.x + other.right) / 2 - center) < 0.15
                for other in around
            )
            folio = printed_number(lines, features[n - 1].get("folio"))
            is_caption = (
                line.y > 0.77
                and len(lines) <= 22
                and not has_figure
                and "wiring diagram" not in folded
            )
            follow = [
                (j, next_line.text)
                for j, (next_line, mid) in enumerate(recognized[i + 1 :], i + 1)
                if 0 < next_line.y - line.y < 0.07 and abs(mid - center) < 0.06
            ]
            is_main = bool(MAIN.match(folded) and line.y < 0.42)
            operation = (
                (
                    folded.endswith(("brake operation", "emergency brake application"))
                    or folded.startswith("safety control deadman")
                )
                and text.isupper()
                and len(folded.split()) <= 8
            )
            body = any(
                0.015 < abs(other.y - line.y) < 0.16
                and len(other.text) > 35
                and not other.text.isupper()
                for other in around
            )
            if len(folded) < 11 and not has_figure or is_caption:
                continue
            if spread and follow:
                rendered = spread_title(text, [word for _, word in follow])
                if rendered != text or is_main:
                    used.update(j for j, _ in follow)
                text = rendered
            heading = Heading(
                n,
                text,
                line.y,
                "section" if is_main else "figure-backed" if has_figure else "heading",
            )
            follows_figure = any(
                h.page == n and h.kind == "figure-backed" and line.y - h.y > 0.12
                for h in strong
            )
            if (
                (is_main or operation)
                and n > 1
                and body
                or not spread
                and (has_figure or follows_figure)
                and folio
                and body
            ):
                strong.append(heading)
            prose = sum(
                0.014 < other.y - line.y < 0.19
                and len(other.text.split()) >= 7
                and not other.text.isupper()
                for other in around
            )
            if prose >= 3 or has_figure:
                headings.append(heading)
        for line in lines:
            text = spaced(line.text)
            if (
                spread
                and line.y > 0.80
                and text.isupper()
                and key(text).startswith("wiring diagram")
            ):
                row = Heading(n, text, line.y, "heading")
                headings.append(row)
                strong.append(row)
    return headings, strong, pages, spread


def heading_outline(records, features, selected=()):
    headings, strong, pages, spread = heading_survey(records, features)
    main = [row for row in strong if row.kind == "section"]
    if len(main) < 2:
        return []
    body_start = main[0].page
    entries = {row for row in strong if row.page >= body_start}
    entries.update(row for row in selected if row.page >= body_start)
    if spread:
        for row in headings:
            text = key(row.text)
            if row.page >= body_start and (
                text.startswith("wiring diagram")
                or row.kind == "heading"
                and 0.12 < row.y < 0.76
                and (
                    text.startswith("the ")
                    and len(text.split()) <= 6
                    or text.startswith(
                        ("automatic ", "train operation", "instructions to detect")
                    )
                )
            ):
                entries.add(row)
    outlines = (
        [[1, "Cover", 1]] if features and features[0].get("kind") == "cover" else []
    )
    if not spread:
        for n in range(max(2, body_start - 3), body_start):
            masthead = [
                spaced(line.text)
                for line, _ in centered_lines(pages[n - 1], False)
                if 0.07 < line.y < 0.20
            ]
            if len(masthead) >= 2 and printed_number(pages[n - 1], None) is not None:
                name = " ".join(masthead[:3])
                if len(key(name).replace(" ", "")) >= 27:
                    outlines.append([1, name, n])
                    break
    if body_start in range(3, 6) and any(
        re.search(r"\binstruction pamphlet\b", key(line.text)) for line in pages[1]
    ):
        outlines.append([1, "Title Page", 2])
        outlines.sort(key=lambda row: row[2])
    primary = False
    for row in sorted(entries, key=lambda h: (h.page, h.y, h.text)):
        # Equipment titles within a description often sit directly above a
        # figure cross-reference. The reference itself is never a bookmark.
        if any(n == row.page and similar(title, row.text) for _, title, n in outlines):
            continue
        top = row.kind == "section" and not key(row.text).startswith(
            "instructions to detect"
        )
        outlines.append([2 if primary and not top else 1, row.text, row.page])
        primary |= top
    if spread:
        # Consecutive plate pages have very little prose. In a facing-page
        # scan, the first plate can share the opposite page with body text.
        for j, first in enumerate(main):
            stop = main[j + 1].page if j + 1 < len(main) else len(pages) + 1
            plate_pages = [
                n
                for n in range(first.page + 1, stop)
                if any(PLATE.match(line.text) for line in pages[n - 1])
            ]
            plate = next(
                (
                    n
                    for n in plate_pages
                    if sum(n <= page <= n + 3 for page in plate_pages) >= 2
                    and n < len(pages)
                    and len(pages[n]) < 40
                ),
                None,
            )
            if plate:
                topic = (
                    "Air Brake Plates"
                    if "air brake" in key(first.text)
                    else "Electrical Equipment Plates"
                )
                outlines.append([2, topic, plate])
    else:
        last = main[-1].page
        for n in range(last + 1, len(pages) - 1):
            if (
                len(pages[n - 2]) <= 2
                and sum(
                    any(PLATE.match(line.text) for line in page)
                    for page in pages[n - 1 : n + 5]
                )
                >= 2
                and all(len(page) <= 36 for page in pages[n - 1 : n + 2])
            ):
                outlines.append([1, "Illustration Plates", n])
                break
        photos = []
        for n, record in enumerate(records, 1):
            text = [line["text"].strip() for line in record["lines"]]
            if (
                n > last + 2
                and 2 <= len(text) <= 8
                and (
                    any(
                        re.fullmatch(r"[A-Z]-\d{4,7}(?:-\d{1,2})?", line)
                        for line in text
                    )
                    and any(sum(c.isalpha() for c in line) >= 7 for line in text)
                )
            ):
                photos.append(n)
        if len(photos) >= 4 and photos[3] - photos[0] <= 9:
            outlines.append([1, "Equipment Photographs", photos[0]])
        foldouts = []
        for n, (record, lines) in enumerate(zip(records, pages), 1):
            w, h = record.get("size_pt", [0, 1])
            marker = next(
                (
                    m[1].upper()
                    for line in lines
                    if (m := re.fullmatch(r"plate ([a-z])", key(line.text)))
                ),
                None,
            )
            if n > last and w > 1.16 * h and marker:
                name = next(
                    (
                        clean(line.text)
                        for line in lines
                        if re.fullmatch(
                            r"(?i)(?:[a-z -]+ )?(?:wiring|piping|diagrammatic|schematic)(?: [a-z -]+)? diagram",
                            line.text,
                        )
                    ),
                    "",
                )
                if not name and any(key(line.text) == "diagrammatic" for line in lines):
                    name = (
                        "Diagrammatic Brake Equipment"
                        if any("brake valve" in key(line.text) for line in lines)
                        else "Diagrammatic"
                    )
                foldouts.append(
                    [2, f"Plate {marker}" + (f" - {name}" if name else ""), n]
                )
        if len(foldouts) >= 2:
            outlines.extend([[1, "Foldout Plates", foldouts[0][2]], *foldouts])
            if (
                foldouts[-1][2] == len(pages) - 1
                and len(pages[-1]) <= 5
                and any(
                    key(line.text) in {"trade", "mark", "trademark", "trade mark"}
                    for line in pages[-1]
                )
            ):
                outlines.append([1, "Back Cover", len(pages)])
    return sorted(outlines, key=lambda row: row[2])
