"""Detect recurring chapter and inspection-sheet boundaries from the page layout."""

import re
from dataclasses import dataclass

from .smart import heading_key


CHAPTER = re.compile(r"^chapter\s*(\d{1,2})?$", re.I)
JOB = re.compile(
    r"\b(W\s*\.?\s*M|I\s*\.?\s*P)\s*[\s.WM]*([0-9OQ]+[.:][0-9OQ]+(?:[.:][0-9OQC]+)?[A-Z]?)",
    re.I,
)
RUNNING = re.compile(
    r"^cars?\s+(?:shops|and shops)\s+(?:work manual|inspection procedures?)"
)
CONTINUED = re.compile(r"\b(?:cont(?:inued|['’.]?\s*d)|conz['’.]?\s*d)\b", re.I)
ACTION = re.compile(r"(?i)^(?:inspect|check|test|clean|adjust|operate)\b")


def chapter_starts(pages, footers, excluded):
    """Use a chapter masthead and confirm its number in the footer or first section."""
    result = []
    for n, page in enumerate(pages, 1):
        if n in excluded:
            continue
        for line in page:
            if line.y > 0.24:
                break
            match = CHAPTER.fullmatch(line.text)
            if not match or not 0.33 < line.x < 0.78:
                continue
            number = match[1] or next(
                (
                    other.text
                    for other in page
                    if -0.015 <= other.x - line.right < 0.10
                    and abs(other.y - line.y) < 0.009
                    and re.fullmatch(r"\d{1,2}", other.text)
                ),
                "",
            )
            if not number:
                continue
            section = re.compile(rf"^{int(number)}\s*\.\s*\d+\b")
            nearby = [
                other
                for other in page
                if line.y + 0.013 <= other.y <= line.y + 0.087 and 0.13 < other.x < 0.82
            ]
            if footers[n - 1] != (number, 1) and not any(
                section.match(other.text) for other in nearby
            ):
                continue
            title = []
            for other in nearby:
                if any(
                    section.match(item.text) and abs(item.y - other.y) < 0.008
                    for item in nearby
                ):
                    break
                if title and other.y - title[-1].y > 0.024:
                    break
                if re.fullmatch(r"[A-Z][A-Z ,/&'-]{4,}", other.text.strip()):
                    title.append(other)
            if title:
                result.append((number, n, " ".join(other.text for other in title)))
                break
    unique = {number for number, _, _ in result}
    if len(unique) != len(result) or len(unique) < 3:
        return []
    return result


def job_key(match):
    marker = heading_key(match[1]).replace(" ", "").upper()
    parts = re.split(r"[.:]", match[2].upper())
    parts = [part.replace("Q", "0").replace("O", "0") for part in parts]
    if len(parts) == 2:
        parts.append("0")
    if parts[-1] == "C":
        parts[-1] = "0"
    return marker + " " + ".".join(parts)


@dataclass(frozen=True)
class Inspection:
    number: int
    code: str
    title: str
    y: float
    continued: bool
    references: set[str]


def inspection_page(number, lines):
    head = [line for line in lines if line.y < 0.30]
    if not any(RUNNING.match(heading_key(line.text)) for line in head):
        return None
    header = next(
        (
            (line, match)
            for line in head
            if line.x >= 0.52
            if (match := JOB.search(line.text))
        ),
        None,
    )
    if header is None:
        return None
    marker, match = header
    code = job_key(match)
    operations = [
        line
        for line in head
        if line.x < 0.34
        and marker.y + 0.018 < line.y
        and re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{1,2}[.:]?", line.text)
    ]
    candidates = [
        line
        for line in head
        if marker.y + 0.016 < line.y < marker.y + 0.092
        and 0.13 <= line.x < 0.68
        and line.right - line.x >= 0.043
        and re.match(r"^[A-Z][A-Za-z0-9 ,&/().:'’+-]+", line.text)
        and not re.match(r"^[A-Z]{2,}\.[A-Z]{2,}\s+[A-Z]{1,2}$", line.text)
        and not re.match(
            r"(?i)^(?:[A-Z][.)]\s|fig(?:ure)?\b|ref\b|use work manual|same as|oper\b|(?:note|caution|warning|safety)[:.]|description\s*$)",
            line.text,
        )
        and (
            len(re.findall(r"[A-Za-z]{3,}", line.text)) >= 2
            or re.fullmatch(r"[A-Za-z]{4,}:", line.text)
            and operations
        )
    ]
    if not candidates:
        return None
    title = candidates[0]
    if code.startswith("WM ") and ACTION.match(title.text) and operations:
        if not operations[0].text.rstrip(".:").endswith(".1"):
            return None
    continued = any(
        CONTINUED.search(line.text)
        for line in head
        if marker.y - 0.015 < line.y < title.y + 0.02
    )
    refs = {
        job_key(ref)
        for line in lines
        if line.y > title.y
        for ref in JOB.finditer(
            re.sub(r"(?i)work manual\s+(?:no\.?\s*)?", "WM ", line.text)
        )
        if job_key(ref).startswith("WM ")
    }
    return Inspection(
        number,
        code,
        " ".join(title.text.split()).strip(" .:;"),
        title.y,
        continued,
        refs,
    )


def inspection_outline(pages, features):
    """Survey collections of job-numbered sheets with no global contents page."""
    from .indexed_navigation import Entry, IndexedOutline, Target, title_strength

    found = [
        item for i, lines in enumerate(pages, 1) if (item := inspection_page(i, lines))
    ]
    if len({item.code for item in found}) < 6 or not any(
        item.code.startswith("IP ") for item in found
    ):
        return None
    anchors = (
        [("cover", "", "Cover", 1)]
        if features and features[0].get("kind") == "cover"
        else []
    )
    rows, choices = [], []
    seen = {}
    parent = None
    previous = None
    for item in found:
        prior_titles = seen.setdefault(item.code, [])
        if (
            previous
            and previous.code == item.code
            and item.number - previous.number <= 2
        ):
            previous.references.update(item.references)
            previous = Inspection(
                item.number,
                previous.code,
                previous.title,
                previous.y,
                previous.continued,
                previous.references,
            )
            continue
        previous = item
        if item.continued or any(
            title_strength(title, item.title) >= 2 for title in prior_titles
        ):
            continue
        prior_titles.append(item.title)
        uid = f"job:{item.number}"
        display = f"{item.code} — {item.title}"
        if item.code.startswith("IP "):
            parent = (uid, item)
            anchors.append((uid, "", display, item.number))
        else:
            parent_id = ""
            if parent and (
                item.code in parent[1].references
                or any(
                    ref.split(".")[0] == item.code.split(".")[0]
                    for ref in parent[1].references
                )
                or item.number - parent[1].number <= 3
                and title_strength(parent[1].title, item.title) >= 2
            ):
                parent_id = parent[0]
            # A work-manual extract can start mid-procedure. The assistant may
            # confirm useful entries that have a job identifier and title here.
            verified = len(heading_key(item.title).split()) >= 3 and not ACTION.match(
                item.title
            )
            rows.append(
                Entry(
                    0, item.code, item.title, None, parent_id, label=display, handle=uid
                )
            )
            choices.append(
                [Target(item.number, item.title, None, item.code, item.y, 10, verified)]
            )
    return IndexedOutline(rows, anchors, choices) if len(anchors) >= 3 else None
