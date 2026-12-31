"""Shared OCR cue helpers for deterministic bookmark recovery."""

import re
from collections import defaultdict
from dataclasses import dataclass

from .smart import heading_key


CAPTION = re.compile(r"(?i)^(?:fig(?:ure)?\.?\s*\d|see\b|note[:.]|warning[:.]|caution[:.])")
CONTINUED = re.compile(r"(?i)\b(?:continued|cont[.'’]\s*d)\b")
LABEL_ONLY = {"handle off", "release", "emergency", "application", "lap", "open", "closed", "stop", "on", "off"}
CHAPTER = re.compile(r"(?i)^(?:chapter|section|part)\s+(?:\d+[a-z]?|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\b")
NUMBER_WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBERED = re.compile(rf"(?i)(chapter|section)\s+(?:(\d{{1,4}})([a-z]?)|({'|'.join(NUMBER_WORDS)}))\s*[.:]?")


@dataclass(frozen=True)
class Landmark:
    page: int
    role: str
    heading: str
    title: str


def page_cues(lines, frequency):
    """Surface title-like lines by shape, position and repetition on all parts of a page."""
    ranked = []
    for i, line in enumerate(lines):
        text = line.text.strip()
        key = heading_key(text)
        if (
            not 0.024 < line.y < 0.96 or not 5 <= len(text) <= 128
            or len(re.findall(r"[A-Za-z]{2,}", text)) < 2
            or CAPTION.match(text) or frequency[key] >= 4 and not CHAPTER.match(text)
        ):
            continue
        centered = abs((line.x + line.right) / 2 - 0.5) < 0.12
        spaced = i == 0 or line.y - lines[i - 1].y >= 0.018
        heading = text.isupper() or text.istitle()
        marker = bool(CHAPTER.match(text) or re.search(
            r"(?i)\b(?:contents|piece list|parts list|index to|sheet\s*(?:no\.?\s*)?\d+|release notice)\b", text
        ))
        rank = 4 * marker + 2 * heading + centered + spaced + (line.y < 0.20) - (len(text.split()) >= 13)
        ranked.append((-rank, line.y, line.x, text))
    return [(round(y, 2), text) for _, y, _, text in sorted(ranked)[:12]]


def numbered_openers(lines):
    """Confirm a printed series of isolated chapter or section mastheads and titles."""
    series = defaultdict(list)
    for page, printed in lines.items():
        for i, line in enumerate(printed):
            if line.y >= 0.22:
                break
            match = NUMBERED.fullmatch(line.text)
            if not match:
                continue
            title = next((other.text for other in printed[i + 1:] if (
                0.012 <= other.y - line.y <= 0.053
                and abs(other.x + other.right - line.x - line.right) < 0.15
                and 5 <= len(other.text) <= 105 and not other.text.endswith((".", ",", ";"))
                and not CAPTION.match(other.text) and not CONTINUED.search(other.text)
                and heading_key(other.text) not in LABEL_ONLY
            )), None)
            if title:
                group, digits, suffix, word = match.groups()
                number = int(digits) if digits else NUMBER_WORDS.index(word.lower()) + 1
                series[(group.lower(), (suffix or "").lower())].append(
                    (number, Landmark(page, "section", title, f"{line.text.rstrip('.:')} - {title}"))
                )

    result = []
    for entries in series.values():
        numbers = [number for number, _ in entries]
        if numbers != sorted(set(numbers)):
            continue
        if sum(b == a + 1 for a, b in zip(numbers, numbers[1:])) >= 2:
            result.extend(item for _, item in entries)
    return result
