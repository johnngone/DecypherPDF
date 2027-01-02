"""Select one release's notes from the cumulative RELEASE_NOTES.md."""

import re
import sys
from pathlib import Path

HEADING = re.compile(r"^# DecypherPDF (\d+\.\d+\.\d+)\s*$", re.MULTILINE)


def extract(text, tag):
    version = tag.removeprefix("v")
    headings = list(HEADING.finditer(text))
    matches = [
        index for index, heading in enumerate(headings) if heading.group(1) == version
    ]
    if len(matches) != 1:
        raise ValueError(f"RELEASE_NOTES.md must contain one section for {tag}")
    index = matches[0]
    end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
    return text[headings[index].start() : end].strip() + "\n"


def main():
    tag, source, destination = sys.argv[1:4]
    path = Path(source)
    Path(destination).write_text(
        extract(path.read_text(encoding="utf-8"), tag), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
