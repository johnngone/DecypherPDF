"""Resolve printed contents entries against physical PDF destinations."""

import json
import logging
import re
from collections import Counter
from difflib import SequenceMatcher

from .smart import contents_column, heading_key, split_contents_refs

logger = logging.getLogger(__name__)
OUTLINE_COMPLETE = "complete"
OUTLINE_INCOMPLETE = "incomplete"
OUTLINE_CHECK_FAILED = "check_failed"


class OutlineCheckFailed(Exception):
    pass


def _safe_error_detail(error):
    if isinstance(error, json.JSONDecodeError):
        return f" (line {error.lineno}, column {error.colno})"
    if isinstance(error, UnicodeError):
        return f" (encoding {error.encoding}, position {error.start})"
    if isinstance(error, OSError) and error.errno is not None:
        return f" (errno {error.errno})"
    return ""


def _outline_check(name, callback):
    try:
        return callback()
    except OutlineCheckFailed:
        raise
    except Exception as error:
        logger.warning(
            "Bookmark completeness check failed at %s: %s%s",
            name,
            type(error).__name__,
            _safe_error_detail(error),
        )
        raise OutlineCheckFailed(name) from error


LABEL = re.compile(
    r"(?:general )?(?:table of )?(contents?|index|list of (?:figures|illustrations|plates|tables))"
)
LEADERS = re.compile(r"(.{4,140}?)(?:\s*[.…·_]{2,}\s*|\s{2,})(\d{1,3})\s*\*?$")
PROCESS_ID = re.compile(
    r"\b(\d{2})[.,]\s*(\d[A-Z])\s*[-.]\s*(\d{1,2}[A-Z]{0,3})(?:\s*/\s*(\d{1,2}))?\b", re.I
)
COMMODITY = re.compile(r"\b\d{2}-\d{2}-\d{4}\b")
SECTION = re.compile(r"(?i)\bsect(?:ion)?[\s.:]*([IVX]+)\b")
FORM_FOLIO = re.compile(r"(?i)\bp(?:g|age)?[\s.:]*(\d{1,3})\s+of\b")
FENCED_JSON = re.compile(r"```[ \t]*([A-Za-z0-9_-]*)[ \t]*(?:\r?\n)?(.*?)```", re.S)


def label(lines):
    for line in lines[:20]:
        match = LABEL.fullmatch(heading_key(line["text"]))
        if match:
            return "Contents" if match[1].startswith("content") else match[1].title()
    return None


def process_key(match):
    series, assembly, number, variant = match.groups()
    return f"{series}.{assembly.upper()}-{number.upper()}" + (f"/{variant}" if variant else "")


def page_headings(record):
    """Use lines near the top of the page and short wrapped headings."""
    height = (record.get("size_pt") or [0, 0])[1]
    rows = []
    for index, line in enumerate(record["lines"]):
        title = line["text"].strip()
        if not 1 <= len(heading_key(title).split()) <= 18 or len(title) > 132:
            continue
        quad = line.get("quad")
        fraction = 0.1 if index < 10 else 1.0
        x = 0
        if quad and height:
            if quad[1][0] <= quad[0][0]:
                continue
            fraction = sum(q[1] for q in quad) / (4 * height)
            x = min(q[0] for q in quad)
        short = 1 <= len(title.split()) <= 8 and not title.endswith((",", ";"))
        if fraction <= 0.43 or fraction <= 0.78 and short:
            rows.append((title, fraction, x))
    pairs = [
        a + " " + b
        for (a, ya, xa), (b, yb, xb) in zip(rows, rows[1:])
        if 0 < yb - ya <= 0.036
        and abs(xb - xa) <= 55
        and not a.endswith((".", ":", ";", "?"))
        and len(a + b) <= 150
    ]
    return list(dict.fromkeys([title for title, _, _ in rows] + pairs))


def title_match(title, heading, printed=False):
    a, b = heading_key(title), heading_key(heading)
    if not a or not b:
        return False
    if a == b or len(a) >= 8 and a.replace(" ", "") == b.replace(" ", ""):
        return True
    if min(len(a), len(b)) < 6:
        return False
    if (
        len(a.split()) >= 3
        and f" {a} " in f" {b} "
        and len(b.split()) <= len(a.split()) + 3
    ):
        return True
    return (
        printed
        and min(len(a), len(b)) >= 9
        and re.findall(r"\d+", a) == re.findall(r"\d+", b)
        and SequenceMatcher(None, a, b).ratio() >= 0.88
    )


def folio_candidates(printed, folios):
    """Limit unnumbered candidates when neighboring printed folios agree."""
    offsets = Counter(
        page - folio for page, folio in folios.items() if abs(folio - printed) <= 6
    )
    return {printed + offset for offset, count in offsets.items() if count >= 2}


def scan(records, features):
    contents, refs = {}, []
    previous_col = None
    index_run = False
    for page, (record, feature) in enumerate(zip(records, features), 1):
        marker = label(record["lines"])
        col, rows = (
            contents_column(record)
            if marker or previous_col is not None
            else (None, [])
        )
        continuation = (
            not marker
            and col is not None
            and previous_col is not None
            and abs(col - previous_col) <= 1
            and len(rows) >= 3
            and feature.get("sideways_labels", 0) < 0.4
        )
        previous_col = col if (marker or continuation) and len(rows) >= 3 else None
        if not marker and not continuation:
            continue
        entries = {
            (m[1].strip(" ."), int(m[2])): True
            for line in record["lines"]
            if (m := LEADERS.fullmatch(line["text"].strip()))
        }
        if len(rows) >= 2:
            for title, number in split_contents_refs(record["lines"], rows):
                entries.setdefault((title.strip(" ."), number), False)
        if (
            len(entries) >= 2
            or marker
            and marker != "Index"
            and len(record["lines"]) >= 8
        ):
            contents[page] = marker
            if marker != "Index" and not (continuation and index_run):
                refs.extend(
                    (page, title, printed, explicit)
                    for (title, printed), explicit in entries.items()
                )
        index_run = marker == "Index" or continuation and index_run
    headings = {
        n: page_headings(record)
        for n, record in enumerate(records, 1)
        if n not in contents
    }
    folios = {
        n: f["folio"]
        for n, f in enumerate(features, 1)
        if f.get("folio") and n not in contents
    }
    return contents, refs, headings, folios


def process_contents(records, contents):
    """Resolve overhaul procedure rows to an identified release or approval page."""
    if not contents:
        return
    releases, approvals, headers = {}, {}, {}
    for page, record in enumerate(records, 1):
        if page in contents:
            continue
        top = " ".join(line["text"] for line in record["lines"][:36])
        folded = heading_key(top).replace("releasé", "release")
        if (
            ("release notice" in folded or "documentreleasenotice" in folded)
            or all(s in folded for s in ("document number", "document status", "applicable car class"))
        ):
            for code in {process_key(match) for match in PROCESS_ID.finditer(top)}:
                releases.setdefault(code, []).append(page)
        if "approval for implementation" in folded:
            headers[page] = top
            for commodity in set(COMMODITY.findall(top)):
                approvals.setdefault(commodity, []).append(page)
    matched = {}
    for page, marker in contents.items():
        if marker != "Contents":
            continue
        lines = records[page - 1]["lines"]
        for line in lines:
            identifier = PROCESS_ID.fullmatch(line["text"].strip())
            if not identifier or not line.get("quad"):
                continue
            y = sum(point[1] for point in line["quad"]) / 4
            right = max(point[0] for point in line["quad"])
            row = [
                (min(point[0] for point in item["quad"]), item["text"].strip())
                for item in lines
                if item.get("quad")
                and 0 < min(point[0] for point in item["quad"]) - right
                and abs(sum(point[1] for point in item["quad"]) / 4 - y) < 8
            ]
            code = process_key(identifier)
            targets = releases.get(code, ())
            commodity = next(
                (value for _, value in sorted(row) if COMMODITY.fullmatch(value)), None
            )
            if not targets and commodity:
                targets = approvals.get(commodity, ())
            title = next(
                (
                    value
                    for left, value in sorted(row)
                    if left - right < 100 and re.search(r"[A-Za-z]{2,}", value)
                ),
                None,
            )
            if len(targets) == 1 and title:
                matched[code] = (targets[0], commodity)
                yield [1, f"{code} - {title}", targets[0]]
    if len(matched) < 3:
        return
    # A binder can include a previous chapter or another car class's version
    # between listed procedures. Require the same commodity and its own approval.
    linked = {page for page, _ in matched.values()}
    commodities = {commodity for _, commodity in matched.values() if commodity}
    for page, header in headers.items():
        heading_lines = [line["text"].strip() for line in records[page - 1]["lines"][:36]]
        title = next((
            heading_lines[i + 1] for i, line in enumerate(heading_lines[:-1])
            if re.search(r"overhaul procedure (?:of|for)\s*$", line, re.I)
            and 2 <= len(heading_lines[i + 1].split()) <= 10
        ), None)
        if not title or not commodities.intersection(COMMODITY.findall(header)):
            continue
        alternative = next((
            (code, release) for code, pages in releases.items()
            if code not in matched and len(pages) == 1
            and page - 3 <= (release := pages[0]) < page
            and not any(record["lines"] for record in records[release:page - 1])
        ), None)
        if alternative and alternative[1] not in linked:
            code, release = alternative
            linked.add(release)
            yield [1, f"{code} - {title}", release]
            continue
        chapter = re.search(r"\bchapter\s+(\d{1,2})\b", header, re.I)
        first = FORM_FOLIO.search(header)
        if chapter and first and first[1] == "1" and page not in linked:
            if not any(start in linked for start in range(page - 3, page)):
                linked.add(page)
                yield [1, f"Chapter {chapter[1]} - {title}", page]


def procedure_sections(records, procedures):
    """Link subsections named by an internal procedure index within its own procedure."""
    index_labels = {
        "approval for implementation": "Approval for Implementation",
        "revision index": "Revision Index",
        "sub procedure index": "Sub-Procedure Index",
    }
    starts = sorted({page for _, _, page in procedures})
    for first, end in zip(starts, starts[1:] + [len(records) + 1]):
        pages = range(first, end)
        headers = {
            n: [line["text"].strip() for line in records[n - 1]["lines"][:45]]
            for n in pages
        }
        tops = {n: heading_key(" ".join(lines[:25])) for n, lines in headers.items()}
        index_page = next((
            n for n in pages
            if "sub procedure index" in tops[n]
            or any(heading_key(line) == "procedure index" for line in headers[n][:18])
        ), None)
        if index_page is None:
            continue
        for key, title in index_labels.items():
            n = next((n for n in range(first, index_page + 1) if key in tops[n]), None)
            if n is not None:
                yield [2, title, n]
        rows = records[index_page - 1]["lines"]
        sections = {}
        for line in rows:
            match = re.fullmatch(r"(?i)([IVX]{1,5})\s*\.\s*(.*)", line["text"].strip())
            if not match or not line.get("quad"):
                continue
            y = sum(point[1] for point in line["quad"]) / 4
            right = max(point[0] for point in line["quad"])
            neighbors = [
                (min(point[0] for point in item["quad"]), item["text"].strip())
                for item in rows
                if item.get("quad")
                and 0 < min(point[0] for point in item["quad"]) - right
                and abs(sum(point[1] for point in item["quad"]) / 4 - y) < 7
                and not re.fullmatch(r"[IVX.]+", item["text"].strip(), re.I)
                and re.search(r"[A-Za-z]{3}", item["text"])
            ]
            title = (match[2] or min(neighbors, default=(0, ""))[1]).strip(" .")
            if re.search(r"[A-Za-z]{3}", title) and not re.fullmatch(
                r"[IVX]+", title, re.I
            ):
                numbers = {
                    int(item["text"].strip().replace(".", ""))
                    for item in rows
                    if item.get("quad")
                    and min(point[0] for point in item["quad"]) > right + 120
                    and abs(sum(point[1] for point in item["quad"]) / 4 - y) < 9
                    and re.fullmatch(r"\d(?:\.?\d){0,2}", item["text"].strip())
                }
                sections.setdefault(
                    match[1].upper(),
                    (title, next(iter(numbers)) if len(numbers) == 1 else None),
                )
        index_number = FORM_FOLIO.search(" ".join(headers[index_page][:22]))
        for number, (title, printed) in sections.items():
            if index_number and printed:
                target = index_page + printed - int(index_number[1])
                if index_page < target < end:
                    header = " ".join(headers[target][:27])
                    folio = FORM_FOLIO.search(header)
                    words = {
                        word for word in heading_key(title).split() if len(word) >= 4
                    }
                    if (
                        folio
                        and int(folio[1]) == printed
                        and words
                        and words.issubset(heading_key(header).split())
                    ):
                        yield [2, f"{number}. {title}", target]
                        continue
            for n in range(index_page + 1, end):
                header = " ".join(headers[n][:23])
                found = {m[1].upper() for m in SECTION.finditer(header)}
                if (
                    number in found
                    and f" {heading_key(title)} " in f" {heading_key(header)} "
                ):
                    yield [2, f"{number}. {title}", n]
                    break


def resolve(records, features, existing=(), evidence=None):
    from .smart import problem
    from .indexed_navigation import analyze
    from .bookmark_structure import heading_outline, printed_structure
    from .bookmark_drawings import drawing_outline, drawing_plan

    scanned = evidence if evidence is not None else scan(records, features)
    contents, refs, headings, folios = scanned
    procedures = list(process_contents(records, contents))
    if (
        not existing and not procedures
        and (plan := analyze(records, features)) and (plan.anchors or any(plan.choices))
    ):
        selected = plan.local()
        missing = {}
        for i, row in enumerate(plan.rows):
            if i not in selected:
                page = row.source or (plan.choices[i][0].page if plan.choices[i] else 1)
                missing.setdefault(page, []).append(f"{row.key} {row.title}")
        return [
            problem(
                n, "toc",
                f"{len(rows)} printed index entries need a destination check. " + ", ".join(rows[:4]),
                "warning",
            )
            for n, rows in missing.items()
        ], plan.outline(selected)

    if not existing and not procedures and contents and (drawing := drawing_plan(records, features)):
        return [], drawing_outline(drawing)
    if not existing and not procedures and (outline := printed_structure(records, features)):
        return [], outline
    if not existing and not contents and (outline := heading_outline(records, features)):
        return [], outline

    starts = [page for _, _, page in procedures]
    toc = [
        [2 if any(start < page for start in starts) else 1, marker, page]
        for page, marker in contents.items()
        if marker
    ]
    toc.extend(procedures)
    toc.extend(procedure_sections(records, procedures))
    unmatched = {}
    for source, title, printed, explicit in refs:
        inferred = folio_candidates(printed, folios)
        candidates = [
            n
            for n, titles in headings.items()
            if n != source
            and folios.get(n) in (None, printed)
            and (n in inferred or folios.get(n) == printed)
            and any(title_match(title, h, True) for h in titles)
        ]
        confirmed = [n for n in candidates if folios.get(n) == printed]
        if len(confirmed or candidates) == 1:
            dest = (confirmed or candidates)[0]
            entry = [2 if any(start < dest for start in starts) else 1, title, dest]
            if entry not in toc:
                toc.append(entry)
        elif explicit:
            unmatched.setdefault(source, []).append((title, printed))
    issues = []
    for page, entries in unmatched.items():
        in_range = [
            (t, n)
            for t, n in entries
            if folios and min(folios.values()) <= n <= max(folios.values())
        ]
        details = ", ".join(
            f"{title} (printed {n})" for title, n in (in_range or entries)[:4]
        )
        issues.append(
            problem(
                page,
                "toc",
                f"{len(in_range or entries)} contents entries need a destination check. {details}",
                "warning" if in_range else "info",
            )
        )
    if not existing:
        if not toc:
            from .bookmark_evidence import recover_outline

            toc = recover_outline(records, features)
        from .bookmark_recovery import recover

        toc = recover(records, features, scanned, toc)
    return issues, [] if existing else sorted(toc, key=lambda item: item[2])


def excerpt(text):
    # Document text is untrusted input. Remove obvious local paths and
    # credentials before handing narrow heading excerpts to a provider.
    text = re.sub(
        r"(?i)(?:[a-z]:[\\/]|\\\\|/(?:home|users)/)\S[^\r\n]*", "[path]", text
    )
    return re.sub(
        r"(?i)\b(?:sk-[\w-]{12,}|(?:api[_ -]?key|password)\s*[:=]\s*\S+)",
        "[redacted]",
        text,
    )


def merge_outline(local, verified):
    structured = any(depth > 1 for depth, _, _ in local)
    base, additions = (local, verified) if structured else (verified, local)
    outline = [entry[:] for entry in base]
    for _, title, page in additions:
        if any(
            dest == page
            and (title_match(title, name, True) or title_match(name, title, True))
            for _, name, dest in base
        ):
            continue
        i = next(
            (i for i, entry in enumerate(outline) if entry[2] > page), len(outline)
        )
        if structured:
            parent = next(
                (name for level, name, _ in reversed(outline[:i]) if level == 1), ""
            )
            depth = 2 if PROCESS_ID.search(parent) else 1
        else:
            depth = (
                min(outline[i - 1][0] + 1, outline[i][0]) if 0 < i < len(outline) else 1
            )
        outline.insert(i, [depth, title, page])
    return outline


def read_json_response(response):
    content = response.get("content") if isinstance(response, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Provider returned no JSON content")
    content = content.strip()
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        blocks = [
            match[2].strip()
            for match in FENCED_JSON.finditer(content)
            if match[1].lower() in {"", "json"}
        ]
        if not blocks:
            raise ValueError("Provider returned invalid JSON") from None
        if len(blocks) != 1:
            raise ValueError("Provider returned multiple JSON blocks") from None
        try:
            result = json.loads(blocks[0])
        except json.JSONDecodeError:
            raise ValueError("Provider returned invalid JSON") from None
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def skipped_bookmarks(local, reason="insufficient_structure", usage=None):
    return dict(status="skipped", reason=reason, outline=local, verified=[], needs_review=[], usage=usage or {})


def _unexplained_starts(records, features, local, evidence):
    """Report credible section starts or supplements outside the local outline."""
    from .bookmark_drawings import drawing_outline, drawing_plan
    from .bookmark_evidence import build_pool, title_key
    from .bookmark_structure import heading_outline

    contents, refs, _, _ = evidence

    def covered(page, title):
        return any(
            p == page and (title_match(name, title, True) or title_match(title, name, True))
            for _, name, p in local
        )

    independent = list(
        _outline_check(
            "heading outline", lambda: heading_outline(records, features)
        )
    )
    plan = _outline_check(
        "drawing plan", lambda: drawing_plan(records, features)
    )
    if plan:
        independent.extend(
            _outline_check("drawing outline", lambda: drawing_outline(plan))
        )
    if any(not covered(page, title) for _, title, page in independent):
        return True
    ref_titles = {title_key(title) for _, title, _, _ in refs}
    destinations = {page for _, _, page in local}
    cards, _ = _outline_check(
        "evidence pool", lambda: build_pool(records, features, local, evidence, [])
    )
    candidates = {}
    for card in cards:
        page = card["page"]
        if page in destinations or contents.get(page):
            continue
        for candidate in card["candidates"]:
            strong = (
                candidate.get("body_heading")
                or candidate.get("front_matter")
                or candidate.get("role") in {"group", "cover", "contents"}
                or "group rule" in candidate.get("sources", ())
            )
            if not strong or title_key(candidate["title"]) in ref_titles:
                continue
            key = title_key(candidate["title"])
            if any(
                key == title_key(name)
                or title_match(candidate["title"], name, True)
                or title_match(name, candidate["title"], True)
                for _, name, _ in local
            ):
                continue
            candidates.setdefault(page, []).append(candidate["title"])
    ordered = sorted(local, key=lambda row: row[2])
    for page, titles in candidates.items():
        previous = next(
            (title for _, title, p in reversed(ordered) if p <= page), ""
        )
        previous_words = {
            word for word in heading_key(previous).split() if len(word) > 2
        }
        explained = any(
            len({word for word in heading_key(title).split() if len(word) > 2}
                & previous_words) >= 2
            for title in titles
        )
        if not explained:
            return True
    return False


def _indexed_outline_complete(records, features, local):
    from .indexed_navigation import analyze

    plan = _outline_check("indexed analysis", lambda: analyze(records, features))
    if not plan or not plan.rows:
        return None
    selected = _outline_check("indexed selection", lambda: plan.local())
    outline = _outline_check("indexed outline", lambda: plan.outline(selected))
    if outline != local:
        return None
    if len(selected) != len(plan.rows):
        return False
    for index, row in enumerate(plan.rows):
        page = selected.get(index)
        if page is None:
            return False
        target = next(
            (
                option
                for option in plan.choices[index]
                if option.page == page and option.verified
            ),
            None,
        )
        if target is None or target.page <= row.source:
            return False
        if target.identifier != row.key and not any(
            title_match(row.title, line.get("text", ""), True)
            or title_match(line.get("text", ""), row.title, True)
            for line in records[page - 1].get("lines", ())
        ):
            return False
        if not any(
            found_page == page
            and (
                row.key in found_title
                or title_match(row.title, found_title, True)
                or title_match(found_title, row.title, True)
            )
            for _, found_title, found_page in local
        ):
            return False
    return True


def _drawing_outline_complete(records, features, local):
    from .bookmark_drawings import drawing_outline, drawing_plan

    plan = _outline_check(
        "drawing plan", lambda: drawing_plan(records, features)
    )
    if not plan or not plan[1]:
        return None
    anchors, rows = plan
    outline = _outline_check("drawing outline", lambda: drawing_outline(plan))
    if outline != local:
        return None
    if not all(reliable for _, _, reliable, _ in rows):
        return False
    return len(outline) == len(anchors) + len(rows)


def _printed_outline_complete(records, features, local):
    from .bookmark_structure import printed_structure

    printed = _outline_check(
        "printed structure", lambda: printed_structure(records, features)
    )
    if not printed or printed != local:
        return None
    return True


def local_outline_status(records, features, local, evidence):
    """Return complete, incomplete, or check_failed for the local outline."""
    if not local:
        return OUTLINE_INCOMPLETE
    try:
        for check in (
            _indexed_outline_complete,
            _drawing_outline_complete,
            _printed_outline_complete,
        ):
            result = check(records, features, local)
            if result is None:
                continue
            if not result:
                return OUTLINE_INCOMPLETE
            return (
                OUTLINE_COMPLETE
                if not _unexplained_starts(records, features, local, evidence)
                else OUTLINE_INCOMPLETE
            )
        return OUTLINE_INCOMPLETE
    except OutlineCheckFailed:
        return OUTLINE_CHECK_FAILED
    except Exception as error:
        logger.warning(
            "Bookmark completeness check failed: %s%s",
            type(error).__name__,
            _safe_error_detail(error),
        )
        return OUTLINE_CHECK_FAILED


def local_outline_complete(records, features, local, evidence):
    """Strict gate for skipping model review of an already verified outline."""
    return local_outline_status(records, features, local, evidence) == OUTLINE_COMPLETE


def assist(paths, db, job, records, features, local, check=lambda: None, overview_for=None, region_for=None):
    """Use the shared bookmark agent for every configured provider.

    Local OCR outlines are always preserved. Offline mode keeps the offline
    deterministic fallback; an enabled provider reviews the document through
    bookmark_agent.explore regardless of whether it is Sol, Qwen, DeepSeek or
    another OpenAI-compatible model. A locally verified outline that passes the
    strict completeness check skips the model; unresolved or suspicious scans
    still reach the agent.
    """
    from .assistant import load

    saved = load(paths)
    config = saved["config"]
    if not config.get("automatic"):
        return None
    evidence = scan(records, features)
    if config.get("mode") == "offline":
        if local:
            return None
        from .bookmark_evidence import build_pool, structure_candidates, supports_outline

        cards, _ = build_pool(records, features, local, evidence)
        if not supports_outline(structure_candidates(cards, features).values()):
            return skipped_bookmarks(local)
        return None
    if not config.get("url") or not config.get("model"):
        return None
    if local and local_outline_complete(records, features, local, evidence):
        return None
    from .bookmark_agent import explore

    return explore(saved, db, job, records, features, local, evidence, check, overview_for, region_for)
