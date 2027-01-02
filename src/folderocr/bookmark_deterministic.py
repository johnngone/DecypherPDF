"""Deterministic bookmark extraction (printed TOC and structural heuristics).

Extracts PDF outline entries ``[level, title, page]`` from OCR page records and
per-page features without an LLM.  The public entry point is ``extract_v2``.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from .smart import heading_key

# ---------------------------------------------------------------------------
# basic text / geometry helpers
# ---------------------------------------------------------------------------
DOTS = re.compile(r"(?:\.\s*){2,}|[.·…_]{3,}")
WS = re.compile(r"\s+")
NUM_ID = re.compile(r"^(\d{1,2}(?:\.\d{1,3})*)[.)]?$")
NUM_ID_TITLE = re.compile(r"^(\d{1,2}(?:\.\d{1,3})*)[.)]?\s+(\S.*)$")
NUM_ID_GLUED = re.compile(r"^(\d{1,2}(?:\.\d{1,3})*)[.)]?\s*([A-Za-z].*)$")
PLAIN_ID = re.compile(r"^(\d{1,2})[.)]$")
COMPOSITE_FOLIO = re.compile(r"^[.\s]*([A-Za-z]{0,4}\s*\d{1,4})\s*[-–]\s*(\d{1,3}(?:\.\d)?)[.\s]*$")
INT_FOLIO = re.compile(r"^[.\s]*(\d{1,3})[.\s]*$")
ROMAN_FOLIO = re.compile(r"^[.\s]*([ivxlcdm]+)[.\s]*$", re.I)


def clean_title(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = DOTS.sub(" ", text)
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("•", " ").replace("●", " ").replace("▪", " ")
    text = WS.sub(" ", text).strip()
    text = text.lstrip(" .,;:·…_-•●▪")
    text = text.strip(" ,;:·…_-•●▪")
    # keep abbreviation dots such as "G.E." or "U.S."; strip sentence-ending dot
    if text.endswith(".") and not re.search(r"(?:^|[\s(])(?:[A-Za-z]\.)+$", text):
        text = text[:-1].strip()
    text = text.strip(" ,;:·…_-•●▪")
    text = re.sub(r"\s+([,.;:?)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    return text.strip()


def strip_leader(text: str) -> str:
    return clean_title(text)


@dataclass(frozen=True)
class Tok:
    text: str
    x0: float
    x1: float
    y: float


@dataclass
class View:
    page: int
    half: int  # 0 left/single, 1 right
    width: float
    height: float
    toks: list[Tok]

    @property
    def is_spread_half(self) -> bool:
        return self.half >= 0 and self.width < 0.99  # marker set by builder


def page_views(records) -> list[list[View]]:
    """Split wide spread records into independent left/right page views."""
    out = []
    for n, rec in enumerate(records, 1):
        w, h = rec.get("size_pt") or (0, 0)
        if not w or not h:
            out.append([])
            continue
        spread = w > 1.22 * h
        raw = []
        for ln in rec["lines"]:
            q = ln.get("quad")
            text = WS.sub(" ", ln["text"]).strip()
            if not q or not text:
                continue
            xs = [pt[0] for pt in q]
            ys = [pt[1] for pt in q]
            x0, x1 = min(xs), max(xs)
            y = sum(ys) / 4
            if q[1][0] <= q[0][0]:
                continue
            raw.append((text, x0, x1, y))
        views = []
        ranges = [(0, w * 0.5, 0), (w * 0.5, w, 1)] if spread else [(0, w, 0)]
        for lo, hi, half in ranges:
            span = hi - lo
            vw = span
            toks = []
            for text, x0, x1, y in raw:
                cx = (x0 + x1) / 2
                if not (lo <= cx < hi):
                    continue
                if spread:
                    # local normalized x inside the half-width page
                    nx0 = max(0.0, (x0 - lo) / span)
                    nx1 = min(1.0, (x1 - lo) / span)
                    vw = span
                else:
                    nx0, nx1, vw = x0 / span, x1 / span, span
                toks.append(Tok(text, nx0, nx1, y / h))
            views.append(View(n, half, vw, h, sorted(toks, key=lambda t: (t.y, t.x0))))
        out.append(views)
    return out


def cluster_rows(toks: Iterable[Tok], tol: float = 0.0055) -> list[list[Tok]]:
    rows: list[list[Tok]] = []
    ys: list[float] = []
    for tok in sorted(toks, key=lambda t: (t.y, t.x0)):
        if rows and abs(tok.y - ys[-1]) <= tol:
            rows[-1].append(tok)
            ys[-1] = sum(t.y for t in rows[-1]) / len(rows[-1])
        else:
            rows.append([tok])
            ys.append(tok.y)
    return [sorted(row, key=lambda t: t.x0) for row in rows]


def row_text(row: Iterable[Tok]) -> str:
    return WS.sub(" ", " ".join(t.text for t in row)).strip()


def is_dots(text: str) -> bool:
    return not re.search(r"[A-Za-z0-9]", text) and bool(re.search(r"[.·…_]", text))


def parse_page_token(text: str):
    t = text.strip()
    if (m := COMPOSITE_FOLIO.fullmatch(t)):
        return ("composite", re.sub(r"\s+", "", m[1]).upper(), int(m[2].replace(".", "")))
    if (m := INT_FOLIO.fullmatch(t)):
        return ("int", int(m[1]))
    if (m := ROMAN_FOLIO.fullmatch(t)):
        return ("roman", m[1].lower())
    return None


# ---------------------------------------------------------------------------
# generic printed TOC parser
# ---------------------------------------------------------------------------
@dataclass
class TocRow:
    source: int          # PDF page where the TOC row appears
    view_half: int
    y: float
    ident: str
    title: str
    folio: tuple | None  # ("int", n) | ("composite", prefix, num) | ("roman", s)
    x_title: float = 0.0
    raw: str = ""

    @property
    def level_hint(self) -> int:
        if self.ident and "." in self.ident:
            return self.ident.count(".") + 1
        if self.ident:
            return 1
        return 0


TOC_HEADER_WORDS = {
    "table of contents", "table of contents continued", "contents", "contents continued",
    "contents cont", "section paragraph title page", "section paragraph", "title page",
    "page", "section", "paragraph", "title", "figure no", "list of illustrations",
    "list of illustrations continued", "list of figures", "list of tables", "list of tables continued",
    "page no", "no", "figure", "figures", "tables", "list of illustrations title page",
    "section title page", "section paragraph page",
}


def _list_page_row_count(view: View, y_min: float) -> int:
    """Count list-like rows below a candidate bare list heading."""
    rows = cluster_rows(
        [t for t in view.toks if y_min <= t.y <= 0.90], tol=0.006
    )
    count = 0
    for row in rows:
        text = row_text(row)
        if len(text) < 4 or not re.search(r"[A-Za-z]{2,}", text):
            continue
        has_page = any(t.x0 > 0.80 and parse_page_token(t.text) for t in row)
        has_leader = bool(re.search(r"(?:[.\u2026]\s*){4,}", text))
        numeric_tokens = sum(
            1
            for t in row
            if re.fullmatch(r"[.\s]*\d{1,4}[.\s]*", t.text.strip())
        )
        if has_leader or (has_page and numeric_tokens <= 2):
            count += 1
    return count


def toc_label(view: View) -> str | None:
    for tok in view.toks:
        if tok.y > 0.27:
            break
        key = heading_key(tok.text)
        if not key:
            continue
        if key in {"contents", "table of contents"}:
            return "contents"
        if key.startswith(("contents cont", "table of contents cont")):
            return "contents-cont"
        if key.startswith(("list of illustrations", "list of figures", "list of tables")):
            return "list"
        # A bare list word in body prose (e.g. "tables") is not a page label.
        # Require a top-margin heading plus actual list rows.
        if (
            key in {"figures", "tables", "illustrations"}
            and tok.y <= 0.14
            and _list_page_row_count(view, tok.y + 0.025) >= 2
        ):
            return "list"
    return None


def looks_like_toc_row(row: list[Tok], view: View) -> bool:
    text = row_text(row)
    if len(text) < 4:
        return False
    # right-hand number token
    has_page = any(t.x0 > 0.55 and parse_page_token(t.text) for t in row)
    has_leader = bool(DOTS.search(text))
    has_ident = any(t.x0 < 0.35 and (NUM_ID.fullmatch(t.text.strip()) or NUM_ID_TITLE.match(t.text.strip()) or PLAIN_ID.fullmatch(t.text.strip())) for t in row)
    # a right-hand page number embedded at end of the row text
    if re.search(r"[.·…_\s]{2,}\d{1,3}$", text):
        has_leader = True
    return has_leader or (has_ident and has_page)


def _page_token_for(tok: Tok):
    t = tok.text.strip()
    if not t or is_dots(t) or tok.x0 < 0.50:
        return None
    parsed = parse_page_token(t)
    if parsed is None and re.fullmatch(r"[Il]\d{1,2}", t):
        parsed = ("int", int("1" + t[1:]))
    return parsed


def parse_toc_view(view: View, source: int) -> list[TocRow]:
    # Separate right-aligned page-number tokens before clustering so vertical
    # skew on scanned TOC pages cannot mix a folio with the neighbouring row.
    left_toks: list[Tok] = []
    page_toks: list[tuple[Tok, tuple]] = []
    for tok in view.toks:
        parsed = _page_token_for(tok)
        if parsed is not None:
            page_toks.append((tok, parsed))
        else:
            left_toks.append(tok)
    rows = cluster_rows([t for t in left_toks if 0.05 <= t.y <= 0.945], tol=0.0065)
    row_ys = [sum(t.y for t in row) / len(row) for row in rows]

    # estimate per-view vertical offset between folio column and title rows
    skew = 0.0
    if rows and page_toks:
        offs = []
        for tok, _ in page_toks:
            j = min(range(len(rows)), key=lambda i: abs(row_ys[i] - tok.y))
            if abs(row_ys[j] - tok.y) <= 0.04:
                offs.append(tok.y - row_ys[j])
        if offs:
            offs.sort()
            skew = offs[len(offs) // 2]
    # globally assign each page token to its nearest row
    pairs = []
    for ti, (tok, parsed) in enumerate(page_toks):
        for ri, ry in enumerate(row_ys):
            d = abs((ry + skew) - tok.y)
            if d <= 0.024:
                pairs.append((d, ti, ri))
    pairs.sort()
    page_for_row: dict[int, tuple] = {}
    used_toks = set()
    for _d, ti, ri in pairs:
        if ti in used_toks or ri in page_for_row:
            continue
        used_toks.add(ti)
        page_for_row[ri] = page_toks[ti][1]

    parsed: list[TocRow] = []
    for ri, row in enumerate(rows):
        text = row_text(row)
        if not text:
            continue
        y = row_ys[ri]
        key = heading_key(text)
        if key in TOC_HEADER_WORDS:
            continue
        # garbage footer lines (sheet footers etc.)
        if re.search(r"(?i)\b(?:doc\s*no|sheet\s+\d+\s+of|revision:|confidential|this document and any information|pce operational user manual)\b", text):
            continue

        embedded_page = page_for_row.get(ri)
        # 1. OCR merged "page next-id" line, e.g. "1 2.0" or "5 2.1"
        if len(row) == 1:
            m = re.fullmatch(r"(\d{1,3})\s+(\d{1,2}(?:\.\d{1,3})*)[.)]?", text.strip())
            if m:
                page_no = int(m[1])
                ident = m[2]
                for prev in reversed(parsed):
                    if prev.source == source and prev.view_half == view.half and prev.folio is None and prev.y > y - 0.05:
                        prev.folio = ("int", page_no)
                        break
                parsed.append(TocRow(source, view.half, y, ident, "", None, 0.15, text))
                continue

        # 2. separate tokens by column
        ident = ""
        title_parts: list[str] = []
        title_x = None
        for tok in row:
            t = tok.text.strip()
            if not t or is_dots(t):
                continue
            if tok.x0 < 0.36 and not ident:
                m = NUM_ID.fullmatch(t)
                if m:
                    ident = m[1]
                    continue
                m = NUM_ID_TITLE.match(t) or (
                    NUM_ID_GLUED.match(t) if re.search(r"[.)]\s*[A-Za-z]|[A-Za-z]$", t[1:]) and tok.x0 < 0.22 else None
                )
                # identifier + title in one token
                if m and tok.x0 < 0.22:
                    ident = m[1]
                    rest = clean_title(m[2])
                    if rest:
                        title_parts.append(rest)
                        title_x = tok.x0
                    continue
                m = PLAIN_ID.fullmatch(t)
                if m and tok.x0 < 0.25:
                    ident = m[1]
                    continue
            if ident and not title_parts and tok.x0 < 0.30 and re.fullmatch(r"\d{1,2}", t):
                # OCR split "3.1. 3 On-board Batteries" into two tokens
                ident = f"{ident}.{t}"
                continue
            # title token: embedded trailing leader+number (e.g. "BACKGROUND ..... 4")
            m = re.match(r"^(.*?)[.·…_\s]{3,}(\d{1,3})\s*$", t)
            if m and tok.x0 < 0.85 and len(clean_title(m[1])) >= 2 and not clean_title(m[1]).isdigit():
                if embedded_page is None:
                    embedded_page = ("int", int(m[2]))
                t = m[1]
            cleaned = clean_title(t)
            if not cleaned:
                continue
            if re.fullmatch(r"[\d\s]+", cleaned):
                # stray number in title column: usually a page number
                if tok.x0 > 0.45 and re.fullmatch(r"\d{1,3}", cleaned):
                    if embedded_page is None:
                        embedded_page = ("int", int(cleaned))
                continue
            if title_x is None:
                title_x = tok.x0
            title_parts.append(cleaned)

        title = clean_title(" ".join(title_parts))
        # drop page-header remnants (running headers / footers mixed in title column)
        if not ident and heading_key(title) in TOC_HEADER_WORDS:
            continue
        if not ident and not title:
            continue
        if re.search(r"(?i)\b(?:doc\s*no|sheet\s+\d+\s+of|revision:|confidential|this document and any information)\b", title):
            continue

        page_val = embedded_page

        # 3. attach continuation/title-only rows or create new row
        prev = parsed[-1] if parsed else None
        same_view = prev is not None and prev.source == source and prev.view_half == view.half
        if not ident:
            if (
                same_view and prev.ident and not prev.title
                and y - prev.y <= 0.035 and title_x is not None and title_x < 0.45
            ):
                prev.title = title
                prev.x_title = title_x
                if page_val is not None and prev.folio is None:
                    prev.folio = page_val
                prev.raw += " | " + text
                continue
            prev_raw_text = prev.raw.split(" | ")[-1].strip() if same_view and prev else ""
            prev_ends_period = bool(re.search(r"(?<!\.)\.\s*$", prev_raw_text))
            prev_ends_leader = bool(re.search(r"[.·…_]{2,}\s*$", prev_raw_text))
            wrapped = (
                same_view and prev.title and prev.folio is None
                and y - prev.y <= 0.032
                and (title_x is not None and abs(title_x - prev.x_title) <= 0.12)
                and page_val is not None
                and (bool(prev.ident) or not prev_ends_period or prev_ends_leader)
            )
            if wrapped:
                prev.title = clean_title(prev.title + " " + title)
                prev.folio = page_val
                prev.raw += " | " + text
                continue
            if not title:
                continue
            new = TocRow(source, view.half, y, "", title, page_val, title_x or 0.0, text)
            parsed.append(new)
            continue

        # ident present
        if (
            same_view and prev is not None and prev.ident and not prev.title
            and y - prev.y <= 0.035 and page_val is None
        ):
            # identifier line immediately followed by title-only line
            prev.ident, prev.title = ident, title
            prev.y = y
            continue
        parsed.append(TocRow(source, view.half, y, ident, title, page_val, title_x or 0.0, text))
    return parsed


def detect_toc_pages(views: list[list[View]]) -> list[tuple[int, int]]:
    """Return (page, half) views that look like printed contents tables."""
    found: list[tuple[int, int]] = []
    front_limit = min(len(views), 12)
    for p_idx in range(1, front_limit + 1):
        for view in views[p_idx - 1]:
            if toc_label(view) in {"contents", "contents-cont"}:
                found.append((p_idx, view.half))
    # continuation pages: directly after a labeled toc, same half, no label
    # (or contents-cont), layout still looks like a table of contents
    changed = True
    while changed and found:
        changed = False
        last_pages = sorted({p for p, _ in found})
        last = last_pages[-1]
        nxt = last + 1
        if nxt > len(views):
            break
        for view in views[nxt - 1]:
            if any(p == nxt and h == view.half for p, h in found):
                continue
            label = toc_label(view)
            if label == "list":
                continue
            rows = parse_toc_view(view, nxt)
            good = [r for r in rows if r.title and r.folio is not None]
            # reject prose pages: many long lowercase lines
            long_lower = sum(
                1 for t in view.toks
                if len(t.text) >= 50 and sum(c.islower() for c in t.text) >= 25
            )
            row_count = max(1, len(cluster_rows(view.toks)))
            if (
                len(good) >= 2
                and len(good) >= 0.35 * row_count
                and label in (None, "contents", "contents-cont")
                and long_lower <= 2
            ):
                found.append((nxt, view.half))
                changed = True
    # unlabeled structured TOC pages: dense rows with
    # left section identifiers and right numeric page column
    if not found:
        for p_idx in range(1, min(len(views), 7) + 1):
            for view in views[p_idx - 1]:
                if toc_label(view) == "list":
                    continue
                rows = cluster_rows(view.toks)
                ident_rows = 0
                for row in rows:
                    text = row_text(row)
                    if len(text) < 5:
                        continue
                    has_left_id = any(t.x0 < 0.30 and NUM_ID.fullmatch(t.text.strip()) for t in row)
                    has_right_num = any(t.x0 > 0.55 and parse_page_token(t.text) for t in row) or bool(
                        re.search(r"[.·…\s]{2,}\d{1,3}$", text)
                    )
                    if has_left_id and has_right_num:
                        ident_rows += 1
                if ident_rows >= 6:
                    found.append((p_idx, view.half))
    return sorted(set(found))


def parse_structured_toc(views: list[list[View]]):
    pages = detect_toc_pages(views)
    rows: list[TocRow] = []
    for p_idx, half in pages:
        view = next(v for v in views[p_idx - 1] if v.half == half)
        rows.extend(parse_toc_view(view, p_idx))
    # drop junk rows
    cleaned = []
    seen = set()
    for r in rows:
        r.title = clean_title(r.title)
        if not r.title or len(r.title) < 2:
            continue
        if not re.search(r"[A-Za-z]{2}", r.title):
            continue
        if heading_key(r.title) in TOC_HEADER_WORDS or heading_key(r.title) in {
            "list of illustrations", "list of tables", "list of figures",
        }:
            continue
        if not r.ident and r.folio is None and not DOTS.search(r.raw):
            continue
        key = (r.source, r.ident, r.title.casefold())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(r)
    return pages, cleaned


# ---------------------------------------------------------------------------
# page anchors and destination verification
# ---------------------------------------------------------------------------

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "that", "the", "their", "this", "to", "under", "upon",
    "using", "was", "were", "with",
}
PAGE_OF = re.compile(r"(?i)\bPage\s+(\d{1,3})\s+of\s+\d+\b")
SHEET_OF = re.compile(r"(?i)\bSheet\s+(\d{1,3})\s+of\s+\d+\b")
DOC_RUN = re.compile(r"\b\d{4,5}\.[A-Za-z0-9]+\s*[-–]\s*(\d{1,3})\b")
COMP_FOOT = re.compile(r"^[.\s]*([A-Za-z]{0,4}\s*\d{1,4})\s*[-–]\s*(\d{1,3})\b")
PLAIN_NUM = re.compile(r"^[.\s]*(\d{1,3})[.\s]*$")


@dataclass
class PageInfo:
    page: int
    text: str
    key: str
    words: set[str]
    compact: str
    views: list[View]


class PageIndex:
    def __init__(self, records, features, views, toc_pages: set[int]):
        self.n = len(records)
        self.pages: dict[int, PageInfo] = {}
        self.int_map: dict[int, int] = {}
        self.comp_map: dict[tuple[str, int], int] = {}
        self.comp_anchors: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.comp_pages: dict[str, list[int]] = defaultdict(list)
        int_candidates: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        comp_candidates: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
        for p, (rec, views_for_page) in enumerate(zip(records, views), 1):
            toks = [t for v in views_for_page for t in v.toks]
            text = WS.sub(" ", " ".join(t.text for t in toks))
            key = heading_key(text)
            info = PageInfo(p, text, key, set(key.split()), key.replace(" ", ""), views_for_page)
            self.pages[p] = info
            if p in toc_pages:
                continue
            # feature folio (low weight; supports plain integer folios)
            folio = features[p - 1].get("folio") if p - 1 < len(features) else None
            if isinstance(folio, int) and 1 <= folio <= self.n:
                int_candidates[folio].append((p, 2, "feature"))
            seen_page_of = set()
            for view in views_for_page:
                top = [t for t in view.toks if t.y < 0.16]
                bottom = [t for t in view.toks if t.y > 0.87]
                top_text = row_text(top)
                bottom_rows = cluster_rows(bottom, tol=0.008)
                # Page N of M / Sheet N of M headers & footers
                for rx in (PAGE_OF, SHEET_OF):
                    m = rx.search(top_text) or rx.search(row_text(bottom))
                    if m and int(m[1]) not in seen_page_of:
                        seen_page_of.add(int(m[1]))
                        int_candidates[int(m[1])].append((p, 4, rx.pattern))
                # running document headers like 84550.1B-5
                for m in DOC_RUN.finditer(top_text):
                    int_candidates[int(m[1])].append((p, 4, "doc_run"))
                # composite footer (e.g. 1-12)
                for row in bottom_rows:
                    txt = row_text(row)
                    if sum(t.y for t in row) / len(row) < 0.92:
                        continue
                    m = COMP_FOOT.match(txt)
                    if m and len(txt) <= 40:
                        prefix = re.sub(r"\s+", "", m[1]).upper()
                        num = int(m[2])
                        comp_candidates[(prefix, num)].append((p, 4))
                # plain footer page number (low weight)
                if bottom_rows:
                    last_txt = row_text(bottom_rows[-1])
                    m = PLAIN_NUM.fullmatch(last_txt)
                    if m:
                        int_candidates[int(m[1])].append((p, 1, "footer"))
        # choose best physical page for each printed number
        for num, cands in int_candidates.items():
            by_page: dict[int, int] = defaultdict(int)
            for page, weight, _src in cands:
                by_page[page] += weight
            if by_page:
                # highest weight wins; ties prefer anchor-type weight then earliest page
                best_page = max(by_page.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                # require reasonable support (weight >=2 or repeated plain footer)
                if by_page[best_page] >= 2:
                    self.int_map[num] = best_page
        for (prefix, num), cands in comp_candidates.items():
            by_page: dict[int, int] = defaultdict(int)
            for page, weight in cands:
                by_page[page] += weight
            if by_page:
                page = max(by_page.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                self.comp_map[(prefix, num)] = page
                self.comp_anchors[prefix].append((num, page))
        for prefix, items in self.comp_anchors.items():
            self.comp_anchors[prefix] = sorted(set(items))
            self.comp_pages[prefix] = sorted({p for _, p in items})

    def find_composite(self, prefix: str, num: int) -> int | None:
        if (page := self.comp_map.get((prefix, num))) is not None:
            return page
        anchors = self.comp_anchors.get(prefix, [])
        pred = [(n, p) for n, p in anchors if n <= num]
        succ = [(n, p) for n, p in anchors if n >= num]
        if pred:
            n, p = pred[-1]
            if 0 <= num - n <= 30 and 1 <= p + (num - n) <= self.n:
                # do not run past next prefix page
                cand = p + (num - n)
                if cand not in {q for _, q in anchors} or (num == n):
                    return cand
        if succ:
            n, p = succ[0]
            if 0 <= n - num <= 30 and 1 <= p - (n - num) <= self.n:
                return p - (n - num)
        return None

    def neighbours(self, num: int) -> list[int]:
        nums = sorted(self.int_map)
        lower = [n for n in nums if n < num]
        upper = [n for n in nums if n > num]
        out = []
        if lower:
            n = lower[-1]
            if num - n <= 30:
                out.append(self.int_map[n] + (num - n))
        if upper:
            n = upper[0]
            if n - num <= 30:
                out.append(self.int_map[n] - (n - num))
        return out


def significant_tokens(title: str) -> list[str]:
    words = heading_key(title).split()
    sig = [w for w in words if w not in STOP and len(w) >= 2]
    return sig or words


def match_score(row: TocRow, info: PageInfo) -> float:
    if (m := re.match(r"(?i)^appendix\s+([A-Z])\b", row.title)):
        letter = m[1]
        if not re.search(rf"(?i)\bappendix\s+{letter}\b", info.text):
            return 0.0
    ident_hit = False
    if row.ident:
        ident = re.escape(row.ident)
        if re.search(rf"(?<![\d.]){ident}(?!\d)(?!\.\d)", info.text):
            ident_hit = True
    tokens = significant_tokens(row.title)
    if not tokens:
        return 3.0 if ident_hit else 0.0
    matched = 0.0
    for tok in tokens:
        if tok in info.words or (len(tok) >= 4 and tok in info.compact):
            matched += 1.0
        elif len(tok) >= 4:
            best = 0.0
            for w in info.words:
                if abs(len(w) - len(tok)) <= 2 and (
                    w[:1] == tok[:1] or w[-2:] == tok[-2:] or len(tok) <= 4
                ):
                    best = max(best, SequenceMatcher(None, tok, w).ratio())
            if best >= (0.80 if len(tok) <= 5 else 0.84):
                matched += 1.0
    coverage = matched / len(tokens)
    if ident_hit:
        return coverage + 1.5
    return coverage


def accept_score(row: TocRow, score: float) -> bool:
    tokens = significant_tokens(row.title)
    if row.ident and score >= 1.5 + 0.45 * max(1, len(tokens)):
        return True
    if len(tokens) <= 1:
        return score >= 0.99
    return score >= 0.65


def verify_on_page(row: TocRow, page: int, index: PageIndex) -> bool:
    info = index.pages.get(page)
    if info is None:
        return False
    return accept_score(row, match_score(row, info))


def search_page(
    row: TocRow,
    candidates: list[int],
    index: PageIndex,
    radius: int = 2,
    exclude: set[int] | None = None,
):
    exclude = exclude or set()
    tried = set()
    best: list[tuple[float, int]] = []
    for p in candidates:
        for q in range(max(1, p - radius), min(index.n, p + radius) + 1):
            if q in tried or q in exclude:
                continue
            tried.add(q)
            info = index.pages.get(q)
            if info is None:
                continue
            score = match_score(row, info)
            if accept_score(row, score):
                best.append((score, q))
    if not best:
        return None
    top = max(s for s, _ in best)
    pages = sorted({q for s, q in best if s >= top - 1e-6})
    if len(pages) == 1:
        return pages[0]
    # multiple pages with same heading (e.g. continuation): prefer nearest to candidates
    for p in candidates:
        for q in pages:
            if abs(q - p) <= radius:
                return q
    return None


def _row_joined_text(row: list[Tok], target_words: set[str] | None = None) -> str:
    """Join OCR spans on a row, repairing split words that are evidenced by
    target title words (e.g. 'DEFINITI' + 'ONS' -> 'DEFINITIONS')."""
    target_words = target_words or set()
    out = ""
    for t in sorted(row, key=lambda x: x.x0):
        txt = t.text.strip()
        if not txt:
            continue
        if not out:
            out = txt
            continue
        m = re.match(r"^([A-Za-z]+)(.*)$", txt)
        prev_m = re.search(r"([A-Za-z]+)$", out)
        if m and prev_m:
            combined = (prev_m[1] + m[1]).lower()
            if combined in target_words and prev_m[1].lower() not in target_words:
                out = out[: prev_m.start(1)] + prev_m[1] + m[1] + m[2]
                continue
        out += " " + txt
    return WS.sub(" ", out).strip()


def refine_title_from_page(row: TocRow, page: int, index: PageIndex) -> str | None:
    """Clean OCR-split TOC titles using the matching body heading on the
    resolved destination page (only when the evidence is a close match)."""
    info = index.pages.get(page)
    if info is None or not row.title:
        return None
    # Only clean titles that show OCR fragmentation evidence: all-caps OCR
    # text, stray one-letter tokens ("U ser") or spaced hyphens.
    words0 = row.title.split()
    letters0 = [c for c in row.title if c.isalpha()]
    all_caps = bool(letters0) and sum(c.isupper() for c in letters0) / len(letters0) >= 0.85
    fragmented = (
        all_caps
        or any(len(w.strip(",.;:()")) == 1 for w in words0)
        or " - " in row.title
    )
    if not fragmented:
        return None
    target_key = heading_key(row.title)
    if not target_key:
        return None
    target_words = target_key.split()
    toks = [t for v in info.views for t in v.toks if 0.05 <= t.y <= 0.55]
    best = None
    target_set = set(target_words)
    for grp in cluster_rows(toks, tol=0.0045):
        text = _row_joined_text(grp, target_set)
        if not (3 <= len(text) <= 130):
            continue
        text = re.sub(r"^\d{1,2}(?:\.\d{1,3})*[.)]?\s+", "", text)
        cand_key = heading_key(text)
        if not cand_key:
            continue
        cand_words = cand_key.split()
        if abs(len(cand_words) - len(target_words)) > 1:
            continue
        ratio = SequenceMatcher(None, target_key.replace(" ", ""), cand_key.replace(" ", "")).ratio()
        if ratio >= 0.9:
            cleaned = clean_title(text)
            # Do not downgrade title case to an uppercase body heading unless
            # the source TOC title itself is uppercase OCR text.
            cand_letters = [c for c in cleaned if c.isalpha()]
            cand_caps = bool(cand_letters) and sum(c.isupper() for c in cand_letters) / len(cand_letters) >= 0.9
            if cand_caps and not all_caps:
                continue
            if cleaned and len(cleaned) <= len(row.title) + 8:
                if best is None or ratio > best[0]:
                    best = (ratio, cleaned)
    return best[1] if best else None


def resolve_rows(rows: list[TocRow], index: PageIndex, toc_pages: set[int]) -> list[tuple[TocRow, int]]:
    resolved: list[tuple[TocRow, int]] = []
    last_int: dict[int, tuple[str, int]] = {}  # source page -> (ident, folio)
    for row in rows:
        if not row.title:
            continue
        dest = None
        # A printed page number that jumps backwards in TOC sequence (while
        # the identifier still descends from the previous row) is likely an
        # OCR truncation such as 45 -> 4.
        suspicious = False
        if row.folio and row.folio[0] == "int":
            prev = last_int.get(row.source)
            if (
                prev
                and row.ident
                and prev[0]
                and row.ident != prev[0]
                and (
                    row.ident.rsplit(".", 1)[0] == canonical_ident(prev[0])
                    or canonical_ident(prev[0]).startswith(row.ident + ".")
                )
                and row.folio[1] < prev[1] - 3
            ):
                suspicious = True
        if row.folio and row.folio[0] == "composite":
            _kind, prefix, num = row.folio
            ident_prefix = row.ident.split(".")[0] if row.ident and "." in row.ident else None
            if ident_prefix and ident_prefix != prefix and prefix.isdigit():
                # OCR paired the row with the wrong chapter's folio
                pass
            else:
                p = index.find_composite(prefix, num)
                if p is not None and p not in toc_pages:
                    if verify_on_page(row, p, index):
                        dest = p
                    else:
                        cands = [p] + index.comp_pages.get(prefix, [])
                        dest = search_page(row, cands, index, radius=2, exclude=toc_pages)
            if dest is None and ident_prefix and prefix.isdigit():
                # fall back to searching inside the identifier's chapter
                chapter_pages = index.comp_pages.get(ident_prefix, [])
                if chapter_pages:
                    lo, hi = min(chapter_pages), max(chapter_pages)
                    hits = []
                    for q in range(lo - 1, hi + 3):
                        if q in toc_pages or q > index.n:
                            continue
                        info = index.pages.get(q)
                        if info is None:
                            continue
                        s = match_score(row, info)
                        if accept_score(row, s):
                            hits.append((s, q))
                    if hits:
                        top = max(s for s, _ in hits)
                        top_pages = sorted({q for s, q in hits if s >= top - 1e-6})
                        if len(top_pages) == 1:
                            dest = top_pages[0]
        elif row.folio and row.folio[0] == "int":
            num = row.folio[1]
            if suspicious:
                prev = last_int[row.source]
                # expected printed page is at least the previous sibling's page
                expected_num = prev[1]
                primary = index.int_map.get(expected_num)
                cands = []
                if primary is not None:
                    cands.append(primary)
                cands.extend(index.neighbours(expected_num))
                cands = [c for c in dict.fromkeys(cands) if 1 <= c <= index.n and c not in toc_pages]
                if cands:
                    dest = search_page(row, cands, index, radius=3, exclude=toc_pages)
            else:
                primary = index.int_map.get(num)
                if primary in toc_pages:
                    primary = None
                cands = []
                if primary is not None:
                    cands.append(primary)
                cands.extend(index.neighbours(num))
                if primary is not None and verify_on_page(row, primary, index):
                    dest = primary
                else:
                    cands = [c for c in dict.fromkeys(cands) if 1 <= c <= index.n and c not in toc_pages]
                    if cands:
                        # search around exact anchor or interpolation
                        dest = search_page(row, cands, index, radius=3, exclude=toc_pages)
        if dest is None:
            # rows without usable folio: only accept a unique strong hit in body
            if row.ident and row.folio is None:
                hits = []
                for q in range(1, index.n + 1):
                    if q in toc_pages:
                        continue
                    info = index.pages.get(q)
                    if info is None or not info.text:
                        continue
                    s = match_score(row, info)
                    if s >= 1.5 + 0.65 * max(1, len(significant_tokens(row.title))):
                        hits.append((s, q))
                if hits:
                    top = max(s for s, _ in hits)
                    pages = sorted({q for s, q in hits if s >= top - 1e-6})
                    if len(pages) == 1:
                        dest = pages[0]
        if dest is not None and dest not in toc_pages:
            refined = refine_title_from_page(row, dest, index)
            if refined:
                row.title = refined
            resolved.append((row, dest))
        if row.folio and row.folio[0] == "int" and not suspicious:
            last_int[row.source] = (row.ident, row.folio[1])
    return resolved


def canonical_ident(ident: str) -> str:
    return ident[:-2] if ident.endswith(".0") else ident


def display_title(row: TocRow) -> str:
    title = clean_title(row.title)
    if not row.ident:
        return title
    if re.match(rf"^{re.escape(row.ident)}(?:[.)]|\s|$)", title):
        return title
    sep = ". " if "." not in row.ident else " "
    return f"{row.ident}{sep}{title}"


def _median(values, default=0.0):
    vals = sorted(values)
    if not vals:
        return default
    return vals[len(vals) // 2]


def _indent_levels(rows, gap: float = 0.008) -> dict[int, int]:
    """Map row indexes to printed-TOC indentation depths (1..6).

    Columns are clustered per printed-TOC page/view, then aligned to a shared
    indentation ladder so a continuation page containing only sub-entries
    keeps its depth instead of restarting at level 1. Tiny leading clusters
    (OCR margin glitches) are ignored and implausible singleton right-side
    outliers do not invent extra levels. Returns ``{}`` when the table is flat
    or too noisy to trust.
    """
    groups: dict[tuple, list[tuple[int, float]]] = defaultdict(list)
    for i, row in enumerate(rows):
        if row.ident:
            # Numbered rows get their depth from the identifier hierarchy.
            continue
        if not row.title or not isinstance(row.x_title, (int, float)) or row.x_title <= 0:
            continue
        groups[(getattr(row, "source", 0), getattr(row, "view_half", 0))].append(
            (i, round(float(row.x_title), 4))
        )
    prepared = []
    for key in sorted(groups):
        pairs = groups[key]
        if not pairs:
            continue
        xs = sorted(x for _i, x in pairs)
        clusters: list[list[float]] = [[xs[0]]]
        for x in xs[1:]:
            if x - clusters[-1][-1] > gap:
                clusters.append([x])
            else:
                clusters[-1].append(x)
        centers = [sum(c) / len(c) for c in clusters]
        counts = [len(c) for c in clusters]
        # Drop a stray far-left OCR outlier, but keep a real small top level
        # (two leading rows, or one close to the next column).
        min_leading = max(2, 0.15 * len(pairs))
        while len(centers) > 1 and counts[0] < min_leading:
            keep_small = counts[0] == 2 or (
                counts[0] == 1 and centers[1] - centers[0] <= 0.03
            )
            if keep_small:
                break
            centers.pop(0)
            counts.pop(0)
        # Drop implausible singleton right-side outlier levels.
        if len(centers) >= 2 and len(pairs) >= 5:
            keep = [0]
            for j in range(1, len(centers)):
                step = centers[j] - centers[j - 1]
                if j >= 2:
                    prev_step = centers[j - 1] - centers[j - 2]
                    limit = max(0.03, 1.4 * max(prev_step, 0.01))
                else:
                    limit = 0.04
                if counts[j] == 1 and step >= limit:
                    continue
                keep.append(j)
            centers = [centers[j] for j in keep]
            counts = [counts[j] for j in keep]
        if not centers:
            continue
        prepared.append((pairs, centers, counts))

    ladder_rel: list[float] = []
    ref_base: float | None = None
    levels: dict[int, int] = {}
    for pairs, centers, counts in prepared:
        trusted = (
            len(pairs) >= 4
            and 2 <= len(centers) <= 6
            and counts[0] >= 1
        )
        if not ladder_rel:
            if not trusted:
                continue
            ref_base = centers[0]
            ladder_rel = [c - centers[0] for c in centers][:6]
            for i, x in pairs:
                ci = min(range(len(centers)), key=lambda j: abs(centers[j] - x))
                levels[i] = ci + 1
            continue
        # Align this group's column centers to the shared indentation ladder.
        step = _median(
            [ladder_rel[j] - ladder_rel[j - 1] for j in range(1, len(ladder_rel))],
            0.014,
        )
        step = max(0.008, step)
        candidates = []
        tried = set()
        for center in centers:
            for rel in ladder_rel:
                base = round(center - rel, 4)
                if base in tried:
                    continue
                tried.add(base)
                mapping = []
                extensions = []
                residual = 0.0
                valid = True
                max_rel = ladder_rel[-1]
                for c in centers:
                    value = c - base
                    if value < -0.012:
                        valid = False
                        break
                    idx = min(
                        range(len(ladder_rel)),
                        key=lambda j: abs(ladder_rel[j] - value),
                    )
                    if abs(ladder_rel[idx] - value) <= 0.012:
                        mapping.append(idx + 1)
                        residual += abs(ladder_rel[idx] - value)
                    elif (
                        value > max_rel + 0.004
                        and value - max_rel <= max(0.04, 2.5 * step)
                        and len(ladder_rel) + len(extensions) < 6
                    ):
                        mapping.append(len(ladder_rel) + len(extensions) + 1)
                        extensions.append(value)
                    else:
                        valid = False
                        break
                if not valid or len(set(mapping)) != len(mapping):
                    continue
                shift = abs(base - (ref_base if ref_base is not None else base))
                score = (round(residual, 4), round(shift, 4), base)
                candidates.append((score, mapping, extensions, base, shift))
        if not candidates:
            continue
        # If no alignment matches the first page's column grid, the page margin
        # itself shifted. Prefer an alignment starting at level 1 rather than
        # pushing the whole page deeper.
        aligned = [c for c in candidates if c[4] <= 0.01]
        pool = aligned or candidates
        if not aligned:
            starts_one = [c for c in pool if c[1] and c[1][0] == 1]
            if starts_one:
                pool = starts_one
        best = min(pool, key=lambda c: c[0])
        _score, mapping, extensions, _base, _shift = best
        for value in extensions:
            if len(ladder_rel) < 6:
                ladder_rel.append(value)
        for i, x in pairs:
            ci = min(range(len(centers)), key=lambda j: abs(centers[j] - x))
            levels[i] = mapping[ci]
    return levels


def printed_hierarchy(rows) -> dict[int, dict]:
    """Return per-row printed hierarchy evidence keyed by ``id(row)``.

    Numbered rows use their identifier depth. Unnumbered rows may use a clear
    indentation cluster when the printed TOC has reliable distinct left edges.
    Parent titles follow row order and nearest lower printed level.
    """
    indent = _indent_levels(rows)
    out: dict[int, dict] = {}
    for i, row in enumerate(rows):
        level = None
        source = None
        if row.ident:
            level = row.level_hint or 1
            source = "ident"
        elif i in indent:
            level = indent[i]
            source = "indent"
        out[id(row)] = {"row_id": i, "level": level, "source": source}
    stack: list[tuple[int, int, str]] = []
    for i, row in enumerate(rows):
        entry = out[id(row)]
        level = entry.get("level")
        if not level:
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        entry["parent_id"] = stack[-1][1] if stack else None
        entry["parent_title"] = stack[-1][2] if stack else None
        entry["parent_level"] = stack[-1][0] if stack else None
        stack.append((level, i, row.title))
    return out


def _has_trusted_indented_hierarchy(resolved, hierarchy) -> bool:
    """True when all resolved printed rows have trustworthy indent levels."""
    if not resolved:
        return False
    return all(
        not row.ident
        and (hierarchy.get(id(row)) or {}).get("source") == "indent"
        and (hierarchy.get(id(row)) or {}).get("level")
        for row, _dest in resolved
    )


def _build_trusted_tree_outline(
    resolved,
    hierarchy,
    *,
    add_cover: bool = True,
    row_ids_out: list | None = None,
) -> list[list]:
    """Emit resolved printed rows in printed parent-first tree order.

    Row ordinals and parent ordinals come from the printed TOC. Children whose
    parent was not resolved attach to the nearest resolved printed ancestor.
    """
    if not resolved:
        return []
    items = []
    seen = set()
    for order, (row, dest) in enumerate(resolved):
        entry = hierarchy.get(id(row)) or {}
        rid = entry.get("row_id")
        key = ("r", rid) if rid is not None else ("t", heading_key(row.title), int(dest), order)
        if key in seen:
            continue
        seen.add(key)
        items.append(
            {"order": order, "row": row, "dest": int(dest), "row_id": rid, "entry": entry}
        )
    if not items:
        return []
    entry_by_rid = {}
    for entry in hierarchy.values():
        rid = entry.get("row_id")
        if rid is not None:
            entry_by_rid[rid] = entry
    item_by_rid = {
        item["row_id"]: idx for idx, item in enumerate(items) if item["row_id"] is not None
    }
    parent_of: list[int | None] = [None] * len(items)
    for idx, item in enumerate(items):
        pid = item["entry"].get("parent_id")
        seen_pids = set()
        while pid is not None and pid not in seen_pids:
            seen_pids.add(pid)
            if pid in item_by_rid:
                parent_of[idx] = item_by_rid[pid]
                break
            parent_entry = entry_by_rid.get(pid)
            pid = parent_entry.get("parent_id") if parent_entry else None
    children: dict[int, list[int]] = defaultdict(list)
    roots = []
    for idx in range(len(items)):
        parent = parent_of[idx]
        if parent is None:
            roots.append(idx)
        else:
            children[parent].append(idx)
    ordered: list[tuple[int, int]] = []

    def visit(idx: int, depth: int) -> None:
        ordered.append((idx, min(depth, 6)))
        for child in children.get(idx, []):
            visit(child, depth + 1)

    for root in roots:
        visit(root, 1)
    if len(ordered) < len(items):
        emitted = {idx for idx, _depth in ordered}
        for idx in range(len(items)):
            if idx not in emitted:
                ordered.append((idx, 1))
    out: list[list] = []
    ids: list[int | None] = []
    if add_cover and ordered and items[ordered[0][0]]["dest"] > 1:
        out.append([1, "Cover", 1])
        ids.append(None)
    for idx, depth in ordered:
        item = items[idx]
        title = display_title(item["row"])
        if not title:
            continue
        out.append([max(1, depth), title, item["dest"]])
        ids.append(item["row_id"])
    if row_ids_out is not None:
        row_ids_out.extend(ids)
    return out


def build_outline(
    resolved: list[tuple[TocRow, int]],
    *,
    add_cover: bool = True,
    include_toc_anchors: bool = True,
    toc_pages: list[int] | None = None,
    hierarchy: dict[int, dict] | None = None,
    trusted_tree: bool = False,
    row_ids_out: list | None = None,
) -> list[list]:
    """Turn resolved TOC rows into a valid hierarchical outline."""
    if not resolved:
        return []
    if hierarchy is None:
        hierarchy = printed_hierarchy([row for row, _dest in resolved])
    if trusted_tree:
        return _build_trusted_tree_outline(
            resolved,
            hierarchy,
            add_cover=add_cover,
            row_ids_out=row_ids_out,
        )
    # dedupe by canonical ident (keep first) or by title+dest
    items = []
    seen = set()
    for order, (row, dest) in enumerate(resolved):
        ident = canonical_ident(row.ident) if row.ident else ""
        key = ("id", ident) if ident else ("t", heading_key(row.title), dest)
        if key in seen:
            continue
        seen.add(key)
        items.append((order, row, dest, ident))
    # map canonical ident -> item index, compute ancestor depth
    by_ident = {ident: i for i, (_o, _r, _d, ident) in enumerate(items) if ident}
    depths: dict[int, int] = {}

    def parent_idents(ident: str):
        cur = ident
        while "." in cur:
            cur = cur.rsplit(".", 1)[0]
            yield cur

    for i, (_order, row, _dest, ident) in enumerate(items):
        depth = 1
        if ident:
            for anc in parent_idents(ident):
                j = by_ident.get(anc) or by_ident.get(canonical_ident(anc))
                if j is not None and j < i:
                    depth = depths.get(j, 1) + 1
                    break
            else:
                if "." in ident:
                    depth = min(ident.count(".") + 1, 4)
        else:
            entry = hierarchy.get(id(row)) or {}
            if entry.get("source") == "indent" and entry.get("level"):
                depth = int(entry["level"])
        depths[i] = depth
    rows = []
    for i, (order, row, dest, ident) in enumerate(items):
        title = display_title(row)
        if not title:
            continue
        entry = hierarchy.get(id(row)) or {}
        indent_derived = not ident and entry.get("source") == "indent"
        rows.append((dest, order, depths[i], title, indent_derived))
    original_order = [row[1] for row in rows]
    rows.sort(key=lambda x: (x[0], x[1]))
    reordered = [row[1] for row in rows] != original_order
    out = []
    if add_cover and rows and rows[0][0] > 1:
        out.append([1, "Cover", 1])
    if include_toc_anchors and toc_pages:
        pass
    prev = 0
    for _dest, _order, depth, title, indent_derived in rows:
        # Indentation depths come from printed order. If page sorting moved
        # unnumbered rows, applying those depths would invent a wrong parent.
        if reordered and indent_derived:
            depth = 1
        level = max(1, min(depth, prev + 1))
        if not out:
            level = 1
        elif level > out[-1][0] + 1:
            level = out[-1][0] + 1
        if any(d == _dest and heading_key(t) == heading_key(title) for _, t, d in out):
            continue
        out.append([level, title, _dest])
        prev = level
    return out


# ---------------------------------------------------------------------------
# title formatting helpers
# ---------------------------------------------------------------------------
SMALL_WORDS = {"and", "or", "of", "the", "for", "to", "in", "on", "with", "a", "an", "from", "by"}
KEEP_UPPER = {"WABCO", "NYCTA", "G.E.", "GE", "A1", "A", "I", "II", "III", "IV", "V", "VI", "VII", "VIII"}


def smart_title(text: str) -> str:
    text = clean_title(text)
    text = re.sub(r"^[*•●▪\-\s]+", "", text)
    words = text.split()
    out = []
    for i, word in enumerate(words):
        low = word.lower()
        core = word.strip(",.;:()")
        first = i == 0
        last = i == len(words) - 1
        if core.lower() in SMALL_WORDS and not first and not last and not re.fullmatch(r"[A-Z]\.", core):
            rendered = low
        elif re.search(r"\d", word) or core.upper() in KEEP_UPPER or re.fullmatch(r"[A-Z]\.(?:[A-Z]\.)*", word):
            rendered = word.upper() if word.isupper() else word
        elif word.isupper():
            parts = re.split(r"([-/])", word)
            rendered_parts = []
            sub_i = 0
            for p in parts:
                if p in {"-", "/"}:
                    rendered_parts.append(p)
                    continue
                if sub_i > 0 and p.lower() in SMALL_WORDS and len(p) > 1:
                    rendered_parts.append(p.lower())
                else:
                    rendered_parts.append(p.lower().capitalize())
                sub_i += 1
            rendered = "".join(rendered_parts)
        else:
            rendered = word
        out.append(rendered)
    result = " ".join(out)
    result = re.sub(r"\s*-\s*", "-", result)
    result = re.sub(r"\s+", " ", result).strip()
    return result


def fix_upper_ocr(text: str) -> str:
    text = WS.sub(" ", text).strip()
    # OCR reads roman III as Ill / I11 etc. in PART / SECTION headers
    text = re.sub(
        r"\b(PART|SECTION|CHAPTER|APPENDIX)\s+([Il1|]{1,4})\b",
        lambda m: f"{m[1]} {m[2].replace('l', 'I').replace('1', 'I').replace('|', 'I')}",
        text,
    )
    # join a one-letter OCR fragment embedded in an ALL-CAPS word ("INTROD U CTION")
    prev = None
    while prev != text:
        prev = text
        text = re.sub(
            r"\b([A-Z]{2,})\s+([A-Z])\s+([A-Z]{2,})\b",
            lambda m: m[1] + m[2] + m[3],
            text,
        )
    # normalise spacing only around the PART / APPENDIX separator hyphen;
    # keep internal hyphens such as "A-LINE" intact
    text = re.sub(r"\b(PART|APPENDIX)\s+([IVX0-9A-Z]+)\s*[-–]\s*", r"\1 \2 - ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    return text


# ---------------------------------------------------------------------------
# overhaul process manual (chapters + sub-procedure sections)
# ---------------------------------------------------------------------------
def overhaul_process_outline(records, features, views) -> list | None:
    n = len(records)
    top_texts = []
    for pviews in views:
        rows = []
        for view in pviews:
            rows.extend(cluster_rows([t for t in view.toks if t.y < 0.176], tol=0.012))
        rows.sort(key=lambda r: sum(t.y for t in r) / len(r))
        txt = " | ".join(row_text(r) for r in rows[:8])
        top_texts.append(txt)
    pg_pages = sum(1 for t in top_texts if re.search(r"(?i)\bPG[.\s]*\d+\s*(?:OF|OF\s*)\s*\d+", t))
    page_upper = []
    for pviews in views:
        page_upper.append(" ".join(t.text for v in pviews for t in v.toks if t.y < 0.45).upper())
    idx_pages = [p for p, t in enumerate(page_upper, 1) if re.search(r"SUB[\s-]*PROCEDURE\s+INDEX", t)]
    if pg_pages < 20 or len(idx_pages) < 3:
        return None

    def parse_chap_sect(txt: str):
        chap = None
        m = re.search(r"(?i)\bCHAPT(?:ER)?[.\s]*([0-9Il]{1,2})\b", txt)
        if m:
            digits = m[1].replace("I", "1").replace("l", "1")
            if digits.isdigit():
                chap = int(digits)
        pg = None
        m = re.search(r"(?i)\bPG[.\s]*([0-9Il]{1,3})\s*(?:OF|OF\s*)\s*([0-9]{1,3})", txt)
        if m:
            num = m[1].replace("I", "1").replace("l", "1")
            if num.isdigit():
                pg = int(num)
        if pg is None:
            m = re.search(r"(?i)\bPG[.\s]*([0-9Il]{1,3})\b", txt)
            if m:
                num = m[1].replace("I", "1").replace("l", "1")
                if num.isdigit():
                    pg = int(num)
        if pg is None:
            m = re.search(r"(?i)\bPG[.\s]*([ivx]{1,4})\b", txt)
            if m:
                roman_vals = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
                pg = roman_vals.get(m[1].lower())
        sect = None
        m = re.search(
            r"(?i)\b(?:SECTION|SECT)[.\s]*([IVXl1|工]{1,4})(?=[\s:.,;\-]|$)", txt
        )
        if m:
            sect = "".join(
                "I" if ch in "Iil1|工" else ch.upper()
                for ch in m[1]
                if ch.upper() in "IVX" or ch in "il1|工"
            )
        return chap, pg, sect

    page_info = {}
    chap_pages: dict[int, list[int]] = defaultdict(list)
    for p, txt in enumerate(top_texts, 1):
        chap, pg, sect = parse_chap_sect(txt)
        info = {"chap": chap, "pg": pg, "sect": sect, "sub_index": p in idx_pages,
                "subject": "", "for": ""}
        # subject / "FOR WABCO ... PORTION" lines near top / index title
        page_toks = [t.text for t in sorted(
            (t for v in views[p - 1] for t in v.toks if t.y < 0.35),
            key=lambda t: (round(t.y, 2), t.x0),
        )]
        joined = " ".join(page_toks)
        m_subj = re.search(r"(?i)SUBJECT\s*:\s*([A-Za-z0-9 ,.&/()\-]{4,80})", joined)
        if m_subj:
            info["subject"] = clean_title(m_subj[1])
        if info["sub_index"]:
            m_for = re.search(
                r"\b(?:FOR\s+)?(WABCO\s+[A-Z0-9 ,.&/()\-]{2,50}?PORTION)\b",
                joined.upper(),
            )
            if m_for:
                info["for"] = clean_title(m_for[1])
        page_info[p] = info
        if chap is not None and (pg is not None or info["sub_index"]):
            chap_pages[chap].append(p)

    # Repair a chapter's SUB PROCEDURE INDEX page when its top header lost
    # the chapter number. Take the number from the following procedure page
    # (not from arbitrary neighboring front-matter pages, which can carry a
    # different chapter number in release notices).
    for p in range(1, n + 1):
        info = page_info[p]
        if info["chap"] is not None or not info["sub_index"]:
            continue
        for q in (p + 1, p + 2):
            if q > n:
                continue
            qinfo = page_info[q]
            if qinfo["sub_index"]:
                continue
            if qinfo["chap"] is None:
                continue
            # Prefer a procedure-body page (has a section/folio header), not
            # an unrelated front-matter or next-chapter page.
            if qinfo.get("sect") is None and qinfo.get("pg") is None:
                continue
            info["chap"] = qinfo["chap"]
            chap_pages[info["chap"]].append(p)
            break

    # TOC chapter titles from front table of contents page(s)
    toc_titles: dict[int, str] = {}
    toc_pages = []
    for p in range(1, min(n, 12) + 1):
        txt = " ".join(t.text for v in views[p - 1] for t in v.toks)
        if "TABLE OF CONTENTS" in heading_key(txt).upper() and "CHAPTERS" in heading_key(txt).upper():
            toc_pages.append(p)
    for p in toc_pages:
        for view in views[p - 1]:
            toks = [t for t in view.toks if 0.18 <= t.y <= 0.86 and t.x0 < 0.95]
            num_items = []
            title_items = []
            for t in toks:
                txt = t.text.strip()
                m = re.fullmatch(r"(\d{1,2})\s*[.。]\s*(.*)", txt)
                if m and t.x0 < 0.30:
                    rest = clean_title(m[2])
                    if rest:
                        # inline number + title e.g. "3. * 1-A INSHOT VALVE"
                        num_items.append((t.y, t.x0, int(m[1]), re.sub(r"^[*\s]+", "", rest), True))
                    else:
                        num_items.append((t.y, t.x0, int(m[1]), "", False))
                    continue
                if t.x0 < 0.30 and re.fullmatch(r"\d{1,2}", txt) and t.x0 > 0.20:
                    # bare chapter number in left margin (only when on same row as title handled below)
                    pass
                if t.x0 >= 0.30 and len(txt) >= 4 and re.search(r"[A-Za-z]{3}", txt) and t.y > 0.23:
                    key = heading_key(txt)
                    if key in {"chapters", "vol i", "vol ii", "vol iii", "a1 operating unit"}:
                        continue
                    if re.search(r"(?i)\b(chapter|volume|appendix)\b", txt):
                        continue
                    title_items.append((t.y, t.x0, clean_title(txt)))
            # standalone bare number lines like "2." are sometimes separate lines
            for t in toks:
                txt = t.text.strip()
                if re.fullmatch(r"\d{1,2}\s*[.。]", txt) and t.x0 < 0.30:
                    if not any(abs(y - t.y) < 1e-6 and n0 == int(txt.rstrip(".。 ")) for y, _, n0, _, _ in num_items):
                        num_items.append((t.y, t.x0, int(txt.rstrip(".。 ")), "", False))
            # pair bare numbers with nearest unpaired title row
            used_titles = set()
            rows = []
            for y, x0, num, rest, inline in sorted(num_items):
                if inline:
                    rows.append((y, num, rest))
                    continue
                best = None
                for j, (ty, tx, tt) in enumerate(title_items):
                    if j in used_titles:
                        continue
                    if abs(ty - y) <= 0.04:
                        d = abs(ty - y)
                        if best is None or d < best[0]:
                            best = (d, j, tt)
                if best:
                    used_titles.add(best[1])
                    rows.append((min(y, title_items[best[1]][0]), num, best[2]))
            # unpaired title rows (chapter numbers missing in OCR)
            for j, (ty, tx, tt) in enumerate(title_items):
                if j not in used_titles:
                    rows.append((ty, None, tt))
            # assign missing numbers in order
            rows.sort()
            prev = 0
            for y, num, title in rows:
                if num is None:
                    num = prev + 1
                if num > prev:
                    toc_titles.setdefault(num, title)
                    prev = num
    # detect appendices from TOC and body
    toc_appendix: dict[str, str] = {}
    for p in toc_pages:
        for view in views[p - 1]:
            for row in cluster_rows(view.toks):
                txt = row_text(row)
                m = re.match(r"(?i)^APPENDIX\s+([A-Z])\b[\s:\-–]*(.+)$", txt)
                if m:
                    toc_appendix[m[1].upper()] = clean_title(m[2])
    appendix_pages = {}
    for p, txt in enumerate(top_texts, 1):
        m = re.search(r"(?i)\bAPPENDIX\s+([A-Z])\b", txt)
        if m:
            letter = m[1].upper()
            pg = page_info[p]["pg"]
            # first page of the appendix (PG. 1) or first occurrence
            if letter not in appendix_pages or pg == 1:
                appendix_pages[letter] = p

    def spaced_index_title(ch: int) -> str:
        for p in chap_pages.get(ch, []):
            info = page_info[p]
            if info["sub_index"]:
                text = info["for"] or info["subject"]
                text = re.sub(r"(?i)^WABCO\s+", "", text)
                text = re.sub(r"(?i)\s+PORTION$", "", text).strip()
                if " " in text:
                    return text
        return ""

    def chapter_title(ch: int) -> str:
        raw = toc_titles.get(ch, "")
        raw = re.sub(r",\s+", " ", raw).strip() if raw else ""
        if raw and " " not in raw and len(raw) > 9:
            spaced = spaced_index_title(ch)
            if spaced:
                raw = spaced
        if raw:
            return smart_title(raw)
        fallback = spaced_index_title(ch)
        if not fallback:
            fallback = next(
                (page_info[p]["subject"] for p in chap_pages.get(ch, []) if page_info[p]["subject"]),
                "",
            )
            fallback = re.sub(r"(?i)^WABCO\s+", "", fallback).strip()
            fallback = re.sub(r"(?i)\s+PORTION$", "", fallback).strip()
        return smart_title(fallback) if fallback else f"Chapter {ch}"

    def parse_sub_sections(ip: int, ch: int):
        """Parse the complete sub-procedure table on ``ip``.

        Rows are clustered from the roman-numeral and page-number columns, so
        a missing roman numeral, a missing folio token, or a wrapped title does
        not make an entire procedure disappear. Destinations are resolved by
        matching the chapter + section header in the body; the index folio is
        only a preference, never trusted as a blind arithmetic offset.
        """
        toks = [
            t for v in views[ip - 1] for t in v.toks
            if 0.20 <= t.y <= 0.80
        ]
        page_col = re.compile(r"^(\d{1,3})(?:\s*[-–—]\s*\d{1,3})?$")
        roman_re = re.compile(r"^([IVX]{1,4})\.?$")

        seeds = []
        for t in sorted(toks, key=lambda x: (x.y, x.x0)):
            s = t.text.strip()
            is_roman = t.x0 < 0.34 and bool(roman_re.fullmatch(s))
            is_page = t.x0 > 0.62 and bool(page_col.fullmatch(s))
            if not (is_roman or is_page):
                continue
            hit = None
            for seed in seeds:
                if abs(seed["y"] - t.y) <= 0.016:
                    hit = seed
                    break
            if hit is None:
                hit = {"y": t.y, "roman": None, "page": None, "titles": []}
                seeds.append(hit)
            if is_roman:
                hit["roman"] = roman_re.fullmatch(s)[1]
            if is_page:
                m = page_col.fullmatch(s)
                hit["page"] = int(m[1])
        seeds.sort(key=lambda x: x["y"])
        # Discard header/approval lines outside the actual table body.
        seeds = [s for s in seeds if 0.25 <= s["y"] <= 0.78 and (s["roman"] or s["page"] is not None)]
        seeds.sort(key=lambda x: x["y"])

        for t in toks:
            if not (0.24 <= t.x0 <= 0.80):
                continue
            stripped = t.text.strip()
            if roman_re.fullmatch(stripped) or page_col.fullmatch(stripped):
                continue
            if not re.search(r"[A-Za-z]{2}", t.text) or is_dots(t.text):
                continue
            if stripped.upper() in {"SECTION", "PAGE"}:
                continue
            nearest = None
            nearest_d = 1.0
            for seed in seeds:
                d = abs(t.y - seed["y"])
                if d < nearest_d:
                    nearest, nearest_d = seed, d
            # Same-row title tokens attach to the nearest seed. Continuation
            # lines just below a row attach to the preceding row, not to a
            # tightly spaced following row.
            target = None
            if nearest is not None and nearest_d <= 0.012:
                target = nearest
            else:
                prev = None
                for seed in seeds:
                    if seed["y"] <= t.y + 0.006:
                        prev = seed
                    else:
                        break
                if prev is not None and 0.0 < t.y - prev["y"] <= 0.032:
                    target = prev
            if target is not None:
                target["titles"].append(t)

        def _int_to_roman(value: int) -> str:
            table = (
                (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
            )
            out = []
            for number, symbol in table:
                while value >= number:
                    out.append(symbol)
                    value -= number
            return "".join(out)

        rows = []
        last_roman_num = 0
        for seed in seeds:
            title = " ".join(
                tok.text.strip()
                for tok in sorted(seed["titles"], key=lambda x: (round(x.y, 3), x.x0))
            )
            title = clean_title(title)
            title = re.sub(r"(?i)^(?:for\s+)?wabco\s+", "", title)
            if not title:
                continue
            roman = seed["roman"]
            if roman:
                roman_vals = {"I": 1, "V": 5, "X": 10}
                total = 0
                for i, ch_ in enumerate(roman):
                    val = roman_vals.get(ch_, 0)
                    if i + 1 < len(roman) and roman_vals.get(roman[i + 1], 0) > val:
                        total -= val
                    else:
                        total += val
                if total <= last_roman_num:
                    continue
                last_roman_num = total
            else:
                last_roman_num += 1
                roman = _int_to_roman(last_roman_num)
            rows.append({
                "roman": roman, "title": title,
                "start": seed["page"], "y": seed["y"],
            })

        chapter_set = sorted(set(chap_pages.get(ch, [])))
        out = []
        for row in rows:
            roman, title, start = row["roman"], row["title"], row["start"]
            target = None
            candidates = [
                q for q in chapter_set
                if q > ip and page_info.get(q, {}).get("sect") == roman
            ]
            if start is not None:
                exact = [q for q in candidates if page_info.get(q, {}).get("pg") == start]
                if exact:
                    target = min(exact)
            if target is None and candidates:
                target = min(candidates)
            if target is None and start is not None:
                pg2 = page_info.get(ip, {}).get("pg")
                if pg2:
                    guess = ip + (start - pg2)
                    if ip < guess <= n and guess in set(chapter_set):
                        target = guess
            if target is not None:
                out.append((roman, title, target))
        return out

    chapters = sorted(ch for ch in chap_pages if chap_pages[ch])
    if not chapters:
        return None
    outline: list[list] = []
    # front matter
    front_rows = []
    first_chapter_page = min(min(chap_pages[ch]) for ch in chapters)
    for p in range(1, min(first_chapter_page, n + 1)):
        txt_all = " ".join(t.text for v in views[p - 1] for t in v.toks)
        key = heading_key(txt_all)
        if "release notice" in key and ("document release notice" in key or "release notice" in key):
            chap_m = re.search(r"(?i)\bCHAPTER\s+(\d{1,2})\b", txt_all)
            label = f"Release Notice - Chapter {chap_m[1]}" if chap_m else "Release Notice - Original Issue"
            front_rows.append([2, label, p])
        elif "table of contents" in key or p in toc_pages:
            if re.search(r"(?i)\bVOL\.?\s*I{2,3}\b", txt_all):
                vol = "Volumes II and III"
            else:
                vol = "Volume I"
            if not any(row[2] == p and "Contents" in row[1] for row in front_rows):
                front_rows.append([2, f"Contents - {vol}", p])
        elif p == 1 and (not front_rows or features[0].get("kind") == "cover"):
            front_rows.append([2, "Cover", p])
    if front_rows and not any(row[1] == "Cover" for row in front_rows):
        front_rows.append([2, "Cover", 1])
    if front_rows:
        first = min(r[2] for r in front_rows)
        outline.append([1, "Front Matter", first])
        outline.extend(sorted(front_rows, key=lambda r: r[2]))
    # chapters & sections
    chapter_start: dict[int, int] = {}
    chapter_idx: dict[int, int | None] = {}
    for ch in chapters:
        pages = sorted(chap_pages[ch])
        idx = next((p for p in pages if page_info[p]["sub_index"]), None)
        pg1 = [p for p in pages if page_info[p]["pg"] == 1]
        start = pg1[0] if pg1 else pages[0]
        if idx is not None and idx - 1 >= 1 and page_info.get(idx - 1, {}).get("pg") == 1:
            prev_chap = page_info[idx - 1].get("chap")
            if prev_chap in (None, ch):
                start = min(start, idx - 1)
        chapter_start[ch] = start
        chapter_idx[ch] = idx
    # fill chapter page ranges (pages whose header OCR lost the chapter number)
    sorted_chapters = sorted(chapters, key=lambda c: chapter_start[c])
    appendix_first_page = min(appendix_pages.values()) if appendix_pages else n + 1
    for i, ch in enumerate(sorted_chapters):
        end = chapter_start[sorted_chapters[i + 1]] if i + 1 < len(sorted_chapters) else appendix_first_page
        for p in range(chapter_start[ch], end):
            if p not in chap_pages[ch]:
                chap_pages[ch].append(p)
        chap_pages[ch].sort()
    for ch in chapters:
        start = chapter_start[ch]
        idx = chapter_idx[ch]
        outline.append([1, f"Chapter {ch} - {chapter_title(ch)}", start])
        if idx is not None:
            index_tokens = " ".join(
                t.text for v in views[idx - 1] for t in v.toks if t.y < 0.45
            )
            if re.search(
                r"(?i)approval\s+sign\s*off\s+page|sub\s*procedure\s+index\s+page",
                index_tokens,
            ):
                outline.append([2, "Subprocedure Index", idx])
            seen_sections = set()
            for _roman, title, target in parse_sub_sections(idx, ch):
                tkey = heading_key(title)
                if tkey in seen_sections and target == idx:
                    continue
                seen_sections.add(tkey)
                outline.append([2, smart_title(title), target])
    for letter, p in sorted(appendix_pages.items(), key=lambda kv: kv[1]):
        title = toc_appendix.get(letter) or page_info[p]["subject"] or ""
        title = re.sub(r"(?i)\bPROCEEDURE\b", "PROCEDURE", smart_title(title))
        label = f"Appendix {letter}" + (f" - {title}" if title else "")
        outline.append([1, label, p])
    # dedupe/sort by page while preserving hierarchy
    outline.sort(key=lambda r: (r[2], 0 if r[0] == 1 else 1))
    # validity pass
    fixed = []
    for lvl, title, page in outline:
        if fixed and lvl > fixed[-1][0] + 1:
            lvl = fixed[-1][0] + 1
        if not fixed:
            lvl = 1
        if any(abs(d - page) == 0 and heading_key(t) == heading_key(title) for _, t, d in fixed):
            continue
        fixed.append([lvl, title, page])
    return fixed if len(fixed) >= 10 else None


# ---------------------------------------------------------------------------
# section index + "Section <roman> Page 1" running headers
# ---------------------------------------------------------------------------
def _view_word_counts(views) -> Counter:
    counts: Counter = Counter()
    for pviews in views:
        for view in pviews:
            for tok in view.toks:
                for word in re.findall(r"[A-Za-z]{3,}", tok.text.upper()):
                    counts[word] += 1
    return counts


GLUED_WORD_GUARD = {
    "TROUBLESHOOTING", "COUNTERBALANCE", "COUNTERSHAFT", "TRANSFORMER",
    "TRANSFORMERS", "PERFORMANCE", "MAINTENANCE", "UNDERSTANDING",
}


def _split_glued_heading_word(word: str, counts: Counter) -> str:
    """Conservatively split an all-caps OCR merge such as RAILWAYMOTORS.

    Only very long merged forms that occur once are considered, both parts
    must be independently common (>=5 occurrences), and common closed
    compounds are left alone. This avoids corrupting legitimate words such
    as OVERHAUL, COUNTERSHAFT, or TROUBLESHOOTING.
    """
    word = word.strip(".,;:()")
    if len(word) < 12 or not word.isalpha() or not word.isupper():
        return word
    if word in GLUED_WORD_GUARD or counts.get(word, 0) > 1:
        return word
    best = None
    for i in range(5, len(word) - 4):
        left, right = word[:i], word[i:]
        lc, rc = counts.get(left, 0), counts.get(right, 0)
        if lc < 5 or rc < 5:
            continue
        score = min(lc, rc) * 10 + lc + rc
        if best is None or score > best[0]:
            best = (score, left + " " + right)
    return best[1] if best else word


def _section_opening_headings(views, page: int, counts: Counter) -> list[str]:
    """Read display headings below a 'Section <roman> Page 1' running header.
    Returns top-of-page candidates because some openers carry a series kicker
    line above the actual section title."""
    candidates = []
    for view in views[page - 1]:
        rows = cluster_rows(
            [t for t in view.toks if 0.045 <= t.y <= 0.27], tol=0.008
        )
        for row in rows:
            txt = row_text(row)
            y = sum(t.y for t in row) / len(row)
            if not txt or re.search(r"(?i)^section\s*[IVX]+\b", txt):
                continue
            if txt.endswith(":"):
                continue
            letters = [c for c in txt if c.isalpha()]
            if len(letters) < 3 or len(txt) > 80 or len(txt.split()) > 8:
                continue
            if sum(c.isupper() for c in letters) / len(letters) < 0.8:
                continue
            if re.search(r"\d", txt):
                continue
            if re.match(
                r"(?i)^(?:warning|caution|danger|notice|note|important|"
                r"attention|safety|reminder|prohibited)\b",
                txt.strip(),
            ):
                continue
            if re.fullmatch(
                r"(?i)(general|introduction|preface|contents|index|summary|scope|purpose)",
                txt.strip(" ."),
            ):
                continue
            candidates.append((y, txt))
    labels = []
    for _y, txt in sorted(candidates):
        cleaned = clean_title(txt)
        words = [
            _split_glued_heading_word(w, counts)
            for w in cleaned.split()
        ]
        label = smart_title(" ".join(words))
        if label and label not in labels:
            labels.append(label)
    return labels


def _choose_section_heading(candidates: list[str], index_title: str) -> str:
    if not candidates:
        return smart_title(index_title) if index_title else ""
    if not index_title:
        return candidates[0]
    index_key = heading_key(index_title).replace(" ", "")
    ranked = sorted(
        enumerate(candidates),
        key=lambda item: (
            -SequenceMatcher(
                None, heading_key(item[1]).replace(" ", ""), index_key
            ).ratio(),
            item[0],
        ),
    )
    best_ratio = SequenceMatcher(
        None, heading_key(ranked[0][1]).replace(" ", ""), index_key
    ).ratio()
    # When the printed index title resembles one of the display headings,
    # use that heading (e.g. an opener with a series kicker line above the
    # actual section title). When the index disagrees with every body
    # heading, trust the body's primary heading.
    return ranked[0][1] if best_ratio >= 0.72 else candidates[0]


def section_index_outline(records, features, views) -> list | None:
    n = len(records)
    section_index: dict[str, str] = {}
    index_pages = []
    contents_pages = []
    for p in range(1, min(n, 15) + 1):
        for view in views[p - 1]:
            rows = cluster_rows(view.toks, tol=0.008)
            found = {}
            row_ys = [sum(t.y for t in r) / len(r) for r in rows]
            for i, row in enumerate(rows):
                txt = row_text(row)
                m = re.match(r"(?i)^Section\s+([IVX]+)\.?\s+(.+)$", txt)
                if m:
                    title = clean_title(m[2])
                    # wrapped title continuation on following row(s)
                    j = i + 1
                    while j < len(rows) and row_ys[j] - row_ys[j - 1] <= 0.045:
                        nxt = row_text(rows[j])
                        if (
                            re.match(r"(?i)^Section\s+[IVX]+\b", nxt)
                            or not 3 <= len(nxt) <= 70
                            or not re.search(r"[A-Za-z]{3}", nxt)
                            or re.search(r"\d{3,}", nxt)
                        ):
                            break
                        if title and title[-1] not in ".,;:" and len(title) < 70:
                            title = clean_title(title + " " + nxt)
                            j += 1
                        else:
                            break
                    if len(title) >= 4 and not re.search(r"(?i)\bPage\b", title):
                        found[m[1].upper()] = title
            if len(found) >= 2:
                section_index.update(found)
                index_pages.append(p)
        if p not in index_pages:
            all_txt = " ".join(t.text for v in views[p - 1] for t in v.toks)
            if "CONTENTS" in heading_key(all_txt).upper() and len(heading_key(all_txt)) < 400:
                contents_pages.append(p)
    # also mechanical-section contents page deeper in the book (contains Section <roman> title)
    extra_contents = []
    for p in range(16, n + 1):
        for view in views[p - 1]:
            rows = cluster_rows(view.toks, tol=0.008)
            txt_rows = [row_text(row) for row in rows]
            joined = " ".join(txt_rows[:25])
            if re.search(r"(?i)\bCONTENTS\b", joined) and re.search(r"(?i)\bSection\s+[IVX]+\b", joined):
                # only if page is mostly a section opening/contents, not body
                total_toks = sum(len(v.toks) for v in views[p - 1])
                if total_toks <= 60:
                    if p not in extra_contents:
                        extra_contents.append(p)
                    row_ys = [sum(t.y for t in r) / len(r) for r in rows]
                    for i, txt in enumerate(txt_rows):
                        m = re.search(r"(?i)\bSection\s+([IVX]+)\.?\s+([A-Za-z].*)", txt)
                        if not m:
                            continue
                        title = clean_title(m[2])
                        j = i + 1
                        while j < len(rows) and row_ys[j] - row_ys[j - 1] <= 0.045:
                            nxt = txt_rows[j]
                            if (
                                re.match(r"(?i)^Section\s+[IVX]+\b", nxt)
                                or not 3 <= len(nxt) <= 70
                                or not re.search(r"[A-Za-z]{3}", nxt)
                                or re.search(r"\d{3,}", nxt)
                            ):
                                break
                            if title and len(title) < 70:
                                title = clean_title(title + " " + nxt)
                                j += 1
                            else:
                                break
                        section_index.setdefault(m[1].upper(), title)
    if len(section_index) < 3 or not index_pages:
        return None
    # locate first page of each section via running header
    dests: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for p in range(max(index_pages) + 1, n + 1):
        top = " ".join(t.text for v in views[p - 1] for t in v.toks if t.y < 0.10)
        m = re.search(r"(?i)\bSection\s*\.?\s*([IVX]+)\b", top)
        if not m:
            continue
        roman = m[1].upper()
        first_seen.setdefault(roman, p)
        if roman not in dests and re.search(r"(?i)\bPage\s*[1lI]\b", top):
            dests[roman] = p
    for roman, p in first_seen.items():
        dests.setdefault(roman, p)
    if len(dests) < 3:
        return None
    outline = []
    if features and features[0].get("kind") == "cover":
        outline.append([1, "Cover", 1])
    first_index = min(index_pages)
    outline.append([1, "Index", first_index])
    for p in extra_contents:
        outline.append([1, "Contents (Mechanical Section)", p])
    roman_order = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
    word_counts = _view_word_counts(views)
    for roman, p in sorted(dests.items(), key=lambda kv: (kv[1], roman_order.get(kv[0], 99))):
        index_title = section_index.get(roman, "")
        candidates = _section_opening_headings(views, p, word_counts)
        label = _choose_section_heading(candidates, index_title)
        if not label:
            label = f"Section {roman}"
        outline.append([1, label, p])
    outline.sort(key=lambda r: r[2])
    return outline if len(outline) >= 4 else None


# ---------------------------------------------------------------------------
# major structural headings (PART / APPENDIX / EXECUTIVE SUMMARY)
# ---------------------------------------------------------------------------
MAJOR_HEAD = re.compile(
    r"^(PART\b|APPENDIX\b|EXECUTIVE SUMMARY\b|ABBREVIATIONS?\b|REFERENCES\b|"
    r"ACKNOWLEDGEMENTS?\b|PREFACE\b|PROLOGUE\b|EPILOGUE\b|FOREWORD\b|"
    r"AFTERWORD\b|GLOSSARY\b|APPENDICES\b|INDEX\b)"
)


def merged_view_rows(view: View, y_max: float = 0.96, tol: float = 0.0038):
    rows = []
    for grp in cluster_rows([t for t in view.toks if t.y <= y_max], tol=tol):
        txt = WS.sub(" ", " ".join(t.text for t in grp)).strip()
        y = sum(t.y for t in grp) / len(grp)
        rows.append((y, min(t.x0 for t in grp), max(t.x1 for t in grp), txt))
    return rows


def major_heading_outline(records, features, views) -> list | None:
    n = len(records)
    groups: list[tuple[int, float, float, float, str]] = []
    for p in range(2, n + 1):
        for view in views[p - 1]:
            if toc_label(view) in {"contents", "contents-cont", "list"}:
                continue
            rows = merged_view_rows(view, y_max=0.22)
            footnotes_y = next(
                (
                    y
                    for y, _x0, _x1, txt in rows
                    if y <= 0.18
                    and heading_key(txt) in {"footnotes", "notes", "endnotes"}
                ),
                None,
            )
            i = 0
            while i < len(rows):
                y, x0, x1, txt = rows[i]
                letters = [c for c in txt if c.isalpha()]
                is_upper = bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.85
                if not (is_upper and y < 0.15 and 5 <= len(txt) <= 95):
                    i += 1
                    continue
                if (m_lead := re.match(r"^[I|]\s+(?=(?:PART|APPENDIX|EXECUTIVE|ABBREV|REFER|ACKNOW|PREFACE|GLOSSARY|APPENDICES|INDEX)\b)", txt)):
                    txt = txt[m_lead.end():]
                    x0 = min(x1 - 0.05, x0 + 0.05)
                    rows[i] = (y, x0, x1, txt)
                block = [(y, x0, x1, txt)]
                j = i + 1
                first_continues = bool(re.search(r"[-–:]\s*$|\b(?:OF|AND|THE|FOR|TO)$", txt)) or bool(
                    re.match(r"^(?:PART|APPENDIX)\s+[IVX0-9A-Z]+\s*$", txt)
                )
                while j < len(rows) and first_continues and len(block) < 3:
                    y2, x02, x12, t2 = rows[j]
                    l2 = [c for c in t2 if c.isalpha()]
                    up2 = bool(l2) and sum(c.isupper() for c in l2) / len(l2) >= 0.85
                    if (
                        up2 and y2 - block[-1][0] <= 0.045 and y2 < 0.17
                        and not re.match(r"(?i)^(TABLE|FIGURE|FIG\b)", t2)
                        and (abs((x02 + x12) / 2 - (x0 + x1) / 2) <= 0.35 if first_continues else False)
                        and len(t2) >= 3
                    ):
                        block.append((y2, x02, x12, t2))
                        j += 1
                    else:
                        break
                combined = fix_upper_ocr(" ".join(b[3] for b in block))
                combined = re.sub(
                    r"^(?:[I|]\s+)+(?=(?:PART|APPENDIX|EXECUTIVE|ABBREV|REFER|ACKNOW|PREFACE|GLOSSARY|APPENDICES|INDEX)\b)",
                    "",
                    combined,
                )
                combined = re.sub(r"\s+", " ", combined).strip(" .-–")
                if MAJOR_HEAD.match(combined) and not (
                    footnotes_y is not None and y > footnotes_y
                ):
                    groups.append((p, y, min(b[1] for b in block), max(b[2] for b in block), combined))
                i = j if j > i else i + 1
    if len(groups) < 2:
        return None
    # Ignore running headers repeated on many pages, but keep the first
    # occurrence of a section label that also appears as a running header
    # later (for example PROLOGUE). A first hit in the extreme top margin is
    # treated as a running header only.
    by_key: dict[str, list[tuple[int, float, float, float, str]]] = defaultdict(list)
    for group in groups:
        by_key[heading_key(group[4])].append(group)
    threshold = max(3, n // 20)
    filtered = []
    for items in by_key.values():
        items.sort(key=lambda g: (g[0], g[1]))
        if len(items) >= threshold:
            if items[0][1] < 0.045:
                continue
            filtered.append(items[0])
        else:
            filtered.extend(items)
    if len(filtered) < 2:
        return None
    outline = []
    if features and features[0].get("kind") == "cover":
        outline.append([1, "Cover", 1])
    seen_in_page = set()
    for p, y, _x0, _x1, txt in sorted(filtered, key=lambda g: (g[0], g[1])):
        key = (p, heading_key(txt))
        if key in seen_in_page or not txt:
            continue
        seen_in_page.add(key)
        outline.append([1, txt, p])
    return outline if len(outline) >= 3 else None


# ---------------------------------------------------------------------------
# short parts catalog with spread pages
# ---------------------------------------------------------------------------
def _compact_heading_key(text: str) -> str:
    return heading_key(text).replace(" ", "")


def _spread_banner_keys(page_rows) -> set[str]:
    """Learn repeated top-of-page banners (mastheads/running heads) across pages."""
    page_sets: dict[str, set[int]] = defaultdict(set)
    for p, pviews in page_rows:
        for _vi, rows in pviews:
            for y, _x0, _x1, txt in rows:
                if y <= 0.22:
                    key = _compact_heading_key(txt)
                    if len(key) >= 6:
                        page_sets[key].add(p)
    if not page_sets:
        return set()
    threshold = max(2, len(page_rows) // 2 + 1)
    # A banner must itself recur on more than half the pages; OCR variants of
    # the same banner can then join that canonical key. Grouping unrelated
    # keys just because they look similar would swallow real section titles.
    exact = {key for key, pages in page_sets.items() if len(pages) >= threshold}
    if not exact:
        return set()
    repeated = set(exact)
    for key in page_sets:
        if key in repeated:
            continue
        for banner in exact:
            contained = (
                len(key) >= 8
                and (key in banner or banner in key)
                and len(key) >= 0.45 * len(banner)
            )
            if contained or SequenceMatcher(None, key, banner).ratio() >= 0.82:
                repeated.add(key)
                break
    return repeated


def _is_spread_banner(txt: str, y: float, repeated: set[str]) -> bool:
    if not repeated or y > 0.22:
        return False
    key = _compact_heading_key(txt)
    if not key or len(key) < 6:
        return False
    if key in repeated:
        return True
    for banner in repeated:
        if (
            len(key) >= 8
            and (key in banner or banner in key)
            and len(key) >= 0.45 * len(banner)
        ):
            return True
        if SequenceMatcher(None, key, banner).ratio() >= 0.82:
            return True
    return False


def spread_heading_outline(records, features, views) -> list | None:
    n = len(records)
    spread_pages = sum(
        1 for rec in records
        if (rec.get("size_pt") or [0, 0])[0] > 1.22 * (rec.get("size_pt") or [0, 1])[1]
    )
    if n > 20 or spread_pages < 2:
        return None
    outline = []
    if features and features[0].get("kind") == "cover":
        outline.append([1, "Cover", 1])
    skip_words = {
        "wabco", "ref.", "ref", "no.", "no", "pc.no.", "pc.no", "parts", "name", "req'd",
        "req*d", "description", "approx.", "approx,", "approx", "page", "table", "figure",
    }
    page_rows = [
        (p, [(vi, merged_view_rows(view, y_max=0.30, tol=0.008)) for vi, view in enumerate(pviews)])
        for p, pviews in enumerate(views, 1)
    ]
    banners = _spread_banner_keys(page_rows)
    for p, pviews in page_rows:
        if p < 2:
            continue
        for _vi, rows in pviews:
            # A contents/index half is a listings page, not a section opener.
            if any(
                y <= 0.14
                and heading_key(txt) in {"index", "contents", "table of contents"}
                for y, _x0, _x1, txt in rows
            ):
                continue
            for y, x0, x1, txt in rows:
                if y < 0.035 or y > 0.24 or len(txt) < 8 or len(txt) > 110:
                    continue
                if _is_spread_banner(txt, y, banners):
                    continue
                if not re.search(r"[A-Za-z]{4}", txt):
                    continue
                letters = [c for c in txt if c.isalpha()]
                if sum(c.isupper() for c in letters) / max(1, len(letters)) < 0.45:
                    continue
                fk = heading_key(txt)
                if not fk or fk in skip_words:
                    continue
                if re.match(r"(?i)^(ref\.?|no\.?|pc\.?\s*no|parts? name|description|req|approx|wabco\b)", txt):
                    continue
                if sum(c.isdigit() for c in txt) > len(txt) * 0.4:
                    continue
                if re.search(r"(?i)\b(?:spring identification tables|following table is shown)\b", txt):
                    if "spring identification tables" in fk:
                        pass
                    else:
                        continue
                title = smart_title(txt)
                # concise label for index page
                if "index" in fk and len(fk) < 40:
                    title = "Index"
                if any(heading_key(t) == heading_key(title) for _, t, _ in outline):
                    continue
                outline.append([1, title, p])
                break
    return outline if len(outline) >= 3 else None


# ---------------------------------------------------------------------------
# no-TOC body headings (uppercase headings followed by prose)
# ---------------------------------------------------------------------------
def uppercase_body_outline(records, features, views) -> list | None:
    n = len(records)
    if n < 3:
        return None
    # repeated running header/footer keys
    margin_keys = Counter()
    for pviews in views:
        page_key_set = set()
        for view in pviews:
            for t in view.toks:
                if t.y < 0.075 or t.y > 0.92:
                    page_key_set.add(heading_key(t.text))
        margin_keys.update(page_key_set)
        # keep raw top-level tokens (not merged) for heading detection
    repeated_margin = {k for k, c in margin_keys.items() if c >= max(3, n // 6)}
    page_texts = []
    for p, pviews in enumerate(views, 1):
        views_data = []
        for view in pviews:
            toks = [t for t in view.toks if 0.055 <= t.y <= 0.93]
            data = []
            for t in toks:
                txt = WS.sub(" ", t.text).strip()
                data.append((t.y, t.x0, t.x1, txt))
            data.sort()
            views_data.append((view, data))
        page_texts.append(views_data)

    heading_hits: dict[str, list[tuple[int, float, str, float]]] = defaultdict(list)

    def is_upper_heading(txt: str) -> bool:
        txt = txt.strip()
        if not (5 <= len(txt) <= 82):
            return False
        if len(txt.split()) > 10:
            return False
        if not re.search(r"[A-Za-z]{3}", txt):
            return False
        letters = [c for c in txt if c.isalpha()]
        if sum(c.isupper() for c in letters) / len(letters) < 0.86:
            return False
        if txt.endswith((":", ";", ",")):
            return False
        if re.match(r"(?i)^(?:fig|figure|table|plate|note|warning|caution|danger|see\b|ref\b|no\.)", txt):
            return False
        if re.search(r"(?i)\b(?:GEH|INSTRUCTIONS)\b", txt) and re.search(r"\d", txt):
            return False
        if heading_key(txt) in repeated_margin:
            return False
        if re.fullmatch(r"[A-Z0-9 .,'()/&\-]+", txt) is None:
            return False
        if sum(c.isdigit() for c in txt) > len(txt) * 0.25 and len(txt.split()) <= 2:
            return False
        return True

    for p, views_data in enumerate(page_texts, 1):
        for view, data in views_data:
            for i, (y, x0, x1, txt) in enumerate(data):
                if not is_upper_heading(txt):
                    continue
                # must be followed nearby by prose (mostly lowercase, reasonably long)
                prose = False
                for y2, x02, x12, t2 in data[i + 1 : i + 9]:
                    if y2 - y < 0.006:
                        continue
                    if y2 - y > 0.11:
                        break
                    l2 = [c for c in t2 if c.isalpha()]
                    if (
                        len(t2) >= 28
                        and l2
                        and sum(c.islower() for c in l2) / len(l2) >= 0.52
                        and abs(x02 - x0) <= 0.22
                    ):
                        prose = True
                        break
                if not prose:
                    continue
                # heading must start near a column left edge or be centered
                if not (x0 <= 0.16 or 0.42 <= x0 <= 0.56 or 0.20 <= (x0 + x1) / 2 <= 0.80):
                    continue
                key = heading_key(txt)
                if not key:
                    continue
                heading_hits[key].append((p, y, txt, x0))
    # keep unique / rare headings
    accepted = []
    for key, hits in heading_hits.items():
        if len(hits) > 2:
            continue
        p, y, txt, x0 = hits[0]
        # skip single generic label like MAINTENANCE? keep if informative (>=2 words or len>=9)
        if len(txt) < 9 and len(txt.split()) == 1:
            continue
        accepted.append((p, y, txt))
    accepted.sort()
    # merge wrapped uppercase headings on the same page, e.g. "Inspection,
    # Maintenance" + "And Lubrication" or "General Description of Air Brake"
    # + "And Safety Car Control Equipment"
    merged: list[tuple[int, float, str]] = []
    connectors = ("AND ", "WITH ", "OF ", "FOR ", "THE ", "TO ")
    for p, y, txt in accepted:
        if merged and merged[-1][0] == p and y - merged[-1][1] <= 0.045:
            prev_txt = merged[-1][2]
            if txt.upper().startswith(connectors) and not prev_txt.endswith((".", ";", ":")):
                merged[-1] = (p, y, prev_txt + " " + txt)
                continue
            if prev_txt.upper().rstrip().endswith((" OF", " AND", " THE", " FOR", " TO")):
                merged[-1] = (p, y, prev_txt + " " + txt)
                continue
        merged.append((p, y, txt))
    accepted = merged
    if len(accepted) < 3:
        return None
    outline = []
    if features and features[0].get("kind") == "cover":
        outline.append([1, "Cover", 1])
    seen_pages_titles = set()
    for p, _y, txt in accepted:
        title = smart_title(txt)
        key = (p, heading_key(title))
        if key in seen_pages_titles:
            continue
        seen_pages_titles.add(key)
        # avoid duplicate title on adjacent page
        if any(heading_key(t) == heading_key(title) and abs(d - p) <= 1 for _, t, d in outline):
            continue
        outline.append([1, title, p])
    return outline if len(outline) >= 4 else None


# ---------------------------------------------------------------------------
# v2 orchestration
# ---------------------------------------------------------------------------
def extract_v2(records, features, structured=None):
    """Return (outline, method, notes)."""
    views = page_views(records)

    out = overhaul_process_outline(records, features, views)
    if out:
        return out, "overhaul_process_manual", ["chapters + sub-procedure index sections"]

    out = section_index_outline(records, features, views)
    if out:
        return out, "section_index", ["section index + running section/page headers"]

    if structured is None:
        structured = extract_structured({"records": records, "features": features})
    struct_outline = structured["outline"] if structured else []
    major = major_heading_outline(records, features, views)
    if struct_outline and len(struct_outline) >= 3:
        major_strong = major and sum(
            1 for row in major if re.match(r"(?i)^(PART|APPENDIX|EXECUTIVE SUMMARY)\b", row[1])
        ) >= 2
        flat_toc = set(levels_of(struct_outline)) <= {"1"}
        hierarchy = structured.get("hierarchy") or {}
        unnumbered_indented = _has_trusted_indented_hierarchy(
            structured["resolved"], hierarchy
        )
        if major_strong and 12 <= len(struct_outline) < 40 and unnumbered_indented:
            tree_outline = structured.get("tree_outline") or struct_outline
            return tree_outline, "structured_toc_indented", [
                "indented printed TOC anchored to structural PART/APPENDIX headings",
                f"{len(structured['rows'])} TOC rows parsed, {len(structured['resolved'])} resolved",
            ]
        if major_strong and 12 <= len(struct_outline) < 40 and flat_toc:
            return struct_outline, "structured_toc_flat", [
                "flat printed TOC anchored to structural PART/APPENDIX headings",
                f"{len(structured['rows'])} TOC rows parsed, {len(structured['resolved'])} resolved",
            ]
        n_res = len(structured["resolved"]) if structured else 0
        return struct_outline, "structured_toc", [
            f"{len(structured['rows'])} TOC rows parsed, {n_res} resolved",
            f"levels {levels_of(struct_outline)}",
        ]
    if major and len(major) >= 3:
        return major, "major_headings", ["structural PART/APPENDIX/EXECUTIVE headings"]

    spread = spread_heading_outline(records, features, views)
    if spread and len(spread) >= 3:
        return spread, "spread_headings", ["top headings from spread page halves"]

    upper = uppercase_body_outline(records, features, views)
    if upper and len(upper) >= 4:
        return upper, "uppercase_body_headings", ["uppercase headings followed by prose"]

    return None, "none", ["no v2 detector matched"]


# ---------------------------------------------------------------------------
# outline level summary / structured TOC helper
# ---------------------------------------------------------------------------
def levels_of(outline) -> dict:
    c = Counter()
    for row in outline:
        c[str(row[0])] += 1
    return dict(sorted(c.items(), key=lambda kv: int(kv[0])))


_HEADING_IDENT = re.compile(
    r"^\s*\(?(\d{1,2}(?:[.,][0-9lI]{1,3})*)\)?(?=[.)\s]|$)(?![.,][0-9])[.)]?\s*(.*)$"
)


def _split_heading_ident(text: str):
    """Return (canonical heading identifier, remaining title) for a line.

    Body headings often glue the section number to the title
    (``4.3.10.1.Localisation``) or wrap/place the number beside the title.
    OCR also occasionally renders a dotted separator as a comma
    (``2.1.5,1.PCMCIA card``) or a digit as ``l``/``I``
    (``2.4.l.2 Auxiliary Mode``).
    """
    match = _HEADING_IDENT.match(text)
    if not match:
        return None, text
    raw_ident = match.group(1).replace(",", ".")
    raw_ident = re.sub(r"[lI]", "1", raw_ident)
    return canonical_ident(raw_ident), match.group(2)


def _runin_heading_prefix(text: str) -> str | None:
    """Return the heading part of a run-in paragraph line such as
    ``2.4.3.1 High Voltage Divider Network. The network is divided...``."""
    match = _HEADING_IDENT.match(text)
    if not match:
        return None
    rest = match.group(2)
    if not rest:
        return None
    split = re.search(r"[.:;]\s+", rest)
    if not split:
        return None
    head = rest[: split.start()].strip()
    words = head.split()
    if not (1 <= len(words) <= 12) or len(head) > 85:
        return None
    if not re.search(r"[A-Za-z]{2}", head):
        return None
    return text[: match.start(2)] + head


def _heading_candidates(views, page: int, max_y: float):
    """Yield candidate heading rows as (y, text, identifier, title_text).

    Candidates are cached per OCR view/page for the common max_y limits so
    destination repair and refinement do not re-scan the same page repeatedly.
    """
    for view in views[page - 1]:
        cache = getattr(view, "_heading_candidates_cache", None)
        if cache is None:
            cache = {}
            setattr(view, "_heading_candidates_cache", cache)
        key = round(float(max_y), 3)
        candidates = cache.get(key)
        if candidates is None:
            # Each Tok is one OCR line (already a column line on two-column
            # scans). Do not cluster by y across columns: that would merge a
            # left heading with unrelated right-column prose at the same
            # height. Build single-line candidates plus wrapped same-column
            # windows; a pure section number on the same row immediately left
            # of the title is attached as the candidate's identifier.
            toks = sorted(view.toks, key=lambda t: (t.y, t.x0))
            line_candidates = []
            for i, tok in enumerate(toks):
                txt = tok.text.strip()
                if not txt:
                    continue
                own_ident, own_rest = _split_heading_ident(txt)
                row_ident = None
                if own_ident is not None and not own_rest.strip(" .,;:()-"):
                    row_ident = own_ident
                elif own_ident is None:
                    for other in toks:
                        if other is tok:
                            continue
                        if abs(other.y - tok.y) > 0.006:
                            continue
                        if not (
                            other.x1 - 0.015 <= tok.x0 <= other.x1 + 0.16
                        ):
                            continue
                        oid, orest = _split_heading_ident(other.text.strip())
                        if oid is not None and not orest.strip(" .,;:()-"):
                            row_ident = oid
                            break
                if row_ident is None:
                    best_prev = None
                    for other in toks:
                        if other is tok:
                            continue
                        dy = tok.y - other.y
                        if not (0.004 < dy <= 0.06):
                            continue
                        if abs(other.x0 - tok.x0) > 0.09:
                            continue
                        oid, orest = _split_heading_ident(other.text.strip())
                        if oid is None or orest.strip(" .,;:()-"):
                            continue
                        if best_prev is None or dy < best_prev[0]:
                            best_prev = (dy, oid)
                    if best_prev is not None:
                        row_ident = best_prev[1]
                line_candidates.append((tok.y, txt, row_ident))
                prefix = _runin_heading_prefix(txt)
                if prefix:
                    line_candidates.append((tok.y, prefix, row_ident))
                parts = [txt]
                prev = tok
                for j in range(i + 1, min(i + 3, len(toks))):
                    nxt = toks[j]
                    gap = nxt.y - prev.y
                    if gap < 0.004 or gap > 0.035 or abs(nxt.x0 - prev.x0) > 0.09:
                        break
                    parts.append(nxt.text.strip())
                    line_candidates.append((tok.y, " ".join(parts), row_ident))
                    prev = nxt
            candidates = []
            for y, txt, hint_ident in line_candidates:
                if not (0.025 <= y <= max_y):
                    continue
                found_ident, remainder = _split_heading_ident(txt)
                if found_ident is None and hint_ident is not None:
                    found_ident = hint_ident
                    remainder = txt
                candidates.append((y, txt, found_ident, remainder))
            cache[key] = candidates
        yield from candidates


def _heading_text_score(title_key, title_tokens, key_text, y, bonus=0.0):
    key = heading_key(key_text)
    if not key:
        return None
    key_toks = key.split()
    compact = key.replace(" ", "")
    matched = sum(
        1 for t in title_tokens if t in key_toks or (len(t) >= 4 and t in compact)
    )
    coverage = matched / len(title_tokens)
    ratio = SequenceMatcher(None, title_key.replace(" ", ""), compact).ratio()
    if coverage < 0.75 or ratio < 0.68:
        return None
    extra = max(0, len(key_toks) - len(title_tokens) - 1)
    return (
        coverage
        + ratio
        + bonus
        - 1.4 * max(0.0, y - 0.35)
        - 0.06 * extra
    )


def _title_match_terms(title: str):
    title_key = heading_key(title)
    title_tokens = [
        t for t in title_key.split() if t not in STOP and len(t) >= 2
    ] or title_key.split()
    return title_key, title_tokens


def _heading_match_on_page(
    title: str,
    views,
    page: int,
    ident: str | None = None,
    *,
    max_y: float = 0.76,
    require_ident: bool = False,
):
    """Best heading-row match for ``title`` on ``page``.

    Unlike the bag-of-words page score used as a fallback by the old resolver,
    this scores short display rows and penalises matches low on the page (for
    example table sub-labels such as ``II. Revenue service tests``). When the
    TOC row has a section identifier, a candidate carrying a *different*
    identifier is rejected; matches with the same identifier are preferred.
    """
    title_key, title_tokens = _title_match_terms(title)
    if not title_tokens:
        return None
    wanted_ident = canonical_ident(str(ident).strip()) if ident else None
    best = None
    for y, txt, cand_ident, remainder in _heading_candidates(
        views, page, max_y
    ):
        if not (2 <= len(txt) <= 110):
            continue
        if len(txt.split()) > max(len(title_tokens) + 5, 11):
            continue
        key_text = txt
        bonus = 0.0
        if wanted_ident is not None:
            if cand_ident is None:
                if require_ident:
                    continue
            elif cand_ident != wanted_ident:
                continue
            else:
                key_text = remainder
                bonus = 0.05
        score = _heading_text_score(
            title_key, title_tokens, key_text, y, bonus=bonus
        )
        if score is None:
            continue
        if best is None or score > best[0] + 1e-9:
            best = (score, y, txt)
    return best


def _standalone_heading_hit(
    title: str, views, page: int, *, max_y: float = 0.36
):
    """Return a heading match only when it is a standalone display row.

    Guards against matching a title word inside running prose on the same page
    (common with word-level OCR).
    """
    hit = _heading_match_on_page(title, views, page, max_y=max_y)
    if hit is None:
        return None
    _score, y, _txt = hit
    _title_key, title_tokens = _title_match_terms(title)
    if not title_tokens:
        return None
    for view in views[page - 1]:
        row = [t for t in view.toks if abs(t.y - y) <= 0.008]
        if not row:
            continue
        match_toks = []
        for t in row:
            tkey = heading_key(t.text)
            tks = set(tkey.split())
            compact = tkey.replace(" ", "")
            if any(
                tok in tks or (len(tok) >= 4 and tok in compact)
                for tok in title_tokens
            ):
                match_toks.append(t)
        if not match_toks:
            continue
        anchor_x = min(t.x0 for t in match_toks)
        band = [
            t
            for t in row
            if anchor_x - 0.03 <= t.x0 <= anchor_x + 0.40
        ]
        words = []
        for t in band:
            words.extend(t.text.split())
        if not words:
            continue
        joined_key = heading_key(" ".join(words))
        matched = sum(1 for tok in title_tokens if tok in joined_key)
        if matched < max(1, int(0.75 * len(title_tokens))):
            continue
        if len(words) > len(title_tokens) + 3:
            continue
        return hit
    return None


def _heading_conflict_on_page(
    title: str, views, page: int, ident: str | None, *, max_y: float = 0.92
) -> bool:
    """True when ``title`` on ``page`` carries a different section number."""
    wanted_ident = canonical_ident(str(ident).strip()) if ident else None
    if not wanted_ident:
        return False
    title_key, title_tokens = _title_match_terms(title)
    if not title_tokens:
        return False
    for y, txt, cand_ident, remainder in _heading_candidates(
        views, page, max_y
    ):
        if cand_ident is None or cand_ident == wanted_ident:
            continue
        if not (2 <= len(txt) <= 110):
            continue
        if len(txt.split()) > max(len(title_tokens) + 5, 11):
            continue
        if (
            _heading_text_score(title_key, title_tokens, remainder, y)
            is not None
        ):
            return True
    return False


def _repair_structured_destinations(
    resolved, views, pages: int, toc_pages, *, radius: int = 3
):
    """Prefer a nearby actual numbered heading over a merely plausible page.

    Printed TOCs occasionally point one page off (or OCR assigns the wrong
    folio). When the mapped page has body prose mentioning the title but no
    heading with the same section identifier, look for the identifier-bearing
    heading a few pages around it. Works even without PART/APPENDIX anchors.
    """
    out = []
    for row, dest in resolved:
        if (
            row.ident
            and dest is not None
            and 1 <= dest <= pages
        ):
            confirmed = _heading_match_on_page(
                row.title,
                views,
                dest,
                ident=row.ident,
                max_y=0.92,
                require_ident=True,
            )
            if confirmed is None:
                # If the mapped page already carries a title-exact heading
                # (even with the section number missing in OCR), do not move it
                # just because another page has a numbered heading or listing.
                title_hit = _heading_match_on_page(
                    row.title, views, dest, ident=None, max_y=0.92
                )
                conflict = _heading_conflict_on_page(
                    row.title, views, dest, row.ident, max_y=0.92
                )
                if title_hit is not None and not conflict:
                    _ident, rest = _split_heading_ident(title_hit[2])
                    if (
                        heading_key(rest) == heading_key(row.title)
                        or SequenceMatcher(
                            None, heading_key(rest), heading_key(row.title)
                        ).ratio()
                        >= 0.96
                    ):
                        out.append((row, dest))
                        continue
                best = None
                lo = max(1, dest - radius)
                hi = min(pages, dest + radius)
                for p in range(lo, hi + 1):
                    if p == dest or p in toc_pages:
                        continue
                    if any(
                        toc_label(view) in {"contents", "contents-cont", "list"}
                        for view in views[p - 1]
                    ):
                        continue
                    hit = _heading_match_on_page(
                        row.title,
                        views,
                        p,
                        ident=row.ident,
                        max_y=0.92,
                        require_ident=True,
                    )
                    if hit is None:
                        continue
                    key = (abs(p - dest), -hit[0], p)
                    if best is None or key < best[0]:
                        best = (key, p)
                if best is not None:
                    dest = best[1]
        out.append((row, dest))
    return out


def _refine_structured_resolution(rows, resolved, views, records, features, toc_pages):
    """Anchor a structured TOC against verified PART/EXECUTIVE/APPENDIX
    headings, then resolve children only inside their structural range and
    only to heading-like occurrences."""
    resolved = _repair_structured_destinations(
        resolved, views, len(records), toc_pages
    )
    major = [
        row for row in (major_heading_outline(records, features, views) or [])
        if 1 <= row[2] <= len(records) and row[2] not in toc_pages
    ]
    if len(major) < 2:
        return resolved
    anchor_for_row: dict[int, int] = {}
    used_rows = set()
    for _lvl, mtitle, mpage in major:
        mkey = heading_key(mtitle).replace(" ", "")
        if not mkey:
            continue
        best = None
        for i, row in enumerate(rows):
            if i in used_rows:
                continue
            rkey = heading_key(row.title).replace(" ", "")
            if not rkey:
                continue
            ratio = SequenceMatcher(None, mkey, rkey).ratio()
            contained = (
                len(rkey) >= 8 and len(mkey) >= 8
                and (rkey in mkey or mkey in rkey)
            )
            if ratio >= 0.82 or contained:
                score = ratio + (0.15 if contained else 0.0)
                if best is None or score > best[0]:
                    best = (score, i)
        if best is not None:
            anchor_for_row[best[1]] = mpage
            used_rows.add(best[1])
    if len(anchor_for_row) < 2:
        return resolved
    # A TOC row order must map to a non-decreasing page sequence. Drop any
    # contradictory anchor rather than creating an inverted (empty) range.
    monotonic_anchors = {}
    last_anchor_page = 0
    for idx in sorted(anchor_for_row):
        page = anchor_for_row[idx]
        if page < last_anchor_page:
            continue
        monotonic_anchors[idx] = page
        last_anchor_page = page
    anchor_for_row = monotonic_anchors
    if len(anchor_for_row) < 2:
        return resolved
    anchor_indexes = sorted(anchor_for_row)
    anchor_pages_by_folio: dict[tuple, list[int]] = defaultdict(list)
    for a in anchor_indexes:
        folio = getattr(rows[a], "folio", None)
        if folio:
            anchor_pages_by_folio[folio].append(anchor_for_row[a])
    dest_by_row = {id(row): dest for row, dest in resolved}
    out = []
    for i, row in enumerate(rows):
        lo_i = max((a for a in anchor_indexes if a <= i), default=None)
        hi_i = min((a for a in anchor_indexes if a >= i), default=None)
        lo = anchor_for_row[lo_i] if lo_i is not None else 1
        hi = anchor_for_row[hi_i] if hi_i is not None else len(records)
        if i in anchor_for_row:
            dest = anchor_for_row[i]
        else:
            dest = dest_by_row.get(id(row))
            if dest is not None and (
                not (lo <= dest <= hi) or dest in toc_pages
            ):
                dest = None
            best_score = None
            if dest is not None:
                if row.ident:
                    # Only an ident-confirmed existing heading is strong
                    # enough to skip the range scan. A title-only (unumbered)
                    # match can be a caption or table label on the wrong page.
                    existing_hit = _heading_match_on_page(
                        row.title,
                        views,
                        dest,
                        ident=row.ident,
                        max_y=0.92,
                        require_ident=True,
                    )
                    if existing_hit is not None:
                        best_score = existing_hit[0]
                    elif _heading_conflict_on_page(
                        row.title, views, dest, row.ident, max_y=0.92
                    ):
                        # The page carries a different numbered heading with
                        # this title (for example a misprinted 4.3.9.4 row
                        # pointing at 4.3.10.7). Drop that destination; only a
                        # matching numbered heading found below may replace it.
                        dest = None
                    # Otherwise keep the old destination as a fallback while
                    # the range scan looks for confirmed/stronger evidence.
                else:
                    existing_hit = _heading_match_on_page(
                        row.title, views, dest, max_y=0.92
                    )
                    if existing_hit is not None:
                        best_score = existing_hit[0]
            # A row sharing a printed folio with an anchored heading normally
            # starts on the same physical page. Prefer that page's standalone
            # heading over a prose occurrence elsewhere in the range.
            anchor_best = None
            if not row.ident and row.folio:
                for anchor_page in anchor_pages_by_folio.get(row.folio, []):
                    if anchor_page in toc_pages or not (lo <= anchor_page <= hi):
                        continue
                    anchor_hit = _standalone_heading_hit(
                        row.title, views, anchor_page, max_y=0.36
                    )
                    if anchor_hit is not None and (
                        anchor_best is None or anchor_hit[0] > anchor_best[0]
                    ):
                        anchor_best = (anchor_hit[0], anchor_page)
            if anchor_best is not None:
                existing_standalone = None
                if dest is not None and dest != anchor_best[1]:
                    existing_standalone = _standalone_heading_hit(
                        row.title, views, dest, max_y=0.92
                    )
                if existing_standalone is None or (
                    anchor_best[0] > (best_score or 0.0) + 0.02
                ):
                    dest = anchor_best[1]
                    best_score = anchor_best[0]
            if best_score is not None:
                out.append((row, dest))
                continue
            if row.ident:
                confirmed = None
                for p in range(max(1, lo), min(len(records), hi) + 1):
                    if p in toc_pages or p == dest:
                        continue
                    hit = _heading_match_on_page(
                        row.title,
                        views,
                        p,
                        ident=row.ident,
                        max_y=0.92,
                        require_ident=True,
                    )
                    if hit is None:
                        continue
                    if confirmed is None or hit[0] > confirmed[0] + 1e-9:
                        confirmed = (hit[0], p)
                if confirmed is not None:
                    best_score, dest = confirmed
                else:
                    # If OCR lost the heading identifier entirely, allow only
                    # one unambiguous, high-confidence title-only match.
                    title_hits = []
                    for p in range(max(1, lo), min(len(records), hi) + 1):
                        if p in toc_pages or p == dest:
                            continue
                        hit = _heading_match_on_page(
                            row.title,
                            views,
                            p,
                            ident=row.ident,
                            max_y=0.76,
                            require_ident=False,
                        )
                        if hit is not None and hit[0] >= 1.6:
                            title_hits.append((hit[0], p))
                    if title_hits:
                        top = max(s for s, _p in title_hits)
                        pages = sorted(
                            {p for s, p in title_hits if s >= top - 1e-9}
                        )
                        if len(pages) == 1:
                            dest = pages[0]
                            best_score = top
            else:
                for p in range(max(1, lo), min(len(records), hi) + 1):
                    if p in toc_pages or p == dest:
                        continue
                    hit = _heading_match_on_page(row.title, views, p)
                    if hit is None:
                        continue
                    # Equal scores keep the earlier page in the structural range.
                    if best_score is None or hit[0] > best_score + 1e-9:
                        dest = p
                        best_score = hit[0]
        if dest is not None and dest not in toc_pages:
            out.append((row, dest))
    return out


def extract_structured(doc: dict):
    views = page_views(doc["records"])
    toc_pages, rows = parse_structured_toc(views)
    if not rows:
        return None
    toc_set = {p for p, _ in toc_pages}
    index = PageIndex(doc["records"], doc["features"], views, toc_set)
    hierarchy = printed_hierarchy(rows)
    resolved = resolve_rows(rows, index, toc_set)
    resolved = _refine_structured_resolution(
        rows, resolved, views, doc["records"], doc["features"], toc_set
    )
    outline = build_outline(
        resolved, toc_pages=sorted(toc_set), hierarchy=hierarchy
    )
    tree_outline = None
    tree_row_ids = None
    if _has_trusted_indented_hierarchy(resolved, hierarchy):
        tree_row_ids = []
        tree_outline = build_outline(
            resolved,
            toc_pages=sorted(toc_set),
            hierarchy=hierarchy,
            trusted_tree=True,
            row_ids_out=tree_row_ids,
        )
    return {
        "views": views, "toc_pages": toc_pages, "rows": rows, "index": index,
        "hierarchy": hierarchy, "resolved": resolved, "outline": outline,
        "tree_outline": tree_outline, "tree_row_ids": tree_row_ids,
    }
