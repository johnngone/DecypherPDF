"""Deterministic bookmark validation helpers.

Merges the page-evidence validator from the hybrid-staged experiment with the
non-IO title/line helpers from the patch-only experiment. No artifact loaders,
file paths or persistence live here.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

WS = re.compile(r"\s+")
NUM_PREFIX = re.compile(
    r"^\s*(?:chapter|section|part|appendix)?\s*(?:[0-9]{1,2}(?:\.[0-9]{1,3})*|[IVXLC]{1,6})[.)]?\s+",
    re.I,
)
RUNIN_PREFIX = re.compile(
    r"^\s*(?:(?i:chapter|section|part|appendix)\s+)?"
    r"(?:(?P<num>[0-9]{1,2}(?:[.,][0-9lI]{1,3})*)[.)]?|(?P<roman>[IVXLC]{1,6})[.)])\s+"
)
LEADER = re.compile(r"(?:\.\s*){2,}|[.·…_]{3,}")
NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "that", "the", "their", "this", "to", "under", "upon",
    "with", "within", "using", "used", "its", "it", "no", "not",
}

COVER_TITLES = {"cover", "front cover", "frontcover"}
JUNK_TITLE = re.compile(
    r"(?i)^(?:<deleted>|deleted|contents|table of contents|index|illustrations?|"
    r"list of (?:illustrations?|figures?|tables?)|page|fig\.?|figure)\b"
)
CAPTION_LIKE = re.compile(
    r"(?i)^(?:fig(?:ure)?\.?\s*\d|piping diagram|wiring diagram|schematic|sectional view|"
    r"diagrammatic\b|diagram\b|illustration|photograph|layout drawing|general arrangement|"
    r"exploded view|looking toward|exterior view|interior view|side view|front view|"
    r"cross[- ]section|parts list|table\s+\d|chart\b|plate\s*\d)"
)
GENERIC_STRUCT = re.compile(
    r"(?i)^(?:front\s+)?cover$|^(?:half[- ]?)?title(?:\s+page)?$|^contents$|^table of contents$|"
    r"^index$|^preface(?:\b.*)?$|^(?:fold[- ]?out|foldout)(?:\s+diagram)?\b.*$|"
    r"^(?:diagram|plate|figure)\b.*$"
)


@lru_cache(maxsize=32768)
def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00ad", "")
    s = LEADER.sub(" ", s)
    s = NON_ALNUM.sub(" ", s)
    return WS.sub(" ", s).strip()


@lru_cache(maxsize=32768)
def strip_ident(s: str) -> str:
    """Remove a leading section identifier (number / roman / chapter word)."""
    s2 = LEADER.sub(" ", s or "")
    m = NUM_PREFIX.match(s2)
    if m and len(s2) - m.end() >= 3:
        return s2[m.end():].strip()
    return s2.strip()


@lru_cache(maxsize=32768)
def norm_title(s: str) -> str:
    return norm_text(strip_ident(s))


@lru_cache(maxsize=32768)
def content_tokens(s: str) -> tuple[str, ...]:
    return tuple(t for t in norm_title(s).split() if t not in STOP and len(t) > 1)


def _tok_match(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.45:
        return 0.0
    if len(a) >= 4 and len(b) >= 4 and (a in b or b in a) and min(len(a), len(b)) / max(len(a), len(b)) >= 0.7:
        return 0.95
    return SequenceMatcher(None, a, b).ratio()


def title_sim(title: str, text: str) -> float:
    """Similarity between a candidate bookmark title and a page line / snippet."""
    na = norm_title(title)
    nb = norm_text(text)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ca, cb = na.replace(" ", ""), nb.replace(" ", "")
    cmin, cmax = min(len(ca), len(cb)), max(len(ca), len(cb))
    if cmin >= 12 and cmax > 0 and (ca in cb or cb in ca) and cmin / cmax >= 0.72:
        return max(0.88, min(0.99, 0.84 + 0.15 * cmin / cmax))
    ratio = SequenceMatcher(None, ca, cb).ratio()
    ta = content_tokens(title)
    if not ta:
        return ratio
    tb = [t for t in nb.split() if t not in STOP and len(t) > 1]
    if not tb:
        return ratio
    matched = 0.0
    for t in ta:
        best = 0.0
        for u in tb:
            m = _tok_match(t, u)
            if m > best:
                best = m
            if best >= 1.0:
                break
        if best >= 0.76:
            matched += best
    cov = matched / len(ta)
    if len(ta) == 1 and len(tb) > 1 and len(tb) > len(ta) + 1:
        # generic one-word title matched inside a longer heading
        cov *= 0.78
    return max(ratio, cov * 0.96, 0.0)


def coverage(title: str, region_text: str) -> float:
    ta = content_tokens(title)
    if not ta:
        return 0.0
    tb = [t for t in norm_text(region_text).split() if t not in STOP and len(t) > 1]
    if not tb:
        return 0.0
    matched = 0.0
    for t in ta:
        best = max((_tok_match(t, u) for u in tb), default=0.0)
        if best >= 0.74:
            matched += best
    return matched / len(ta)


def filter_boilerplate(lines: list[list[dict]]) -> list[list[dict]]:
    """Drop repeated running header/footer lines (top 10% / bottom 8% bands).

    A line key is the normalised text with digits removed; keys repeated on at
    least max(3, 8% of pages) pages are treated as boilerplate. Real headings
    are unique and survive; unique first-page headings in the same band survive.
    """
    n = len(lines)
    if n < 6:
        return lines
    counts: Counter = Counter()
    for ls in lines:
        keys = set()
        for ln in ls:
            if ln["y0"] <= 0.10 or ln["y1"] >= 0.92:
                k = re.sub(r"\d+", "", norm_text(ln["text"]))
                if len(k) >= 6:
                    keys.add(k)
        for k in keys:
            counts[k] += 1
    thr = max(3, int(0.08 * n))
    boiler = {k for k, c in counts.items() if c >= thr}
    if not boiler:
        return lines
    out = []
    for ls in lines:
        kept = []
        for ln in ls:
            if ln["y0"] <= 0.10 or ln["y1"] >= 0.92:
                k = re.sub(r"\d+", "", norm_text(ln["text"]))
                if len(k) >= 6 and k in boiler:
                    continue
            kept.append(ln)
        out.append(kept)
    return out


def _heading_like(title: str, window_text: str) -> bool:
    """True when window text looks like a heading carrying the title rather
    than a prose sentence or table cell that merely mentions its words."""
    ta = content_tokens(title)
    tb = [t for t in norm_text(window_text).split() if t not in STOP and len(t) > 1]
    if not tb:
        return False
    if len(tb) > len(ta) + 2:
        return False
    if len(window_text) > max(80, len(title) * 2.0 + 25):
        return False
    return True


def _starts_with_title(title: str, window_text: str) -> bool:
    """True when the window begins with the title (optionally after a section
    number) and may continue into following prose or wrapped heading text."""
    nt = norm_title(title)
    nw = norm_text(window_text)
    if not nt or not nw:
        return False
    if nw.startswith(nt):
        return True
    pos = nw.find(nt)
    if pos <= 0 or pos > len(nt) + 14:
        return False
    prefix = nw[:pos]
    return all(ch.isdigit() or ch.isspace() or ch in "lI" for ch in prefix)


def _page_metrics(lines: list[dict]):
    sizes = [float(ln.get("size") or 0.0) for ln in lines if float(ln.get("size") or 0.0) > 0]
    sizes.sort()
    med = sizes[len(sizes) // 2] if sizes else 0.0
    n = len(lines)
    short = sum(1 for ln in lines if len(ln["text"].split()) <= 3) / max(1, n)
    table_like = n >= 100 and short >= 0.65
    return med, table_like


def page_evidence(lines: list[dict], title: str, top_frac: float = 0.5) -> dict:
    """Measure heading-like matches of `title` on a page.

    Only heading-like line windows count. On table-like pages (>=100 lines,
    mostly <=3-word cells) the matching window must additionally be display-like
    (bold, or font size >= 1.12x page median) or sit in the top 12% band.
    """
    med, table_like = _page_metrics(lines)
    sorted_lines = sorted(lines, key=lambda ln: (ln["y0"], ln["x0"]))

    def disp(ln):
        return bool(ln.get("bold")) or (med > 0 and float(ln.get("size") or 0.0) >= med * 1.3)

    def runin_prefix(text):
        """(heading text, identifier, dotted?, display-like?) for a run-in line."""
        match = RUNIN_PREFIX.match(text)
        if not match:
            return None
        rest = text[match.end():]
        split = re.search(r"[.:;]\s+", rest)
        if not split:
            return None
        head = rest[: split.start()].strip()
        words = head.split()
        if not (1 <= len(words) <= 12) or len(head) > 90:
            return None
        if not head or not (head[0].isupper() or head[0].isdigit()):
            return None
        small = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}
        significant = [
            w.strip(".,;:()[]")
            for w in words
            if len(w.strip(".,;:()[]")) >= 2
            and w.strip(".,;:()[]").lower() not in small
        ]
        if not significant or not all(w[0].isupper() for w in significant):
            return None
        num = match.group("num") or ""
        dotted = bool(num and re.search(r"[.,]", num))
        return head, num or match.group("roman") or "", dotted

    wins_y = []  # (text, y0, display_like, x0)
    runin_candidates = []
    for i, ln in enumerate(sorted_lines):
        x0 = float(ln.get("x0") or 0.0)
        display = disp(ln)
        wins_y.append((ln["text"], ln["y0"], display, x0))
        prefix = runin_prefix(ln["text"])
        if prefix:
            head, _ident, dotted = prefix
            runin_candidates.append((head, ln["y0"], display, x0, dotted))
        if i + 1 < len(sorted_lines):
            nxt = sorted_lines[i + 1]
            gap = nxt["y0"] - ln["y1"]
            if -0.008 <= gap <= 0.02 and 0.0 <= nxt["x0"] - ln["x0"] <= 0.35:
                wins_y.append((ln["text"] + " " + nxt["text"], ln["y0"], display or disp(nxt), x0))
            if 0.0 <= nxt["y0"] - ln["y1"] <= 0.03 and abs(nxt["x0"] - ln["x0"]) <= 0.08:
                wins_y.append((ln["text"] + " " + nxt["text"], ln["y0"], display or disp(nxt), x0))
                if i + 2 < len(sorted_lines):
                    n3 = sorted_lines[i + 2]
                    if 0.0 <= n3["y0"] - nxt["y1"] <= 0.03 and abs(n3["x0"] - ln["x0"]) <= 0.08:
                        wins_y.append((ln["text"] + " " + nxt["text"] + " " + n3["text"], ln["y0"], display or disp(nxt) or disp(n3), x0))
    runin_score = 0.0
    runin_line, runin_y, runin_x, runin_display, runin_dotted = "", None, None, False, False
    for head, y0, display, x0, dotted in runin_candidates:
        if _heading_like(title, head) and _starts_with_title(title, head):
            score = title_sim(title, head)
            if score > runin_score:
                runin_score = score
                runin_line = head
                runin_y = y0
                runin_x = x0
                runin_display = display
                runin_dotted = dotted
    top_score = 0.0
    top_line, top_y0, top_x = "", None, None
    any_score = 0.0
    any_line, any_y0, any_x = "", None, None
    head_score = 0.0
    head_line, head_y0, head_x = "", None, None
    for text, y0, display, x0 in wins_y:
        # A page that merely contains a table below its prose is not a table
        # page. Allow short multi-word heading phrases through even when the
        # global table heuristic fired; strict mode's position rule still
        # rejects low table sub-labels.
        phrase_like = (
            len(text.split()) >= 2
            and bool(norm_title(title))
            and norm_title(title) == norm_title(text)
        )
        if table_like and not (display or y0 <= 0.12 or phrase_like):
            continue
        sc = title_sim(title, text)
        if _starts_with_title(title, text) and sc > any_score:
            any_score, any_line, any_y0, any_x = sc, text, y0, x0
        hl = _heading_like(title, text)
        if hl and sc > head_score:
            head_score, head_line, head_y0, head_x = sc, text, y0, x0
        if hl and y0 <= top_frac and sc > top_score:
            top_score, top_line, top_y0, top_x = sc, text, y0, x0
    top_region = " ".join(ln["text"] for ln in sorted_lines if ln["y0"] <= top_frac + 0.1)
    full_text = " ".join(ln["text"] for ln in sorted_lines)
    return {
        "top_score": round(top_score, 3),
        "top_line": top_line[:160],
        "top_y": top_y0,
        "top_x": top_x,
        "any_score": round(any_score, 3),
        "any_line": any_line[:160],
        "any_y": any_y0,
        "any_x": any_x,
        "head_score": round(head_score, 3),
        "head_line": head_line[:160],
        "head_y": head_y0,
        "head_x": head_x,
        "runin_score": round(runin_score, 3),
        "runin_line": runin_line[:160],
        "runin_y": runin_y,
        "runin_x": runin_x,
        "runin_display": runin_display,
        "runin_dotted": runin_dotted,
        "top_coverage": round(coverage(title, top_region), 3),
        "full_coverage": round(coverage(title, full_text), 3),
        "table_like": table_like,
    }


def _heading_position_ok(title: str, y, line, *, strict: bool) -> bool:
    """A heading low on the page is accepted only when its text is an exact
    title match after removing a leading section/list identifier. This keeps
    genuine lower-page headings (e.g. "Report Organization") while rejecting
    table sub-labels such as "II. Revenue service tests" for a "Revenue
    service test" bookmark."""
    try:
        yf = float(y)
    except (TypeError, ValueError):
        return False
    if not strict or yf <= 0.72:
        return True
    nt = norm_title(title)
    nl = norm_title(str(line or ""))
    return bool(nt) and nt == nl


def _page_is_spread(lines: list[dict]) -> bool:
    """True only when page-size metadata identifies a landscape spread."""
    for ln in lines or []:
        size = ln.get("_page_size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            try:
                width, height = float(size[0]), float(size[1])
            except (TypeError, ValueError):
                return False
            return width > 1.22 * height
    return False


def _is_contents_listing_page(lines: list[dict], region_x=None) -> bool:
    """True when the page itself is a printed contents/index listing.

    On a known landscape spread, the listing label only applies to its own
    horizontal region: an INDEX half on the left does not invalidate a real
    section heading in the right half. On ordinary portrait pages (including
    two-column index pages) the whole page remains a listing.
    """
    ordered = sorted(
        lines or [],
        key=lambda ln: (float(ln.get("y0") or 0.0), float(ln.get("x0") or 0.0)),
    )
    labels = []
    for ln in ordered[:40]:
        y0 = float(ln.get("y0") or 0.0)
        if y0 > 0.30:
            break
        txt = norm_text(ln.get("text") or "").strip(" .:")
        if txt in {"index", "contents", "table of contents"} or txt.startswith(
            ("table of contents", "contents ", "index ")
        ):
            labels.append(float(ln.get("x0") or 0.0))
    if not labels:
        return False
    if region_x is None or not _page_is_spread(lines):
        return True
    try:
        rx = float(region_x)
    except (TypeError, ValueError):
        return True
    return any(abs(label_x - rx) <= 0.30 for label_x in labels)


def validate_page(lines: list[dict], title: str, strict: bool = True) -> tuple[bool, dict]:
    """Accept a destination page when the title appears heading-like there, or
    when a long window (merged heading + following prose, or wrapped lines)
    carries the title near the top of the page."""
    ev = page_evidence(lines, title)
    thr = 0.78 if strict else 0.68
    ok = False
    accepted_x = None
    # A short display-like line low on the page is often a table sub-label
    # ("II. Revenue service tests") rather than the start of the section.
    # Low-page matches therefore need an exact title match (after a leading
    # identifier is removed); high-page matches keep the normal tolerance.
    head_position_ok = _heading_position_ok(
        title, ev.get("head_y"), ev.get("head_line"), strict=strict
    )
    if (
        head_position_ok
        and ev["head_score"] >= thr
        and (ev["full_coverage"] >= 0.62 or ev["head_score"] >= 0.9)
    ):
        ok = True
        accepted_x = ev.get("head_x")
    if not ok and ev["top_score"] >= 0.8 and ev["top_coverage"] >= 0.62:
        ok = True
        accepted_x = ev.get("top_x")
    # Wrapped multi-line heading / line starting with the title.
    if not ok and ev["any_score"] >= 0.9 and ev["top_coverage"] >= 0.7:
        if _heading_position_ok(
            title, ev.get("any_y"), ev.get("any_line"), strict=strict
        ):
            ok = True
            accepted_x = ev.get("any_x")
    # Run-in paragraph headings (``2.4.3.1 High Voltage Divider Network. The...``)
    # need a dotted section identifier (or display styling), may not sit at the
    # bottom of a page unless display-styled, and are checked against the real
    # page coverage rather than a short numbered-step prefix.
    if (
        not ok
        and ev.get("runin_score", 0.0) >= 0.9
        and ev.get("full_coverage", 0.0) >= 0.7
        and (ev.get("runin_dotted") or ev.get("runin_display"))
        and (
            float(ev.get("runin_y") if ev.get("runin_y") is not None else 1.0) <= 0.82
            or ev.get("runin_display")
        )
    ):
        ok = True
        accepted_x = ev.get("runin_x")
    if ok and strict and _is_contents_listing_page(lines, accepted_x):
        # A contents/index entry is not a body section destination. Allow
        # bookmarks that intentionally name the contents/index page itself.
        nt = norm_text(title)
        if not any(word in nt for word in ("index", "contents")):
            ok = False
    return ok, ev


def clean_ws(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def clean_title_text(s) -> str:
    s = clean_ws(s)
    s = re.sub(r"(?:\.\s*){2,}|[·…]{2,}", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" .;:-")
    return s


def is_cover(title: str) -> bool:
    return norm_title(title) in COVER_TITLES


def is_junk_title(title: str) -> bool:
    return bool(JUNK_TITLE.match(clean_ws(title)))


def is_caption_like(title: str) -> bool:
    return bool(CAPTION_LIKE.match(clean_ws(title)))


def cleaned_lines(lines: list[list[dict]]) -> list[list[dict]]:
    """Drop OCR junk lines and merge same-baseline fragments so heading windows can form."""
    out = []
    for ls in lines:
        keep = []
        for ln in ls:
            t = (ln.get("text") or "").strip()
            alnum = [c for c in t if c.isalnum()]
            if len(alnum) >= 2 and any(c.isalpha() for c in alnum):
                keep.append(dict(ln))
        keep.sort(key=lambda ln: (ln["y0"], ln["x0"]))
        merged: list[dict] = []
        for ln in keep:
            if merged:
                cur = merged[-1]
                same_line = abs(ln["y0"] - cur["y0"]) <= 0.012
                gap = ln["x0"] - cur.get("x1", cur["x0"] + 0.01)
                if same_line and -0.01 <= gap <= 0.06:
                    cur["text"] = (cur["text"] + " " + ln["text"]).strip()
                    cur["x1"] = max(cur.get("x1", 0), ln.get("x1", 0))
                    cur["y1"] = max(cur.get("y1", 0), ln.get("y1", 0))
                    cur["size"] = max(cur.get("size", 0), ln.get("size", 0))
                    continue
            merged.append(ln)
        out.append(merged)
    return out


def running_header_keys(lines: list[list[dict]]) -> set[str]:
    """Normalized top-of-page strings that repeat on >=2 pages (running headers)."""
    freq: dict[str, int] = {}
    for ls in lines:
        seen = set()
        for ln in sorted(ls, key=lambda x: (x["y0"], x["x0"]))[:2]:
            if ln["y0"] <= 0.10:
                key = re.sub(r"\d+", " ", norm_text(ln["text"]))
                key = " ".join(key.split())
                if len(key) >= 4 and key not in seen:
                    seen.add(key)
                    freq[key] = freq.get(key, 0) + 1
    return {k for k, v in freq.items() if v >= 2}


def _running_header_match(ev: dict, header_keys: set[str]) -> bool:
    if not header_keys:
        return False
    for key in ("head", "top"):
        y = ev.get(f"{key}_y")
        ln = ev.get(f"{key}_line") or ""
        if y is None or y > 0.105 or not ln:
            continue
        nln = " ".join(re.sub(r"\d+", " ", norm_text(ln)).split())
        if not nln:
            continue
        for h in header_keys:
            if h and (nln == h or nln.startswith(h + " ") or (" " + h + " ") in (" " + nln + " ")):
                return True
    return False


def is_table_like(page_lines: list[dict]) -> bool:
    n = len(page_lines)
    if n < 35:
        return False
    mean_words = sum(len(ln["text"].split()) for ln in page_lines) / n
    numratio = sum(1 for ln in page_lines if re.search(r"\d", ln["text"])) / n
    return (mean_words <= 5.0 and numratio >= 0.15) or (n >= 70 and mean_words <= 6.0 and numratio >= 0.13)


class SearchIndex:
    """Pre-tokenised page index for fast title-candidate search (from hybrid-staged)."""

    def __init__(self, lines: list[list[dict]]):
        self.lines = lines
        self.n = len(lines)
        self.tokens: list[set[str]] = []
        for p in range(self.n):
            toks = set()
            for ln in lines[p]:
                for t in norm_text(ln["text"]).split():
                    if t not in STOP and len(t) > 1:
                        toks.add(t)
            self.tokens.append(toks)

    def evidence(self, page: int, title: str) -> dict:
        return page_evidence(self.lines[page - 1], title)

    def search(self, title: str, exclude=(), top_k: int = 5, min_head: float = 0.70, min_top: float = 0.80):
        ttoks = content_tokens(title)
        if not ttoks:
            return []
        excl = set(exclude)
        out = []
        for p in range(1, self.n + 1):
            if p in excl:
                continue
            toks = self.tokens[p - 1]
            hit = 0
            for t in ttoks:
                if t in toks or any(
                    len(t) >= 4 and len(u) >= 3 and (u.startswith(t) or t.startswith(u)) for u in toks
                ):
                    hit += 1
            if hit / len(ttoks) < 0.5:
                continue
            ev = page_evidence(self.lines[p - 1], title)
            if ev["head_score"] >= min_head or ev["top_score"] >= min_top:
                out.append(
                    {
                        "page": p,
                        **ev,
                        "score": round(max(ev["head_score"], ev["top_score"] * 0.95, ev["any_score"] * 0.85), 3),
                    }
                )
        out.sort(key=lambda x: (-x["head_score"], -x["top_score"], -x["full_coverage"], x["page"]))
        return out[:top_k]


def accept_lenient(ev: dict, confidence: str = "medium") -> bool:
    if confidence == "low":
        return False
    if ev.get("head_score", 0.0) >= 0.62 and ev.get("full_coverage", 0.0) >= 0.5:
        return True
    if ev.get("top_score", 0.0) >= 0.72 and ev.get("top_coverage", 0.0) >= 0.5:
        return True
    if confidence == "high" and ev.get("any_score", 0.0) >= 0.86 and ev.get("full_coverage", 0.0) >= 0.8:
        return True
    return False


def lenient_destination(lines: list[dict], title: str, ev: dict) -> bool:
    """Lenient evidence still may not point at a low table label or a
    contents/index listing for a body section."""
    runin_ok = (
        ev.get("runin_score", 0.0) >= 0.9
        and ev.get("full_coverage", 0.0) >= 0.7
        and (ev.get("runin_dotted") or ev.get("runin_display"))
        and (
            float(ev.get("runin_y") if ev.get("runin_y") is not None else 1.0) <= 0.82
            or ev.get("runin_display")
        )
    )
    if not runin_ok and not accept_lenient(ev, "medium"):
        return False
    if runin_ok:
        region_x = ev.get("runin_x")
    else:
        region_x = (
            ev.get("head_x")
            if ev.get("head_score", 0.0) >= 0.62
            else (ev.get("top_x") if ev.get("top_score", 0.0) >= 0.72 else ev.get("any_x"))
        )
    if _is_contents_listing_page(lines, region_x):
        nt = norm_text(title)
        if not any(word in nt for word in ("index", "contents")):
            return False
    if ev.get("head_score", 0.0) >= 0.62 and ev.get("full_coverage", 0.0) >= 0.5:
        if not _heading_position_ok(
            title, ev.get("head_y"), ev.get("head_line"), strict=True
        ):
            return False
    if ev.get("any_score", 0.0) >= 0.86 and ev.get("full_coverage", 0.0) >= 0.8:
        if not _heading_position_ok(
            title, ev.get("any_y"), ev.get("any_line"), strict=True
        ):
            return False
    return True


def top_lines_text(lines_page: list[dict], k: int = 6, max_chars: int = 220) -> str:
    ls = sorted(lines_page, key=lambda ln: (ln["y0"], ln["x0"]))
    ls = [ln for ln in ls if ln["text"].strip()][:k]
    return " | ".join(ln["text"][:72] for ln in ls)[:max_chars]


def display_page_lines(lines_page: list[dict], k: int = 4, max_chars: int = 150) -> str:
    """Top lines for row evidence, with standalone printed folio numbers removed to avoid physical-page confusion."""
    ls = sorted(lines_page, key=lambda ln: (ln["y0"], ln["x0"]))
    out = []
    for ln in ls:
        t = ln["text"].strip()
        if not t or re.fullmatch(r"\d{1,4}", t):
            continue
        t = re.sub(r"^\d{1,4}\s+", "", t)
        if not t:
            continue
        out.append(t[:72])
        if len(out) >= k:
            break
    return " | ".join(out)[:max_chars]


def best_line_summary(ev: dict) -> str:
    """Compact description of the strongest heading-like evidence."""
    cand = []
    for key in ("head", "top", "any"):
        sc = float(ev.get(f"{key}_score") or 0.0)
        ln = ev.get(f"{key}_line") or ""
        if ln:
            cand.append((sc, key, ln))
    if not cand:
        return "no matching line"
    sc, key, ln = max(cand)
    return f"{key}='{ln[:80]}' sim={sc:.2f}"


def detect_toc_pages(lines: list[list[dict]]) -> list[int]:
    """Detect printed contents/index listing pages (never bookmark destinations except for a Contents/Index entry)."""
    out = []
    for p, ls in enumerate(lines, start=1):
        if not ls:
            continue
        top_lines = [ln["text"].strip() for ln in sorted(ls, key=lambda ln: (ln["y0"], ln["x0"]))[:4]]
        leaders = sum(1 for ln in ls if re.search(r"(?:\.\s*){4,}|\.{5,}", ln["text"]))
        trailing_num = sum(
            1
            for ln in ls
            if re.search(r"[A-Za-z].*\s\d{1,4}\s*$", ln["text"].strip()) and len(ln["text"].strip()) <= 70
        )
        contents_heading = any(
            len(t) <= 45 and re.match(r"(?i)^(?:\W*\w{0,4}\W*)?(?:table of\s+)?contents\b", t) for t in top_lines[:3]
        )
        index_heading = any(
            len(t) <= 40 and re.match(r"(?i)^(?:\d{1,4}\s+)?index\b(?:\s+\d{1,4})?\s*$", t) for t in top_lines[:3]
        )
        if contents_heading and len(ls) >= 8:
            out.append(p)
        elif leaders >= 6 and leaders / len(ls) >= 0.28:
            out.append(p)
        elif index_heading and len(ls) >= 8:
            out.append(p)
        elif trailing_num >= 10 and p <= 20 and len(ls) >= 15:
            out.append(p)
    return out


_IDENT_PREFIX = re.compile(r"^\s*(?:(chapter|section|part|appendix)\s+)?([0-9]{1,3}|[IVXLC]{1,6})\b[\.\)\-:]?\s+", re.I)


def identifier_on_page(title: str, raw_page_lines: list[dict]) -> bool:
    """If a title starts with a printed chapter/section identifier, require that identifier in the page-top text."""
    m = _IDENT_PREFIX.match(title or "")
    if not m:
        return True
    ident = m.group(2)
    target = str(int(ident)) if ident.isdigit() else ident.upper()
    for ln in sorted(raw_page_lines, key=lambda x: (x["y0"], x["x0"]))[:8]:
        if ln["y0"] > 0.32:
            break
        for tok in re.findall(r"[A-Za-z]{1,6}|\d{1,4}", ln["text"]):
            ntok = str(int(tok)) if tok.isdigit() else tok.upper()
            if ntok == target:
                return True
    return False


def validate_destination(
    title: str,
    page: int,
    n: int,
    lines: list[list[dict]],
    confidence: str = "medium",
    toc_pages: list[int] | None = None,
    header_keys: set[str] | None = None,
) -> dict:
    """Validate that `title` is a plausible bookmark destination on physical `page`.

    Returns {"ok": bool, "rule": str, "ev": {...}}. Rules:
      - page bounds
      - TOC/index listing pages are not destinations unless the entry itself is Contents/Index
      - strict page-evidence rule copied from hybrid-staged validate.py, plus the matching heading
        must be in the upper half of the page (not a body/table mention)
      - lenient page-evidence fallback for medium/high confidence (same thresholds as hybrid-staged)
      - structural rules for generic editorial labels (cover/title page/foldout...)
    """
    if not isinstance(page, int) or not (1 <= page <= n):
        return {"ok": False, "rule": "page_out_of_bounds", "ev": {}}
    nt = norm_title(title)
    toc_pages = toc_pages or []
    if page in toc_pages and nt not in {"contents", "table of contents", "index"}:
        return {"ok": False, "rule": "toc_or_index_listing_page", "ev": {}}
    if nt in COVER_TITLES:
        if page == 1:
            return {"ok": True, "rule": "structural_cover_page1", "ev": {}}
        return {"ok": False, "rule": "cover_must_be_page1", "ev": {}}
    ev = page_evidence(lines[page - 1], title)
    if header_keys and _running_header_match(ev, header_keys):
        return {"ok": False, "rule": "running_header_match_only", "ev": ev}
    upper = (ev.get("head_y") is not None and ev["head_y"] <= 0.92) or float(ev.get("top_score") or 0.0) >= 0.78
    top_line_len = len(ev.get("top_line") or "")
    heading_ok = (
        ev.get("head_score", 0.0) >= 0.78
        and ev.get("full_coverage", 0.0) >= 0.62
        and upper
    )
    top_ok = (
        ev.get("top_score", 0.0) >= 0.82
        and ev.get("top_coverage", 0.0) >= 0.62
        and ev.get("top_y") is not None
        and ev["top_y"] <= 0.35
        and top_line_len <= max(75, len(title) * 1.8 + 25)
    )
    # tighter than hybrid's lenient fallback: near-complete heading match or short top-line match
    lenient_ok = upper and (
        (ev.get("head_score", 0.0) >= 0.72 and ev.get("full_coverage", 0.0) >= 0.70 and len(ev.get("head_line") or "") <= max(85, len(title) * 2.2 + 25))
        or (
            ev.get("top_score", 0.0) >= 0.78
            and ev.get("top_coverage", 0.0) >= 0.62
            and top_line_len <= max(85, len(title) * 2.0 + 25)
            and ev.get("top_y") is not None
            and ev["top_y"] <= 0.4
        )
        or (confidence == "high" and accept_lenient(ev, confidence) and top_line_len <= max(95, len(title) * 2.2 + 25))
    )
    # table-like destination pages: only allow specific multi-token titles matching a multi-word heading-like line
    if is_table_like(lines[page - 1]):
        tok_n = len(content_tokens(title))
        hl_words = len((ev.get("head_line") or "").split())
        top_heading = (
            ev.get("head_score", 0.0) >= 0.90
            and ev.get("full_coverage", 0.0) >= 0.80
            and ev.get("head_y") is not None
            and ev["head_y"] <= 0.15
            and hl_words >= 2
        )
        hl_ok = top_heading or (
            ev.get("full_coverage", 0.0) >= 0.65
            and hl_words >= 3
            and (
                ev.get("head_score", 0.0) >= 0.78
                or (ev.get("head_score", 0.0) >= 0.70 and ev.get("head_y") is not None and ev["head_y"] <= 0.45)
            )
        )
        if tok_n < 3 and not top_heading:
            return {"ok": False, "rule": "table_like_page_weak_heading", "ev": ev}
        if not hl_ok:
            return {"ok": False, "rule": "table_like_page_weak_heading", "ev": ev}
    if heading_ok:
        return {"ok": True, "rule": "strict_page_evidence", "ev": ev}
    if top_ok:
        return {"ok": True, "rule": "strict_top_line_evidence", "ev": ev}
    if lenient_ok:
        return {"ok": True, "rule": "lenient_page_evidence", "ev": ev}
    # structural generic labels
    if re.match(r"(?i)^(?:half[- ]?)?title(?:\s+page)?$", clean_ws(title)):
        if page <= 15 and len(lines[page - 1]) >= 1:
            return {"ok": True, "rule": "structural_title_page_frontmatter", "ev": ev}
        return {"ok": False, "rule": "title_page_not_frontmatter", "ev": ev}
    if re.match(r"(?i)^(?:publication|copyright|imprint)(?:\s+page)?$|^imprint$", clean_ws(title)):
        ptxt = " ".join(ln["text"] for ln in lines[page - 1]).lower()
        if page <= 12 and any(k in ptxt for k in ("copyright", "all rights reserved", "isbn", "printed in", "printing")):
            return {"ok": True, "rule": "structural_publication_page", "ev": ev}
        return {"ok": False, "rule": "not_publication_page", "ev": ev}
    if re.match(r"(?i)^(?:fold[- ]?out|foldout)(?:\s+diagram)?\b", clean_ws(title)) or re.match(
        r"(?i)^(?:diagram|plate)\b", clean_ws(title)
    ):
        page_txt = norm_text(" ".join(ln["text"] for ln in lines[page - 1]))
        has_kw = any(
            k in page_txt
            for k in ("diagram", "plate", "piping", "schematic", "wiring", "equipment", "locomotive", "brake")
        )
        if (len(lines[page - 1]) <= 30 or has_kw) and page >= 2:
            return {"ok": True, "rule": "structural_diagram_page", "ev": ev}
        return {"ok": False, "rule": "not_diagram_like", "ev": ev}
    if heading_ok or top_ok or accept_lenient(ev, confidence):
        return {"ok": False, "rule": "evidence_not_heading_like_or_not_near_top", "ev": ev}
    return {"ok": False, "rule": "page_evidence_failed", "ev": ev}


def _sentence_like(txt: str) -> bool:
    words = txt.split()
    if len(words) > 10 or len(txt) > 85:
        return True
    low_words = [w.strip(".,;:()[]\"'").lower() for w in words]
    stops = sum(1 for w in low_words if w in STOP)
    if stops >= 3:
        return True
    if txt.rstrip().endswith(".") and not txt.isupper():
        return True
    return False


def structural_candidates(idx: int, lines: list[list[dict]], outline: list[dict], max_n: int = 30) -> list[dict]:
    """Compact list of non-outline pages that look like section starts / diagrams.

    Deterministic, no model scouting. Used only to make 'add' patches possible.
    `idx` is accepted for API compatibility with the experiment dispatcher.
    """
    n = len(lines)
    used = {int(r["page"]) for r in outline}
    toc_pages = set(detect_toc_pages(lines))
    # detect repeated top-of-page lines (running headers)
    freq: dict[str, int] = {}
    for p in range(n):
        seen = set()
        for ln in sorted(lines[p], key=lambda x: (x["y0"], x["x0"]))[:3]:
            if ln["y0"] <= 0.12:
                key = re.sub(r"\d+", "", norm_text(ln["text"]))
                if key and key not in seen:
                    seen.add(key)
                    freq[key] = freq.get(key, 0) + 1
    kw_upper, larges, diagrams = [], [], []
    seen_pages = set()
    kw_re = re.compile(
        r"(?i)\b(contents|appendix|part\b|chapter\b|executive summary|preface|foreword|introduction|"
        r"conclusion|references|glossary|abstract|acknowledg\w*|plate|piping diagram|schematic)\b"
    )
    for p in range(1, n + 1):
        if p in used or p in toc_pages:
            continue
        ls = sorted(lines[p - 1], key=lambda ln: (ln["y0"], ln["x0"]))
        if not ls:
            continue
        med = sorted(ln.get("size", 0) for ln in ls)[len(ls) // 2] if ls else 0
        # diagram / plate / sparse page candidates (after front matter)
        if p > 12:
            diag_lines = [
                ln["text"].strip()
                for ln in ls
                if len(ln["text"].strip()) <= 55
                and len(ln["text"].strip().split()) <= 8
                and re.match(r"(?i)^(?:plate\b|piping diagram|wiring diagram|schematic\b|diagram\b|fig(?:ure)?\.?\s*\d)", ln["text"].strip())
            ]
            sparse = len(ls) <= 8
            if diag_lines:
                diagrams.append({"page": p, "line": diag_lines[0][:85], "y": round(ls[0]["y0"], 2), "why": "diagram", "next": top_lines_text(ls, 2, 90), "prio": 2})
                seen_pages.add(p)
            elif sparse:
                diagrams.append({"page": p, "line": top_lines_text(ls, 1, 80), "y": round(ls[0]["y0"], 2), "why": "diagram", "next": top_lines_text(ls, 2, 90), "prio": 1})
                seen_pages.add(p)
        for i, ln in enumerate(ls[:10]):
            if ln["y0"] > 0.48:
                break
            txt = ln["text"].strip()
            if len(txt) < 3:
                continue
            key = re.sub(r"\d+", "", norm_text(txt))
            if ln["y0"] <= 0.12 and freq.get(key, 0) >= 3:
                continue  # running header
            letters = [c for c in txt if c.isalpha()]
            upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
            kw = kw_re.search(txt)
            size_boost = med > 0 and ln.get("size", 0) >= 1.18 * med and len(ls) > 6
            if _sentence_like(txt):
                continue
            heading_like = bool(kw) or (upper_ratio >= 0.8 and len(letters) >= 4) or size_boost
            if not heading_like:
                continue
            nxt = " | ".join(x["text"][:60] for x in ls[i + 1 : i + 3]) if i + 1 < len(ls) else ""
            rec = {
                "page": p,
                "line": txt[:85],
                "y": round(ln["y0"], 2),
                "why": "keyword" if kw else ("upper" if upper_ratio >= 0.8 else "large"),
                "next": nxt[:110],
            }
            if rec["why"] in ("keyword", "upper"):
                kw_upper.append(rec)
            else:
                larges.append(rec)
            seen_pages.add(p)
            break
    # selection caps
    kw_upper.sort(key=lambda c: (0 if c["why"] == "keyword" else 1, c["page"]))
    kw_sel = sorted(kw_upper[:16], key=lambda c: c["page"])
    large_sel = []  # prose lines detected only by font size were too noisy for add hints
    diagrams.sort(key=lambda c: (-c["prio"], c["page"]))
    diag_sel = sorted(diagrams[:8], key=lambda c: c["page"])
    out = kw_sel + large_sel + diag_sel
    out_pages = {c["page"] for c in out}
    front = []
    for p in range(1, min(12, n) + 1):
        if p in used or p in toc_pages or not lines[p - 1] or p in out_pages:
            continue
        first_lines = sorted(lines[p - 1], key=lambda ln: (ln["y0"], ln["x0"]))[:3]
        if first_lines:
            skip_front = False
            for ln in first_lines:
                if ln["y0"] <= 0.12:
                    k0 = re.sub(r"\d+", "", norm_text(ln["text"]))
                    if k0 and freq.get(k0, 0) >= 2:
                        skip_front = True
                        break
            if skip_front:
                continue  # page begins with a running header (body continuation, not front matter)
        front.append(
            {
                "page": p,
                "line": top_lines_text(lines[p - 1], k=1, max_chars=80),
                "y": round(min(ln["y0"] for ln in lines[p - 1]), 2),
                "why": "front_matter",
                "next": top_lines_text(lines[p - 1], k=3)[:110],
            }
        )
    out.extend(front[:6])
    # first page of each printed contents/index listing block (may be bookmarked as Contents/Index only)
    toc_sorted = sorted(toc_pages)
    for i, p in enumerate(toc_sorted):
        if i > 0 and toc_sorted[i - 1] == p - 1:
            continue
        if p in used or p > n:
            continue
        ls = sorted(lines[p - 1], key=lambda ln: (ln["y0"], ln["x0"]))
        if not ls:
            continue
        out.append(
            {
                "page": p,
                "line": top_lines_text(ls, 2, 70),
                "y": round(ls[0]["y0"], 2),
                "why": "listing",
                "next": top_lines_text(ls, 3, 100),
            }
        )
    out.sort(key=lambda c: c["page"])
    return out[: max_n + len(toc_sorted)]
