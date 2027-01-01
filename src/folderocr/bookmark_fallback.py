"""Deterministic no-LLM bookmark fallback for no-TOC / RapidOCR documents.

Reuses the deterministic v2 extractor (``bookmark_deterministic.py``) as the
default extractor and adds two evidence-based fallbacks for documents where
v2's output is poor:

1. ``refine_uppercase_outline`` -- running-header/footer families + title lines
   + cleaned uppercase headings.
2. ``foldout_outline`` -- page-geometry outliers (physical foldout plates) +
   front-matter anchors (cover / title page / first numbered body page).

Routing (``extract_fallback``) leaves every other document on v2 unchanged.

Public API
----------
extract_fallback(records, features) -> dict
    keys: outline, method, notes, v2_outline, v2_method, fallback_applied,
          diagnostics
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from . import bookmark_deterministic as v2

# presentation-only: keep equipment abbreviations upper-case in smart_title
v2.KEEP_UPPER.update({"EW", "PC"})

WS = re.compile(r"\s+")
STOP = {"the", "a", "an", "of", "and", "for", "with", "to", "in", "on", "or", "by", "from", "at", "as"}
SUBTITLE_STOP = STOP | {"type"}
CONNECTORS = ("WITH ", "AND ", "OR ", "FOR ", "THE ", "OF ", "TO ", "IN ", "ON ", "AT ", "BY ", "AS ")
TRAILING_CONNECTIVES = (" OF", " AND", " WITH", " THE", " FOR", " TO", " OR", " IN", " ON", " AT", " BY", " AS")
TYPE_CODE_RE = re.compile(r"(?i)^type\s*[\w./-]+$")
PAREN_RE = re.compile(r"^\([^)]{2,42}\)$")
BOILERPLATE_RE = re.compile(
    r"""(?ix)^(?:
      maintenance(?:\s*:.*)?|function|overhaul|adjustments?|
      lubrication(?:\s+of\b.*)?|insulating\s+joints|apparatus|test|
      light\s+inspection\s+and\s+heavy\s+inspection|
      light\s+and\s+heavy\s+inspection|
      light\s+inspection|heavy\s+inspection|
      general\s+(?:overhaul|test|inspection|maintenance|repair)|
      power\s+(?:off|on)|
      (?:first|second|third|fourth)\b.*\bposition|
      [a-z]+\s+as\s+per\s+diagram\b.*
    )\s*[:.]?\s*$"""
)


# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------
def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def ratio(a: str, b: str) -> float:
    a, b = norm_key(a), norm_key(b)
    if not a or not b:
        return 0.0
    return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()


def upper_ratio(t: str) -> float:
    letters = [c for c in t if c.isalpha()]
    return (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0


def lower_ratio(t: str) -> float:
    letters = [c for c in t if c.isalpha()]
    return (sum(c.islower() for c in letters) / len(letters)) if letters else 0.0


def is_captionish(t: str) -> bool:
    return bool(re.match(r"(?i)^(?:fig(?:ure)?\.?\s*\d+\s*[.:\-]|table\s+\d|plate\s+\d|chart\s+\d)", t.strip()))


def is_prose_line(t: str) -> bool:
    t = WS.sub(" ", t.strip())
    if len(t) < 24 or is_captionish(t):
        return False
    if len(t.split()) < 4:
        return False
    return lower_ratio(t) >= 0.62


def titlecase_ratio(t: str) -> float:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", t) if w.lower() not in STOP and len(w) > 1]
    if not words:
        return 0.0
    return sum(w[0].isupper() for w in words) / len(words)


def is_titlecase_heading(t: str) -> bool:
    t = WS.sub(" ", t.strip())
    if not (15 <= len(t) <= 85):
        return False
    words = t.split()
    if not (2 <= len(words) <= 10):
        return False
    if t.endswith((".", ",", ";")):
        return False
    if upper_ratio(t) >= 0.60:
        return False
    if not re.search(r"[A-Za-z]{3}", t):
        return False
    if re.match(r"(?i)^(?:fig|figure|table|plate|note|warning|caution|danger|see\b|ref\b|no\.|by\b|chapter\b|section\b)", t):
        return False
    return titlecase_ratio(t) >= 0.75


def is_upper_text(t: str, min_len: int = 4, max_len: int = 85) -> bool:
    t = WS.sub(" ", t.strip())
    if not (min_len <= len(t) <= max_len):
        return False
    if len(t.split()) > 11:
        return False
    if not re.search(r"[A-Za-z]{3}", t):
        return False
    if upper_ratio(t) < 0.86:
        return False
    if sum(c.isdigit() for c in t) > len(t) * 0.34 and len(t.split()) <= 2:
        return False
    if not re.fullmatch(r"[A-Z0-9 .,'()/&\-:;]+", t):
        return False
    return True


def canon_token(tok: str) -> str:
    tok = tok.lower()
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return tok


def significant_tokens(text: str, drop=STOP) -> set[str]:
    return {canon_token(t) for t in re.findall(r"[A-Za-z0-9]+", text.lower()) if t not in drop and len(t) >= 1}


# ---------------------------------------------------------------------------
# page geometry / margins
# ---------------------------------------------------------------------------
def classify_margin(text: str, y: float, W: float, H: float):
    """Classify a line in the top/bottom margin band as printed furniture."""
    tl = text.strip().lower()
    if not tl:
        return None
    top = y < 0.10 * H
    bottom = y > 0.86 * H
    if not (top or bottom):
        return None
    m_form = re.fullmatch(r"\(\s*(\d{3,5})\s*\)?[.,]?", tl)
    if m_form:
        return ("form_code", m_form.group(1))
    m_pw = re.match(r"^pa[sgq]?[eo]?\s*[.,]?\s*(\d{1,4})\s*[.,。a-z]*$", tl)
    if m_pw:
        return ("page_word", int(m_pw.group(1)))
    m_code = re.match(r"^m[\s\-]*(\d{4,6})[\s\-:.]*(\d*)$", tl)
    if m_code:
        return ("doc_code", m_code.group(1))
    m = re.fullmatch(r"[\(\[~—\-.]*\s*(\d{1,4})\s*[\)\]~—\-.,。]*", tl)
    if m:
        if bottom:
            return ("folio", int(m.group(1)))
        if top:
            return ("folio_top", int(m.group(1)))
    return None


def page_lines(rec: dict) -> list[dict]:
    """Return a page's OCR lines sorted top-to-bottom, left-to-right.

    Same-row fragments whose boxes touch/overlap horizontally (OCR sometimes
    splits one heading into two boxes, e.g. "ELECTRO" + "PNEUMATIC UNIT
    SWITCH") are merged.  Multi-column rows with a real gutter are untouched.
    """
    W, H = rec.get("size_pt") or (612.0, 792.0)
    raw = []
    for ln in rec.get("lines", []):
        q = ln.get("quad")
        txt = WS.sub(" ", ln.get("text", "")).strip()
        if not q or not txt:
            continue
        y = float(q[0][1])
        raw.append({
            "y": y, "x0": float(q[0][0]), "x1": float(q[1][0]), "text": txt,
            "h": abs(float(q[2][1]) - float(q[0][1])), "W": float(W), "H": float(H),
        })
    raw.sort(key=lambda d: (d["y"], d["x0"]))
    merged: list[dict] = []
    used = [False] * len(raw)
    for i, a in enumerate(raw):
        if used[i]:
            continue
        used[i] = True
        group = [a]
        for j in range(i + 1, len(raw)):
            if used[j]:
                continue
            b = raw[j]
            if abs(b["y"] - a["y"]) > 3.5:
                continue
            if b["x0"] - max(g["x1"] for g in group) <= 2.0 and b["x1"] >= min(g["x0"] for g in group) - 2.0:
                group.append(b)
                used[j] = True
        group.sort(key=lambda g: g["x0"])
        text = WS.sub(" ", " ".join(g["text"] for g in group)).strip()
        m = {
            "y": min(g["y"] for g in group), "x0": min(g["x0"] for g in group),
            "x1": max(g["x1"] for g in group), "text": text,
            "h": max(g["h"] for g in group), "W": float(W), "H": float(H),
        }
        m["margin"] = classify_margin(text, m["y"], float(W), float(H))
        merged.append(m)
    merged.sort(key=lambda d: (round(d["y"] / 4.0), d["x0"]))
    return merged


def analyze_margins(records: list[dict], features: list[dict]) -> list[dict]:
    """Per-page margin classification (running header / footer family evidence)."""
    pages = []
    for rec in records:
        W, H = rec.get("size_pt") or (612.0, 792.0)
        flags = {"doc_code": False, "page_word": False, "form_code": False,
                 "folio_footer": False, "folio_top": False}
        items = []
        for ln in rec.get("lines", []):
            q = ln.get("quad")
            txt = WS.sub(" ", ln.get("text", "")).strip()
            if not q or not txt:
                continue
            y = float(q[0][1])
            kind = classify_margin(txt, y, W, H)
            if not kind:
                continue
            k, val = kind
            if k == "doc_code":
                flags["doc_code"] = True
            elif k == "page_word":
                flags["page_word"] = True
            elif k == "form_code":
                flags["form_code"] = True
            elif k == "folio":
                flags["folio_footer"] = True
            elif k == "folio_top":
                flags["folio_top"] = True
            items.append({"kind": k, "value": val, "y": y / H, "text": txt})
        pages.append({"flags": flags, "items": items, "W": W, "H": H})
    return pages


def family_signature(flags: dict) -> str | None:
    if flags["doc_code"]:
        return "doc_code"
    if flags["form_code"]:
        return "form_code"
    if flags["page_word"]:
        return "page_word"
    return None


# ---------------------------------------------------------------------------
# internal vocabulary + OCR spelling repair
# ---------------------------------------------------------------------------
def edit_distance_1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        if len(diff) == 2 and diff[1] == diff[0] + 1:
            i, j = diff
            return a[i] == b[j] and a[j] == b[i]
        return False
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            skipped += 1
            if skipped > 1:
                return False
            j += 1
    return True


def build_vocab(records: list[dict]) -> Counter:
    counts = Counter()
    for rec in records:
        for ln in rec.get("lines", []):
            for w in re.findall(r"[A-Za-z]+", ln.get("text", "").lower()):
                counts[w] += 1
    return counts


def fix_ocr_title(title: str, vocab: Counter, vocab_by_len: dict[int, list[str]]) -> tuple[str, list[str]]:
    """Deterministic spelling/spacing repair using the document's own vocabulary."""
    changes: list[str] = []
    tokens = title.split()
    out = []
    for tok in tokens:
        core = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)
        # split glued all-alpha words (e.g. COMPRESSORCONTACTOR); a token seen
        # only once in the whole document (the heading itself) counts as OOV
        if core.isalpha() and len(core) >= 10 and vocab[core.lower()] <= 1:
            best = None
            for k in range(3, len(core) - 2):
                a, b = core[:k], core[k:]
                if vocab[a.lower()] >= 3 and vocab[b.lower()] >= 3:
                    score = min(vocab[a.lower()], vocab[b.lower()])
                    if best is None or score > best[0]:
                        best = (score, a, b)
            if best:
                _, a, b = best
                new = a + " " + b
                changes.append(f"{core}->{new} (split)")
                tok = tok.replace(core, new)
                out.append(tok)
                continue
        low = core.lower()
        if core.isalpha() and len(core) >= 4 and vocab[low] <= 1:
            cands = []
            for L in (len(low) - 1, len(low), len(low) + 1):
                for w in vocab_by_len.get(L, []):
                    if vocab[w] >= 5 and edit_distance_1(low, w):
                        cands.append((vocab[w], w))
            if cands:
                cands.sort(reverse=True)
                if len(cands) == 1 or cands[0][0] >= 4 * cands[1][0]:
                    bestw = cands[0][1]
                    if core.isupper():
                        rep = bestw.upper()
                    elif core[0].isupper():
                        rep = bestw.capitalize()
                    else:
                        rep = bestw
                    changes.append(f"{core}->{rep}")
                    tok = tok.replace(core, rep)
        out.append(tok)
    return " ".join(out), changes


# ---------------------------------------------------------------------------
# heading detection for the running-header-guided mode
# ---------------------------------------------------------------------------
def geom_ok(ln: dict, W: float, H: float) -> bool:
    width = ln["x1"] - ln["x0"]
    center = (ln["x0"] + ln["x1"]) / 2.0
    return width >= 0.13 * W or abs(center - 0.5 * W) <= 0.12 * W


def lookahead_heading(lines: list[dict], i: int, W: float, H: float):
    """Decide whether lines[i] is a heading.  Returns (title, subtitle, consumed) or None."""
    ln = lines[i]
    y = ln["y"]
    below = [j for j in range(i + 1, len(lines)) if lines[j]["y"] - y > 2.5]
    if not below:
        return None
    text = ln["text"].strip()
    subtitle = None
    consumed: set[int] = set()
    prose = False
    examined = 0
    for j in below:
        line = lines[j]
        if line["y"] - y > 0.085 * H:
            break
        txt = line["text"].strip()
        if PAREN_RE.fullmatch(txt):
            subtitle = (subtitle + " " + txt) if subtitle else txt
            consumed.add(j)
            examined += 1
            continue
        if TYPE_CODE_RE.fullmatch(txt) and len(txt) <= 24:
            st = re.sub(r"(?i)^type\s*", "TYPE ", txt.strip(" .:;"))
            subtitle = st
            consumed.add(j)
            examined += 1
            continue
        if is_upper_text(txt, min_len=2, max_len=60):
            up = txt.upper()
            if examined == 0 and (up.startswith(CONNECTORS) or text.upper().rstrip().endswith(TRAILING_CONNECTIVES)):
                text = text + " " + txt
                consumed.add(j)
                examined += 1
                continue
            # another uppercase line (subheading): look past it, do not merge
            examined += 1
            if examined >= 4:
                break
            continue
        if is_prose_line(txt):
            prose = True
        break
    if not prose:
        return None
    return text, subtitle, consumed


def collect_heading_candidates(records, features, margins, diag=None):
    """Return (candidates, all_lines) after geometry + boilerplate filtering."""
    all_lines = [page_lines(rec) for rec in records]
    raw_cands = []
    if diag is None:
        diag = {}
    diag["dropped_boilerplate"] = 0
    diag["dropped_subheadings"] = 0
    diag["dropped_standalone_subtitles"] = 0
    for p, (lines, m) in enumerate(zip(all_lines, margins), 1):
        W, H = m["W"], m["H"]
        skip_idx: set[int] = set()
        page_cands = []
        for i, ln in enumerate(lines):
            if i in skip_idx:
                continue
            txt = ln["text"]
            y = ln["y"]
            if ln.get("margin") is not None:
                continue
            if not is_upper_text(txt):
                continue
            if TYPE_CODE_RE.fullmatch(txt) and len(txt) <= 24:
                diag["dropped_standalone_subtitles"] += 1
                continue
            if len(txt.split()) == 1 and len(txt) < 8:
                continue
            if txt.endswith((";", ",")):
                continue
            if re.match(r"(?i)^(?:fig|figure|table|plate|note|warning|caution|danger|see\b|ref\b|no\.)", txt):
                continue
            if not geom_ok(ln, W, H):
                continue
            if y > 0.90 * H:
                continue
            res = lookahead_heading(lines, i, W, H)
            if not res:
                continue
            heading, subtitle, consumed = res
            skip_idx |= consumed
            page_cands.append({
                "page": p, "y": y, "x0": ln["x0"], "x1": ln["x1"], "H": H,
                "text": heading, "subtitle": subtitle, "kind": "heading",
            })
        # mixed-case display heading at the very top of a page (article titles
        # such as "Modern Maintenance of Electro-Pneumatic Valves")
        if not page_cands:
            body_h = [line["h"] for line in lines if line.get("margin") is None and line["text"]]
            med_h = statistics.median(body_h) if body_h else 0
            for i, ln in enumerate(lines):
                txt = ln["text"]
                if ln.get("margin") is not None or ln["y"] > 0.14 * H:
                    continue
                if not is_titlecase_heading(txt):
                    continue
                if ln["x1"] - ln["x0"] < 0.25 * W:
                    continue
                # display type: distinctly taller than the page's body lines
                if med_h <= 0 or ln["h"] < 1.4 * med_h:
                    continue
                below = [line for line in lines[i + 1:] if line["y"] - ln["y"] > 2.5][:3]
                ok = False
                for line in below:
                    if line["y"] - ln["y"] > 0.09 * H:
                        break
                    if is_upper_text(line["text"], min_len=2, max_len=60):
                        continue
                    if is_prose_line(line["text"]):
                        ok = True
                    break
                if ok:
                    page_cands.append({
                        "page": p, "y": ln["y"], "x0": ln["x0"], "x1": ln["x1"], "H": H,
                        "text": txt, "subtitle": None, "kind": "heading_titlecase",
                    })
                    break
        # drop colon-ending labels directly under another heading on the page
        page_cands.sort(key=lambda c: c["y"])
        kept = []
        for c in page_cands:
            txt = c["text"].strip()
            if txt.endswith(":"):
                if any(0 <= c["y"] - prev["y"] <= 0.06 * H for prev in kept):
                    diag["dropped_subheadings"] += 1
                    continue
            kept.append(c)
        for c in kept:
            title = f"{c['text'].strip(' :;')} ({c['subtitle'].strip(' ()')})" if c["subtitle"] else c["text"].strip(" :;")
            if BOILERPLATE_RE.match(title) or BOILERPLATE_RE.match(c["text"].strip(" :;")):
                diag["dropped_boilerplate"] += 1
                continue
            c["pre_repair"] = title
            raw_cands.append(c)
    return raw_cands, all_lines


def running_section_titles(all_lines, margins, repair=None):
    """Repeated uppercase lines near the top of consecutive pages = running section titles."""
    buckets: list[dict] = []
    for p, (lines, m) in enumerate(zip(all_lines, margins), 1):
        W, H = m["W"], m["H"]
        for ln in lines:
            y = ln["y"]
            if not (0.06 * H <= y <= 0.19 * H):
                continue
            txt = ln["text"]
            if not is_upper_text(txt, min_len=10):
                continue
            if re.search(r"\d", txt) or "#" in txt:
                continue
            width = ln["x1"] - ln["x0"]
            center = (ln["x0"] + ln["x1"]) / 2.0
            if not (width >= 0.16 * W or abs(center - 0.5 * W) <= 0.12 * W):
                continue
            key = norm_key(txt)
            for b in buckets:
                if ratio(b["key"], key) >= 0.86:
                    b["hits"].append((p, ln["y"], txt))
                    break
            else:
                buckets.append({"key": key, "hits": [(p, ln["y"], txt)]})
    out = []
    for b in buckets:
        pages = sorted({h[0] for h in b["hits"]})
        if len(pages) < 2 or pages[-1] - pages[0] > 14:
            continue
        if len(b["key"].replace(" ", "")) < 12:
            continue
        repaired_hits = []
        for p, y, txt in b["hits"]:
            fixed = repair(txt)[0] if repair else txt
            repaired_hits.append((p, y, fixed))
        cnt = Counter(h[2] for h in repaired_hits)
        rep_txt = sorted(cnt.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
        first = min(b["hits"], key=lambda h: (h[0], h[1]))
        out.append({
            "page": first[0], "y": first[1], "x0": 0, "x1": 0, "H": 0,
            "text": rep_txt, "subtitle": None, "kind": "running_section",
            "hit_pages": pages,
        })
    out.sort(key=lambda c: (c["page"], c["y"]))
    return out


def cluster_exact(cands):
    """Cluster candidate headings by exact normalized title (after OCR repair)."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_key[norm_key(c["title"])].append(c)
    out = []
    for key, cl in by_key.items():
        pages = sorted({c["page"] for c in cl})
        out.append((key, cl, pages))
    out.sort(key=lambda t: (min(c["page"] for c in t[1]), min(c["y"] for c in t[1])))
    return out


def refine_uppercase_outline(records, features, debug=False):
    """Running-header-guided cleanup of an uppercase-heading document."""
    n = len(records)
    margins = analyze_margins(records, features)

    # document vocabulary for OCR repair
    vocab = build_vocab(records)
    vocab_by_len = defaultdict(list)
    for w, c in vocab.items():
        if c >= 4 and w.isalpha():
            vocab_by_len[len(w)].append(w)
    fixes = []

    def repair(text):
        fixed, changes = fix_ocr_title(text, vocab, vocab_by_len)
        if changes:
            fixes.append((text, fixed, changes))
        return fixed, changes

    diag = {}
    raw_cands, all_lines = collect_heading_candidates(records, features, margins, diag)
    for c in raw_cands:
        c["title"] = repair(c["pre_repair"])[0]
        c["title_raw"] = c["pre_repair"]
    diag["raw_candidates"] = len(raw_cands)

    running = running_section_titles(all_lines, margins, repair=repair)
    for r in running:
        r["title"] = r["text"]
        r["title_raw"] = r["text"]

    # boilerplate / duplicate filtering by exact normalized title
    accepted = []
    clusters = cluster_exact(raw_cands)
    diag["dropped_duplicate"] = 0
    diag["dropped_repeat3"] = 0
    for key, cl, pages in clusters:
        if len(pages) >= 3:
            all_top = all(c["y"] < 0.16 * c.get("H", 792) for c in cl)
            contiguous = pages[-1] - pages[0] <= len(pages) + 3
            if all_top and contiguous:
                first = dict(min(cl, key=lambda c: (c["page"], c["y"])))
                first["kind"] = "running_section"
                accepted.append(first)
            else:
                diag["dropped_repeat3"] += len(cl)
            continue
        if len(pages) == 2:
            first = dict(min(cl, key=lambda c: (c["page"], c["y"])))
            diag["dropped_duplicate"] += len(cl) - 1
            accepted.append(first)
            continue
        accepted.append(dict(cl[0]))
    accepted.extend(dict(r) for r in running)

    # ---- title pages (front matter before the first running family) ----------
    first_family = None
    for i, m in enumerate(margins, 1):
        if family_signature(m["flags"]) is not None:
            first_family = i
            break
    title_pages = []
    if first_family and first_family >= 3:
        W, H = margins[0]["W"], margins[0]["H"]
        for p in range(2, first_family):
            lines = all_lines[p - 1]
            if len(lines) < 2:
                continue
            centered = []
            for ln in lines:
                if not (0.05 * H <= ln["y"] <= 0.72 * H):
                    continue
                width = ln["x1"] - ln["x0"]
                center = (ln["x0"] + ln["x1"]) / 2.0
                if width >= 0.07 * W and abs(center - 0.5 * W) <= 0.13 * W:
                    centered.append(ln)
            if not centered:
                continue
            centered.sort(key=lambda d: d["y"])
            groups = [[centered[0]]]
            for ln in centered[1:]:
                if ln["y"] - groups[-1][-1]["y"] <= 0.06 * H:
                    groups[-1].append(ln)
                else:
                    groups.append([ln])
            scored = []
            for g in groups:
                total_w = sum(line["x1"] - line["x0"] for line in g)
                if total_w < 0.5 * W:
                    continue
                if len(g) < 2 and len(" ".join(line["text"] for line in g).split()) < 4:
                    continue
                scored.append((total_w, g))
            if not scored:
                continue
            _, best = max(scored, key=lambda t: t[0])
            title_text = " ".join(line["text"] for line in best)
            title_title = repair(v2.smart_title(title_text))[0]
            title_pages.append({"page": p, "y": best[0]["y"], "title": title_title})
            break  # first title page only
    for t in title_pages:
        accepted.append({"page": t["page"], "y": t["y"], "x0": 0, "x1": 0, "H": 0,
                         "title": t["title"], "title_raw": t["title"],
                         "kind": "title_page", "subtitle": None})

    # ---- deferred heading merge (lone title line on a sparse figure page) ----
    by_page: dict[int, list[dict]] = defaultdict(list)
    for c in accepted:
        by_page[c["page"]].append(c)
    moved = []
    for p in range(1, n):
        lines = all_lines[p - 1]
        if len(lines) > 4:
            continue
        if any(c["kind"] == "heading" for c in by_page.get(p, [])):
            continue
        title_lines = [line for line in lines if is_upper_text(line["text"], min_len=5)]
        if not title_lines:
            continue
        lt = significant_tokens(" ".join(line["text"] for line in title_lines), SUBTITLE_STOP)
        if not lt:
            continue
        for nxt in (p + 1, p + 2):
            if nxt > n:
                break
            nxt_cands = [c for c in by_page.get(nxt, []) if c["kind"] == "heading"]
            if not nxt_cands:
                continue
            first = min(nxt_cands, key=lambda c: (c["page"], c["y"]))
            ht = significant_tokens(first["title"], SUBTITLE_STOP)
            shared = lt & ht
            if len(shared) >= 2 and len(shared) / len(lt) >= 0.49:
                c = dict(first)
                c["src_page"] = nxt
                c["page"] = p
                c["kind"] = "heading_from_next_page"
                c["y"] = 0
                by_page[nxt].remove(first)
                by_page[p] = [c]
                moved.append({"page": p, "src_page": nxt, "title": first["title"], "shared": sorted(shared)})
            break
    accepted = [c for page in sorted(by_page) for c in by_page[page]]
    for c in accepted:
        if c["kind"] != "heading_from_next_page":
            c.setdefault("title_raw", c.get("title"))
    diag["deferred_moves"] = moved

    # final ordering + exact duplicate safeguard
    accepted.sort(key=lambda c: (c["page"], c["y"]))
    final_cands = []
    seen = set()
    for c in accepted:
        k = norm_key(c["title"])
        if k in seen:
            diag["dropped_duplicate"] += 1
            continue
        seen.add(k)
        final_cands.append(c)

    # ---- clean outline selection: page-opening headings only, one per page ----
    # Mid-page equipment/table labels (e.g. "TYPE M MAIN ACCELERATING RESISTOR"
    # printed halfway down a spec sheet) are real headings but too granular for
    # an outline; keep page-opening headings plus document/title anchors.
    before_n = len(final_cands)
    per_page: dict[int, list[dict]] = defaultdict(list)
    for c in final_cands:
        H = c.get("H") or 792
        if c["kind"] in ("title_page", "running_section", "heading_from_next_page"):
            keep = True
        else:
            keep = c["y"] < 0.17 * H
        if keep:
            per_page[c["page"]].append(c)
    selected = []
    for page in sorted(per_page):
        cands = sorted(per_page[page], key=lambda c: (c["y"], 0 if c["kind"] in ("title_page", "running_section") else 1))
        selected.append(cands[0])
    selected_ids = {id(c) for c in selected}
    diag["dropped_midpage_or_extra"] = before_n - len(selected)
    diag["dropped_midpage_titles"] = [{"page": c["page"], "title": v2.smart_title(c["title"]),
                                       "kind": c["kind"]} for c in final_cands if id(c) not in selected_ids]
    diag["selected_after_top_rule"] = [(c["page"], c["kind"], c["title"]) for c in selected]
    final_cands = selected

    # ---- running-family runs -> segment starts -> levels ----------------------
    raw_sig = [family_signature(m["flags"]) for m in margins]
    runs = []
    for cls in ("doc_code", "page_word", "form_code"):
        pos = [i for i, s in enumerate(raw_sig, 1) if s == cls]
        if not pos:
            continue
        cur = [pos[0]]
        for x in pos[1:]:
            if x - cur[-1] <= 8:
                cur.append(x)
            else:
                runs.append((cls, cur))
                cur = [x]
        runs.append((cls, cur))
    runs = [(cls, ps) for cls, ps in runs if len(ps) >= 3]
    runs.sort(key=lambda r: r[1][0])
    heading_pages = sorted({c["page"] for c in final_cands
                            if c["kind"] in ("heading", "heading_from_next_page")})
    run_spans = []
    for cls, ps in runs:
        start = ps[0]
        for hp in heading_pages:
            if 0 < start - hp <= 2 and raw_sig[hp - 1] is None and all(
                    raw_sig[k - 1] is None for k in range(hp, start)):
                start = hp
        run_spans.append({"cls": cls, "start": start, "end": ps[-1]})
    for i in range(len(run_spans) - 1):
        run_spans[i]["end"] = min(run_spans[i]["end"], run_spans[i + 1]["start"] - 1)

    def in_run(page):
        return any(r["start"] <= page <= r["end"] for r in run_spans)

    promoted = set()
    for r in run_spans:
        inside = [c for c in final_cands if r["start"] <= c["page"] <= r["end"]
                  and c["kind"] in ("heading", "heading_titlecase", "heading_from_next_page",
                                    "title_page", "running_section")]
        if inside:
            promoted.add(id(inside[0]))
    # None blocks between runs: promote only a heading that opens the block at the
    # top of its page and is a long multi-word title (article opening)
    none_blocks = []
    p = 1
    while p <= n:
        if in_run(p):
            p += 1
            continue
        q = p
        while q <= n and not in_run(q):
            q += 1
        none_blocks.append((p, q - 1))
        p = q
    for a, b in none_blocks:
        firsts = [c for c in final_cands if a <= c["page"] <= b]
        if not firsts:
            continue
        f = firsts[0]
        if (f["page"] - a <= 2 and f["kind"] in ("heading", "heading_titlecase")
                and f["y"] < 0.13 * 792
                and len(f["title"].split()) >= 3 and len(f["title"]) >= 20):
            promoted.add(id(f))

    outline = []
    if features and features[0].get("kind") == "cover":
        outline.append({"page": 1, "title": "Cover", "level": 1, "kind": "cover", "y": 0})
    for c in final_cands:
        level = 1 if (id(c) in promoted or c["kind"] == "title_page") else 2
        outline.append({"page": c["page"], "title": v2.smart_title(c["title"]), "level": level,
                        "kind": c["kind"], "y": c["y"], "title_raw": c.get("title_raw")})
    outline.sort(key=lambda d: (d["page"], 0 if d["level"] == 1 else 1, d["y"]))
    dedup = []
    seen2 = set()
    for e in outline:
        key = (e["page"], norm_key(e["title"]))
        if key in seen2:
            continue
        seen2.add(key)
        dedup.append(e)
    diag["segments"] = run_spans
    diag["fixes"] = fixes[:60]
    diag["running_sections"] = [(r["page"], r["title"]) for r in running]
    diag["title_pages"] = title_pages
    diag["none_blocks"] = none_blocks
    diag["vocab_size"] = len(vocab)
    return dedup, diag


# ---------------------------------------------------------------------------
# foldout / front-matter mode
# ---------------------------------------------------------------------------
def detect_foldout_pages(records, features):
    """Pages whose physical size is far outside the document's normal page size,
    excluding two-page spreads (width ~= 2x normal width, normal height)."""
    sizes = []
    for rec, feat in zip(records, features):
        s = feat.get("size") or rec.get("size_pt") or (0, 0)
        sizes.append((float(s[0]), float(s[1])))
    if not sizes:
        return [], {}
    mw = statistics.median(s[0] for s in sizes)
    mh = statistics.median(s[1] for s in sizes)
    if mw <= 0 or mh <= 0:
        return [], {}
    med_area = mw * mh
    out = []
    info = {}
    for n, (w, h) in enumerate(sizes, 1):
        area_ratio = (w * h) / med_area
        dim_ratio = max(w / mw, h / mh)
        if area_ratio <= 1.35 or dim_ratio <= 1.30:
            continue
        is_spread = abs(w / (2.0 * mw) - 1.0) <= 0.25 and abs(h / mh - 1.0) <= 0.25
        if is_spread:
            continue
        out.append(n)
        info[n] = {"size": [round(w, 1), round(h, 1)], "area_ratio": round(area_ratio, 2),
                   "dim_ratio": round(dim_ratio, 2)}
    return out, {"median_size": [mw, mh], "foldouts": info}


def foldout_outline(records, features, debug=False):
    """Outline for books whose structure is front matter + physical foldout plates."""
    n = len(records)
    foldouts, geo = detect_foldout_pages(records, features)
    outline = []
    cover_page = None
    if features and features[0].get("kind") == "cover":
        outline.append({"page": 1, "title": "Front cover", "level": 1, "kind": "cover", "y": 0})
        cover_page = 1
    all_lines = [page_lines(rec) for rec in records]

    # title page: among early pages (2..20), the text-rich page with the tallest
    # display typography (largest token height)
    best = None
    for p in range(2, min(20, n) + 1):
        if p == cover_page:
            continue
        lines = all_lines[p - 1]
        if len(lines) < 20:
            continue
        hs = sorted((line["h"] for line in lines if line["text"]), reverse=True)
        top = statistics.median(hs[: max(1, len(hs) // 10)])
        if hs[0] >= 11.0 and top >= 8.5:
            if best is None or hs[0] > best[0]:
                best = (hs[0], p, top)
    title_page = None
    if best:
        title_page = best[1]
        outline.append({"page": title_page, "title": "Title page", "level": 1,
                        "kind": "title_page", "y": 0,
                        "evidence": {"max_text_height": round(best[0], 1)}})
    # first numbered body page: first page after the title page whose printed
    # folio (OCR folio feature) is 1
    body_page = None
    folio_one = []
    for p in range((title_page or cover_page or 1) + 1, n + 1):
        if features[p - 1].get("folio") == 1:
            folio_one.append(p)
    if folio_one:
        body_page = folio_one[0]
    if body_page is None:
        for p in range((title_page or cover_page or 1) + 1, min(n, (title_page or 1) + 20) + 1):
            lines = all_lines[p - 1]
            if len(lines) >= 10 and is_upper_text(lines[0]["text"], min_len=4):
                body_page = p
                break
    body_title = None
    if body_page is not None:
        lines = all_lines[body_page - 1]
        H = lines[0]["H"] if lines else 792
        head = []
        for ln in lines[:8]:
            if is_upper_text(ln["text"], min_len=3) and (not head or ln["y"] - head[-1]["y"] < 0.06 * H):
                head.append(ln)
            elif head:
                break
        body_title = v2.smart_title(" ".join(line["text"] for line in head)) if head else "Body"
        outline.append({"page": body_page, "title": body_title, "level": 1,
                        "kind": "body_start", "y": 0})
    # foldout markers from page geometry
    for p in foldouts:
        outline.append({"page": p, "title": f"Foldout diagram {p}", "level": 1,
                        "kind": "foldout", "y": 0, "evidence": geo["foldouts"][p]})
    outline.sort(key=lambda d: d["page"])
    diag = {"geometry": geo, "title_page_best": best, "body_page": body_page,
            "body_title": body_title, "foldout_pages": foldouts}
    return outline, diag


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def extract_fallback(records, features, debug=False):
    """Run v2, then apply evidence-gated deterministic fallbacks.

    Returns dict(outline, method, notes, v2_outline, v2_method,
    fallback_applied, diagnostics).
    """
    v2_outline, v2_method, v2_notes = v2.extract_v2(records, features)
    v2_outline = v2_outline or []
    result = {
        "outline": v2_outline,
        "method": v2_method,
        "notes": list(v2_notes),
        "v2_outline": v2_outline,
        "v2_method": v2_method,
        "fallback_applied": False,
        "diagnostics": {},
    }
    # --- 1) foldout / front-matter mode --------------------------------------
    foldouts, geo = detect_foldout_pages(records, features)
    if len(foldouts) >= 3:
        entries, diag = foldout_outline(records, features, debug=debug)
        outline = [[e["level"], e["title"], e["page"]] for e in entries]
        if outline:
            result.update({
                "outline": outline,
                "method": "foldout_frontmatter",
                "notes": [f"{len(foldouts)} geometry-outlier foldout pages; front cover/title page/first numbered page"],
                "fallback_applied": True,
                "diagnostics": {"foldout": diag},
            })
            return result
    # --- 2) running-header-guided uppercase cleanup --------------------------
    if v2_method == "uppercase_body_headings" and len(v2_outline) >= 45:
        entries, diag = refine_uppercase_outline(records, features, debug=debug)
        outline = [[e["level"], e["title"], e["page"]] for e in entries]
        if outline:
            result.update({
                "outline": outline,
                "method": "running_header_guided",
                "notes": [
                    f"v2 uppercase_body_headings had {len(v2_outline)} entries; refined to {len(outline)}",
                    "running margin families: " + ", ".join(
                        f"{r['cls']}[{r['start']}-{r['end']}]" for r in diag.get("segments", [])),
                ],
                "fallback_applied": True,
                "diagnostics": {"uppercase": diag},
            })
            return result
    return result