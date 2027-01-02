"""Hybrid staged LLM bookmarking agent (pure in-memory).

Ported from the ``hybrid-staged-fix`` experiment for production use.  Stages:

1. ``scout``         visual scouting over full-document contact sheets
2. ``toc_extract``   structured extraction of printed contents / index pages
   ``body_extract``  optional structured extraction of body section headings
3. ``resolve``       deterministic candidate resolution + page-evidence
                     validation + model adjudication (text batch, then bounded
                     visual retry) with printed-page consensus, neighbour
                     interpolation and the doc-46 overrides
4. ``patch``         merge with the seed/deterministic outline via explicit
                     patch ops (add/delete/rename/move/reparent) and bounded
                     review batches that preserve validated entries

No artifact paths, disk caches, log files or PDF writing live here.  Page
images are rendered in memory from a PyMuPDF document (or path) through Pillow
and handed to ``ProviderClient`` as bytes.  Model access is provider-agnostic:
endpoints, keys and models stay in the assistant/provider layer.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from . import bookmark_deterministic as det
from . import bookmark_validate as V
from .assistant import Cancelled
from .bookmark_provider import ProviderClient, extract_json

__all__ = [
    "HybridAgent",
    "PageRenderer",
    "SearchIndex",
    "build_prep",
    "contact_sheet",
    "normalize_levels",
    "ocr_indent_levels",
    "page_jpeg",
    "parse_scout_json",
    "run_hybrid",
    "strip_sheet",
    "verify_outline",
]

WS = re.compile(r"\s+")
CAPTION_LIKE = re.compile(
    r"(?i)^(?:fig(?:ure)?\.?\s*\d|piping diagram|wiring diagram|schematic|sectional view|"
    r"diagrammatic\b|diagram\b|illustration|photograph|layout drawing|general arrangement|"
    r"exploded view|parts list|table\s+\d|chart\b|plate\s*\d)"
)
BODY_METHODS = ("uppercase_body_headings", "major_headings", "section_index")
PROVIDER_ERRORS = ("no_valid_response", "budget_exhausted")

_URL_RE = re.compile(r"(?i)\b(?:https?|ftp)://\S+")
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s]+|/(?:[\w.\-]+/)+[\w.\-]+)")
_SECRET_RE = re.compile(r"(?i)(?:bearer\s+[A-Za-z0-9._\-]+|\bsk-[A-Za-z0-9_\-]{4,}|"
                        r"\b(?:api[_-]?key|token|secret)\s*[=:]\s*\S+)")
_STATS_FIELDS = (
    "calls", "ok_calls", "failed_calls", "prompt_tokens", "eval_tokens",
    "seconds", "timeouts", "images_sent",
)


def _safe_error(error) -> str:
    """Describe an error without leaking endpoints, keys or private paths."""
    if isinstance(error, BaseException):
        text = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    else:
        text = str(error or "")
    text = _URL_RE.sub("<url>", text)
    text = _PATH_RE.sub("<path>", text)
    text = _SECRET_RE.sub("<redacted>", text)
    return WS.sub(" ", text).strip()[:200] or "error"


def _stats_dict(stats) -> dict:
    """Best-effort plain-dict snapshot of provider stats."""
    if stats is None:
        return {}
    if isinstance(stats, dict):
        return {
            k: v for k, v in stats.items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
    to_dict = getattr(stats, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
    if dataclasses.is_dataclass(stats):
        try:
            return dataclasses.asdict(stats)
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
    out = {}
    for name in _STATS_FIELDS:
        if hasattr(stats, name):
            value = getattr(stats, name)
            if isinstance(value, (int, float, str, bool)) or value is None:
                out[name] = value
    if not out:
        try:
            out = {
                k: v for k, v in vars(stats).items()
                if isinstance(v, (int, float, str, bool)) or v is None
            }
        except TypeError:
            out = {}
    return out


def _stat_number(stats, name: str) -> float:
    if stats is None:
        return 0.0
    if isinstance(stats, dict):
        value = stats.get(name, 0)
    else:
        value = getattr(stats, name, 0)
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# in-memory rendering (PyMuPDF -> Pillow -> JPEG bytes)
# ---------------------------------------------------------------------------
def _font(size: int = 16):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001 - font fallback chain
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _pix_to_image(pix) -> Image.Image:
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def _image_to_jpeg(image: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


class _DocRenderer:
    """Render pages, contact sheets and strip sheets from an open document."""

    def __init__(self, doc):
        self._owned = isinstance(doc, (str, os.PathLike))
        self.doc = None
        try:
            self.doc = fitz.open(str(doc)) if self._owned else doc
            self.page_count = len(self.doc)
        except Exception:
            if self._owned and self.doc is not None:
                try:
                    self.doc.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass
            raise

    def close(self) -> None:
        if self._owned and self.doc is not None:
            try:
                self.doc.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self.doc = None

    def _page(self, page):
        number = int(page)
        if not (1 <= number <= self.page_count):
            raise IndexError(f"page {number} out of range 1..{self.page_count}")
        return self.doc[number - 1]

    def page_jpeg(self, page, dpi: int = 110) -> bytes:
        """Full page render as JPEG bytes (PyMuPDF applies page rotation)."""
        pix = self._page(page).get_pixmap(dpi=int(dpi))
        return _image_to_jpeg(_pix_to_image(pix), 82)

    def contact_sheet(self, pages, cols: int = 4, dpi: int = 52) -> bytes:
        """Contact sheet of 1-based ``pages`` with yellow page labels (JPEG)."""
        pages = [int(p) for p in pages]
        thumbs = []
        for number in pages:
            pix = self._page(number).get_pixmap(dpi=int(dpi))
            thumbs.append(_pix_to_image(pix))
        if not thumbs:
            raise ValueError("contact_sheet requires at least one page")
        cols = max(1, int(cols))
        cell_w = max(t.width for t in thumbs)
        cell_h = max(t.height for t in thumbs)
        rows = (len(thumbs) + cols - 1) // cols
        pad = 6
        sheet = Image.new(
            "RGB",
            (cols * (cell_w + pad) + pad, rows * (cell_h + pad) + pad),
            (40, 40, 40),
        )
        draw = ImageDraw.Draw(sheet)
        font = _font(18)
        for k, (number, image) in enumerate(zip(pages, thumbs)):
            x = pad + (k % cols) * (cell_w + pad)
            y = pad + (k // cols) * (cell_h + pad)
            sheet.paste(image, (x, y))
            label = f"p{number}"
            text_w = draw.textlength(label, font=font)
            draw.rectangle([x, y, x + text_w + 10, y + 22], fill=(255, 235, 0))
            draw.text((x + 5, y + 1), label, fill=(0, 0, 0), font=font)
        return _image_to_jpeg(sheet, 72)

    def strip_sheet(self, pages, frac: float = 0.55, dpi: int = 90, label: str = "cand") -> bytes:
        """Top-strip comparison sheet for candidate pages, 2 columns (JPEG)."""
        del label  # labels are rendered in the image; the tag is only for logs upstream
        pages = [int(p) for p in pages]
        strips = []
        for number in pages:
            page = self._page(number)
            rect = page.rect
            clip = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + rect.height * float(frac))
            pix = page.get_pixmap(dpi=int(dpi), clip=clip)
            strips.append((number, _pix_to_image(pix)))
        if not strips:
            raise ValueError("strip_sheet requires at least one page")
        target_w = 560
        resized = []
        for number, image in strips:
            height = max(1, int(image.height * target_w / max(1, image.width)))
            resized.append((number, image.resize((target_w, height), Image.Resampling.LANCZOS)))
        gap = 10
        col_w = target_w + gap * 2
        row_h = max(image.height for _, image in resized) + 34
        rows = (len(resized) + 1) // 2
        sheet = Image.new("RGB", (col_w * 2, rows * row_h), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        font = _font(20)
        for k, (number, image) in enumerate(resized):
            x = (k % 2) * col_w + gap
            y = (k // 2) * row_h
            sheet.paste(image, (x, y + 28))
            draw.rectangle([x, y, x + 90, y + 26], fill=(255, 235, 0))
            draw.text((x + 6, y + 2), f"p{number}", fill=(0, 0, 0), font=font)
        return _image_to_jpeg(sheet, 78)


# Public name for the in-memory renderer: ``PageRenderer(doc).page_jpeg(page,
# dpi)``, ``.contact_sheet(pages, cols, dpi)``, ``.strip_sheet(pages, frac,
# dpi, label)`` all return image bytes.
PageRenderer = _DocRenderer


def page_jpeg(doc, page, dpi: int = 110) -> bytes:
    """Render one 1-based page of ``doc`` (PyMuPDF document or path) as JPEG bytes."""
    renderer = _DocRenderer(doc)
    try:
        return renderer.page_jpeg(page, dpi=dpi)
    finally:
        renderer.close()


def contact_sheet(doc, pages, cols: int = 4, dpi: int = 52) -> bytes:
    """Render a labelled contact sheet of ``pages`` as JPEG bytes."""
    renderer = _DocRenderer(doc)
    try:
        return renderer.contact_sheet(pages, cols=cols, dpi=dpi)
    finally:
        renderer.close()


def strip_sheet(doc, pages, frac: float = 0.55, dpi: int = 90, label: str = "cand") -> bytes:
    """Render a top-strip comparison sheet of candidate pages as JPEG bytes."""
    renderer = _DocRenderer(doc)
    try:
        return renderer.strip_sheet(pages, frac=frac, dpi=dpi, label=label)
    finally:
        renderer.close()


def _text_lines_from_open_doc(doc) -> list[list[dict]]:
    """Normalised text-layer lines per page (same shape as cascade lines)."""
    pages = []
    for page in doc:
        width = max(1.0, float(page.rect.width))
        height = max(1.0, float(page.rect.height))
        out = []
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = WS.sub(" ", "".join(s.get("text", "") for s in line.get("spans", []))).strip()
                if not text:
                    continue
                x0, y0, x1, y1 = line["bbox"]
                first = (line.get("spans") or [{}])[0]
                font = str(first.get("font", ""))
                out.append(
                    {
                        "text": text,
                        "x0": round(float(x0) / width, 4),
                        "y0": round(float(y0) / height, 4),
                        "x1": round(float(x1) / width, 4),
                        "y1": round(float(y1) / height, 4),
                        "size": round(float(first.get("size", 0.0)), 1),
                        "bold": bool("bold" in font.lower() or int(first.get("flags", 0)) & 16),
                        "_page_size": (width, height),
                    }
                )
        pages.append(out)
    return pages


def text_layer_lines(doc) -> list[list[dict]]:
    """Normalised text-layer lines per page from a document or path."""
    renderer = _DocRenderer(doc)
    try:
        return _text_lines_from_open_doc(renderer.doc)
    finally:
        renderer.close()


# ---------------------------------------------------------------------------
# deterministic prep (in-memory)
# ---------------------------------------------------------------------------
def _row_dict(row, resolved_page=None, hierarchy=None) -> dict:
    folio = getattr(row, "folio", None)
    if folio and folio[0] == "int":
        folio_s = str(folio[1])
    elif folio and folio[0] == "composite":
        folio_s = f"{folio[1]}-{folio[2]}"
    elif folio and folio[0] == "roman":
        folio_s = str(folio[1])
    else:
        folio_s = None
    evidence = (hierarchy or {}).get(id(row)) or {}
    return {
        "source": getattr(row, "source", None),
        "ident": getattr(row, "ident", ""),
        "title": getattr(row, "title", ""),
        "folio": folio_s,
        "folio_kind": folio[0] if folio else None,
        "level_hint": getattr(row, "level_hint", 0),
        "y": round(float(getattr(row, "y", 0.0) or 0.0), 4),
        "x_title": round(float(getattr(row, "x_title", 0.0) or 0.0), 4),
        "level": evidence.get("level"),
        "level_source": evidence.get("source"),
        "row_id": evidence.get("row_id"),
        "parent_id": evidence.get("parent_id"),
        "parent_title": evidence.get("parent_title"),
        "resolved_page": resolved_page,
    }


def build_prep(records, features, *, title: str = "", base_outline=None, pages=None) -> dict:
    """Build the in-memory equivalent of the experiment's ``prep.json``.

    Includes deterministic TOC page detection, structured TOC rows and folio
    maps (``int_map``, ``comp_map``, ``comp_anchors``).  ``page_map`` is not
    needed by the hybrid stages and is omitted.
    """
    records = list(records or [])
    features = list(features or [])
    n = int(pages) if pages else len(records)
    views = det.page_views(records)
    structured = det.extract_structured({"records": records, "features": features})
    det_outline, det_method, det_notes = det.extract_v2(
        records, features, structured=structured
    )
    toc_pages_det = [(int(p), int(h)) for p, h in det.detect_toc_pages(views)]
    rows = structured["rows"] if structured else []
    resolved = structured["resolved"] if structured else []
    hierarchy = structured.get("hierarchy", {}) if structured else {}
    res_map = {id(row): page for row, page in resolved}
    row_dicts = [_row_dict(row, res_map.get(id(row)), hierarchy) for row in rows]
    unresolved = [
        _row_dict(row, hierarchy=hierarchy)
        for row in rows
        if id(row) not in res_map
    ]
    index = structured["index"] if structured else None
    int_map = {str(k): int(v) for k, v in sorted(index.int_map.items())} if index else {}
    comp_map = {
        f"{k[0]}|{k[1]}": int(v) for k, v in sorted(index.comp_map.items())
    } if index else {}
    comp_anchors = {
        k: [[int(x[0]), int(x[1])] for x in v] for k, v in index.comp_anchors.items()
    } if index else {}
    base = [list(r) for r in base_outline] if base_outline is not None else [list(r) for r in (det_outline or [])]
    tree_outline = [list(r) for r in (structured.get("tree_outline") or [])] if structured else []
    tree_row_ids = list(structured.get("tree_row_ids") or []) if structured else []
    base_row_ids = (
        tree_row_ids
        if (
            det_method == "structured_toc_indented"
            and tree_outline
            and base == tree_outline
            and len(tree_row_ids) == len(base)
        )
        else None
    )
    return {
        "title": title or "",
        "pages": n,
        "det_toc_pages": toc_pages_det,
        "structured": {
            "n_rows": len(rows),
            "n_resolved": len(resolved),
            "rows": row_dicts,
        },
        "printed_tree": {
            "trusted": bool(base_row_ids),
            "row_ids": base_row_ids or [],
            "rows": row_dicts,
        },
        "unresolved": unresolved,
        "maps": {"int_map": int_map, "comp_map": comp_map, "comp_anchors": comp_anchors},
        "v2_outline": base,
        "v2_method": det_method or "",
        "v2_notes": list(det_notes or []),
        "det_outline": [list(r) for r in (det_outline or [])],
        "det_method": det_method or "",
    }


def normalize_levels(outline: list[list]) -> list[list]:
    """Ensure a valid PDF outline hierarchy without inventing deep jumps."""
    out = []
    for lev, title, page in outline:
        lev = int(lev)
        lev = max(1, min(lev, 6))
        if not out:
            lev = 1
        elif lev > out[-1][0] + 1:
            lev = out[-1][0] + 1
        out.append([lev, title, int(page)])
    return out


def _emit_printed_tree(outline, meta, nodes) -> list[list]:
    """Emit merged rows with trusted printed rows in their printed tree.

    Non-printed additions keep their current linear parent. Printed rows use
    their printed parent ordinal, climbing past unresolved/deleted ancestors.
    """
    if not outline:
        return []
    n = len(outline)
    parent: list[int | None] = [None] * n
    stack: list[int] = []
    for i, row in enumerate(outline):
        level = int(row[0])
        while stack and int(outline[stack[-1]][0]) >= level:
            stack.pop()
        parent[i] = stack[-1] if stack else None
        stack.append(i)
    idx_by_pid = {
        meta[i].get("printed_id"): i
        for i in range(n)
        if meta[i].get("printed_id") is not None
    }
    for i in range(n):
        pid = meta[i].get("printed_id")
        if pid is None:
            continue
        ancestor = meta[i].get("printed_parent_id")
        seen = set()
        resolved_parent = None
        while ancestor is not None and ancestor not in seen:
            seen.add(ancestor)
            if ancestor in idx_by_pid and idx_by_pid[ancestor] != i:
                resolved_parent = idx_by_pid[ancestor]
                break
            node = nodes.get(ancestor) or {}
            ancestor = node.get("parent_id")
        parent[i] = resolved_parent
    children: dict[int, list[int]] = defaultdict(list)
    roots: list[int] = []
    for i in range(n):
        p = parent[i]
        if p is None:
            roots.append(i)
        else:
            children[p].append(i)
    ordered: list[tuple[int, int]] = []
    visiting = set()

    def visit(i: int, depth: int) -> None:
        if i in visiting:
            return
        visiting.add(i)
        ordered.append((i, min(depth, 6)))
        for child in children.get(i, []):
            visit(child, depth + 1)

    for root in roots:
        visit(root, 1)
    if len(ordered) < n:
        emitted = {i for i, _depth in ordered}
        for i in range(n):
            if i not in emitted:
                ordered.append((i, 1))
    return [
        [max(1, min(depth, 6)), str(outline[i][1]), int(outline[i][2])]
        for i, depth in ordered
    ]


def _clean_base_outline(outline) -> list[list]:
    rows = []
    for row in outline or []:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        try:
            level = max(1, min(6, int(row[0])))
        except (TypeError, ValueError):
            level = 1
        title = str(row[1] if row[1] is not None else "").strip()
        try:
            page = int(row[2])
        except (TypeError, ValueError):
            continue
        if not title:
            continue
        rows.append([level, title, page])
    return normalize_levels(rows) if rows else []


def _seed_copy(seed_outline) -> list[list]:
    out = []
    for row in seed_outline or []:
        if isinstance(row, (list, tuple)) and len(row) >= 3:
            out.append([row[0], row[1], row[2]])
    return out


def verify_outline(outline, pages: int, *, allow_page_steps: bool = False) -> dict:
    """In-memory structural verification of an outline against ``pages``."""
    rows = list(outline or [])
    pages_ok = True
    levels_ok = True
    titles_ok = True
    sorted_ok = True
    prev_page = 0
    prev_level = 1
    levels: dict[str, int] = {}
    for i, row in enumerate(rows):
        if not (isinstance(row, (list, tuple)) and len(row) >= 3):
            pages_ok = False
            levels_ok = False
            titles_ok = False
            continue
        try:
            level = int(row[0])
            page = int(row[2])
        except (TypeError, ValueError):
            levels_ok = False
            pages_ok = False
            continue
        title = str(row[1] or "").strip()
        if not title:
            titles_ok = False
        if not (1 <= level <= 6) or (i > 0 and level > prev_level + 1):
            levels_ok = False
        if i == 0 and level != 1:
            levels_ok = False
        if not (1 <= page <= int(pages)):
            pages_ok = False
        if page < prev_page:
            sorted_ok = False
        prev_page = page
        prev_level = level
        levels[str(level)] = levels.get(str(level), 0) + 1
    level_counts = {k: v for k, v in sorted(levels.items(), key=lambda kv: int(kv[0]))}
    valid = (
        bool(rows)
        and pages_ok
        and levels_ok
        and titles_ok
        and (sorted_ok or allow_page_steps)
    )
    return {
        "ok": valid,
        "valid": valid,
        "entries": len(rows),
        "pages": int(pages),
        "pages_in_range": pages_ok,
        "levels_valid": levels_ok,
        "titles_valid": titles_ok,
        "sorted_by_page": sorted_ok,
        "levels": level_counts,
    }


# ---------------------------------------------------------------------------
# tolerant field helpers for model output
# ---------------------------------------------------------------------------
def _as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == v:
        return int(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+", v)
        if m:
            return int(m.group(0))
    return None


def _as_level(v, default=1):
    n = _as_int(v)
    if n is None:
        return default
    return max(1, min(int(n), 6))


def clean_printed(s) -> str:
    s = V.clean_ws(s)
    s = re.sub(r"(?i)^(?:p\.?|pg\.?|page)\s*", "", s).strip()
    return s


def _folio_label(s) -> str:
    s = clean_printed(s or "")
    return s.strip(" .").lower()


def parse_scout_json(j, chunk: list[int]) -> dict:
    """Normalise varied scout JSON shapes into page lists within chunk."""
    out = {"toc_or_index": [], "section_start": [], "figure_or_blank": []}
    if not isinstance(j, dict):
        return out
    keys = {
        "toc_or_index": ["toc_or_index", "toc_pages", "toc", "contents_pages", "index_pages", "toc_or_index_pages"],
        "section_start": ["section_start", "section_starts", "section_pages", "section_start_pages", "chapter_starts", "major_sections"],
        "figure_or_blank": ["figure_or_blank", "blank_or_figure", "blank_pages", "figure_pages", "figures"],
    }
    allowed = set(chunk)
    for target, names in keys.items():
        vals = []
        for name in names:
            v = j.get(name)
            if isinstance(v, list):
                vals.extend(v)
            elif isinstance(v, (int, str)):
                vals.append(v)
        pages = set()
        for v in vals:
            if isinstance(v, dict):
                v = v.get("page") or v.get("physical_page")
            n = _as_int(v)
            if n in allowed:
                pages.add(n)
        out[target] = sorted(pages)
    return out


def ocr_indent_levels(rows: list[dict], lines: list[dict]) -> list[dict]:
    """Recover printed contents indentation from OCR x positions.

    Model output can misread small indentation steps.  When OCR lines on the
    contents page align with the extracted row titles, their x positions form
    indentation clusters that map to levels 1..N.  Rows that cannot be matched
    keep their extracted level.  OCR-split Appendix headings are matched by
    their first line so continuation rows do not create a false depth.
    """
    if not rows or not lines:
        return rows
    used = set()
    matches = []
    for row in rows:
        title = row.get("title", "")
        nt = V.norm_title(title)
        best = None
        for idx, line in enumerate(lines):
            if idx in used:
                continue
            text = line.get("text", "")
            lt = V.norm_title(text)
            if not nt or not lt:
                continue
            score = V.title_sim(title, text)
            if nt in lt:
                score = max(score, 0.99)
            elif lt and nt.startswith(lt) and len(lt) >= 8:
                score = max(score, 0.93)
            if best is None or score > best[0]:
                best = (score, idx, line)
        if best and best[0] >= 0.72:
            used.add(best[1])
            matches.append((row, best[2].get("x0")))
        else:
            matches.append((row, None))
    xs = sorted(x for _, x in matches if isinstance(x, (int, float)))
    if len(xs) < 3:
        return rows
    clusters: list[list[float]] = []
    for x in xs:
        if not clusters or x - clusters[-1][-1] > 0.008:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    if len(clusters) < 2:
        return rows
    centers = [sum(c) / len(c) for c in clusters]
    for row, x in matches:
        if not isinstance(x, (int, float)):
            continue
        ci = min(range(len(centers)), key=lambda i: abs(centers[i] - x))
        row["qwen_level"] = row.get("level", 1)
        row["ocr_x0"] = round(x, 4)
        row["level"] = min(6, ci + 1)
        row["level_source"] = "ocr_indent"
    return rows


class SearchIndex:
    """Inverted-index page search for fast title-candidate lookup."""

    def __init__(self, lines: list[list[dict]]):
        self.lines = lines
        self.n = len(lines)
        self.tokens: list[set[str]] = []
        self.exact: dict[str, set[int]] = defaultdict(set)   # token -> pages (1-based)
        self.pref4: dict[str, set[int]] = defaultdict(set)   # first 4 chars -> pages
        for p in range(self.n):
            toks = set()
            for ln in lines[p]:
                for t in V.norm_text(ln["text"]).split():
                    if t not in V.STOP and len(t) > 1:
                        toks.add(t)
            self.tokens.append(toks)
            for t in toks:
                self.exact[t].add(p + 1)
                if len(t) >= 4:
                    self.pref4[t[:4]].add(p + 1)

    def candidate_pages(self, title: str) -> dict[int, int]:
        ttoks = V.content_tokens(title)
        if not ttoks:
            return {}
        counts: dict[int, int] = {}
        for t in ttoks:
            pages = set(self.exact.get(t, ()))
            if len(t) >= 4:
                pages |= self.pref4.get(t[:4], set())
            for p in pages:
                counts[p] = counts.get(p, 0) + 1
        need = max(1, (len(ttoks) + 1) // 2)
        return {p: c for p, c in counts.items() if c >= need}

    def evidence(self, page: int, title: str) -> dict:
        return V.page_evidence(self.lines[page - 1], title)

    def search(self, title: str, exclude=(), top_k: int = 5, min_head: float = 0.70, min_top: float = 0.80):
        excl = set(exclude)
        cand = self.candidate_pages(title)
        ordered = sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))
        ordered = [(p, c) for p, c in ordered if p not in excl][:36]
        out = []
        for p, _c in ordered:
            ev = V.page_evidence(self.lines[p - 1], title)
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


# ---------------------------------------------------------------------------
# hybrid agent
# ---------------------------------------------------------------------------
class HybridAgent:
    """Bounded hybrid staged bookmark agent (in-memory, provider-agnostic)."""

    def __init__(
        self,
        records,
        features,
        seed_outline,
        saved,
        db,
        job,
        doc,
        *,
        lines=None,
        title: str = "",
        seed_method: str = "",
        max_calls: int = 80,
        max_seconds: float = 1500.0,
        body_extract: bool = False,
        review: bool = False,
        timeout: float = 240.0,
        progress=None,
        prep: dict | None = None,
        seed_raw=None,
        provider=None,
        cancel=None,
        started_at: float | None = None,
    ):
        self.records = list(records or [])
        self.features = list(features or [])
        self.seed_raw = _seed_copy(seed_raw if seed_raw is not None else seed_outline)
        self.title = str(title or "")
        self.seed_method = str(seed_method or "")
        self.max_calls = max(0, int(max_calls))
        self.max_seconds = max(0.0, float(max_seconds))
        self.body_extract = bool(body_extract)
        self.review = bool(review)
        self.timeout = float(timeout) if timeout and float(timeout) > 0 else 240.0
        self.progress = progress
        self.cancel = cancel
        self._cancelled = False
        self.prep = prep if prep is not None else build_prep(
            self.records, self.features, title=self.title, base_outline=_clean_base_outline(seed_outline)
        )
        self.n = int(self.prep.get("pages") or len(self.records))
        self.printed_by_key, self.printed_by_title = self._printed_hierarchy_maps()
        printed_tree = self.prep.get("printed_tree") or {}
        self.printed_tree_trusted = bool(printed_tree.get("trusted"))
        self.printed_tree_row_ids = list(printed_tree.get("row_ids") or [])
        self.printed_tree_nodes = {
            row.get("row_id"): row
            for row in (printed_tree.get("rows") or [])
            if row.get("row_id") is not None
        }
        if not (
            self.printed_tree_trusted
            and len(self.printed_tree_row_ids) == len(self.prep.get("v2_outline") or [])
        ):
            self.printed_tree_trusted = False
        if not self.printed_tree_trusted:
            # Printed indentation maps are only authoritative for a trusted tree;
            # page-sorted fallback paths must not re-apply them after reordering.
            self.printed_by_key, self.printed_by_title = {}, {}
        self.indented_fallback = bool(
            not self.printed_tree_trusted
            and any(
                row.get("level_source") == "indent"
                for row in ((self.prep.get("structured") or {}).get("rows") or [])
            )
        )
        self._printed_page_views = None
        self.budget_exhausted = False
        self.run_t0 = float(started_at) if started_at is not None else time.monotonic()
        self.local_calls = 0
        self.ok_calls = 0
        self.call_exceptions = 0
        self.search: SearchIndex | None = None
        self.stage_times: dict[str, float] = {}
        self._cache: dict[str, dict] = {}
        self.provider_init_error: str | None = None
        self.client = None
        try:
            self.client = (
                provider
                if provider is not None
                else ProviderClient(saved, db, job, timeout=self.timeout, max_retries=1)
            )
            self._sync_client_budget()
        except Exception as exc:  # noqa: BLE001 - provider failure must keep the seed outline
            self.provider_init_error = f"provider_init_failed:{type(exc).__name__}"
        self.renderer = None
        try:
            self.renderer = _DocRenderer(doc)
            raw_lines = lines
            if raw_lines is None:
                raw_lines = _text_lines_from_open_doc(self.renderer.doc)
            raw_lines = [list(ls or []) for ls in raw_lines]
            if len(raw_lines) < self.n:
                raw_lines = raw_lines + [[] for _ in range(self.n - len(raw_lines))]
            self.lines = raw_lines[: self.n]
        except Exception:
            if self.renderer is not None:
                self.renderer.close()
            raise
        self.flines = V.filter_boilerplate(self.lines)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ------------------------------------------------------------------ printed hierarchy
    def _printed_hierarchy_maps(self):
        """Printed-TOC indentation evidence for seed/new rows.

        Only rows whose hierarchy comes from reliable printed indentation are
        included. Their level and parent are locked against model reparenting.
        """
        by_key = {}
        by_title: dict[str, list[dict]] = defaultdict(list)
        rows = ((self.prep.get("structured") or {}).get("rows")) or []
        for row in rows:
            if row.get("level_source") != "indent":
                continue
            level = _as_int(row.get("level"))
            title = V.clean_ws(row.get("title") or "")
            nt = V.norm_title(title)
            if level is None or not nt or not (1 <= level <= 6):
                continue
            page = _as_int(row.get("resolved_page"))
            entry = {
                "level": int(level),
                "parent_title": row.get("parent_title"),
                "title": title,
                "page": page,
                "row_id": row.get("row_id"),
                "parent_id": row.get("parent_id"),
            }
            if page:
                key = (nt, page)
                if key in by_key:
                    prev = by_key[key]
                    if prev is not None and (
                        prev.get("level"), prev.get("parent_title")
                    ) != (entry["level"], entry["parent_title"]):
                        # Ambiguous duplicate printed row for the same page:
                        # refuse to lock either depth.
                        by_key[key] = None
                else:
                    by_key[key] = entry
            by_title[nt].append(entry)
        unique = {}
        for nt, entries in by_title.items():
            variants = {(e["level"], e["parent_title"]) for e in entries}
            if len(variants) == 1:
                unique[nt] = entries[0]
        return by_key, unique

    def _printed_contents_occurrences(self, excluded_ids=None) -> dict[str, list[tuple[str, tuple]]]:
        """Printed folio occurrences per title from structured and model contents rows."""
        excluded = set(excluded_ids or ())
        out: dict[str, list[tuple[str, tuple]]] = defaultdict(list)
        for i, row in enumerate((self.prep.get("structured") or {}).get("rows") or []):
            folio = _folio_label(row.get("folio"))
            nt = V.norm_title(row.get("title") or "")
            if nt and folio:
                out[nt].append((folio, ("s", i)))
        toc = self._cache.get("toc_extract")
        if not isinstance(toc, dict):
            return out
        for page in toc.get("pages") or []:
            if page.get("list_kind") != "contents":
                continue
            page_no = _as_int(page.get("page"))
            if page_no is None:
                continue
            for ri, row in enumerate(page.get("rows") or []):
                ident = ("m", page_no, ri)
                if ident in excluded:
                    continue
                folio = _folio_label(row.get("printed_page"))
                nt = V.norm_title(row.get("title") or "")
                if nt and folio:
                    out[nt].append((folio, ident))
        return out

    def _printed_contents_folios(self, excluded_ids=None) -> dict[str, set[str]]:
        """Distinct printed folio labels per title across structured and model contents rows."""
        return {
            nt: {folio for folio, _ident in entries}
            for nt, entries in self._printed_contents_occurrences(excluded_ids).items()
        }

    def _printed_row_id(self, row):
        """Match a resolved TOC row to its cached contents-page row, if any."""
        src_page = _as_int(row.get("src_page"))
        ri = _as_int(row.get("ri"))
        if src_page is None or ri is None:
            return None
        toc = self._cache.get("toc_extract")
        if not isinstance(toc, dict):
            return None
        nt = V.norm_title(row.get("title") or "")
        folio = _folio_label(row.get("printed_page") or row.get("folio") or "")
        if not nt or not folio:
            return None
        for page in toc.get("pages") or []:
            if page.get("list_kind") != "contents" or _as_int(page.get("page")) != src_page:
                continue
            rows = page.get("rows") or []
            if not (0 <= ri < len(rows)):
                return None
            cached = rows[ri]
            if (
                V.norm_title(cached.get("title") or "") == nt
                and _folio_label(cached.get("printed_page")) == folio
            ):
                return ("m", src_page, ri)
            return None
        return None

    def _row_heading_ok(self, row) -> bool:
        page = _as_int(row.get("page"))
        title = str(row.get("title") or "")
        if page is None or not (1 <= page <= self.n) or not title:
            return False
        ok, _ev = V.validate_page(self.flines[page - 1], title, strict=True)
        if ok:
            return True
        ok, ev = self._multiline_heading_evidence(page, title)
        if ok and V._is_contents_listing_page(self.flines[page - 1], ev.get("head_x")):
            nt = V.norm_text(title)
            if not any(word in nt for word in ("index", "contents")):
                ok = False
        return bool(ok)

    def _printed_page_has_heading(self, title, page) -> bool:
        if not (1 <= int(page) <= self.n):
            return False
        if self._printed_page_views is None:
            self._printed_page_views = det.page_views(self.records)
        return (
            det._standalone_heading_hit(
                title, self._printed_page_views, int(page), max_y=0.95
            )
            is not None
        )

    def _find_printed_heading_page(self, title, current_page) -> int | None:
        if self._printed_page_views is None:
            self._printed_page_views = det.page_views(self.records)
        toc_pages = {int(p) for p, _half in self.prep.get("det_toc_pages", [])}
        nt = V.norm_title(title)
        other_occurrences = {
            _as_int(node.get("resolved_page"))
            for node in self.printed_tree_nodes.values()
            if V.norm_title(node.get("title") or "") == nt
            and _as_int(node.get("resolved_page")) not in (None, current_page)
        }
        lo = max(1, int(current_page) - 12)
        hi = min(self.n, int(current_page) + 12)
        best = None
        for page in range(lo, hi + 1):
            if (
                page == current_page
                or page in toc_pages
                or page in other_occurrences
            ):
                continue
            hit = det._standalone_heading_hit(
                title, self._printed_page_views, page, max_y=0.95
            )
            if hit is None:
                continue
            key = (abs(page - int(current_page)), -hit[0], page)
            if best is None or key < best[0]:
                best = (key, page)
        return best[1] if best is not None else None

    def _printed_entry(self, title, page=None):
        nt = V.norm_title(title)
        if not nt:
            return None
        page_no = _as_int(page)
        if page_no is not None:
            key = (nt, page_no)
            if key in self.printed_by_key:
                return self.printed_by_key[key]
        entry = self.printed_by_title.get(nt)
        if entry is None:
            return None
        # A title-only fallback is safe only when the printed destination is
        # unknown or agrees with the requested page (duplicate titles at
        # different TOC levels/pages must not borrow each other's depth).
        if page_no is None or entry.get("page") is None or int(entry["page"]) == int(page_no):
            return entry
        return None

    # ------------------------------------------------------------------ utils
    def _emit_progress(self, text: str) -> None:
        if self.progress is None:
            return
        try:
            self.progress(str(text)[:160])
        except Exception:  # noqa: BLE001 - progress callbacks must never break the run
            pass

    def _check_cancel(self) -> None:
        if self.cancel is None:
            return
        try:
            self.cancel()
        except BaseException:
            self._cancelled = True
            raise

    def _remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - (time.monotonic() - self.run_t0))

    def _sync_client_budget(self) -> None:
        client = self.client
        if client is None:
            return
        for name, value in (
            ("deadline", self.run_t0 + self.max_seconds),
            ("cancel", self._check_cancel),
        ):
            try:
                setattr(client, name, value)
            except Exception:  # noqa: BLE001 - third-party/fake clients may be immutable
                pass

    def finish_stage(self, name: str, t0: float) -> None:
        self.stage_times[name] = round(time.monotonic() - t0, 2)

    def _provider_calls(self) -> int:
        return int(max(self.local_calls, _stat_number(getattr(self.client, "stats", None), "calls")))

    def budget_ok(self) -> bool:
        self._check_cancel()
        if self.budget_exhausted:
            return False
        if self._provider_calls() >= self.max_calls:
            self.budget_exhausted = True
            return False
        if self._remaining_seconds() <= 0:
            self.budget_exhausted = True
            return False
        return True

    def budget_left(self) -> int:
        return max(0, self.max_calls - self._provider_calls())

    def _call_timeout(self, base: float) -> float:
        return max(0.0, min(float(base), self.timeout, self._remaining_seconds()))

    def qwen_call(self, tag: str, prompt: str, images=None, timeout: float | None = None, num_predict: int = 1000):
        self._check_cancel()
        if not self.budget_ok():
            return None
        call_timeout = self._call_timeout(timeout if timeout is not None else self.timeout)
        if call_timeout <= 0:
            self.budget_exhausted = True
            return None
        self.local_calls += 1
        messages = [
            {"role": "system", "content": "You are a precise document-structure analyst. Reply with JSON only."},
            {"role": "user", "content": prompt},
        ]
        if self.client is None:
            return {
                "ok": False, "content": "", "usage": {}, "elapsed": 0.0,
                "error": self.provider_init_error or "provider_unavailable", "raw": None,
            }
        self._sync_client_budget()
        self._check_cancel()
        try:
            result = self.client.chat(
                messages,
                tag=tag,
                images=images,
                fmt="json",
                timeout=call_timeout,
                num_predict=num_predict,
            )
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - every provider failure becomes a result
            if self._cancelled or isinstance(exc, Cancelled):
                raise
            self.call_exceptions += 1
            return {
                "ok": False, "content": "", "usage": {}, "elapsed": 0.0,
                "error": f"exception:{type(exc).__name__}", "raw": None,
            }
        self._check_cancel()
        if not isinstance(result, dict):
            return {
                "ok": False, "content": "", "usage": {}, "elapsed": 0.0,
                "error": "bad_provider_response", "raw": None,
            }
        if result.get("ok"):
            self.ok_calls += 1
        return result

    def ocr_text(self, page: int, max_lines: int = 120, max_chars: int = 5200) -> str:
        ls = sorted(self.lines[page - 1], key=lambda ln: (ln["y0"], ln["x0"]))
        out = []
        for ln in ls[:max_lines]:
            out.append(f"y={ln['y0']:.2f} {ln['text']}")
        return "\n".join(out)[:max_chars]

    def _stage(self, name: str, fn):
        if name in self._cache:
            return self._cache[name]
        t0 = time.monotonic()
        out = fn()
        out.setdefault("seconds", round(time.monotonic() - t0, 2))
        self.finish_stage(name, t0)
        self._cache[name] = out
        return out

    # ------------------------------------------------------------------ stage 1: scout
    def stage_scout(self) -> dict:
        return self._stage("scout", self._stage_scout)

    def _stage_scout(self) -> dict:
        t0 = time.monotonic()
        n = self.n
        if n <= 40:
            per, cols, dpi = 12, 4, 58
        elif n <= 160:
            per, cols, dpi = 20, 5, 50
        else:
            per, cols, dpi = 24, 6, 47
        chunks = [list(range(s, min(s + per, n + 1))) for s in range(1, n + 1, per)]
        self._emit_progress(f"hybrid scout: {len(chunks)} contact sheets, {n} pages")
        sheets = []
        agg = {"toc_or_index": set(), "section_start": set(), "figure_or_blank": set()}
        for ci, chunk in enumerate(chunks):
            self._check_cancel()
            sheet = self.renderer.contact_sheet(chunk, cols, dpi)
            prompt = (
                f"The image is a contact sheet of {len(chunk)} scanned pages; the yellow labels p{{n}} "
                f"are physical PDF page numbers shown at the top-left of each thumbnail.\n"
                "Inspect every thumbnail and identify:\n"
                '- "toc_or_index": pages showing a printed table of contents, contents continuation, '
                "list of sections/chapters, or an index (including continuation pages without a heading).\n"
                '- "section_start": pages where a major chapter/section/part heading or section title page starts '
                '(large heading, often with "SECTION", "PART", "CHAPTER", a number, or a prominent title).\n'
                '- "figure_or_blank": pages that are mostly blank, plates, foldout drawings, or full-page tables.\n'
                "Only include pages where you actually see such content; do not guess from page order.\n"
                'Return JSON: {"toc_or_index": [ints], "section_start": [ints], "figure_or_blank": [ints], "notes": "one short sentence"}'
            )
            r = self.qwen_call(f"scout-{chunk[0]}-{chunk[-1]}", prompt, images=[sheet], timeout=180, num_predict=420)
            rec = {"pages": chunk, "ok": bool(r and r.get("ok")), "parsed": False, "usage": None, "elapsed": None}
            if r is None:
                rec["error"] = "budget_exhausted"
            elif not r.get("ok"):
                rec["error"] = _safe_error(r.get("error") or "provider_error")
            else:
                rec["usage"] = r.get("usage")
                rec["elapsed"] = round(float(r.get("elapsed") or 0.0), 1)
                j = extract_json(r.get("content") or "")
                if isinstance(j, dict):
                    rec["parsed"] = True
                    parsed = parse_scout_json(j, chunk)
                    rec.update(parsed)
                    rec["notes"] = str(j.get("notes", ""))[:300]
                    for k in agg:
                        agg[k].update(parsed[k])
                else:
                    rec["error"] = "invalid_json"
                    rec["raw"] = (r.get("content") or "")[:800]
            sheets.append(rec)
            self._emit_progress(f"hybrid scout {ci + 1}/{len(chunks)}")
        out = {
            "sheets": sheets,
            "n_sheets": len(sheets),
            "n_pages": n,
            "per_sheet": per,
            "toc_or_index": sorted(agg["toc_or_index"]),
            "section_start": sorted(agg["section_start"]),
            "figure_or_blank": sorted(agg["figure_or_blank"]),
            "budget_exhausted": self.budget_exhausted,
            "seconds": round(time.monotonic() - t0, 2),
        }
        return out

    # ------------------------------------------------------------------ stage 2a: toc extract
    def stage_toc_extract(self) -> dict:
        return self._stage("toc_extract", self._stage_toc_extract)

    def _stage_toc_extract(self) -> dict:
        t0 = time.monotonic()
        scout = self.stage_scout()
        det_pages = sorted({p for p, _ in self.prep.get("det_toc_pages", [])})
        scout_pages = scout.get("toc_or_index", [])
        det_set = set(det_pages)

        def _has_cue(p: int) -> bool:
            top_txt = " ".join(ln["text"] for ln in self.flines[p - 1] if ln["y0"] <= 0.45)
            return bool(re.search(r"(?i)\b(contents|table\s+of\s+contents|index)\b", top_txt))

        # Scout often over-flags tables/revision pages.  Pages already detected
        # deterministically are kept; scout-only pages need an explicit
        # contents/index cue in their top text layer.
        all_cands = sorted(set(det_pages) | set(scout_pages))
        candidates = [p for p in all_cands if 1 <= p <= self.n and (p in det_set or _has_cue(p))]
        skipped_scout = [p for p in all_cands if p not in candidates]
        out = {
            "candidates": candidates,
            "skipped_scout_candidates": skipped_scout,
            "det_pages": det_pages,
            "scout_pages": scout_pages,
            "pages": [],
        }
        self._emit_progress(f"hybrid toc extract: {len(candidates)} candidate pages")
        for ci, p in enumerate(candidates):
            self._check_cancel()
            if not self.budget_ok():
                out["budget_exhausted"] = True
                break
            img = self.renderer.page_jpeg(p, dpi=110)
            ocr = self.ocr_text(p, max_lines=130, max_chars=5200)
            prompt = (
                f"This image is physical page {p} of a scanned document. It may contain a printed table of contents, "
                "a contents continuation, an index (section or subject index), or something else.\n"
                "Extract ONLY the printed contents / index entries. IGNORE illustration or figure lists, tables of figures, "
                "running headers/footers, and body prose.\n"
                'For every entry in reading order return: "level" (1 = top-level entry, 2 = indented sub-entry, '
                '3 = deeper sub-entry; use indentation and section numbering), "title" (the entry text without leader dots '
                'and without the trailing page number), and "printed_page" (the page/folio label printed on that row exactly '
                'as shown, e.g. "12", "3-4", "iv"; empty string if none).\n'
                'Return JSON only: {"list_kind": "contents|index|illustrations|other|none", '
                '"rows": [{"level": 1, "title": "...", "printed_page": "..."}], "notes": "short"}\n'
                "OCR text layer of this page (noisy; use the image as authority for titles and numbers):\n" + ocr
            )
            r = self.qwen_call(f"toc-p{p:04d}", prompt, images=[img], timeout=260, num_predict=2600)
            rec = {"page": p, "ok": bool(r and r.get("ok")), "list_kind": "none", "rows": [], "notes": ""}
            if r is None:
                rec["error"] = "budget_exhausted"
            elif not r.get("ok"):
                rec["error"] = _safe_error(r.get("error") or "provider_error")
            else:
                rec["usage"] = r.get("usage")
                rec["elapsed"] = round(float(r.get("elapsed") or 0.0), 1)
                j = extract_json(r.get("content") or "")
                if not isinstance(j, dict):
                    rec["error"] = "invalid_json"
                    rec["raw"] = (r.get("content") or "")[:800]
                else:
                    kind = V.clean_ws(j.get("list_kind", "")).lower()
                    if kind in ("table of contents", "table-of-contents", "toc", "contents"):
                        kind = "contents"
                    if kind not in ("contents", "index", "illustrations", "other", "none"):
                        kind = "other" if (j.get("rows") or []) else "none"
                    rec["list_kind"] = kind
                    rec["notes"] = V.clean_ws(j.get("notes", ""))[:300]
                    rows = []
                    raw_rows = j.get("rows") or j.get("entries") or []
                    if isinstance(raw_rows, list):
                        for rr in raw_rows[:100]:
                            if not isinstance(rr, dict):
                                continue
                            title = V.clean_title_text(rr.get("title") or rr.get("text") or rr.get("entry") or "")
                            if len(title) < 2 or not re.search(r"[A-Za-z]{2}", title):
                                continue
                            rows.append(
                                {
                                    "level": _as_level(rr.get("level", rr.get("indent", 1))),
                                    "title": title[:180],
                                    "printed_page": clean_printed(
                                        rr.get("printed_page", rr.get("page", rr.get("folio", "")))
                                    )[:12],
                                }
                            )
                        if len(raw_rows) > 100:
                            rec["truncated"] = len(raw_rows)
                    # collapse exact duplicates on the page
                    dedup, seen = [], set()
                    for row in rows:
                        key = (V.norm_title(row["title"]), row["printed_page"])
                        if key in seen:
                            continue
                        seen.add(key)
                        dedup.append(row)
                    rec["rows"] = ocr_indent_levels(dedup, self.lines[p - 1])
                    # Scout can over-flag pages (revision tables, references,
                    # glossary, lists of tables/figures).  A scout-only page is
                    # accepted as contents/index only when its own text layer
                    # shows a contents/index cue near the top; otherwise downgrade.
                    if p not in det_pages and rec["list_kind"] in ("contents", "index"):
                        top_lines = [ln for ln in self.lines[p - 1] if ln["y0"] <= 0.38]
                        top_txt = " ".join(ln["text"] for ln in top_lines)
                        cue = bool(re.search(r"(?i)\b(contents|table\s+of\s+contents|index)\b", top_txt))
                        listy = bool(re.search(
                            r"(?i)\b(list\s+of\s+(tables|figures|illustrations)|tables|figures|illustrations)\b",
                            top_txt,
                        ))
                        if not cue or (listy and not re.search(r"(?i)\b(contents|index)\b", top_txt)):
                            rec["downgraded_from"] = rec["list_kind"]
                            rec["list_kind"] = "other"
            out["pages"].append(rec)
            self._emit_progress(f"hybrid toc {ci + 1}/{len(candidates)}")
        out["seconds"] = round(time.monotonic() - t0, 2)
        out["active_pages"] = [
            e["page"] for e in out["pages"] if e.get("list_kind") in ("contents", "index") and e.get("rows")
        ]
        return out

    # ------------------------------------------------------------------ stage 2b: body extract
    def stage_body_extract(self) -> dict:
        if not self.body_extract:
            return {"pages": [], "candidates": [], "cap": 0, "truncated_candidates": 0, "seconds": 0.0}
        return self._stage("body_extract", self._stage_body_extract)

    def _stage_body_extract(self) -> dict:
        t0 = time.monotonic()
        scout = self.stage_scout()
        toc = self.stage_toc_extract()
        v2_pages = [p for _, _, p in self.prep["v2_outline"] if 1 <= p <= self.n]
        active = set(toc.get("active_pages", []))
        v2_set = set(v2_pages)
        cand = []
        # new (non-v2) scouted pages first, then v2 destination pages not yet
        # covered, then remaining scouted pages
        for p in list(scout.get("section_start", [])) + v2_pages:
            if p not in cand and 1 <= p <= self.n and p not in active and p not in v2_set:
                cand.append(p)
        for p in v2_pages:
            if p not in cand and 1 <= p <= self.n and p not in active:
                cand.append(p)
        for p in scout.get("section_start", []):
            if p not in cand and 1 <= p <= self.n and p not in active:
                cand.append(p)
        cap = 22 if self.n < 200 else 14
        out = {"pages": [], "candidates": cand, "cap": cap, "truncated_candidates": max(0, len(cand) - cap)}
        self._emit_progress(f"hybrid body extract: {min(len(cand), cap)} of {len(cand)} pages")
        for bi, p in enumerate(cand[:cap]):
            self._check_cancel()
            if not self.budget_ok():
                out["budget_exhausted"] = True
                break
            img = self.renderer.page_jpeg(p, dpi=100)
            ocr_lines = sorted(self.lines[p - 1], key=lambda ln: (ln["y0"], ln["x0"]))[:26]
            ocr = "\n".join(f"y={ln['y0']:.2f} {ln['text'][:110]}" for ln in ocr_lines)[:2400]
            prompt = (
                f"This image is physical page {p} of a scanned document. List ONLY section/chapter headings that START "
                "on this page. Do not include running headers/footers, figure or table captions, words inside prose, "
                "or continuing text from the previous page.\n"
                'For each heading starting here return: "level" (1 = chapter/major section heading or title page, '
                '2 = subsection, 3 = sub-subsection; judge from printed size, numbering and indentation) and "title" '
                '(exact printed text, keeping a leading section number if printed, e.g. "SECTION 3 OPERATION" or "2.1.4 PTE Utilization").\n'
                "If no section heading starts on this page, return empty headings.\n"
                'Return JSON only: {"headings": [{"level": 1, "title": "..."}], "page_label": "printed folio if visible", "notes": "short"}\n'
                "OCR text layer of this page (noisy; for cross-checking only):\n" + ocr
            )
            r = self.qwen_call(f"body-p{p:04d}", prompt, images=[img], timeout=200, num_predict=700)
            rec = {"page": p, "ok": bool(r and r.get("ok")), "headings": [], "rejected": [], "page_label": "", "notes": ""}
            if r is None:
                rec["error"] = "budget_exhausted"
            elif not r.get("ok"):
                rec["error"] = _safe_error(r.get("error") or "provider_error")
            else:
                rec["usage"] = r.get("usage")
                rec["elapsed"] = round(float(r.get("elapsed") or 0.0), 1)
                j = extract_json(r.get("content") or "")
                if not isinstance(j, dict):
                    rec["error"] = "invalid_json"
                    rec["raw"] = (r.get("content") or "")[:800]
                else:
                    rec["page_label"] = clean_printed(j.get("page_label", ""))[:12]
                    rec["notes"] = V.clean_ws(j.get("notes", ""))[:200]
                    raw_h = j.get("headings") or j.get("entries") or []
                    for hh in raw_h[:24] if isinstance(raw_h, list) else []:
                        if not isinstance(hh, dict):
                            continue
                        title = V.clean_title_text(hh.get("title") or hh.get("text") or "")
                        if len(title) < 2 or not re.search(r"[A-Za-z]{2}", title):
                            continue
                        level = _as_level(hh.get("level", 1))
                        if V.is_junk_title(title) and len(title.split()) <= 2:
                            rec["rejected"].append({"title": title, "reason": "list_header"})
                            continue
                        ev = V.page_evidence(self.flines[p - 1], title)
                        ok = (
                            ev["head_score"] >= 0.62
                            or ev["top_score"] >= 0.68
                            or (ev["any_score"] >= 0.8 and ev["full_coverage"] >= 0.7)
                        )
                        if ok:
                            rec["headings"].append({"level": level, "title": title[:180], "evidence": ev})
                        else:
                            rec["rejected"].append({"title": title, "reason": "no_page_evidence", "evidence": ev})
            out["pages"].append(rec)
            self._emit_progress(f"hybrid body {bi + 1}/{min(len(cand), cap)}")
        out["seconds"] = round(time.monotonic() - t0, 2)
        return out

    # ------------------------------------------------------------------ folio mapping
    def folio_pages(self, printed: str) -> list[int]:
        s = clean_printed(printed)
        maps = self.prep["maps"]
        int_map = {int(k): v for k, v in maps.get("int_map", {}).items()}
        out = []
        if not s:
            return out
        if re.fullmatch(r"\d{1,4}", s):
            num = int(s)
            if num in int_map:
                out.append(int_map[num])
            else:
                # interpolate between nearest anchors (max gap 30)
                nums = sorted(int_map)
                lower = [n for n in nums if n < num]
                upper = [n for n in nums if n > num]
                cands = []
                if lower and num - lower[-1] <= 30:
                    cands.append(int_map[lower[-1]] + (num - lower[-1]))
                if upper and upper[0] - num <= 30:
                    cands.append(int_map[upper[0]] - (upper[0] - num))
                for c in cands:
                    if 1 <= c <= self.n and c not in out:
                        out.append(c)
            return [p for p in dict.fromkeys(out) if 1 <= p <= self.n]
        # composite folio like 1-12, A-3, 5-1
        m = re.fullmatch(r"([A-Za-z]{0,4}\s*-?\s*\d{0,4})\s*-\s*(\d{1,3})", s)
        if m:
            prefix = re.sub(r"\s+", "", m.group(1)).upper()
            num = int(m.group(2))
            comp_map = maps.get("comp_map", {})
            anchors = maps.get("comp_anchors", {})
            variants = [prefix, prefix.rstrip("-"), prefix + "-"]
            for pv in variants:
                if f"{pv}|{num}" in comp_map:
                    out.append(comp_map[f"{pv}|{num}"])
                    break
            else:
                for pv in variants:
                    anc = anchors.get(pv)
                    if anc:
                        pred = [(n, p) for n, p in anc if n <= num]
                        succ = [(n, p) for n, p in anc if n >= num]
                        if pred:
                            n0, p0 = pred[-1]
                            if 0 <= num - n0 <= 30:
                                cand = p0 + (num - n0)
                                if 1 <= cand <= self.n:
                                    out.append(cand)
                        if not out and succ:
                            n0, p0 = succ[0]
                            if 0 <= n0 - num <= 30:
                                cand = p0 - (n0 - num)
                                if 1 <= cand <= self.n:
                                    out.append(cand)
                        if out:
                            break
        return [p for p in dict.fromkeys(out) if 1 <= p <= self.n]

    # ------------------------------------------------------------------ prompts for resolution
    def _candidate_lines(self, p: int, k: int = 8) -> str:
        ls = sorted(self.flines[p - 1], key=lambda ln: (ln["y0"], ln["x0"]))
        ls = [ln for ln in ls if ln["text"].strip()][:k]
        txt = " | ".join(ln["text"][:72] for ln in ls)
        return txt[:520]

    def _items_block(self, items: list[dict]) -> str:
        blocks = []
        for it in items:
            pp = it.get("printed_page") or ""
            lines = ["ITEM id=%s title=%r printed_page=%r" % (it["id"], it["title"], pp)]
            if it.get("current_page"):
                lines.append(f"  current bookmark page (may be wrong): p{it['current_page']}")
            for c in it["candidates"]:
                ev = it["evidence"][c]
                score_ev = ev.get("head_score", 0.0)
                use_ev = ev
                if ev.get("top_score", 0.0) > score_ev:
                    score_ev = ev.get("top_score", 0.0)
                    use_ev = {**ev, "head_score": ev.get("top_score", 0.0), "head_line": ev.get("top_line", ""), "head_y": ev.get("top_y")}
                lines.append(
                    f"  candidate p{c}: top lines: {self._candidate_lines(c)} || best matching heading-like line: "
                    f"{use_ev.get('head_line', '')!r} at y={use_ev.get('head_y')} (match={score_ev})"
                )
            blocks.append("\n".join(lines))
        return "\n".join(blocks)

    def _adjudicate_text(self, items: list[dict], tag_prefix: str) -> list[dict]:
        decisions = []
        batch_size = 5
        for bi in range(0, len(items), batch_size):
            self._check_cancel()
            batch = items[bi:bi + batch_size]
            if not self.budget_ok():
                decisions.extend(
                    {"id": it["id"], "page": None, "confidence": "low", "reason": "budget_exhausted", "budget": True}
                    for it in batch
                )
                continue
            prompt = (
                "You are resolving bookmark destinations in a scanned document. For each ITEM you get the entry title, "
                "its printed page/folio if known, and candidate physical PDF pages with the first lines of text found at "
                "the top of each candidate page plus simple match scores.\n"
                "Decide on which physical page the section/heading for the entry actually STARTS: the heading text (or a "
                "close OCR variant) must appear as a heading on that page, normally near the top. Running headers, figure "
                "captions, lists of illustrations, and prose mentions do NOT count. A printed folio can be wrong or offset; "
                "trust the page evidence over the folio. If none of the candidate pages shows the entry starting there, "
                "answer null for page.\n"
                'Return JSON only: {"decisions": [{"id": <int>, "page": <int or null>, "confidence": "high|medium|low", "reason": "short"}]}\n'
                "ITEMS:\n" + self._items_block(batch)
            )
            r = self.qwen_call(f"{tag_prefix}-{bi // batch_size:02d}", prompt, timeout=180, num_predict=800)
            got = {}
            if r and r.get("ok"):
                j = extract_json(r.get("content") or "")
                if isinstance(j, dict):
                    for d in j.get("decisions") or []:
                        if not isinstance(d, dict):
                            continue
                        did = _as_int(d.get("id"))
                        if did is not None:
                            got[did] = d
            for it in batch:
                d = got.get(it["id"])
                if d is None:
                    decisions.append(
                        {
                            "id": it["id"],
                            "page": None,
                            "confidence": "low",
                            "reason": "no_valid_response",
                            "error": None if (r and r.get("ok")) else _safe_error((r or {}).get("error") or "budget_exhausted"),
                        }
                    )
                else:
                    pg = _as_int(d.get("page"))
                    if pg is not None and pg not in it["candidates"]:
                        decisions.append(
                            {"id": it["id"], "page": None, "confidence": "low", "reason": f"invalid_page_{pg}", "claimed_page": pg}
                        )
                    else:
                        decisions.append(
                            {
                                "id": it["id"],
                                "page": pg,
                                "confidence": V.clean_ws(d.get("confidence", "")).lower() or "medium",
                                "reason": V.clean_ws(d.get("reason", ""))[:200],
                            }
                        )
        return decisions

    def _adjudicate_visual(self, items: list[dict], tag_prefix: str) -> list[dict]:
        decisions = []
        for it in items:
            self._check_cancel()
            if not self.budget_ok():
                decisions.append({"id": it["id"], "page": None, "confidence": "low", "reason": "budget_exhausted", "budget": True})
                continue
            cands = it["candidates"][:4]
            sheet = self.renderer.strip_sheet(cands, frac=0.58, dpi=88, label=f"{tag_prefix}-{it['id']}")
            prompt = (
                "You are verifying a bookmark destination from page images. The attached image shows the TOP portion of "
                "candidate physical pages side by side; the yellow label pX gives the physical PDF page number.\n"
                f'Entry title: "{it["title"]}"' + (f' (printed page/folio: {it.get("printed_page")})' if it.get("printed_page") else "") + ".\n"
                "Look at the images: on which candidate page does this entry actually appear as a section/chapter heading "
                "(normally near the top, in larger or bold type)? Do not choose a page merely because its running header "
                "or body text mentions the words. If the heading does not start on any shown candidate page, answer null.\n"
                "Candidate pages shown: " + ", ".join(f"p{c}" for c in cands) + ".\n"
                'Return JSON only: {"page": <int or null>, "confidence": "high|medium|low", "reason": "short"}\n'
                "Text at the top of candidate pages (for cross-check):\n" + self._items_block([{**it, "candidates": cands}])
            )
            r = self.qwen_call(f"{tag_prefix}-{it['id']}", prompt, images=[sheet], timeout=200, num_predict=350)
            if not (r and r.get("ok")):
                decisions.append(
                    {"id": it["id"], "page": None, "confidence": "low", "reason": "no_valid_response",
                     "error": _safe_error((r or {}).get("error") or "budget_exhausted")}
                )
                continue
            j = extract_json(r.get("content") or "")
            if not isinstance(j, dict):
                decisions.append({"id": it["id"], "page": None, "confidence": "low", "reason": "invalid_json"})
                continue
            pg = _as_int(j.get("page"))
            if pg is not None and pg not in cands:
                decisions.append({"id": it["id"], "page": None, "confidence": "low", "reason": f"invalid_page_{pg}", "claimed_page": pg})
            else:
                decisions.append(
                    {
                        "id": it["id"],
                        "page": pg,
                        "confidence": V.clean_ws(j.get("confidence", "")).lower() or "medium",
                        "reason": V.clean_ws(j.get("reason", ""))[:200],
                    }
                )
        return decisions

    def _multiline_heading_evidence(self, page: int, title: str):
        """Match a wrapped heading split over adjacent text lines near the page top."""
        nt = V.norm_title(title)
        if not nt:
            return False, {}
        lines = sorted(
            (ln for ln in self.flines[page - 1] if ln.get("y0", 1) <= 0.36),
            key=lambda ln: (ln["y0"], ln["x0"]),
        )
        for i in range(len(lines)):
            parts = []
            for j in range(i, min(i + 5, len(lines))):
                cur = lines[j]
                if j > i:
                    prev = lines[j - 1]
                    if (
                        cur["y0"] - prev["y0"] > 0.07
                        or abs(cur["x0"] - prev["x0"]) > 0.07
                        or abs(float(cur.get("size", 0)) - float(prev.get("size", 0))) > 2.5
                    ):
                        break
                parts.append(cur["text"])
                joined = " ".join(parts)
                if V.norm_title(joined) == nt or V.title_sim(joined, title) >= 0.93:
                    ev = {
                        "page": page, "top_score": 0.94, "head_score": 0.94, "any_score": 0.94,
                        "full_coverage": 1.0, "top_coverage": 1.0, "table_like": False,
                        "head_line": V.clean_ws(joined)[:160], "top_line": V.clean_ws(joined)[:160],
                        "head_y": float(lines[i]["y0"]), "top_y": float(lines[i]["y0"]),
                        "multiline": True,
                    }
                    return True, ev
        return False, {}

    def _accept_lenient(self, page: int, title: str, confidence: str = "medium") -> tuple[bool, dict]:
        strict, ev = V.validate_page(self.flines[page - 1], title, strict=True)
        if strict:
            return True, ev
        # A weak match on a table-like page is not enough for a TOC/adjudicated entry.
        if ev.get("table_like") and max(ev.get("head_score", 0.0), ev.get("top_score", 0.0)) < 0.88:
            return False, ev
        if confidence == "low":
            return False, ev
        allowed = V.lenient_destination(self.flines[page - 1], title, ev)
        if allowed and ev["head_score"] >= 0.72 and ev["full_coverage"] >= 0.6:
            return True, ev
        if allowed and ev["top_score"] >= 0.78 and ev["top_coverage"] >= 0.55:
            return True, ev
        if allowed and confidence == "high" and ev["any_score"] >= 0.86 and ev["full_coverage"] >= 0.8:
            return True, ev
        return False, ev

    # ------------------------------------------------------------------ stage 3: resolution
    def stage_resolve(self) -> dict:
        return self._stage("resolve", self._stage_resolve)

    def _stage_resolve(self) -> dict:
        t0 = time.monotonic()
        self._check_cancel()
        self.stage_scout()
        toc = self.stage_toc_extract()
        body = self.stage_body_extract() if self.body_extract else {"pages": []}
        active_toc_pages = set(toc.get("active_pages", []))
        self.search = SearchIndex(self.flines)
        self._emit_progress("hybrid resolve: candidates")

        items: list[dict] = []          # adjudication queue
        item_by_id: dict[int, dict] = {}
        new_candidates = []              # deterministic resolved new rows
        new_rejected = []                # rejected new rows
        v2_decisions = []                # per seed/v2 row
        next_id = 0

        def queue_item(**kw):
            nonlocal next_id
            it = {"id": next_id, **kw}
            next_id += 1
            items.append(it)
            item_by_id[it["id"]] = it
            return it

        # ---------- A. model TOC rows
        toc_rows = []
        det_pages = {p for p, _ in self.prep.get("det_toc_pages", [])}
        for te in toc.get("pages", []):
            if te.get("list_kind") not in ("contents", "index"):
                continue
            page = te["page"]
            if page not in det_pages:
                # guard against scout false positives that the extractor labelled
                # contents/index: a scout-only page must show a contents/index cue
                top_txt = " ".join(ln["text"] for ln in self.flines[page - 1] if ln["y0"] <= 0.38)
                cue = re.search(r"(?i)\b(contents|table\s+of\s+contents|index)\b", top_txt)
                listy = re.search(r"(?i)\b(list\s+of\s+(tables|figures|illustrations)|tables|figures|illustrations)\b", top_txt)
                if not cue or (listy and not re.search(r"(?i)\b(contents|index)\b", top_txt)):
                    for row in te.get("rows", []):
                        toc_rows.append({
                            "src_page": page, "list_kind": "skipped", "ri": 0, "level": row.get("level", 1),
                            "title": row.get("title", ""), "printed_page": row.get("printed_page", ""),
                            "skipped_page": True,
                        })
                    continue
            for ri, row in enumerate(te.get("rows", [])):
                toc_rows.append(
                    {
                        "src_page": te["page"],
                        "list_kind": te["list_kind"],
                        "ri": ri,
                        "level": row["level"],
                        "title": row["title"],
                        "printed_page": row.get("printed_page", ""),
                    }
                )
        # dedupe identical entries across TOC pages (same title+printed page)
        seen_toc = set()
        toc_rows_dedup = []
        for row in toc_rows:
            key = (V.norm_title(row["title"]), row["printed_page"])
            if key in seen_toc:
                continue
            seen_toc.add(key)
            toc_rows_dedup.append(row)

        for row in toc_rows_dedup:
            title = row["title"]
            if row.get("skipped_page"):
                if len(title) >= 2:
                    new_rejected.append({
                        "title": title, "level": row["level"], "printed_page": row["printed_page"],
                        "src_page": row["src_page"], "reason": "scout_only_page_without_contents_cue",
                    })
                continue
            if len(title) < 2 or not re.search(r"[A-Za-z]{2}", title):
                continue
            if V.is_junk_title(title) and (
                V.norm_title(title) in {"contents", "index", "page", "illustrations", "table of contents"}
                or V.norm_title(title).startswith("list of")
            ):
                continue
            if row.get("list_kind") == "index" and (
                V.norm_title(title) == "index" or V.norm_title(title).endswith(" index")
            ):
                continue
            if "<deleted>" in title.lower() or V.norm_title(title) == "deleted":
                new_rejected.append({
                    "title": title, "level": row["level"], "printed_page": row["printed_page"],
                    "src_page": row["src_page"], "reason": "deleted_marker",
                })
                continue
            folio = self.folio_pages(row["printed_page"])
            hits = self.search.search(title, exclude=active_toc_pages, top_k=4)
            if row.get("list_kind") == "index":
                # A bare index (no page numbers / unmapped folios) is only a reliable
                # source for top-level section entries backed by strong top-of-page evidence.
                strong_top = bool(hits) and hits[0]["head_score"] >= 0.85 and (hits[0].get("head_y") or 1.0) <= 0.32
                if row["level"] != 1 or (not folio and not strong_top):
                    new_rejected.append({
                        "title": title, "level": row["level"], "printed_page": row["printed_page"],
                        "src_page": row["src_page"], "reason": "index_entry_not_structural",
                    })
                    continue
            ev_map = {h["page"]: h for h in hits}
            for fp in folio:
                if fp in active_toc_pages:
                    continue
                if fp not in ev_map:
                    ev = self.search.evidence(fp, title)
                    ev_map[fp] = {"page": fp, **ev}
            # keep folio page(s) + top evidence pages, max 4
            ordered = [h["page"] for h in hits]
            for fp in folio:
                if fp in ev_map and fp not in ordered:
                    ordered.append(fp)
            ordered = ordered[:4]
            if not ordered:
                new_rejected.append({
                    "title": title, "level": row["level"], "printed_page": row["printed_page"],
                    "src_page": row["src_page"], "reason": "no_candidate_page",
                })
                continue
            cands = ordered
            top = ev_map[cands[0]]
            second_score = max([ev_map[c]["head_score"] for c in cands[1:]] or [0.0])
            ok_strict, _ = V.validate_page(self.flines[cands[0] - 1], title, strict=True)
            if len(cands) == 1:
                if ok_strict:
                    new_candidates.append({**row, "page": cands[0], "decision": "deterministic_single", "evidence": top})
                else:
                    queue_item(
                        kind="new_toc", title=title, printed_page=row["printed_page"], src_page=row["src_page"],
                        ri=row["ri"], level=row["level"], candidates=cands, evidence=ev_map, retried=False,
                    )
                continue
            folio_match = (not folio) or (cands[0] in folio)
            if ok_strict and top["head_score"] >= 0.86 and top["head_score"] - second_score >= 0.12 and (folio_match or top["head_score"] >= 0.95):
                new_candidates.append({**row, "page": cands[0], "decision": "deterministic_top", "evidence": top})
            else:
                queue_item(
                    kind="new_toc", title=title, printed_page=row["printed_page"], src_page=row["src_page"],
                    ri=row["ri"], level=row["level"], candidates=cands, evidence=ev_map, retried=False,
                )

        # ---------- B. model body headings
        body_rows = []
        for be in body.get("pages", []):
            for hi, h in enumerate(be.get("headings", [])):
                body_rows.append({
                    "src_page": be["page"], "ri": hi, "level": h["level"], "title": h["title"],
                    "page": be["page"], "evidence": h.get("evidence", {}),
                })
        for row in body_rows:
            title = row["title"]
            page_lines = self.flines[row["page"] - 1]
            ok_strict, ev = V.validate_page(page_lines, title, strict=True)
            ok = ok_strict or V.lenient_destination(page_lines, title, ev)
            if ok:
                new_candidates.append({**row, "printed_page": "", "decision": "body_visual", "evidence": ev})
            else:
                new_rejected.append({**row, "reason": "body_evidence_failed", "evidence": ev})

        # ---------- C. verify seed/v2 rows
        v2 = self.prep["v2_outline"]
        for i, (lev, title, page) in enumerate(v2):
            base = {"index": i, "level": lev, "title": title, "page": page}
            if V.is_cover(title):
                v2_decisions.append({**base, "action": "keep", "decision": "synthetic_cover"})
                continue
            if not (1 <= page <= self.n):
                v2_decisions.append({**base, "action": "delete", "decision": "bad_page", "reason": "page_out_of_range"})
                continue
            ok, ev = V.validate_page(self.flines[page - 1], title, strict=True)
            if ok:
                v2_decisions.append({**base, "action": "keep", "decision": "validated", "evidence": ev})
                continue
            hits = self.search.search(title, exclude=active_toc_pages, top_k=4)
            cand_pages = []
            ev_map = {}
            for h in hits:
                if h["page"] not in ev_map:
                    ev_map[h["page"]] = h
                    cand_pages.append(h["page"])
            if page not in ev_map:
                ev_map[page] = {"page": page, **ev}
                cand_pages.append(page)
            cand_pages = cand_pages[:4]
            v2_decisions.append({**base, "action": "pending", "decision": "adjudication_queued", "evidence": ev})
            queue_item(
                kind="v2", title=title, printed_page="", src_page=None, ri=None, level=lev, v2_index=i,
                current_page=page, candidates=cand_pages, evidence=ev_map, retried=False,
                initial_evidence=ev, initial_validated=False,
            )

        # ---------- C2. printed-page consensus + neighbour interpolation for queued TOC rows.
        if items and new_candidates:
            folio_votes = defaultdict(Counter)
            for row in new_candidates:
                pp = clean_printed(row.get("printed_page", ""))
                if pp and re.fullmatch(r"\d{1,4}", pp) and row.get("src_page") is not None:
                    folio_votes[pp][int(row["page"])] += 1
            remaining_items = []
            for it in items:
                self._check_cancel()
                pp = clean_printed(it.get("printed_page", ""))
                votes = folio_votes.get(pp) if re.fullmatch(r"\d{1,4}", pp or "") else None
                if it.get("kind") == "new_toc" and votes:
                    page, count = votes.most_common(1)[0]
                    if count >= 2 and 1 <= page <= self.n:
                        ok, ev = V.validate_page(self.flines[page - 1], it["title"], strict=True)
                        if ok:
                            new_candidates.append(
                                {
                                    "title": it["title"],
                                    "level": it["level"],
                                    "printed_page": it.get("printed_page", ""),
                                    "src_page": it.get("src_page"),
                                    "ri": it.get("ri"),
                                    "page": page,
                                    "decision": "deterministic_printed_page_consensus",
                                    "evidence": ev,
                                    "consensus_count": count,
                                }
                            )
                            continue
                remaining_items.append(it)
            items = remaining_items

            # Neighbour interpolation for a printed folio without a majority:
            # use uniquely resolved neighbouring printed pages to predict the
            # physical page, then accept only if the title validates there.
            resolved_pages = {}
            for pp, votes in folio_votes.items():
                ranked = votes.most_common()
                if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
                    resolved_pages[int(pp)] = int(ranked[0][0])
            for it in list(items):
                self._check_cancel()
                if it.get("kind") != "new_toc":
                    continue
                pp = clean_printed(it.get("printed_page", ""))
                if not re.fullmatch(r"\d{1,4}", pp or ""):
                    continue
                num = int(pp)
                if num in resolved_pages:
                    continue
                lower = [n for n in resolved_pages if n < num]
                upper = [n for n in resolved_pages if n > num]
                if not lower or not upper:
                    continue
                n0, n1 = max(lower), min(upper)
                if num - n0 > 4 or n1 - num > 4 or n1 == n0:
                    continue
                pred = round(resolved_pages[n0] + (resolved_pages[n1] - resolved_pages[n0]) * (num - n0) / (n1 - n0))
                if not (1 <= pred <= self.n):
                    continue
                ok, ev = V.validate_page(self.flines[pred - 1], it["title"], strict=True)
                if ok:
                    new_candidates.append(
                        {
                            "title": it["title"],
                            "level": it["level"],
                            "printed_page": it.get("printed_page", ""),
                            "src_page": it.get("src_page"),
                            "ri": it.get("ri"),
                            "page": pred,
                            "decision": "deterministic_printed_page_interpolation",
                            "evidence": ev,
                        }
                    )
                    items.remove(it)

        # ---------- D. adjudicate queued items (text batch, then visual retry)
        adj_log = []
        resolved_items = {}

        def _fallback_page(it):
            """Strong validated evidence can override a null/incorrect model pick."""
            scored = []
            for c in it["candidates"]:
                ev = it["evidence"].get(c, {})
                ok, _ = V.validate_page(self.flines[c - 1], it["title"], strict=True)
                scored.append((float(ev.get("head_score", 0.0)), float(ev.get("top_score", 0.0)), int(c), bool(ok)))
            if not scored:
                return None
            scored.sort(key=lambda x: (-max(x[0], x[1] * 0.95), x[2]))
            best = scored[0]
            second = max([max(s[0], s[1] * 0.95) for s in scored[1:]] or [0.0])
            if best[3] and best[0] >= 0.88 and (best[0] - second >= 0.15 or len(scored) == 1):
                return best[2]
            if len(scored) == 1 and best[3] and best[1] >= 0.9:
                return best[2]
            # preserve an existing bookmark at its current page when evidence is moderately supportive
            cur = it.get("current_page")
            if it["kind"] == "v2" and cur in it["candidates"]:
                ev = it["evidence"].get(cur, {})
                h = float(ev.get("head_score", 0.0))
                a = float(ev.get("any_score", 0.0))
                fc = float(ev.get("full_coverage", 0.0))
                if (h >= 0.68 and fc >= 0.62) or (a >= 0.86 and fc >= 0.7):
                    return cur
            return None

        def _alternative_to_running_header(it, pg, ev):
            """A model pick that matches only an extreme top-band line (likely a
            running header) loses to another candidate with a stronger/deeper heading match."""
            hy = ev.get("head_y")
            if hy is None or hy > 0.085:
                return None
            best, best_score = None, -1.0
            for c in it["candidates"]:
                if c == pg:
                    continue
                cev = it["evidence"].get(c) or {}
                cy = cev.get("head_y")
                # An alternative must be an actual heading near the page top, not a table row/caption.
                if cy is None or cy < 0.10 or cy > 0.30 or cev.get("table_like"):
                    continue
                ok, _ = V.validate_page(self.flines[c - 1], it["title"], strict=True)
                sc = float(cev.get("head_score", 0.0))
                current_score = float(ev.get("head_score", 0.0))
                # Only replace a current top-band match when the alternative is
                # strictly stronger (e.g. an exact full title vs a running header).
                if ok and sc >= max(0.92, current_score + 0.02) and sc > best_score:
                    best, best_score = c, sc
            return best

        def apply_decisions(batch_items, decisions, mode):
            for it in batch_items:
                d = next((x for x in decisions if x["id"] == it["id"]), None)
                rec = {
                    "item_id": it["id"], "mode": mode, "kind": it["kind"], "title": it["title"],
                    "candidates": it["candidates"], "decision": d,
                }
                adj_log.append(rec)
                if d is None or d.get("budget"):
                    continue
                pg = d.get("page")
                if pg is not None:
                    ok, ev = self._accept_lenient(pg, it["title"], d.get("confidence", "medium"))
                    if not ok:
                        ml_ok, ml_ev = self._multiline_heading_evidence(pg, it["title"])
                        if ml_ok:
                            ok, ev = True, ml_ev
                    if ok:
                        # Prefer a clean exact heading over a candidate whose matched
                        # line has extra list/footnote markers (e.g. "I. Duty cycle tests*").
                        target_raw = V.clean_ws(it["title"]).lower()
                        chosen_raw = V.clean_ws(ev.get("head_line", "")).lower()
                        if chosen_raw != target_raw:
                            exact_alt = None
                            for c in it["candidates"]:
                                if c == pg:
                                    continue
                                aok, aev = V.validate_page(self.flines[c - 1], it["title"], strict=True)
                                if (
                                    aok
                                    and V.clean_ws(aev.get("head_line", "")).lower() == target_raw
                                    and float(aev.get("head_score", 0.0)) >= 0.98
                                ):
                                    if exact_alt is None or aev["head_score"] > exact_alt[1]:
                                        exact_alt = (c, aev)
                            if exact_alt is not None:
                                rec["exact_heading_override"] = {"from": pg, "to": exact_alt[0]}
                                pg, ev = exact_alt
                        # If the model picked a mid/lower-page occurrence (e.g. an
                        # appendix list or table citation), prefer a candidate with
                        # a strong heading at the top of the page.
                        hy = ev.get("head_y")
                        if hy is None or float(hy) > 0.35:
                            best_alt = None
                            for c in it["candidates"]:
                                if c == pg:
                                    continue
                                aok, aev = V.validate_page(self.flines[c - 1], it["title"], strict=True)
                                ay = aev.get("head_y")
                                if aok and ay is not None and ay <= 0.22 and float(aev.get("head_score", 0.0)) >= 0.97:
                                    if best_alt is None or aev["head_score"] > best_alt[1]:
                                        best_alt = (c, aev)
                            if best_alt is not None:
                                rec["top_band_override"] = {"from": pg, "to": best_alt[0]}
                                pg, ev = best_alt
                        alt = _alternative_to_running_header(it, pg, ev)
                        if alt is not None:
                            aok, aev = V.validate_page(self.flines[alt - 1], it["title"], strict=True)
                            if aok:
                                rec["header_override"] = {"from": pg, "to": alt}
                                pg, ev = alt, aev
                        resolved_items[it["id"]] = {
                            "page": pg,
                            "decision": mode + ("_header_override" if rec.get("header_override") else ""),
                            "confidence": d.get("confidence"),
                            "reason": d.get("reason", ""),
                            "evidence": ev,
                        }
                        continue
                    rec["validation_failed"] = {"page": pg, **ev}
                # model answered null or its pick failed validation: deterministic evidence override
                fb = _fallback_page(it)
                if fb is not None:
                    ok, ev = V.validate_page(self.flines[fb - 1], it["title"], strict=True)
                    resolved_items[it["id"]] = {
                        "page": fb, "decision": mode + "_evidence_override", "confidence": "high",
                        "reason": "strong page evidence", "evidence": ev,
                    }
                    rec["evidence_override_page"] = fb

        if items:
            self._emit_progress(f"hybrid resolve: adjudicating {len(items)} items (text)")
            decisions = self._adjudicate_text(items, "resolve-text")
            apply_decisions(items, decisions, "qwen_text")
        # retries: unresolved items with plausible candidates, bounded to 1 visual retry
        retry_ranked = []
        for it in items:
            self._check_cancel()
            if it["id"] in resolved_items:
                continue
            last = next((r for r in reversed(adj_log) if r["item_id"] == it["id"]), None)
            if last and last.get("decision") and last["decision"].get("budget"):
                continue
            maxh = max([float(it["evidence"].get(c, {}).get("head_score", 0.0)) for c in it["candidates"]] or [0.0])
            if it["kind"] != "v2" and maxh < 0.70:
                continue
            retry_ranked.append((0 if it["kind"] == "v2" else 1, -maxh, it))
        retry_ranked.sort(key=lambda x: (x[0], x[1]))
        retry_items = [it for _a, _b, it in retry_ranked[:12]]
        retry_log = []
        if retry_items:
            self._emit_progress(f"hybrid resolve: visual retry {len(retry_items)} items")
            r_decisions = self._adjudicate_visual(retry_items, "resolve-visual")
            before = len(adj_log)
            apply_decisions(retry_items, r_decisions, "qwen_visual_retry")
            retry_log = adj_log[before:]
            for it in retry_items:
                it["retried"] = True

        # ---------- E. finalize resolution records
        for it in items:
            self._check_cancel()
            res = resolved_items.get(it["id"])
            if it["kind"] == "v2":
                dec = next(d for d in v2_decisions if d["index"] == it["v2_index"])
                if res:
                    pg = res["page"]
                    if pg == it["current_page"]:
                        dec.update({"action": "keep", "decision": res["decision"], "evidence": res["evidence"], "note": res.get("reason", "")})
                    else:
                        dec.update({"action": "move", "new_page": pg, "decision": res["decision"], "evidence": res["evidence"], "note": res.get("reason", "")})
                    continue
                ev0 = it.get("initial_evidence", {})
                recs_for_item = [r for r in adj_log if r["item_id"] == it["id"] and r.get("decision")]
                decisive_negative = any(
                    (
                        r["decision"].get("page") is None
                        and not r["decision"].get("budget")
                        and r["decision"].get("reason") not in PROVIDER_ERRORS
                    )
                    or r.get("validation_failed")
                    for r in recs_for_item
                )
                initial_validated = bool(it.get("initial_validated", False))
                # Safeguard: budget exhaustion, provider failure and null/timeout
                # adjudication must never delete validated/preserved seed rows.
                # Delete only when initial validation failed AND there is a
                # decisive negative verdict AND the budget was not exhausted.
                if (not initial_validated) and decisive_negative and not self.budget_exhausted:
                    dec.update({
                        "action": "delete", "decision": "unresolved", "evidence": ev0,
                        "reason": "validation_failed_and_no_confirmed_page",
                    })
                else:
                    if self.budget_exhausted:
                        decision = "kept_unverified_budget"
                        note = "adjudication budget exhausted; original seed row preserved"
                    elif decisive_negative:
                        decision = "kept_unverified_budget_guard"
                        note = "decisive negative ignored while budget guard applies; original seed row preserved"
                    else:
                        decision = "kept_unverified"
                        note = "no decisive negative; original seed row preserved"
                    dec.update({"action": "keep", "decision": decision, "evidence": ev0, "reason": note})
            else:
                row = {
                    "title": it["title"], "level": it["level"], "printed_page": it.get("printed_page", ""),
                    "src_page": it.get("src_page"), "ri": it.get("ri"),
                }
                if res:
                    new_candidates.append({
                        **row, "page": res["page"], "decision": res["decision"], "confidence": res.get("confidence"),
                        "evidence": res["evidence"], "note": res.get("reason", ""),
                    })
                else:
                    new_rejected.append({**row, "reason": "adjudication_unresolved", "candidates": it["candidates"]})

        out = {
            "new_accepted": new_candidates,
            "new_rejected": new_rejected,
            "v2_decisions": v2_decisions,
            "adjudication_log": adj_log,
            "retry_log": retry_log,
            "counts": {
                "toc_rows_considered": len(toc_rows_dedup),
                "body_headings_considered": len(body_rows),
                "new_accepted_deterministic": sum(
                    1 for r in new_candidates if str(r.get("decision", "")).startswith(("deterministic", "body"))
                ),
                "new_accepted_adjudicated": sum(
                    1 for r in new_candidates if str(r.get("decision", "")).startswith("qwen")
                ),
                "new_rejected": len(new_rejected),
                "v2_keep": sum(1 for d in v2_decisions if d["action"] == "keep"),
                "v2_move": sum(1 for d in v2_decisions if d["action"] == "move"),
                "v2_delete": sum(1 for d in v2_decisions if d["action"] == "delete"),
                "adjudicated_items": len(items),
                "adjudicated_resolved": len(resolved_items),
                "visual_retries": len(retry_items),
            },
            "budget_exhausted": self.budget_exhausted,
            "seconds": round(time.monotonic() - t0, 2),
        }
        return out

    # ------------------------------------------------------------------ stage 4: patches
    def _review_batches(self, outline: list[list], batch_size: int = 28) -> tuple[list[dict], list[dict]]:
        ops, log = [], []
        nb = math.ceil(len(outline) / batch_size)
        for bi in range(nb):
            self._check_cancel()
            batch = [(i, outline[i]) for i in range(bi * batch_size, min((bi + 1) * batch_size, len(outline)))]
            if not self.budget_ok():
                log.append({"batch": bi, "skipped": "budget_exhausted"})
                break
            entries = [[i, lev, title, page] for i, (lev, title, page) in batch]
            prompt = (
                "You are editing a bookmark outline for a scanned technical document. Entries are given as "
                "[id, level, title, page] where level 1 = major chapter/section, 2 = subsection, 3 = sub-subsection, "
                "and page is the physical PDF page.\n"
                "Propose small patch operations only where clearly needed:\n"
                '- "reparent": change the level of an entry so the hierarchy reflects the printed structure '
                "(for example make sub-entries level 2 under their major section, or raise a mis-nested entry).\n"
                '- "rename": fix clear OCR/typo errors in a title (keep the wording; do not invent new names).\n'
                '- "delete": remove an entry that is clearly NOT a section heading (a figure caption, running header, '
                "prose fragment, list-of-illustrations entry, or exact duplicate). Be conservative: keep real section "
                "headings even if minor.\n"
                "Do not move entries to other pages. Return an empty list if the outline is already fine.\n"
                'Return JSON only: {"patches": [{"op": "reparent", "id": <int>, "level": <int>}, '
                '{"op": "rename", "id": <int>, "title": "..."}, {"op": "delete", "id": <int>, "reason": "..."}]}\n'
                "OUTLINE ENTRIES:\n" + json.dumps(entries, ensure_ascii=False)
            )
            r = self.qwen_call(f"patch-review-{bi:02d}", prompt, timeout=180, num_predict=1200)
            rec = {"batch": bi, "ids": [i for i, _ in batch], "ok": bool(r and r.get("ok")), "applied": [], "rejected": []}
            if r and r.get("ok"):
                j = extract_json(r.get("content") or "")
                if isinstance(j, dict) and isinstance(j.get("patches"), list):
                    valid_ids = {i for i, _ in batch}
                    for op in j["patches"]:
                        if not isinstance(op, dict):
                            continue
                        oid = _as_int(op.get("id"))
                        opn = V.clean_ws(op.get("op", "")).lower()
                        if oid not in valid_ids or opn not in ("reparent", "rename", "delete"):
                            rec["rejected"].append({"op": op, "reason": "bad_target_or_op"})
                            continue
                        ops.append({"op": opn, "id": oid, "level": op.get("level"), "title": op.get("title"), "reason": op.get("reason", "")})
                        rec["applied"].append(op)
                else:
                    rec["error"] = "no_patches_list"
            else:
                rec["error"] = _safe_error((r or {}).get("error") or "budget_exhausted")
            log.append(rec)
            self._emit_progress(f"hybrid review {bi + 1}/{nb}")
        return ops, log

    def stage_patch(self) -> dict:
        return self._stage("patch", self._stage_patch)

    def _stage_patch(self) -> dict:
        t0 = time.monotonic()
        res = self.stage_resolve()
        v2 = self.prep["v2_outline"]
        n = self.n
        self._emit_progress("hybrid patch: merging seed and extracted rows")
        dec_by_idx = {d["index"]: d for d in res["v2_decisions"]}
        patch_ops = []  # explicit operations from base -> final
        rejected_ops = []

        # ---- base rows after move/delete decisions
        base = []
        for i, (lev, title, page) in enumerate(v2):
            dec = dec_by_idx.get(i, {})
            action = dec.get("action", "keep")
            tree_id = self.printed_tree_row_ids[i] if self.printed_tree_trusted else None
            tree_node = self.printed_tree_nodes.get(tree_id) if tree_id is not None else None
            if "<deleted>" in str(title).lower() or V.norm_title(title) == "deleted":
                patch_ops.append({"op": "delete", "id": i, "title": title, "page": page, "reason": "deleted_marker"})
                continue
            new_page = page
            if action == "delete":
                # Trusted printed rows remain in the skeleton; resolution can
                # correct their destination, not silently drop them.
                if tree_node is None or not (1 <= int(page) <= n):
                    patch_ops.append({"op": "delete", "id": i, "title": title, "page": page, "reason": dec.get("reason", "resolution_failed")})
                    continue
                if not self._printed_page_has_heading(title, page):
                    found_page = self._find_printed_heading_page(title, page)
                    if found_page is not None:
                        new_page = found_page
                        patch_ops.append({
                            "op": "move", "id": i, "title": title,
                            "from_page": page, "to_page": found_page,
                            "reason": "printed_heading_correction",
                        })
            if action == "move" and dec.get("new_page"):
                candidate_page = int(dec["new_page"])
                duplicate_occurrence = False
                if tree_node is not None:
                    nt = V.norm_title(title)
                    duplicate_occurrence = any(
                        node.get("row_id") != tree_id
                        and V.norm_title(node.get("title") or "") == nt
                        and _as_int(node.get("resolved_page")) == candidate_page
                        for node in self.printed_tree_nodes.values()
                    )
                    if self._printed_page_has_heading(title, page):
                        duplicate_occurrence = True
                if duplicate_occurrence:
                    rejected_ops.append({
                        "op": "move", "id": i, "title": title,
                        "from_page": page, "to_page": candidate_page,
                        "reject_reason": "printed_duplicate_occurrence",
                    })
                else:
                    new_page = candidate_page
                    patch_ops.append({"op": "move", "id": i, "title": title, "from_page": page, "to_page": new_page, "reason": dec.get("decision", "")})
            printed = self._printed_entry(title, new_page)
            row_level = int(lev)
            locked = False
            printed_parent = printed.get("parent_title") if printed else None
            if tree_node is not None:
                node_level = _as_int(tree_node.get("level"))
                if node_level is not None and node_level != row_level:
                    patch_ops.append({
                        "op": "reparent", "id": i, "title": title,
                        "from_level": row_level, "to_level": node_level,
                        "reason": "printed_tree_ordinal",
                    })
                    row_level = node_level
                locked = True
                printed_parent = tree_node.get("parent_title")
            elif printed is not None:
                if int(printed["level"]) != row_level:
                    patch_ops.append({
                        "op": "reparent", "id": i, "title": title,
                        "from_level": row_level, "to_level": int(printed["level"]),
                        "reason": "printed_toc_indent",
                    })
                    row_level = int(printed["level"])
                locked = True
            base.append({
                "level": row_level, "title": title, "page": new_page,
                "origin": "v2", "v2_index": i, "locked": locked,
                "printed_parent": printed_parent,
                "printed_id": tree_id if tree_node is not None else None,
                "printed_parent_id": tree_node.get("parent_id") if tree_node is not None else None,
            })

        new_acc = [dict(r) for r in res["new_accepted"] if 1 <= int(r.get("page", 0)) <= n]
        new_acc = [r for r in new_acc if "<deleted>" not in str(r.get("title", "")).lower() and V.norm_title(r.get("title", "")) != "deleted"]
        v2_flat = all(int(r[0]) == 1 for r in v2) if v2 else False

        # ---- dedupe / match new rows against base
        consumed = set()
        conflicts = []
        for b in base:
            best_k = None
            best_sim = 0.0
            for k, row in enumerate(new_acc):
                if k in consumed:
                    continue
                if int(row["page"]) != int(b["page"]):
                    continue
                sim = V.title_sim(row["title"], b["title"])
                if sim > best_sim:
                    best_sim, best_k = sim, k
            if best_k is not None and best_sim >= 0.82:
                consumed.add(best_k)
                nr = new_acc[best_k]
                # Flat outlines can inherit hierarchy from the printed TOC/body
                # extraction. A moved row whose title was in the printed TOC also
                # uses the extracted level for its new destination (the original
                # occurrence may have had a different depth/parent).
                printed_title = V.norm_title(b["title"]) in self.printed_by_title
                printed_for_new = self._printed_entry(b["title"], b["page"])
                proposed_level = (
                    int(printed_for_new["level"])
                    if printed_for_new is not None
                    else int(nr["level"])
                )
                if (
                    ((v2_flat and not self.indented_fallback) or printed_title or printed_for_new is not None)
                    and not b.get("locked")
                    and nr.get("src_page") is not None
                    and proposed_level > int(b["level"])
                ):
                    patch_ops.append({
                        "op": "reparent", "id": b["v2_index"], "title": b["title"],
                        "from_level": b["level"], "to_level": proposed_level, "reason": "printed_toc_indent",
                    })
                    b["level"] = proposed_level
                    b["locked"] = True
                # fill a truncated v2 title from the visual extraction when it is clearly a longer prefix extension
                bt, nt = V.norm_title(b["title"]), V.norm_title(nr["title"])
                if len(nt) > len(bt) + 2 and nt.startswith(bt) and best_sim >= 0.85 and nr.get("src_page") is not None:
                    patch_ops.append({
                        "op": "rename", "id": b["v2_index"], "from_title": b["title"],
                        "to_title": nr["title"], "reason": "complete_toc_title",
                    })
                    b["title"] = nr["title"]
        # new rows vs base by title only (conflict: same title, different page)
        excluded_printed: set[tuple] = set()
        for r in res.get("new_rejected") or []:
            ident = self._printed_row_id(r)
            if ident is not None:
                excluded_printed.add(ident)
        printed_occ = (
            self._printed_contents_occurrences(excluded_printed)
            if self.printed_tree_trusted
            else {}
        )
        linked: dict[str, int] = defaultdict(int)
        taken: dict[str, set[str]] = defaultdict(set)
        for b in base:
            nt_b = V.norm_title(b.get("title") or "")
            if not nt_b:
                continue
            linked[nt_b] += 1
            pid = b.get("printed_id")
            node = self.printed_tree_nodes.get(pid) if pid is not None else None
            folio_b = _folio_label((node or {}).get("folio"))
            if folio_b:
                taken[nt_b].add(folio_b)
        kept: dict[str, int] = defaultdict(int)
        near_taken: set[tuple[str, str]] = set()
        remaining = []
        for k, row in enumerate(new_acc):
            if k in consumed:
                continue
            nt = V.norm_title(row.get("title") or "")
            folio = _folio_label(row.get("printed_page") or "")
            row_ident = self._printed_row_id(row) if self.printed_tree_trusted else None
            printed_row = row_ident is not None and bool(folio)
            occ = printed_occ.get(nt) or []
            row_folios = {f for f, _ident in occ}
            other_folios = {f for f, ident in occ if ident != row_ident}
            row_ok_cache = None

            def row_ok():
                nonlocal row_ok_cache
                if row_ok_cache is None:
                    row_ok_cache = self._row_heading_ok(row)
                return row_ok_cache

            dup = False
            near_keys: list[tuple[str, str]] = []
            for b in base:
                sim = V.title_sim(row["title"], b["title"])
                if sim < 0.88:
                    continue
                if int(b["page"]) == int(row["page"]):
                    dup = True
                    break
                nt_b = V.norm_title(b.get("title") or "")
                pid = b.get("printed_id")
                node = self.printed_tree_nodes.get(pid) if pid is not None else None
                base_folio = _folio_label((node or {}).get("folio"))
                if nt != nt_b:
                    # Similar wording is not a duplicate when its own printed
                    # TOC row, a distinct folio from the existing row, and its
                    # destination heading verify it.
                    near_key = (nt_b, folio)
                    if (
                        self.printed_tree_trusted
                        and printed_row
                        and folio in row_folios
                        and base_folio
                        and base_folio != folio
                        and near_key not in near_taken
                        and row_ok()
                    ):
                        near_keys.append(near_key)
                        continue
                    conflicts.append({
                        "title": row["title"], "new_page": row["page"],
                        "existing_title": b["title"], "existing_page": b["page"],
                        "reason": "same_title_different_page",
                    })
                    dup = True
                    break
                # Exact repeated title: allow only a separate printed occurrence
                # with its own corroborated folio and verified destination heading.
                if (
                    self.printed_tree_trusted
                    and printed_row
                    and base_folio
                    and folio in row_folios
                    and base_folio in other_folios
                    and linked[nt] + kept[nt] < len(row_folios)
                    and folio not in taken[nt]
                    and row_ok()
                ):
                    continue
                conflicts.append({
                    "title": row["title"], "new_page": row["page"],
                    "existing_title": b["title"], "existing_page": b["page"],
                    "reason": "same_title_different_page",
                })
                dup = True
                break
            if dup:
                continue
            for key in near_keys:
                near_taken.add(key)
            kept[nt] += 1
            if printed_row:
                taken[nt].add(folio)
            remaining.append(row)
        # dedupe among remaining rows (same page & similar title -> keep first)
        rem_dedup = []
        for row in remaining:
            if any(V.title_sim(row["title"], x["title"]) >= 0.88 and int(row["page"]) == int(x["page"]) for x in rem_dedup):
                continue
            rem_dedup.append(row)
        remaining = rem_dedup

        # ---- merge remaining rows into base (stable by page; existing rows first on same page)
        # Restore the printed/TOC order of added rows before inserting them.
        # This matters for same-page parent/child pairs (e.g. an existing/new
        # section heading on the same PDF page as its subsections).
        def _row_source_order(row):
            src = row.get("src_page")
            ri = row.get("ri")
            return (
                0 if src is not None else 1,
                int(src) if isinstance(src, (int, float)) else 10**9,
                int(ri) if isinstance(ri, (int, float)) else 10**9,
            )

        remaining.sort(key=_row_source_order)
        merged = list(base)
        for k, row in enumerate(remaining):
            row = dict(row)
            row["_ord"] = k
            # insertion position: after last row with page <= row.page
            pos = len(merged)
            for j in range(len(merged) - 1, -1, -1):
                if int(merged[j]["page"]) <= int(row["page"]):
                    pos = j + 1
                    break
            else:
                pos = 0
            printed = self._printed_entry(row["title"], row["page"])
            merged.insert(pos, {
                "level": int(printed["level"]) if printed else int(row["level"]),
                "title": row["title"], "page": int(row["page"]), "origin": "new",
                "new_row": row,
                "locked": bool(printed) or row.get("src_page") is not None,
                "printed_parent": printed.get("parent_title") if printed else None,
                "printed_id": printed.get("row_id") if printed else None,
                "printed_parent_id": printed.get("parent_id") if printed else None,
            })
        # keep added rows inside an existing sub-tree from accidentally becoming top-level
        for j in range(1, len(merged) - 1):
            m = merged[j]
            if m["origin"] == "new" and m["level"] == 1 and not m.get("locked"):
                prev, nxt = merged[j - 1], merged[j + 1]
                if prev["level"] >= 2 and nxt["level"] >= 2 and int(prev["page"]) <= int(m["page"]) <= int(nxt["page"]) + 1:
                    m["level"] = max(2, min(prev["level"], nxt["level"]))
        # record add ops (against merged order)
        for idx_m, m in enumerate(merged):
            if m["origin"] == "new":
                nr = m["new_row"]
                patch_ops.append({
                    "op": "add", "after": idx_m - 1, "index": idx_m, "level": m["level"],
                    "title": m["title"], "page": m["page"],
                    "source": "qwen_toc" if nr.get("src_page") is not None else "qwen_body",
                    "decision": nr.get("decision", ""),
                })

        outline = [[m["level"], m["title"], m["page"]] for m in merged]
        meta = list(merged)
        locked_ids = {i for i, m in enumerate(merged) if m.get("locked")}

        # ---- bounded model patch review (reparent/rename/delete)
        review_log = []
        if self.review and outline and self.budget_ok():
            ops, review_log = self._review_batches(outline, batch_size=28)
            # apply reparent / rename first, validate each
            deletes = []
            for op in ops:
                i = op["id"]
                if not (0 <= i < len(outline)):
                    rejected_ops.append({**op, "reject_reason": "bad_id"})
                    continue
                if op["op"] == "reparent":
                    lev = _as_int(op.get("level"))
                    if i in locked_ids:
                        rejected_ops.append({**op, "reject_reason": "toc_level_locked"})
                    elif lev is None or not (1 <= lev <= 6):
                        rejected_ops.append({**op, "reject_reason": "bad_level"})
                    elif lev == outline[i][0]:
                        rejected_ops.append({**op, "reject_reason": "unchanged"})
                    else:
                        patch_ops.append({
                            "op": "reparent", "id": i, "title": outline[i][1],
                            "from_level": outline[i][0], "to_level": lev, "reason": op.get("reason", "qwen_review"),
                        })
                        outline[i][0] = lev
                elif op["op"] == "rename":
                    nt = V.clean_title_text(op.get("title", ""))
                    if len(nt) < 2 or not re.search(r"[A-Za-z]{2}", nt) or len(nt) > 160:
                        rejected_ops.append({**op, "reject_reason": "bad_title"})
                    elif V.norm_title(nt) == V.norm_title(outline[i][1]):
                        rejected_ops.append({**op, "reject_reason": "unchanged"})
                    else:
                        patch_ops.append({
                            "op": "rename", "id": i, "from_title": outline[i][1],
                            "to_title": nt, "reason": op.get("reason", "qwen_review"),
                        })
                        outline[i][1] = nt
                elif op["op"] == "delete":
                    deletes.append(op)
            # deletes: only accepted for weak-evidence / junk / duplicate rows (preserve validated entries)
            for op in deletes:
                i = op["id"]
                if not (0 <= i < len(outline)) or outline[i] is None:
                    rejected_ops.append({**op, "reject_reason": "bad_id"})
                    continue
                lev, title, page = outline[i]
                printed_row = (meta[i] or {}).get("printed_id") is not None
                reason = None
                if V.is_junk_title(title) or "<deleted>" in title.lower():
                    reason = "junk_title"
                elif CAPTION_LIKE.match(V.clean_ws(title)):
                    reason = "caption_like"
                elif not (1 <= page <= n):
                    reason = "bad_page"
                elif not printed_row:
                    ok, _ev = V.validate_page(self.flines[page - 1], title, strict=True)
                    if not ok:
                        reason = "weak_evidence"
                if reason:
                    patch_ops.append({"op": "delete", "id": i, "title": title, "page": page, "reason": f"qwen_review:{reason}"})
                    outline[i] = None
                    meta[i] = None
                elif printed_row:
                    rejected_ops.append({**op, "reject_reason": "printed_row_preserved"})
                else:
                    rejected_ops.append({**op, "reject_reason": "validated_entry_preserved"})
            outline = [r for r in outline if r is not None]
            meta = [m for m in meta if m is not None]

        if self.printed_tree_trusted:
            outline = _emit_printed_tree(outline, meta, self.printed_tree_nodes)
        else:
            outline = sorted(outline, key=lambda r: r[2])  # stable: keep reading order within a page
            outline = normalize_levels([[int(lev), str(title), int(page)] for lev, title, page in outline])
        out = {
            "outline": outline,
            "patch_ops": patch_ops,
            "rejected_ops": rejected_ops,
            "review_log": review_log,
            "conflicts": conflicts,
            "stats": {
                "v2_count": len(v2),
                "final_count": len(outline),
                "ops": {
                    op: sum(1 for x in patch_ops if x["op"] == op)
                    for op in ("add", "delete", "rename", "move", "reparent")
                },
                "rejected_ops": len(rejected_ops),
            },
            "budget_exhausted": self.budget_exhausted,
            "seconds": round(time.monotonic() - t0, 2),
        }
        return out

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        t_start = time.monotonic()
        self._check_cancel()
        scout = self.stage_scout()
        toc = self.stage_toc_extract()
        body = self.stage_body_extract() if self.body_extract else {"pages": [], "candidates": [], "seconds": 0.0}
        res = self.stage_resolve()
        patch = self.stage_patch()
        self._emit_progress("hybrid: verify")
        outline = [list(r) for r in patch["outline"]]
        provider_ok = self.ok_calls > 0
        if not provider_ok:
            # Zero budget or provider failure: the seed outline is returned untouched.
            outline = [list(r) for r in self.seed_raw]
        verify = verify_outline(
            outline, self.n, allow_page_steps=self.printed_tree_trusted
        )
        stats = _stats_dict(getattr(self.client, "stats", None))
        counts = {
            "pages": self.n,
            "seed_rows": len(self.seed_raw),
            "scout_sheets": scout.get("n_sheets", 0),
            "scout_toc_or_index_pages": scout.get("toc_or_index", []),
            "scout_section_start_pages": scout.get("section_start", []),
            "toc_candidate_pages": toc.get("candidates", []),
            "toc_active_pages": toc.get("active_pages", []),
            "toc_rows_extracted": sum(len(e.get("rows", [])) for e in toc.get("pages", [])),
            "body_candidate_pages": body.get("candidates", []),
            "body_headings_extracted": sum(len(e.get("headings", [])) for e in body.get("pages", [])),
            **res.get("counts", {}),
            **patch.get("stats", {}),
        }
        ok = bool(verify.get("ok")) and provider_ok
        error = None
        if not provider_ok:
            if self.provider_init_error:
                error = self.provider_init_error
            elif self.budget_exhausted and self.local_calls == 0:
                error = "budget_exhausted"
            else:
                error = "no_provider_response"
        diagnostics = {
            "v2_method": self.prep.get("v2_method", ""),
            "v2_notes": self.prep.get("v2_notes", []),
            "seed_method": self.seed_method,
            "base_method": self.prep.get("base_method", ""),
            "body_extract": self.body_extract,
            "review": self.review,
            "stage_seconds": dict(self.stage_times),
            "provider": {
                "attempted": self.local_calls,
                "ok": self.ok_calls,
                "exceptions": self.call_exceptions,
                "init_error": self.provider_init_error,
            },
            "prep": {
                "det_toc_pages": self.prep.get("det_toc_pages", []),
                "structured_rows": self.prep.get("structured", {}).get("n_rows", 0),
                "structured_resolved": self.prep.get("structured", {}).get("n_resolved", 0),
                "int_map_size": len(self.prep.get("maps", {}).get("int_map", {})),
                "comp_map_size": len(self.prep.get("maps", {}).get("comp_map", {})),
            },
            "resolve": {
                "new_accepted": len(res.get("new_accepted", [])),
                "new_rejected": len(res.get("new_rejected", [])),
                "adjudicated_items": res.get("counts", {}).get("adjudicated_items", 0),
                "adjudicated_resolved": res.get("counts", {}).get("adjudicated_resolved", 0),
                "visual_retries": res.get("counts", {}).get("visual_retries", 0),
            },
            "patch": {
                "ops": patch.get("stats", {}).get("ops", {}),
                "conflicts": len(patch.get("conflicts", [])),
                "rejected_ops": len(patch.get("rejected_ops", [])),
                "review_batches": len(patch.get("review_log", [])),
            },
            "error": error,
        }
        return {
            "outline": outline,
            "seed_outline": [list(r) for r in self.seed_raw],
            "stats": stats,
            "counts": counts,
            "verify": verify,
            "budget_exhausted": bool(self.budget_exhausted),
            "ok": ok,
            "seconds": round(time.monotonic() - t_start, 2),
            "method": "hybrid_staged",
            "error": error,
            "diagnostics": diagnostics,
        }


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def _failure_result(seed_copy, n_pages, started, error, agent=None) -> dict:
    outline = [list(r) for r in seed_copy]
    return {
        "outline": outline,
        "seed_outline": [list(r) for r in seed_copy],
        "stats": _stats_dict(getattr(getattr(agent, "client", None), "stats", None)),
        "counts": {},
        "verify": verify_outline(
            outline,
            n_pages,
            allow_page_steps=bool(getattr(agent, "printed_tree_trusted", False)),
        ),
        "budget_exhausted": bool(getattr(agent, "budget_exhausted", False)),
        "ok": False,
        "seconds": round(time.monotonic() - started, 2),
        "method": "hybrid_staged",
        "error": error,
        "diagnostics": {"error": error},
    }


def run_hybrid(
    records,
    features,
    seed_outline,
    saved,
    db,
    job,
    doc,
    lines=None,
    title="",
    seed_method="",
    max_calls=80,
    max_seconds=1500.0,
    body_extract=None,
    review=None,
    timeout=240.0,
    progress=None,
    provider=None,
    cancel=None,
    started_at: float | None = None,
):
    """Run the bounded hybrid staged bookmark agent in memory.

    ``doc`` is an open PyMuPDF document or a path; page images are rendered in
    memory and passed to ``ProviderClient`` as bytes.  ``seed_outline`` is the
    deterministic seed ([level, title, page] rows) that the hybrid stages may
    refine; it is never lost on provider failure, zero budget or an internal
    error (the result then carries ``ok=False``, ``outline == seed_outline`` and
    a log-free ``error`` string).  Returned keys: ``outline``, ``seed_outline``,
    ``stats``, ``counts``, ``verify``, ``budget_exhausted``, ``ok``, ``seconds``,
    ``method`` (``"hybrid_staged"``), ``error`` and compact ``diagnostics``.
    """
    started = float(started_at) if started_at is not None else time.monotonic()
    if cancel is not None:
        cancel()
    records = list(records or [])
    features = list(features or [])
    seed_copy = _seed_copy(seed_outline)
    n_pages = len(records)
    agent = None
    try:
        if not n_pages:
            renderer = _DocRenderer(doc)
            try:
                n_pages = renderer.page_count
            finally:
                renderer.close()
        seed_base = _clean_base_outline(seed_copy)
        prep = build_prep(
            records, features, title=title, base_outline=seed_base if seed_base else None, pages=n_pages
        )
        prep["base_method"] = seed_method or prep.get("det_method", "") or ""
        if body_extract is None:
            body_extract = (seed_method in BODY_METHODS) or (prep["structured"]["n_rows"] == 0)
        review_flag = bool(review) if review is not None else False
        agent = HybridAgent(
            records,
            features,
            seed_copy,
            saved,
            db,
            job,
            doc,
            lines=lines,
            title=title,
            seed_method=seed_method,
            max_calls=max_calls,
            max_seconds=max_seconds,
            body_extract=bool(body_extract),
            review=review_flag,
            timeout=timeout,
            progress=progress,
            prep=prep,
            seed_raw=seed_copy,
            provider=provider,
            cancel=cancel,
            started_at=started,
        )
        return agent.run()
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - never break the caller; fall back to the seed outline
        if getattr(agent, "_cancelled", False) or isinstance(exc, Cancelled):
            raise
        return _failure_result(seed_copy, n_pages, started, _safe_error(exc), agent=agent)
    finally:
        if agent is not None:
            agent.close()
