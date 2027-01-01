"""Deterministic-by-default bookmark cascade.

Order of preference:
1. Local deterministic extraction (v2 with gated fallbacks).
2. Conditional, validated patch-only model edits for weak seeds.
3. Last-resort staged hybrid extraction, preserving verified seed rows.

The configured assistant provider is used through the shared assistant layer so
local and hosted OpenAI-compatible endpoints follow the same policy, budget and
privacy rules. Offline mode never calls a model.
"""

from __future__ import annotations

import logging
import re
import time

logger = logging.getLogger(__name__)
WS = re.compile(r"\s+")


def _norm_title(text):
    from . import bookmark_validate as V

    return V.norm_title(str(text or ""))


def _normalize_outline(outline, pages):
    cleaned = []
    for row in outline or []:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        try:
            level, title, page = int(row[0]), str(row[1]).strip(), int(row[2])
        except (TypeError, ValueError):
            continue
        if not title or not (1 <= page <= pages):
            continue
        level = max(1, min(level, 6))
        if not cleaned:
            level = 1
        elif level > cleaned[-1][0] + 1:
            level = cleaned[-1][0] + 1
        cleaned.append([level, title, page])
    return cleaned


def _lines_from_records(records):
    out = []
    for record in records:
        width, height = record.get("size_pt") or (0, 0)
        lines = []
        for line in record.get("lines", []):
            quad = line.get("quad")
            text = WS.sub(" ", str(line.get("text", ""))).strip()
            if not quad or not text or not width or not height:
                continue
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            line_height = max(ys) - min(ys)
            lines.append(
                {
                    "text": text,
                    "x0": round(min(xs) / width, 4),
                    "y0": round(min(ys) / height, 4),
                    "x1": round(max(xs) / width, 4),
                    "y1": round(max(ys) / height, 4),
                    "size": round(max(1.0, line_height), 1),
                    "bold": False,
                }
            )
        out.append(lines)
    return out


def lines_from_document(doc, records=()):
    """Extract normalized text-layer lines for validation and model evidence."""
    pages = []
    try:
        for page in doc:
            width = max(1.0, float(page.rect.width))
            height = max(1.0, float(page.rect.height))
            lines = []
            data = page.get_text("dict")
            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    text = WS.sub(
                        " ", "".join(span.get("text", "") for span in line.get("spans", []))
                    ).strip()
                    if not text:
                        continue
                    x0, y0, x1, y1 = line["bbox"]
                    spans = line.get("spans") or [{}]
                    first = spans[0]
                    font = str(first.get("font", ""))
                    size = round(float(first.get("size", 0.0)), 1)
                    bold = bool(
                        "bold" in font.lower()
                        or (int(first.get("flags", 0)) & 16)
                        or size >= 12.5
                    )
                    lines.append(
                        {
                            "text": text,
                            "x0": round(float(x0) / width, 4),
                            "y0": round(float(y0) / height, 4),
                            "x1": round(float(x1) / width, 4),
                            "y1": round(float(y1) / height, 4),
                            "size": size,
                            "bold": bold,
                        }
                    )
            pages.append(lines)
    except Exception:
        pages = []
    if not pages or (records and not any(pages) and any(records)):
        return _lines_from_records(records)
    if records and len(pages) != len(records):
        return _lines_from_records(records)
    return pages


def extract_deterministic(records, features):
    """Run deterministic v2 plus gated fallbacks, with baseline compatibility."""
    try:
        from .bookmark_fallback import extract_fallback

        result = extract_fallback(records, features)
        outline = _normalize_outline(result.get("outline"), len(records))
        result["outline"] = outline
        return result
    except Exception as error:  # pragma: no cover - defensive fallback
        logger.warning("Deterministic bookmark extraction failed: %s", type(error).__name__)
        return {
            "outline": [],
            "method": "none",
            "notes": ["deterministic extraction failed"],
            "v2_outline": [],
            "v2_method": "none",
            "fallback_applied": False,
            "diagnostics": {},
        }


MACHINE_TITLE = re.compile(r"^(?:[A-Za-z0-9_.]{1,20}[-_])?\d{10,}$")
MACHINE_STEM = re.compile(r"^[A-Za-z0-9_.-]+\.pdf$", re.I)


def classify_existing_outline(outline, pages=None):
    """Conservatively identify only clearly machine-generated outlines.

    Authored outlines are preserved. Machine outlines in the validation corpus
    look like scan filenames or timestamp suffixes (for example a short prefix
    followed by 12+ digits) or page entries outside the document. One weak cue
    is never enough.
    """
    if not outline:
        return {"kind": "empty", "confidence": 0.0, "reason": "no existing outline"}
    total = len(outline)
    machine = 0
    bad_pages = 0
    for row in outline:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        title = str(row[1] or "").strip()
        try:
            page = int(row[2])
        except (TypeError, ValueError):
            page = 0
        if pages is not None and not (1 <= page <= pages):
            bad_pages += 1
        stem = title.rsplit("/", 1)[-1]
        if MACHINE_TITLE.fullmatch(stem) or MACHINE_STEM.fullmatch(stem):
            machine += 1
        elif re.search(r"(?:^|[-_])[A-Za-z0-9]{2,12}[-_]\d{12,}$", stem):
            machine += 1
    if total >= 2 and machine >= max(2, int(0.6 * total)):
        return {
            "kind": "machine",
            "confidence": round(machine / total, 2),
            "reason": f"{machine}/{total} entries are scan/timestamp names",
        }
    if total >= 2 and bad_pages >= max(2, int(0.6 * total)):
        return {
            "kind": "machine",
            "confidence": round(bad_pages / total, 2),
            "reason": f"{bad_pages}/{total} entries have invalid pages",
        }
    return {"kind": "authored", "confidence": 1.0 - machine / total, "reason": "real title structure"}


def _structural_title(title):
    clean = WS.sub(" ", str(title or "")).strip()
    return bool(
        re.fullmatch(
            r"(?i)(?:front\s+)?cover|(?:half[- ]?)?title(?:\s+page)?|"
            r"publication(?:\s+page)?|copyright(?:\s+page)?|imprint|"
            r"fold[- ]?out(?:\s+diagram)?.*|diagram.*|plate.*",
            clean,
        )
    )


def assess_outline(outline, lines, pages):
    """Score seed confidence using destination evidence, not page count alone."""
    from . import bookmark_validate as V

    rows = len(outline or [])
    if not rows:
        return {
            "rows": 0,
            "valid": 0,
            "invalid": 0,
            "junk": 0,
            "ratio": 0.0,
            "weak": True,
            "reasons": ["empty outline"],
        }
    valid = 0
    junk = 0
    invalid_pages = []
    for _level, title, page in outline:
        flagged = V.is_junk_title(title) or V.is_caption_like(title)
        repeated_header = bool(re.match(r"(?i)^(?:index|contents)\s+\d+\s*$", title.strip()))
        if not (1 <= page <= pages):
            invalid_pages.append(page)
            if flagged:
                junk += 1
            continue
        if _structural_title(title):
            valid += 1
            continue
        strict, evidence = V.validate_page(lines[page - 1], title, strict=True)
        if strict or V.accept_lenient(evidence, "medium"):
            valid += 1
            if repeated_header:
                junk += 1
        else:
            invalid_pages.append(page)
            if flagged:
                junk += 1
    ratio = valid / rows
    reasons = []
    if ratio < 0.75:
        reasons.append(f"only {valid}/{rows} rows have page evidence")
    if junk:
        reasons.append(f"{junk} junk/caption rows")
    if invalid_pages:
        reasons.append(f"{len(invalid_pages)} unverified destinations")
    return {
        "rows": rows,
        "valid": valid,
        "invalid": rows - valid,
        "junk": junk,
        "ratio": round(ratio, 3),
        "weak": bool(reasons) and (ratio < 0.85 or (junk >= 2 and ratio < 0.90)),
        "reasons": reasons,
    }


def _seed_rows_preserved(seed, final, lines, pages):
    """Reject a model stage that dropped or broke validated deterministic rows."""
    from . import bookmark_validate as V

    final_rows = list(final or [])
    for level, title, page in seed or []:
        if _structural_title(title):
            continue
        ok, _ = V.validate_page(lines[page - 1], title, strict=True)
        if not ok:
            continue
        matched = False
        for _l2, t2, p2 in final_rows:
            if int(p2) != int(page):
                continue
            if (
                V.norm_title(t2) == V.norm_title(title)
                or V.title_sim(t2, title) >= 0.90
            ):
                matched = True
                break
            # A validated row may be given a clearer printed title on the same
            # page only if the replacement itself validates there.
            ok2, _ = V.validate_page(lines[int(p2) - 1], t2, strict=True)
            if ok2 and V.title_sim(t2, title) >= 0.55:
                matched = True
                break
        if not matched:
            return False, f"verified seed row lost: {title!r} p{page}"
    return True, ""


def should_try_patch(result):
    quality = result.get("quality") or {}
    method = result.get("method") or ""
    if quality.get("rows", 0) == 0:
        return True
    if not quality.get("weak"):
        return False
    if quality.get("junk", 0) >= 2:
        return True
    if (
        method == "structured_toc"
        and quality.get("ratio", 1.0) < 0.85
        and quality.get("rows", 0) <= 40
    ):
        return True
    if quality.get("ratio", 1.0) < 0.75 and quality.get("rows", 0) <= 40:
        return True
    return False


def should_try_hybrid(result, after_patch=False):
    quality = result.get("quality") or {}
    method = result.get("method") or ""
    if method in {"major_headings_over_fragmented_toc", "major_headings"}:
        return True
    if method == "none" and quality.get("rows", 0) == 0:
        return True
    if method == "section_index" and quality.get("ratio", 1.0) < 0.85:
        return True
    if after_patch and quality.get("weak"):
        return True
    if after_patch and quality.get("ratio", 1.0) < 0.85:
        return True
    return False


def _document_title(job, default="document"):
    relative = (job or {}).get("relative") or ""
    if relative:
        from pathlib import Path

        return Path(relative).stem[:180] or default
    return default


def _result(outline, seed, status, method, stages, usage=None, message=None):
    verified = [row for row in outline if row not in seed]
    result = {
        "status": status,
        "outline": outline,
        "verified": verified,
        "needs_review": [],
        "usage": usage or {},
        "method": method,
        "stages": stages,
    }
    if message:
        result["message"] = message
    return result


def assist(
    paths,
    db,
    job,
    records,
    features,
    local,
    deterministic=None,
    document=None,
    check=lambda: None,
    overview_for=None,
    region_for=None,
    lines=None,
):
    """Run the automatic bookmark cascade for a configured chat provider.

    Deterministic local extraction has already run in the caller. OpenAI Sol
    keeps the existing verified tool-agent path; all other configured
    OpenAI-compatible chat providers use this deterministic -> patch -> hybrid
    cascade.
    """
    from . import assistant, navigation

    saved = assistant.load(paths)
    config = saved.get("config") or {}
    if not config.get("automatic"):
        return None
    if config.get("mode") == "offline" or not config.get("url") or not config.get("model"):
        return None
    if assistant.uses_openai_sol(config):
        return navigation.assist(
            paths,
            db,
            job,
            records,
            features,
            local,
            check=check,
            overview_for=overview_for,
            region_for=region_for,
        )

    deterministic = deterministic or {
        "outline": list(local or []),
        "method": "baseline",
        "notes": [],
    }
    seed = _normalize_outline(deterministic.get("outline") or local, len(records))
    if seed != _normalize_outline(local, len(records)):
        # Prefer the deterministic stack output when the caller passed a raw baseline.
        local = seed
    pages = len(records)
    if not pages:
        return None
    if lines is None:
        lines = lines_from_document(document, records) if document is not None else _lines_from_records(records)
    method = deterministic.get("method") or "baseline"
    quality = assess_outline(seed, lines, pages)
    stages = [
        {
            "stage": "deterministic",
            "method": method,
            "rows": len(seed),
            "quality": quality,
        }
    ]
    started = time.time()

    # A clean deterministic outline is the default and skips the model.
    fragmented = method in {"major_headings_over_fragmented_toc", "major_headings"}
    if not quality["weak"] and not fragmented:
        return None

    title = _document_title(job)
    try:
        budget = assistant.bookmark_budget(config, pages)
    except Exception:
        budget = {"calls": 32, "seconds": 600, "provider": "other"}
    check()

    from .bookmark_patch import run_patch_only

    current = seed
    current_quality = quality
    final_method = "deterministic"

    try_patch = should_try_patch(
        {"outline": current, "method": method, "quality": current_quality}
    )
    if fragmented:
        try_patch = False
    if try_patch:
        try:
            patch_calls = min(12, max(4, int(budget.get("calls") or 12)))
            patch_seconds = min(600.0, float(budget.get("seconds") or 600))
            check()
            patch_result = run_patch_only(
                seed_outline=current,
                lines=lines,
                pages=pages,
                title=title,
                saved=saved,
                db=db,
                job=job,
                max_calls=patch_calls,
                max_seconds=patch_seconds,
                max_rounds=5,
                progress=lambda _message: check(),
            )
            candidate = _normalize_outline(patch_result.get("outline"), pages)
            preserved, why = _seed_rows_preserved(seed, candidate, lines, pages)
            if candidate and preserved:
                current = candidate
                final_method = "patch_only"
                current_quality = assess_outline(current, lines, pages)
                stages.append(
                    {
                        "stage": "patch_only",
                        "ok": bool(patch_result.get("ok")),
                        "rows": len(current),
                        "quality": current_quality,
                        "stats": patch_result.get("stats"),
                        "stop_reason": patch_result.get("stop_reason"),
                    }
                )
            else:
                stages.append(
                    {
                        "stage": "patch_only",
                        "ok": False,
                        "rows": len(candidate),
                        "rejected": why or "empty_or_unchanged",
                    }
                )
        except Exception as error:
            logger.warning("Patch-only bookmark stage failed: %s", type(error).__name__)
            stages.append(
                {"stage": "patch_only", "ok": False, "error": type(error).__name__}
            )

    # Hybrid is the last resort: only on fragmented/major-heading seeds or
    # seeds that remain weak after the patch pass, and only with page images
    # allowed by the provider policy.
    images_allowed = config.get("mode") == "local" or bool(config.get("images"))
    try_hybrid = (
        document is not None
        and images_allowed
        and should_try_hybrid(
            {"outline": current, "method": method, "quality": current_quality},
            after_patch=(final_method == "patch_only" or try_patch),
        )
    )
    if try_hybrid:
        try:
            from .bookmark_hybrid import run_hybrid

            hybrid_calls = min(100, max(64, int(budget.get("calls") or 32)))
            base_seconds = float(budget.get("seconds") or 600)
            hybrid_seconds = min(1800.0, max(600.0, base_seconds * 2))
            body_extract = method not in {
                "structured_toc",
                "overhaul_process_manual",
                "major_headings_over_fragmented_toc",
            }
            review = bool(fragmented or current_quality.get("weak"))
            check()
            hybrid_result = run_hybrid(
                records=records,
                features=features,
                seed_outline=current,
                saved=saved,
                db=db,
                job=job,
                doc=document,
                lines=lines,
                title=title,
                seed_method=method,
                max_calls=hybrid_calls,
                max_seconds=hybrid_seconds,
                body_extract=body_extract,
                review=review,
                progress=lambda _message: check(),
            )
            candidate = _normalize_outline(hybrid_result.get("outline"), pages)
            preserved, why = _seed_rows_preserved(current, candidate, lines, pages)
            hybrid_quality = assess_outline(candidate, lines, pages) if candidate else None
            if (
                candidate
                and preserved
                and (hybrid_result.get("ok") or candidate != current)
                and (hybrid_quality is None or hybrid_quality["ratio"] >= current_quality.get("ratio", 0) - 0.05)
            ):
                current = candidate
                current_quality = hybrid_quality
                final_method = "hybrid_staged"
                stages.append(
                    {
                        "stage": "hybrid_staged",
                        "ok": bool(hybrid_result.get("ok")),
                        "rows": len(current),
                        "quality": current_quality,
                        "budget_exhausted": bool(hybrid_result.get("budget_exhausted")),
                        "counts": hybrid_result.get("counts"),
                    }
                )
            else:
                stages.append(
                    {
                        "stage": "hybrid_staged",
                        "ok": False,
                        "rows": len(candidate),
                        "rejected": why or "did_not_improve_or_failed",
                        "budget_exhausted": bool(hybrid_result.get("budget_exhausted")),
                    }
                )
        except Exception as error:
            logger.warning("Hybrid bookmark stage failed: %s", type(error).__name__)
            stages.append(
                {"stage": "hybrid_staged", "ok": False, "error": type(error).__name__}
            )

    elapsed = round(time.time() - started, 2)
    changed = current != seed
    result = _result(
        current,
        seed,
        "applied" if changed else "checked",
        final_method,
        stages,
        usage={"seconds": elapsed},
    )
    result["quality"] = current_quality
    return result


# Short alias used by the worker.
assist_cascade = assist
