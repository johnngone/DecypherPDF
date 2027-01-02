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

from .assistant import Cancelled
from .bookmark_provider import ProviderClient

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
                    "_page_size": (width, height),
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
                            "_page_size": (width, height),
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
# PyMuPDF link kinds for bookmark actions that do not target a page in this
# document: URI, LAUNCH, NAMED, GOTOR. Their simple TOC page is -1, but that
# is a valid action, not an invalid destination.
NON_PAGE_LINK_KINDS = {2, 3, 4, 5}


def _toc_entry_is_nonpage_action(row) -> bool:
    if not isinstance(row, (list, tuple)) or len(row) < 4:
        return False
    destination = row[3]
    if not isinstance(destination, dict):
        return False
    return destination.get("kind") in NON_PAGE_LINK_KINDS


def classify_existing_outline(outline, pages=None):
    """Conservatively identify only clearly machine-generated outlines.

    Authored outlines are preserved, including mixed outlines that contain a
    real heading alongside scan-style rows. Machine outlines in the validation
    corpus look like scan filenames or timestamp suffixes (for example a short
    prefix followed by 12+ digits), or every entry has an invalid page
    destination. Non-page bookmark actions (URI etc.) are judged by action
    type, not by their ``-1`` simple TOC page.
    """
    if not outline:
        return {"kind": "empty", "confidence": 0.0, "reason": "no existing outline"}
    total = len(outline)
    machine = 0
    bad_pages = 0
    stems = []
    matched_stems = []
    for row in outline:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            stems.append("")
            continue
        title = str(row[1] or "").strip()
        try:
            page = int(row[2])
        except (TypeError, ValueError):
            page = 0
        if (
            pages is not None
            and not _toc_entry_is_nonpage_action(row)
            and not (1 <= page <= pages)
        ):
            bad_pages += 1
        stem = title.rsplit("/", 1)[-1]
        stems.append(stem)
        if (
            MACHINE_TITLE.fullmatch(stem)
            or MACHINE_STEM.fullmatch(stem)
            or re.search(r"(?:^|[-_])[A-Za-z0-9]{2,12}[-_]\d{12,}$", stem)
        ):
            matched_stems.append(stem)
    # A scan outline may have one bare prefix row alongside its timestamped
    # rows (for example "cst6" + "cst6-2011030314145963"). That shared bare
    # prefix is machine-generated too, not an authored mixed outline.
    machine_prefixes = {
        re.sub(r"[-_]\d{10,}$", "", stem).casefold()
        for stem in matched_stems
        if re.search(r"[-_]\d{10,}$", stem)
    }
    for stem in stems:
        if not stem:
            continue
        is_machine = (
            MACHINE_TITLE.fullmatch(stem)
            or MACHINE_STEM.fullmatch(stem)
            or re.search(r"(?:^|[-_])[A-Za-z0-9]{2,12}[-_]\d{12,}$", stem)
            or stem.casefold() in machine_prefixes
        )
        if is_machine:
            machine += 1

    if total >= 2 and machine == total:
        return {
            "kind": "machine",
            "confidence": round(machine / total, 2),
            "reason": f"{machine}/{total} entries are scan/timestamp names",
        }
    if total >= 2 and bad_pages == total:
        return {
            "kind": "machine",
            "confidence": round(bad_pages / total, 2),
            "reason": f"{bad_pages}/{total} entries have invalid pages",
        }
    return {
        "kind": "authored",
        "confidence": round(1.0 - machine / total, 2),
        "reason": "real title structure" if not machine else "mixed outline with authored entries",
    }


def _lines_have_heading_evidence(lines):
    rows = []
    sizes = []
    for page in lines or []:
        for line in page or []:
            if not isinstance(line, dict):
                continue
            text = WS.sub(" ", str(line.get("text") or "")).strip()
            if not text:
                continue
            try:
                size = float(line.get("size") or 0.0)
            except (TypeError, ValueError):
                size = 0.0
            rows.append((text, size, bool(line.get("bold"))))
            if size > 0:
                sizes.append(size)
    if not rows:
        return False
    sizes.sort()
    median = sizes[len(sizes) // 2] if sizes else 0.0
    for text, size, bold in rows:
        if len(text) < 2 or len(text) > 140:
            continue
        words = text.split()
        if not (1 <= len(words) <= 16):
            continue
        if not re.search(r"[A-Za-z]{2,}", text):
            continue
        if text.endswith((".", "?", "!", ";", ",")):
            continue
        if re.match(r"(?i)^(?:page|sheet)\s+\d+\b", text):
            continue
        if re.match(
            r"(?i)^(?:table\s+of\s+)?contents\b|^index\b|^(?:chapter|section|part|appendix)\b",
            text,
        ):
            return True
        if bold and median > 0 and size >= median * 1.05:
            return True
        if median > 0 and size >= median * 1.2 and size >= 11.0:
            return True
        if size >= 14.0 and (text.isupper() or text[:1].isupper()) and len(words) <= 10:
            return True
    return False


def _has_structure_evidence(records, features, lines, deterministic):
    method = str((deterministic or {}).get("method") or "")
    if method and method not in {"none", "baseline"}:
        return True
    for feature in features or []:
        if isinstance(feature, dict) and feature.get("headings"):
            return True
    if _lines_have_heading_evidence(lines):
        return True
    try:
        from . import navigation

        contents, refs, _headings, _folios = navigation.scan(records or [], features or [])
    except Exception:  # noqa: BLE001 - evidence probing is best effort
        return False
    if contents or refs:
        return True
    # navigation.scan() also returns loose page_headings() for ordinary prose
    # lines; those are not structural evidence. Only explicit contents/index
    # references (above), feature headings, styled lines, or mastheads count.
    # A printed contents/index masthead can be present even when the scan helper
    # cannot build columns from sparse lines.
    for page in lines or []:
        for line in page or []:
            if not isinstance(line, dict):
                continue
            text = WS.sub(" ", str(line.get("text") or "")).strip()
            if re.fullmatch(r"(?i)(?:table\s+of\s+)?contents|index", text):
                return True
    return False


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
        if strict or V.lenient_destination(lines[page - 1], title, evidence):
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


def _semantic_quality_ok(candidate_q, current_q) -> bool:
    """Reject a model stage that introduces unverified destinations, even when
    a few bad rows would be diluted by many good ones."""
    if candidate_q is None:
        return False
    cur = current_q or {}
    if candidate_q.get("invalid", 0) > cur.get("invalid", 0):
        return False
    if candidate_q.get("ratio", 0.0) < max(0.0, cur.get("ratio", 0.0) - 0.03):
        return False
    return True


def _prune_unverified_candidate(candidate, current, lines, pages):
    """Drop model-added rows whose destinations do not validate semantically.

    Existing seed rows are never pruned here (seed preservation checks handle
    them). This keeps the good part of a model candidate instead of either
    accepting a bad link or discarding a large valid outline for one caption /
    table label."""
    from . import bookmark_validate as V

    protected = {
        (str(title or "").strip(), int(page))
        for _level, title, page in (current or [])
        if isinstance(page, int)
    }
    kept = []
    dropped = []
    # Track the candidate hierarchy while pruning. If a parent is removed,
    # its descendants must not silently attach to the previous chapter; hold
    # the whole subtree out of the accepted outline instead.
    stack: list[tuple[int, bool]] = []
    malformed_hold_level: int | None = None
    for level, title, page in candidate or []:
        title = str(title or "").strip()
        try:
            level = max(1, min(6, int(level)))
            page = int(page)
        except (TypeError, ValueError):
            dropped.append(
                {
                    "title": title,
                    "page": page,
                    "reason": "malformed_row",
                    "held_for_review": True,
                }
            )
            # The malformed row's level is unknown. Hold deeper following
            # rows until a row at or above the last known level resets us.
            malformed_hold_level = stack[-1][0] if stack else 0
            continue
        if malformed_hold_level is not None:
            if level > malformed_hold_level:
                dropped.append(
                    {
                        "title": title,
                        "page": page,
                        "reason": "parent_malformed",
                        "held_for_review": True,
                    }
                )
                continue
            malformed_hold_level = None
        while stack and stack[-1][0] >= level:
            stack.pop()
        ancestor_dropped = any(is_dropped for _lvl, is_dropped in stack)
        reason = None
        if ancestor_dropped:
            reason = "parent_unverified"
        elif not (1 <= page <= pages):
            reason = "page_out_of_range"
        elif (title, page) not in protected:
            strict, evidence = V.validate_page(lines[page - 1], title, strict=True)
            if not (strict or V.lenient_destination(lines[page - 1], title, evidence)):
                reason = "unverified_destination"
        if reason is None:
            kept.append([level, title, page])
            stack.append((level, False))
            continue
        entry = {"title": title, "page": page, "reason": reason}
        if reason == "parent_unverified":
            entry["held_for_review"] = True
        dropped.append(entry)
        stack.append((level, True))
    return _normalize_outline(kept, pages), dropped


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
    if method in {
        "major_headings_over_fragmented_toc",
        "major_headings",
        "structured_toc_flat",
        "structured_toc_indented",
    }:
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
    cancel_state = {"cancelled": False}

    def checked():
        if check is None:
            return
        try:
            check()
        except BaseException:
            cancel_state["cancelled"] = True
            raise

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
    fragmented = method in {
        "major_headings_over_fragmented_toc",
        "major_headings",
        "structured_toc_flat",
        "structured_toc_indented",
    }
    if not quality["weak"] and not fragmented:
        return None

    # One/two-page documents with no contents or heading evidence gain nothing
    # from model stages and would only burn latency/budget on noise.
    if pages <= 2 and not _has_structure_evidence(
        records, features, lines, deterministic
    ):
        checked()
        stages.append(
            {
                "stage": "tiny_document_gate",
                "skipped": "tiny_document_no_structure",
                "reason": "tiny_document_no_structure",
                "pages": pages,
            }
        )
        result = _result(
            seed,
            seed,
            "checked",
            "deterministic",
            stages,
            usage={"seconds": round(time.time() - started, 2)},
        )
        result["quality"] = quality
        result["note"] = "tiny_document_no_structure"
        return result

    title = _document_title(job)
    try:
        budget = assistant.bookmark_budget(config, pages)
    except Exception:
        budget = {"calls": 32, "seconds": 600, "provider": "other"}
    total_calls = max(0, int(budget.get("calls") or 0))
    total_seconds = max(0.0, float(budget.get("seconds") or 0.0))
    model_started = time.monotonic()
    model_deadline = model_started + total_seconds
    # One shared provider, attempt counter and wall-clock deadline across the
    # patch-only and hybrid stages (including retries/format fallbacks).
    shared_provider = None
    if total_calls > 0 and total_seconds > 0:
        try:
            shared_provider = ProviderClient(
                saved,
                db,
                job,
                timeout=240.0,
                max_retries=1,
                deadline=model_deadline,
                attempt_limit=total_calls,
            )
        except Exception as exc:  # noqa: BLE001 - provider setup must not break cascade
            logger.warning(
                "Bookmark provider setup failed: %s", type(exc).__name__
            )
            shared_provider = None
    model_available = shared_provider is not None
    checked()

    from .bookmark_patch import run_patch_only

    current = seed
    current_quality = quality
    final_method = "deterministic"

    try_patch = model_available and should_try_patch(
        {"outline": current, "method": method, "quality": current_quality}
    )
    if fragmented:
        try_patch = False
    if try_patch:
        try:
            patch_calls = min(12, total_calls)
            patch_seconds = total_seconds
            checked()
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
                provider=shared_provider,
                cancel=checked,
                started_at=model_started,
            )
            checked()
            candidate = _normalize_outline(patch_result.get("outline"), pages)
            candidate, pruned = _prune_unverified_candidate(
                candidate, current, lines, pages
            )
            preserved, why = _seed_rows_preserved(seed, candidate, lines, pages)
            patch_quality = assess_outline(candidate, lines, pages) if candidate else None
            if (
                candidate
                and candidate != current
                and preserved
                and _semantic_quality_ok(patch_quality, current_quality)
            ):
                current = candidate
                final_method = "patch_only"
                current_quality = patch_quality
                stages.append(
                    {
                        "stage": "patch_only",
                        "ok": bool(patch_result.get("ok")),
                        "rows": len(current),
                        "quality": current_quality,
                        "stats": patch_result.get("stats"),
                        "stop_reason": patch_result.get("stop_reason"),
                        "pruned_unverified": pruned[:20],
                    }
                )
            else:
                if not candidate or candidate == current:
                    rejected = "empty_or_unchanged"
                elif why:
                    rejected = why
                elif preserved:
                    rejected = "semantic_quality_not_improved"
                else:
                    rejected = "empty_or_unchanged"
                stages.append(
                    {
                        "stage": "patch_only",
                        "ok": False,
                        "rows": len(candidate),
                        "rejected": rejected,
                        "quality": patch_quality,
                        "pruned_unverified": pruned[:20],
                    }
                )
        except Exception as error:
            if cancel_state["cancelled"] or isinstance(error, Cancelled) or type(error).__name__ == "Cancelled":
                raise
            logger.warning("Patch-only bookmark stage failed: %s", type(error).__name__)
            stages.append(
                {"stage": "patch_only", "ok": False, "error": type(error).__name__}
            )

    # Hybrid is the last resort: only on fragmented/major-heading seeds or
    # seeds that remain weak after the patch pass, and only with page images
    # allowed by the provider policy.
    images_allowed = config.get("mode") == "local" or bool(config.get("images"))
    try_hybrid = (
        model_available
        and document is not None
        and images_allowed
        and should_try_hybrid(
            {"outline": current, "method": method, "quality": current_quality},
            after_patch=(final_method == "patch_only" or try_patch),
        )
    )
    if try_hybrid:
        try:
            from .bookmark_hybrid import run_hybrid

            hybrid_calls = total_calls
            hybrid_seconds = total_seconds
            body_extract = method not in {
                "structured_toc",
                "structured_toc_flat",
                "structured_toc_indented",
                "overhaul_process_manual",
                "major_headings_over_fragmented_toc",
            }
            review = bool(fragmented or current_quality.get("weak"))
            checked()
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
                provider=shared_provider,
                cancel=checked,
                started_at=model_started,
            )
            checked()
            candidate = _normalize_outline(hybrid_result.get("outline"), pages)
            candidate, pruned = _prune_unverified_candidate(
                candidate, current, lines, pages
            )
            preserved, why = _seed_rows_preserved(current, candidate, lines, pages)
            hybrid_quality = assess_outline(candidate, lines, pages) if candidate else None
            if (
                candidate
                and candidate != current
                and preserved
                and (hybrid_result.get("ok") or candidate != current)
                and _semantic_quality_ok(hybrid_quality, current_quality)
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
                        "pruned_unverified": pruned[:20],
                    }
                )
            else:
                if not candidate or candidate == current:
                    rejected = "empty_or_unchanged"
                elif why:
                    rejected = why
                elif preserved:
                    rejected = "semantic_quality_not_improved"
                else:
                    rejected = "did_not_improve_or_failed"
                stages.append(
                    {
                        "stage": "hybrid_staged",
                        "ok": False,
                        "rows": len(candidate),
                        "rejected": rejected,
                        "quality": hybrid_quality,
                        "budget_exhausted": bool(hybrid_result.get("budget_exhausted")),
                        "pruned_unverified": pruned[:20],
                    }
                )
        except Exception as error:
            if cancel_state["cancelled"] or isinstance(error, Cancelled) or type(error).__name__ == "Cancelled":
                raise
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
