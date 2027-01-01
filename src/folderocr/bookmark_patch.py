"""Provider-agnostic patch-only bookmark editor.

Adapted from the patch-only experiment: the deterministic seed outline is
shown to the configured LLM provider together with page evidence and candidate
pages; the model returns small validated patch operations (add / delete /
rename / move / reparent). Rejected patches are fed back for a bounded retry,
followed by one focused missing-entry (add) pass.

Everything is in memory: no files, prompts, logs or PDFs are written. Provider
access goes through ``bookmark_provider.ProviderClient``; validation goes
through ``bookmark_validate``. No URLs, models, credentials or paths live here.

Public API
----------
normalize_op(op) -> dict
PatchOnlyAgent(seed_outline, lines, pages, title, saved, db, job, ...) -> .run()
run_patch_only(seed_outline, lines, pages, title, saved, db, job, ...) -> dict

Result keys: outline, seed_outline, stats, rounds, accepted, rejected,
stop_reason, budget_exhausted, ok, seconds.

* ``outline``: final validated outline ``[[level, title, page], ...]`` with
  levels clamped to 1..6 and rows sorted stably by page.
* ``rounds``: compact per-call summaries (phase, ok, counts, parse error);
  never prompts or raw model output.
* ``accepted`` / ``rejected``: compact patch logs (no raw provider payloads).
* ``ok``: True when the returned outline is the trusted, validated output of
  the run (possibly the unchanged seed after a provider failure); False only
  when an unexpected internal error forced a fallback to the seed outline.
* ``budget_exhausted``: True when the call/time budget stopped the run.
"""
from __future__ import annotations

import inspect
import json
import re
import time

from . import bookmark_validate as V
from .assistant import Cancelled
from .bookmark_provider import ProviderClient, extract_json

OP_ALIASES = {
    "rename": "rename",
    "retitle": "rename",
    "edit_title": "rename",
    "set_title": "rename",
    "change_title": "rename",
    "move": "move",
    "retarget": "move",
    "change_page": "move",
    "set_page": "move",
    "edit_page": "move",
    "reparent": "reparent",
    "level": "reparent",
    "change_level": "reparent",
    "set_level": "reparent",
    "edit_level": "reparent",
    "relevel": "reparent",
    "delete": "delete",
    "remove": "delete",
    "drop": "delete",
    "add": "add",
    "insert": "add",
    "new": "add",
}

_SECRET_RE = re.compile(
    r"(?i)(bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|apikey|token|password|secret)\s*[=:]\s*\S+|https?://\S+)"
)
_PARSE_KEYS = ("op", "id", "title", "page", "level", "confidence")


# --------------------------------------------------------------------------- normalisation helpers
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


def _as_level(v):
    n = _as_int(v)
    if n is None:
        return None
    return max(1, min(int(n), 6))


def normalize_op(op: dict) -> dict:
    """Normalise one model-proposed patch into the canonical internal shape."""
    if not isinstance(op, dict):
        return {"raw": op, "op": "", "reason": "", "id": None, "confidence": "medium"}
    raw_op = V.clean_ws(op.get("op") or op.get("action") or op.get("type") or "").lower()
    opn = OP_ALIASES.get(raw_op, raw_op)
    out = {"raw": op, "op": opn, "reason": V.clean_ws(op.get("reason") or op.get("why") or "")[:220]}
    out["id"] = _as_int(op.get("id") if op.get("id") is not None else op.get("target_id"))
    if opn == "rename":
        t = None
        for key in ("title", "new_title", "to_title", "to", "new", "name"):
            if op.get(key) is not None and not isinstance(op.get(key), (dict, list)):
                v = op.get(key)
                if isinstance(v, str) and not re.fullmatch(r"\s*\d+\s*", v):
                    t = v
                    break
        out["title"] = V.clean_title_text(t) if t is not None else None
    elif opn == "move":
        p = None
        for key in (
            "page", "to_page", "new_page", "physical_page", "target_page", "destination_page",
            "dest_page", "destination", "dest", "page_number", "to", "new", "target",
        ):
            if op.get(key) is not None:
                p = op.get(key)
                break
        out["page"] = _as_int(p)
        t = op.get("title") if op.get("title") is not None else op.get("new_title")
        if isinstance(t, str) and t.strip():
            out["also_title"] = V.clean_title_text(t)
    elif opn == "reparent":
        lv = None
        for key in ("level", "to_level", "new_level", "to"):
            if op.get(key) is not None:
                lv = op.get(key)
                break
        out["level"] = _as_level(lv)
    elif opn == "add":
        t = None
        for key in ("title", "new_title", "to_title", "name"):
            if op.get(key) is not None:
                t = op.get(key)
                break
        out["title"] = V.clean_title_text(t) if t is not None else None
        lv = op.get("level") if op.get("level") is not None else op.get("to_level", 1)
        out["level"] = _as_level(lv) if lv is not None else 1
        p = None
        for key in (
            "page", "physical_page", "to_page", "new_page", "target_page", "destination_page",
            "dest_page", "destination", "dest", "to",
        ):
            if op.get(key) is not None:
                p = op.get(key)
                break
        out["page"] = _as_int(p)
    out["confidence"] = V.clean_ws(op.get("confidence") or "medium").lower() or "medium"
    if out["confidence"] not in ("high", "medium", "low"):
        out["confidence"] = "medium"
    return out


# --------------------------------------------------------------------------- safe stats / error helpers
def _safe_error(err) -> str:
    s = _SECRET_RE.sub("[redacted]", str(err or "request_failed"))
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:80] or "request_failed")


def _stat_int(stats, *names: str) -> int:
    if stats is None:
        return 0
    for name in names:
        v = stats.get(name) if isinstance(stats, dict) else getattr(stats, name, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return 0


_STATS_DROP = {"raw", "messages", "prompt", "content", "url", "endpoint", "base_url", "key", "api_key", "apikey", "secret", "password", "headers"}
_STATS_DROP_PARTS = ("secret", "password", "credential", "bearer", "apikey", "api_key", "auth")


def _stats_dict(stats) -> dict:
    """Compact, secret-free view of provider stats."""
    if stats is None:
        return {}
    data = None
    to_dict = getattr(stats, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:  # noqa: BLE001 - diagnostics must never break the run
            data = None
    if isinstance(data, dict):
        src = data
    elif isinstance(stats, dict):
        src = stats
    elif hasattr(stats, "__dict__"):
        src = vars(stats)
    else:
        return {}
    out: dict = {}
    for k, v in src.items():
        if not isinstance(k, str) or k.startswith("_"):
            continue
        lk = k.lower()
        if lk in _STATS_DROP or any(part in lk for part in _STATS_DROP_PARTS):
            continue
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, (int, float)):
            out[k] = round(v, 2) if isinstance(v, float) else v
        elif isinstance(v, str) and len(v) <= 40 and lk.endswith(("error", "category", "kind", "status")):
            out[k] = _safe_error(v)
    return out


def _elapsed_s(r: dict | None) -> float:
    try:
        return round(float((r or {}).get("elapsed") or 0.0), 2)
    except (TypeError, ValueError):
        return 0.0


def _compact_record(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k != "raw"}
    if isinstance(out.get("detail"), str):
        out["detail"] = out["detail"][:240]
    if isinstance(out.get("reason"), str):
        out["reason"] = out["reason"][:120]
    return out


def _seed_snapshot(seed_outline) -> list[list]:
    snap: list[list] = []
    for row in seed_outline or []:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        lev = _as_int(row[0])
        page = _as_int(row[2])
        if page is None:
            continue
        snap.append([max(1, min(6, lev if lev is not None else 1)), str(row[1] if row[1] is not None else ""), page])
    return snap


def _fallback_result(seed_outline, stop_reason: str) -> dict:
    snap = _seed_snapshot(seed_outline)
    outline = [list(r) for r in sorted(snap, key=lambda r: r[2])]
    return {
        "outline": outline,
        "seed_outline": snap,
        "stats": {
            "calls": 0,
            "max_calls": 0,
            "rounds": 0,
            "seed_count": len(snap),
            "final_count": len(outline),
            "accepted": 0,
            "rejected": 0,
            "provider": {},
        },
        "rounds": [],
        "accepted": [],
        "rejected": [],
        "stop_reason": stop_reason,
        "budget_exhausted": False,
        "ok": False,
        "seconds": 0.0,
    }


# --------------------------------------------------------------------------- agent
class PatchOnlyAgent:
    """Bounded patch-only bookmark editor (in-memory, provider-agnostic)."""

    def __init__(
        self,
        seed_outline,
        lines,
        pages,
        title,
        saved=None,
        db=None,
        job=None,
        max_calls: int = 12,
        max_seconds: float = 900.0,
        max_rounds: int = 5,
        timeout: float = 240.0,
        progress=None,
        provider=None,
        cancel=None,
        started_at: float | None = None,
    ):
        self.t0 = float(started_at) if started_at is not None else time.monotonic()
        self.title = str(title or "")
        self.saved = saved
        self.db = db
        self.job = job
        self.max_calls = max(0, int(max_calls))
        self.max_seconds = max(0.0, float(max_seconds))
        self.max_rounds = max(0, int(max_rounds))
        self.timeout = float(timeout)
        self.progress = progress
        self.cancel = cancel
        self._cancelled = False

        raw_lines = list(lines or [])
        self.n = max(0, int(pages)) if pages is not None else len(raw_lines)
        if len(raw_lines) < self.n:
            raw_lines = raw_lines + [[] for _ in range(self.n - len(raw_lines))]
        self.lines = raw_lines[: self.n]
        self.ev_lines = [list(ls or []) for ls in V.cleaned_lines(self.lines)]
        if len(self.ev_lines) < self.n:
            self.ev_lines = self.ev_lines + [[] for _ in range(self.n - len(self.ev_lines))]
        self.ev_lines = self.ev_lines[: self.n]
        self.toc_pages = list(V.detect_toc_pages(self.lines) or [])
        self.header_keys = set(V.running_header_keys(self.lines) or set())
        self.search = V.SearchIndex(self.ev_lines)

        self.rows: list[dict] = []
        self.rows_by_id: dict[int, dict] = {}
        for i, row in enumerate(seed_outline or []):
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                continue
            lev = _as_int(row[0])
            page = _as_int(row[2])
            if page is None:
                continue
            r = {
                "id": len(self.rows),
                "level": max(1, min(6, lev if lev is not None else 1)),
                "title": str(row[1] if row[1] is not None else ""),
                "page": page,
                "origin": "seed",
                "v2_index": i,
                "deleted": False,
                "deleted_round": None,
                "ops": [],
            }
            self.rows.append(r)
            self.rows_by_id[r["id"]] = r
        self._initial_rows = [dict(r, ops=[]) for r in self.rows]
        self.next_id = len(self.rows)
        self.doc_title_tokens = set(V.content_tokens(self.title))

        self.provider = provider
        self._provider_init_error: str | None = None
        self._provider_init_tried = False
        self.calls = 0
        self.rounds_log: list[dict] = []
        self.accepted_log: list[dict] = []
        self.rejected_log: list[dict] = []

    # ------------------------------------------------------------------ logging/budget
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
        return max(0.0, self.max_seconds - (time.monotonic() - self.t0))

    def _sync_provider(self, prov) -> None:
        deadline = self.t0 + self.max_seconds
        for name, value in (("deadline", deadline), ("cancel", self._check_cancel)):
            try:
                setattr(prov, name, value)
            except Exception:  # noqa: BLE001 - third-party/fake provider objects may be immutable
                pass

    def _get_provider(self):
        if self.provider is not None:
            self._sync_provider(self.provider)
            return self.provider
        if not self._provider_init_tried:
            self._provider_init_tried = True
            try:
                self.provider = ProviderClient(self.saved, self.db, self.job, timeout=self.timeout, max_retries=1)
                self._sync_provider(self.provider)
            except Exception as exc:  # noqa: BLE001 - classified failure, keep seed outline
                self._provider_init_error = f"provider_init_failed:{type(exc).__name__}"
                self.provider = None
        return self.provider

    def _provider_calls(self) -> int:
        stats = getattr(self.provider, "stats", None) if self.provider is not None else None
        return max(self.calls, _stat_int(stats, "calls", "total_calls", "requests"))

    def _budget_ok(self) -> bool:
        self._check_cancel()
        if self._provider_calls() >= self.max_calls:
            return False
        if self._remaining_seconds() <= 0:
            return False
        return True

    def _remaining_calls(self) -> int:
        return max(0, self.max_calls - self._provider_calls())

    def _chat(self, messages: list[dict], tag: str) -> dict:
        """One provider call; never raises except for cancellation."""
        self._check_cancel()
        prov = self._get_provider()
        if prov is None:
            return {"ok": False, "content": "", "error": self._provider_init_error or "provider_unavailable", "elapsed": 0.0}
        remaining = self._remaining_seconds()
        if remaining <= 0:
            return {
                "ok": False,
                "content": "",
                "error": "deadline_exhausted",
                "error_kind": "timeout",
                "elapsed": 0.0,
            }
        self.calls += 1
        try:
            r = prov.chat(
                messages,
                tag=tag,
                fmt="json",
                timeout=max(0.0, min(self.timeout, remaining)),
            )
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - provider failure must leave outline untouched
            if self._cancelled or isinstance(exc, Cancelled):
                raise
            return {"ok": False, "content": "", "error": f"exception:{type(exc).__name__}", "elapsed": 0.0}
        self._check_cancel()
        if not isinstance(r, dict):
            return {"ok": False, "content": "", "error": "bad_provider_response", "elapsed": 0.0}
        return r

    def _page_lines(self, page) -> list[dict]:
        try:
            p = int(page)
        except (TypeError, ValueError):
            return []
        if 1 <= p <= self.n and p <= len(self.lines):
            return self.lines[p - 1]
        return []

    # ------------------------------------------------------------------ evidence blocks
    def _alt_hits(self, title: str, current_page: int) -> list[dict]:
        try:
            generic = V.norm_title(title) in {"contents", "table of contents", "index"}
            exclude = () if generic else tuple(self.toc_pages)
            hits = self.search.search(title, exclude=exclude, top_k=5, min_head=0.62, min_top=0.72)
        except Exception:  # noqa: BLE001 - hints are optional
            return []
        out = []
        for h in hits:
            if h["page"] == current_page:
                continue
            res = V.validate_destination(title, h["page"], self.n, self.ev_lines, "medium", self.toc_pages, self.header_keys)
            if not res["ok"]:
                continue  # only show destination alternatives that pass the same validator
            h = dict(h)
            h["dest_ok"] = res["ok"]
            h["dest_rule"] = res["rule"]
            out.append(h)
            if len(out) >= 3:
                break
        return out

    def _context_hints(self, page: int) -> list[dict]:
        """For a failed row, see whether a non-running-header top line of its current page is a real heading elsewhere."""
        if not (1 <= page <= self.n):
            return []
        ls = sorted(self.lines[page - 1], key=lambda item: (item["y0"], item["x0"]))
        top = []
        for line in ls[:8]:
            t = str(line.get("text") or "").strip()
            if not t or re.fullmatch(r"\d{1,4}", t):
                continue
            top.append(t)
            if len(top) >= 3:
                break
        hints = []
        try:
            for line in top:
                toks = V.content_tokens(line)
                if not toks or len(toks) > 6:
                    continue
                if all(t in self.doc_title_tokens for t in toks):
                    continue  # book running title
                if len(line.split()) > 9:
                    continue
                hits = self.search.search(line, exclude=tuple(self.toc_pages), top_k=4, min_head=0.76, min_top=0.84)
                for h in hits:
                    if h["page"] == page:
                        continue
                    res = V.validate_destination(line, h["page"], self.n, self.ev_lines, "medium", self.toc_pages, self.header_keys)
                    if res["ok"]:
                        hints.append(
                            {
                                "from_line": line[:90],
                                "page": h["page"],
                                "title": V.clean_title_text(line),
                                "rule": res["rule"],
                                "top": V.top_lines_text(self._page_lines(h["page"]), 3, 110),
                            }
                        )
                        break
                if hints:
                    break
        except Exception:  # noqa: BLE001 - hints are optional
            return []
        return hints

    def rows_block(self) -> str:
        blocks = []
        failed_ids = []
        junk_ids = []
        for r in self.rows:
            page = r["page"]
            title = r["title"]
            if V.is_cover(title):
                blocks.append(f'[{r["id"]}] L{r["level"]} p{page} "{title[:120]}" -> OK cover page 1')
                continue
            res = V.validate_destination(title, page, self.n, self.ev_lines, "medium", self.toc_pages, self.header_keys)
            ev = res.get("ev") or {}
            ok = res["ok"]
            tag = ""
            if V.is_junk_title(title):
                tag = " [JUNK? repeated index/listing header]"
                junk_ids.append(r["id"])
            elif V.is_caption_like(title):
                tag = " [CAPTION? diagram/figure label]"
                junk_ids.append(r["id"])
            if not ok:
                failed_ids.append(r["id"])
            if ok:
                evs = V.best_line_summary(ev) if ev else res["rule"]
                blocks.append(f'[{r["id"]}] L{r["level"]} p{page} "{title[:120]}" -> OK ({res["rule"]}; {evs}){tag}')
            else:
                evs = V.best_line_summary(ev) if ev else "no matching heading"
                top = V.display_page_lines(self._page_lines(page), 4, 150)
                blocks.append(
                    f'[{r["id"]}] L{r["level"]} p{page} "{title[:120]}" -> FAIL ({res["rule"]}; best {evs}; '
                    f"page top: {top}){tag}"
                )
                alts = [] if (V.is_junk_title(title) or V.is_caption_like(title)) else self._alt_hits(title, page)
                if alts:
                    alt_txt = []
                    for h in alts:
                        ln = h.get("head_line") or h.get("top_line") or ""
                        sim = max(h.get("head_score", 0.0), h.get("top_score", 0.0), h.get("any_score", 0.0))
                        top_h = V.display_page_lines(self._page_lines(h["page"]), 3, 110)
                        alt_txt.append(f'p{h["page"]}: line "{ln[:70]}" sim={sim:.2f} dest=OK | page top: {top_h}')
                    blocks.append("      alt pages (validated): " + " ;; ".join(alt_txt))
                if not V.is_junk_title(title) and not V.is_caption_like(title):
                    hints = self._context_hints(page)
                    if hints:
                        h = hints[0]
                        blocks.append(
                            f'      context hint: current page top line "{h["from_line"]}" is a real heading on physical '
                            f'p{h["page"]} (page top: {h["top"]}); consider rename + move to p{h["page"]}.'
                        )
        summary = (
            f"ATTENTION: rows with FAIL page evidence: ids {failed_ids or 'none'}; "
            f"JUNK/CAPTION-tagged ids: {junk_ids or 'none'}.\n"
        )
        return summary + "\n".join(blocks)

    def _structural_candidates(self, max_n: int) -> list[dict]:
        fn = V.structural_candidates
        try:
            params = [
                p
                for p in inspect.signature(fn).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            params = []
        if len(params) >= 4 and params[0].name in ("idx", "index", "doc_idx", "doc_index"):
            return list(fn(0, self.lines, self.rows, max_n=max_n))
        return list(fn(self.lines, self.rows, max_n=max_n))

    def candidates_block(self, max_n: int = 28) -> tuple[str, list[dict]]:
        try:
            cands = self._structural_candidates(max_n)
        except Exception:  # noqa: BLE001 - candidates are optional hints
            return "", []
        lines = []
        for c in cands:
            top = V.top_lines_text(self._page_lines(c["page"]), 3, 110)
            lines.append(f'p{c["page"]} [{c["why"]}] {str(c["line"])[:80]} || page top: {top}')
        return "\n".join(lines), cands

    # ------------------------------------------------------------------ validation
    def _levels_valid(self, rows: list[dict]) -> tuple[bool, str]:
        prev = 0
        for i, r in enumerate(rows):
            lv = int(r["level"])
            if lv < 1 or lv > 6:
                return False, "bad_level_range"
            if i == 0 and lv != 1:
                return False, "first_entry_not_level_1"
            if lv > prev + 1:
                return False, f"level_jump_{prev}_to_{lv}"
            prev = lv
        return True, "ok"

    def _transition_check(
        self,
        row: dict,
        new_title: str,
        new_page: int,
        new_level: int,
        confidence: str = "medium",
    ) -> tuple[bool, str, str]:
        """Validate changing `row` to (new_title, new_page, new_level)."""
        old_title, old_page = row["title"], row["page"]
        if not isinstance(new_page, int) or not (1 <= new_page <= self.n):
            return False, "page_out_of_bounds", f"page {new_page} outside 1..{self.n}"
        if new_level is None or not (1 <= int(new_level) <= 6):
            return False, "bad_level", f"level {new_level} not in 1..6"
        new_level = int(new_level)
        if len(new_title) < 2 or len(new_title) > 160 or not re.search(r"[A-Za-z]{2}", new_title):
            return False, "bad_title", f"title {new_title!r} rejected"
        if re.fullmatch(r"(?i)(deleted|n/?a|none|null|<deleted>|untitled)", new_title.strip()):
            return False, "placeholder_title", f"title {new_title!r}"
        if re.search(r"[\[\]{}]|page prefix|page top", new_title, re.I):
            return False, "bad_title_artifact", f"title contains prompt/bracket artifact: {new_title!r}"
        title_norm = V.norm_title(new_title)
        if new_title != old_title:
            old_cf = V.clean_ws(old_title).casefold()
            new_cf = V.clean_ws(new_title).casefold()
            if new_cf == old_cf:
                return False, "unchanged_title", f"title identical up to case/whitespace to {old_title!r}"
            if title_norm == V.norm_title(old_title):
                # allow adding a printed identifier prefix (e.g. "Chapter 6 - Boilers Blow Up"),
                # reject other normalized-identical rewrites as cosmetic
                if len(V.clean_ws(new_title)) < len(V.clean_ws(old_title)) + 3:
                    return False, "unchanged_title_after_normalization", f"normalized title same as {old_title!r}"
        rule = "level_only"
        ev = {}
        if new_title != old_title or new_page != old_page:
            res = V.validate_destination(new_title, new_page, self.n, self.ev_lines, confidence, self.toc_pages, self.header_keys)
            ev = res.get("ev") or {}
            rule = res["rule"]
            if not res["ok"]:
                evs = V.best_line_summary(ev) if ev else "no matching heading"
                top = V.display_page_lines(self._page_lines(new_page), 4, 140)
                return False, res["rule"], f"best {evs}; p{new_page} top: {top}"
            if new_title != old_title and not V.identifier_on_page(new_title, self._page_lines(new_page)):
                top = V.top_lines_text(self._page_lines(new_page), 3, 110)
                return (
                    False,
                    "identifier_not_printed_on_page",
                    f"title prefix identifier in {new_title!r} is not visible in p{new_page} top lines: {top}",
                )
        # duplicate checks against other active rows
        for o in self.rows:
            if o["id"] == row["id"] or o.get("deleted"):
                continue
            if o["page"] == new_page and (
                V.norm_title(o["title"]) == title_norm or V.title_sim(o["title"], new_title) >= 0.88
            ):
                return False, "duplicate_same_page", f"duplicate of id {o['id']} {o['title']!r} on p{new_page}"
            if new_title != old_title and V.norm_title(o["title"]) == title_norm and V.norm_text(o["title"]) == V.norm_text(new_title):
                return False, "duplicate_title_elsewhere", f"same title as id {o['id']} on p{o['page']}"
        # hierarchy check after replacing row and stable page sort
        temp = []
        for o in self.rows:
            if o["id"] == row["id"]:
                temp.append({"id": o["id"], "level": new_level, "page": new_page})
            elif not o.get("deleted"):
                temp.append({"id": o["id"], "level": o["level"], "page": o["page"]})
        temp.sort(key=lambda r: r["page"])
        ok_lv, why_lv = self._levels_valid(temp)
        if not ok_lv:
            return False, "hierarchy_invalid", why_lv
        return True, rule, ""

    def validate_delete(self, row: dict) -> tuple[bool, str, str]:
        title, page = row["title"], row["page"]
        if V.is_cover(title):
            return False, "cover_preserved", "Cover page 1 is a valid entry"
        if not (1 <= page <= self.n):
            return True, "bad_page", f"page {page} out of range"
        if V.is_junk_title(title):
            return True, "junk_title", f"title {title!r} matches junk/repeated-header pattern"
        if V.is_caption_like(title):
            return True, "caption_like", f"title {title!r} looks like a figure caption/diagram label"
        # duplicate of another entry on the same page
        for o in self.rows:
            if o["id"] == row["id"] or o.get("deleted"):
                continue
            if o["page"] == page and (
                V.norm_title(o["title"]) == V.norm_title(title) or V.title_sim(o["title"], title) >= 0.92
            ):
                return True, "duplicate_same_page", f"duplicate of id {o['id']} {o['title']!r}"
        res = V.validate_destination(title, page, self.n, self.ev_lines, "medium", self.toc_pages, self.header_keys)
        if not res["ok"]:
            ev = res.get("ev") or {}
            evs = V.best_line_summary(ev) if ev else "no matching heading"
            return True, "weak_evidence", f"{res['rule']}; best {evs}"
        return False, "validated_entry_preserved", f"entry passes page evidence ({res['rule']})"

    def validate_add(self, op: dict) -> tuple[bool, str, str, int | None]:
        title = op.get("title")
        page = op.get("page")
        level = op.get("level")
        if not title:
            return False, "missing_title", "add requires title", None
        if not isinstance(page, int) or not (1 <= page <= self.n):
            return False, "page_out_of_bounds", f"page {page} outside 1..{self.n}", None
        if level is None or not (1 <= int(level) <= 6):
            return False, "bad_level", f"level {level}", None
        level = int(level)
        if len(title) < 2 or len(title) > 160 or not re.search(r"[A-Za-z]{2}", title):
            return False, "bad_title", f"title {title!r}", None
        if re.search(r"[\[\]{}]|page prefix|page top", title, re.I):
            return False, "bad_title_artifact", f"title contains prompt/bracket artifact: {title!r}", None
        n_letters = len(re.findall(r"[A-Za-z]", title))
        if n_letters < 4 or (len(title.split()) == 1 and n_letters < 6):
            return False, "bad_title_too_short_or_noise", f"title {title!r}", None
        if V.is_caption_like(title):
            return False, "caption_like", f"add title {title!r} looks like a caption/diagram label", None
        res = V.validate_destination(
            title, page, self.n, self.ev_lines, op.get("confidence", "medium"), self.toc_pages, self.header_keys
        )
        if not res["ok"]:
            ev = res.get("ev") or {}
            evs = V.best_line_summary(ev) if ev else "no matching heading"
            top = V.display_page_lines(self._page_lines(page), 4, 140)
            return False, res["rule"], f"best {evs}; p{page} top: {top}", None
        if not V.identifier_on_page(title, self._page_lines(page)):
            top = V.top_lines_text(self._page_lines(page), 3, 110)
            return False, "identifier_not_printed_on_page", f"title prefix identifier in {title!r} is not visible in p{page} top lines: {top}", None
        # duplicates
        for o in self.rows:
            if o.get("deleted"):
                continue
            if o["page"] == page and (
                V.norm_title(o["title"]) == V.norm_title(title) or V.title_sim(o["title"], title) >= 0.88
            ):
                return False, "duplicate_same_page", f"duplicate of id {o['id']} {o['title']!r} on p{page}", None
            if V.norm_title(o["title"]) == V.norm_title(title) or V.title_sim(o["title"], title) >= 0.95:
                return False, "duplicate_title_exists", f"similar title already at id {o['id']} p{o['page']}", None
        # insertion position: after last row with page <= new page
        pos = 0
        for i, o in enumerate(self.rows):
            if not o.get("deleted") and o["page"] <= page:
                pos = i + 1
        temp = [{"id": o["id"], "level": o["level"], "page": o["page"]} for o in self.rows[:pos]]
        temp.append({"id": None, "level": level, "page": page})
        temp.extend({"id": o["id"], "level": o["level"], "page": o["page"]} for o in self.rows[pos:])
        ok_lv, why_lv = self._levels_valid(temp)
        if not ok_lv:
            return False, "hierarchy_invalid", why_lv, None
        return True, res["rule"], "", pos

    # ------------------------------------------------------------------ patch batch application
    def apply_batch(self, raw_patches: list, round_no: int) -> tuple[list[dict], list[dict]]:
        accepted: list[dict] = []
        rejected: list[dict] = []
        parsed: list[dict] = []
        for oi, op in enumerate(raw_patches):
            if not isinstance(op, dict):
                rejected.append({"index": oi, "op": "", "id": None, "parsed": {}, "accepted": False, "reason": "not_an_object", "detail": ""})
                continue
            p = normalize_op(op)
            p["index"] = oi
            parsed.append(p)

        adds = []
        groups: dict[int, list[dict]] = {}
        group_order = []
        for p in parsed:
            if p["op"] not in ("add", "delete", "rename", "move", "reparent"):
                rejected.append({**{k: v for k, v in p.items() if k != "raw"}, "accepted": False, "reason": "unknown_op", "detail": f"op {p['op']!r} not allowed"})
                continue
            if p["op"] == "add":
                adds.append(p)
                continue
            if p["id"] is None:
                rejected.append({**{k: v for k, v in p.items() if k != "raw"}, "accepted": False, "reason": "missing_id", "detail": "patch requires integer id"})
                continue
            if p["id"] not in groups:
                groups[p["id"]] = []
                group_order.append(p["id"])
            groups[p["id"]].append(p)

        def rec_accepted(p, rule, detail="", **extra):
            rec = {
                "index": p["index"], "op": p["op"], "id": p.get("id"),
                "parsed": {k: p.get(k) for k in _PARSE_KEYS},
                "accepted": True, "rule": rule, "detail": detail, **extra,
            }
            accepted.append(rec)

        def rec_rejected(p, reason, detail="", **extra):
            rec = {
                "index": p["index"], "op": p["op"], "id": p.get("id"),
                "parsed": {k: p.get(k) for k in _PARSE_KEYS},
                "accepted": False, "reason": reason, "detail": detail, **extra,
            }
            rejected.append(rec)

        # ---- per-id groups (delete first, then combined transition)
        for rid in group_order:
            ops = groups[rid]
            row = self.rows_by_id.get(rid)
            if row is None or row.get("deleted"):
                for p in ops:
                    rec_rejected(p, "unknown_id", f"id {rid} does not exist in current outline")
                continue
            del_ops = [p for p in ops if p["op"] == "delete"]
            if del_ops:
                pdel = del_ops[0]
                ok, reason, detail = self.validate_delete(row)
                if ok:
                    from_state = [row["level"], row["title"], row["page"]]
                    row["deleted"] = True
                    row["deleted_round"] = round_no
                    row["ops"].append({"op": "delete", "round": round_no, "from": from_state, "reason": reason})
                    rec_accepted(pdel, reason, detail, from_state=from_state, to_state=None)
                    self.rows = [r for r in self.rows if r["id"] != rid]
                    for p in ops:
                        if p is not pdel:
                            rec_rejected(p, "target_deleted", f"id {rid} was deleted in this batch")
                    continue
                else:
                    rec_rejected(pdel, reason, detail, from_state=[row["level"], row["title"], row["page"]])
                    ops = [p for p in ops if p["op"] != "delete"]

            # tolerate a move patch carrying a new title: treat it as rename + move
            if any(p["op"] == "move" and p.get("also_title") for p in ops) and not any(p["op"] == "rename" for p in ops):
                exp = []
                for p in ops:
                    exp.append(p)
                    if p["op"] == "move" and p.get("also_title") and p["also_title"] != row["title"]:
                        rp = {
                            "op": "rename", "id": row["id"], "title": p["also_title"],
                            "index": p["index"], "confidence": p.get("confidence", "medium"),
                            "reason": p.get("reason", ""), "synthetic_from_move_title": True,
                        }
                        exp.append(rp)
                ops = exp

            # filter field-completeness problems up front
            usable = []
            for p in ops:
                if p["op"] == "rename":
                    if p.get("title") is None:
                        rec_rejected(p, "missing_title", "rename requires title")
                    elif p.get("title") == row["title"]:
                        rec_rejected(p, "unchanged", "title identical to current title")
                    else:
                        usable.append(p)
                elif p["op"] == "move":
                    if p.get("page") is None:
                        rec_rejected(p, "missing_page", "move requires integer page")
                    elif p["page"] == row["page"]:
                        rec_rejected(p, "unchanged", "page identical to current page")
                    else:
                        usable.append(p)
                elif p["op"] == "reparent":
                    if p.get("level") is None:
                        rec_rejected(p, "missing_level", "reparent requires integer level")
                    elif p["level"] == row["level"]:
                        rec_rejected(p, "unchanged", "level identical to current level")
                    else:
                        usable.append(p)
            if not usable:
                continue

            # try combined transition of all usable ops on this id
            orig = {"level": row["level"], "title": row["title"], "page": row["page"]}
            new_title, new_page, new_level = row["title"], row["page"], row["level"]
            conf = "medium"
            for p in usable:
                conf = p.get("confidence", conf)
                if p["op"] == "rename":
                    new_title = p["title"]
                elif p["op"] == "move":
                    new_page = p["page"]
                elif p["op"] == "reparent":
                    new_level = p["level"]
            ok, rule, detail = self._transition_check(row, new_title, new_page, new_level, conf)
            if ok:
                row["level"], row["title"], row["page"] = new_level, new_title, new_page
                row["ops"].append({"op": "combined", "round": round_no, "from": orig, "to": [new_level, new_title, new_page]})
                for p in usable:
                    rec_accepted(
                        p, rule, detail, from_state=orig, to_state=[new_level, new_title, new_page], combined=len(usable) > 1
                    )
                self.rows.sort(key=lambda r: r["page"])
                continue

            # combined failed: try each op individually/sequentially from current state
            combined_reason, combined_detail = rule, detail
            for p in usable:
                cur = {"level": row["level"], "title": row["title"], "page": row["page"]}
                t_title, t_page, t_level = row["title"], row["page"], row["level"]
                if p["op"] == "rename":
                    t_title = p["title"]
                elif p["op"] == "move":
                    t_page = p["page"]
                elif p["op"] == "reparent":
                    t_level = p["level"]
                if (t_title, t_page, t_level) == (cur["title"], cur["page"], cur["level"]):
                    rec_rejected(p, "unchanged", "no change from current state")
                    continue
                ok1, rule1, detail1 = self._transition_check(row, t_title, t_page, t_level, p.get("confidence", "medium"))
                if ok1:
                    row["level"], row["title"], row["page"] = t_level, t_title, t_page
                    row["ops"].append(
                        {
                            "op": p["op"], "round": round_no, "from": [cur["level"], cur["title"], cur["page"]],
                            "to": [t_level, t_title, t_page], "rejected_combined": f"{combined_reason}: {combined_detail}",
                        }
                    )
                    rec_accepted(p, rule1, detail1, from_state=cur, to_state=[t_level, t_title, t_page], combined=False)
                    self.rows.sort(key=lambda r: r["page"])
                else:
                    rec_rejected(
                        p, rule1, f"{detail1} (combined attempt also failed: {combined_reason}: {combined_detail})", from_state=cur
                    )

        # ---- adds
        for p in adds:
            ok, rule, detail, _pos = self.validate_add(p)
            if not ok:
                rec_rejected(p, rule, detail)
                continue
            nid = self.next_id
            self.next_id += 1
            row = {
                "id": nid,
                "level": int(p["level"]),
                "title": p["title"],
                "page": int(p["page"]),
                "origin": "added",
                "v2_index": None,
                "deleted": False,
                "deleted_round": None,
                "ops": [{"op": "add", "round": round_no}],
            }
            # recompute insertion position on current rows
            pos2 = 0
            for i, o in enumerate(self.rows):
                if o["page"] <= row["page"]:
                    pos2 = i + 1
            self.rows.insert(pos2, row)
            self.rows_by_id[nid] = row
            rec_accepted(p, rule, detail, new_id=nid, to_state=[row["level"], row["title"], row["page"]])

        self.rows.sort(key=lambda r: r["page"])
        return accepted, rejected

    # ------------------------------------------------------------------ prompts
    def _initial_prompt(self, rows_text: str, cand_text: str) -> str:
        return (
            "You are correcting an existing bookmark outline for a scanned technical document using SMALL, evidence-backed "
            "patch operations. Do not rebuild the whole outline.\n"
            f'Document: "{self.title}". Physical PDF pages are 1..{self.n} (1-based). Physical pages are always written '
            "as p<N> in this outline and in the candidate list (e.g. p17, candidate p35). Numbers inside quoted page-top text are "
            "printed folios or chapter numbers and must NEVER be used as physical page numbers.\n"
            "The outline comes from a deterministic extractor: some rows have wrong destinations, garbled titles, missing printed "
            "chapter numbers, wrong levels, or are junk; some major sections are missing. Unchanged rows are preserved automatically.\n\n"
            "CURRENT OUTLINE + PAGE EVIDENCE (id, level, title, physical page):\n"
            + rows_text
            + "\n\nOTHER CANDIDATE PAGES for missing major entries (raw deterministic hints; may be noisy - verify the page top):\n"
            + cand_text
            + "\n\nWHAT TO DO - return JSON {\"patches\": [...]}:\n"
            "1) FAIL rows: for each row whose evidence says FAIL, either (a) if its validated alt pages or context hint show a real "
            "heading for it, emit rename (to the printed heading, adding a printed chapter number prefix if shown) AND move to that "
            "physical page; or (b) if no valid destination is shown for it, emit delete for that id. Never move a FAIL row to a "
            "running header, table cell, prose mention, or contents/index listing.\n"
            "2) JUNK/CAPTION rows tagged [JUNK?] or [CAPTION?]: emit delete for each.\n"
            "3) OK rows: leave unchanged except clear OCR/typo fixes in the title (e.g. 'Prouble Shooting' -> 'Trouble Shooting', "
            "'Segtion' -> 'Section'). Do not rewrite already-correct titles, never append bracketed notes/hints to a title, and never "
            "invent chapter numbers. Only use a prefix like \"Chapter 6 - <Heading>\" when the page top itself literally shows that same "
            "number immediately with the heading (e.g. a standalone '16' above OPERATORS' ERRORS).\n"
            "4) MISSING MAJOR ENTRIES: scan OTHER CANDIDATE PAGES and emit add for clearly missing major entries (chapter / part / "
            "appendix / preface / contents / title page / foldout) whose page top clearly shows such a heading. Use the heading as printed; "
            "only add a prefix like \"Chapter 9 - Early Rear-End Collisions\" if the target page top literally shows that same number '9' "
            "with the heading (e.g. '9 | EARLY REAR-END COLLISIONS'). Never invent chapter numbers. Do not add minor entries or OCR noise.\n"
            "5) HIERARCHY: reparent only if clearly needed; valid levels are 1..6, the first entry is level 1, and a level may not jump by more than +1.\n\n"
            "PATCH FORMATS (each needs a short reason; you may emit rename + move for the same id):\n"
            '- {"op":"rename","id":<int>,"title":"<new title>","reason":"..."}\n'
            '- {"op":"move","id":<int>,"page":<physical page int>,"reason":"..."}\n'
            '- {"op":"delete","id":<int>,"reason":"..."}\n'
            '- {"op":"add","title":"<title>","level":<int>,"page":<physical page int>,"reason":"..."}\n'
            '- {"op":"reparent","id":<int>,"level":<int>,"reason":"..."}\n'
            "Never emit an unchanged title or the current page. Only pages 1..%d are valid. If nothing is clearly wrong return {\"patches\": []}.\n"
            "Illustrative style only (not this document): {\"patches\":[{\"op\":\"rename\",\"id\":5,\"title\":\"Chapter 4 - Brake Tests\",\"reason\":\"garbled title + printed chapter number 4\"},{\"op\":\"move\",\"id\":5,\"page\":27,\"reason\":\"heading starts on p27\"},{\"op\":\"delete\",\"id\":6,\"reason\":\"no heading evidence\"}]}\n"
            "Return the JSON patch list now." % self.n
        )

    @staticmethod
    def _brief(rec: dict) -> str:
        ps = rec.get("parsed") or {}
        if rec.get("op") == "add":
            return f'add "{ps.get("title")}" L{ps.get("level")} p{ps.get("page")}'
        s = f'{rec.get("op")} id={rec.get("id")}'
        if rec.get("op") == "rename":
            s += f' -> "{ps.get("title")}"'
        elif rec.get("op") == "move":
            s += f' -> p{ps.get("page")}'
        elif rec.get("op") == "reparent":
            s += f' -> L{ps.get("level")}'
        return s

    def _retry_prompt(self, round_no: int, prev_accepted: list[dict], prev_rejected: list[dict], rows_text: str, cand_text: str) -> str:
        acc_txt = "\n".join(f"- {self._brief(a)} [ACCEPTED: {a.get('rule')}]" for a in prev_accepted) or "- (none)"
        rej_lines = []
        for r in prev_rejected:
            rej_lines.append(f'- {self._brief(r)} [REJECTED: {r.get("reason")}] {str(r.get("detail", ""))[:260]}')
        rej_txt = "\n".join(rej_lines) or "- (none)"
        return (
            f"Round {round_no}: a previous patch round was applied and validated. Here is the CURRENT outline + evidence.\n"
            "Rules reminder: allowed ops are add/delete/rename/move/reparent; page numbers are PHYSICAL pages written as p<N> in this outline and candidates - never use printed folio numbers quoted inside page-top text as page numbers; use the heading as printed; "
            "only use a prefix like \"Chapter 16 - <Heading>\" if the exact number 16 is literally printed with the heading at the top of that page; never append bracketed notes or invent chapter numbers; "
            "do not touch entries with OK evidence except clear OCR typos; do not move to running headers, prose, tables or listings; "
            "junk/repeated INDEX rows and caption labels should be deleted; do not add entries in this retry round (a dedicated add pass follows later).\n"
            "Patch formats (always include \"reason\"): rename {\"op\":\"rename\",\"id\":<int>,\"title\":\"...\"} ; move {\"op\":\"move\",\"id\":<int>,\"page\":<physical int>} ; delete {\"op\":\"delete\",\"id\":<int>} ; reparent {\"op\":\"reparent\",\"id\":<int>,\"level\":<int>}.\n"
            "ACCEPTED in previous round:\n" + acc_txt + "\n\n"
            "REJECTED by the validator in previous round (do NOT repeat these unchanged; fix the destination/title/level or omit them):\n"
            + rej_txt
            + "\n\nCURRENT OUTLINE + PAGE EVIDENCE:\n" + rows_text
            + "\n\nOTHER CANDIDATE PAGES for 'add' patches:\n" + cand_text
            + "\n\nIMPORTANT: If a proposed destination/title/level keeps failing validation, do NOT resubmit it unchanged. "
            "Either propose a different destination/title/level that is actually supported by the shown evidence, or omit it. "
            "An entry with no heading evidence on its page (and no valid destination) may be deleted; entries with valid evidence must be preserved. "
            "Add patches are still welcome for clearly missing major entries shown in the candidate pages.\n"
            "Propose only the remaining corrective patches as JSON {\"patches\": [...]}. "
            "If the current outline is acceptable, return {\"patches\": []}."
        )

    def rows_compact_block(self) -> str:
        lines = []
        for r in self.rows:
            page, title = r["page"], r["title"]
            tag = ""
            if V.is_junk_title(title):
                tag = " [JUNK?]"
            elif V.is_caption_like(title):
                tag = " [CAPTION?]"
            lines.append(f'[{r["id"]}] L{r["level"]} p{page} "{title[:120]}"{tag}')
        return "\n".join(lines)

    def _additions_prompt(self, rows_text: str, cand_text: str, rejected_text: str = "") -> str:
        return (
            "You are doing a focused MISSING-ENTRY pass for an existing bookmark outline. Do not rebuild or reorder it; "
            "most entries are already correct.\n"
            f'Document: "{self.title}". Physical PDF pages are 1..{self.n} and are written as p<N> (e.g. p17). '
            "Numbers inside quoted page-top text are printed folios/chapter numbers - never treat them as physical pages.\n\n"
            "CURRENT OUTLINE (id, level, physical page, title):\n" + rows_text + "\n\n"
            "OTHER CANDIDATE PAGES not currently bookmarked (raw deterministic hints; may be noisy - verify the page top):\n"
            + cand_text + "\n\n"
            "TASK - propose ONLY these two kinds of patches (return JSON {\"patches\": [...]}):\n"
            "1) add: a clearly missing MAJOR entry (chapter / part / appendix / preface / contents / title page / foldout) when a "
            "candidate page top clearly shows such a heading. If the page top starts with a standalone chapter number then the heading "
            "(e.g. '9 | EARLY REAR-END COLLISIONS'), title it like \"Chapter 9 - Early Rear-End Collisions\". Add at most 8 entries. "
            "Do NOT add minor subheadings, figure labels, tables, running headers, or OCR noise.\n"
            "2) rename: ONLY to fix an obvious OCR typo in an existing title (e.g. \"Prouble Shooting\" -> \"Trouble Shooting\"). "
            "Never append a bracketed note/page number to a title and never invent a chapter number; a \"Chapter N - ...\" prefix is "
            "allowed only if the exact number N is literally printed with the heading at the top of that row's current page.\n"
            "move/delete/reparent are NOT allowed in this pass. If nothing is clearly missing, return {\"patches\": []}.\n"
            "Formats (always include \"reason\" and an integer \"page\" for adds - never use dest_id or printed numbers): "
            "{\"op\":\"add\",\"title\":\"...\",\"level\":1,\"page\":<physical page int>,\"reason\":\"...\"} ; "
            "{\"op\":\"rename\",\"id\":<int>,\"title\":\"...\",\"reason\":\"...\"}\n"
            + rejected_text
            + "\nReturn the JSON patch list now."
        )

    @staticmethod
    def _parse_patches(content: str, ok: bool, r: dict | None) -> tuple[list | None, str | None]:
        patches = None
        parse_err = None
        j = extract_json(content) if ok else None
        if ok:
            if isinstance(j, dict):
                pv = j.get("patches")
                if isinstance(pv, list):
                    patches = pv
                elif isinstance(j.get("operations"), list):
                    patches = j["operations"]
                elif isinstance(j.get("ops"), list):
                    patches = j["ops"]
                elif len(j) == 0:
                    patches = []
                else:
                    parse_err = "no_patches_list"
            elif isinstance(j, list):
                patches = j
            else:
                parse_err = "response_not_json"
        else:
            kind = (r or {}).get("error_kind")
            parse_err = _safe_error(kind or (r or {}).get("error") or "request_failed")
        return patches, parse_err

    def run_add_scan(self) -> str:
        """One bounded focused pass asking only for missing major entries / chapter-prefix renames."""
        rejected_text = ""
        for attempt in range(3):
            self._check_cancel()
            if not self._budget_ok():
                return "budget_exhausted"
            rows_text = self.rows_compact_block()
            cand_text, _cands = self.candidates_block(max_n=28)
            prompt = self._additions_prompt(rows_text, cand_text, rejected_text)
            rnd = len(self.rounds_log)
            tag = f"add-scan-{attempt}"
            self._emit_progress(f"add scan {attempt + 1}/3")
            r = self._chat(
                [
                    {"role": "system", "content": "You are a precise document-structure analyst. Reply with JSON only."},
                    {"role": "user", "content": prompt},
                ],
                tag=tag,
            )
            ok = bool(r.get("ok"))
            content = str(r.get("content") or "") if ok else ""
            patches, parse_err = self._parse_patches(content, ok, r)
            rec = {
                "round": rnd, "tag": tag, "phase": "add_scan", "prompt_chars": len(prompt),
                "ok": ok, "elapsed_s": _elapsed_s(r), "parse_error": parse_err,
                "n_patches": len(patches) if isinstance(patches, list) else None,
                "accepted": 0, "rejected": 0,
            }
            if not ok:
                self.rounds_log.append(rec)
                return f"provider_error:{parse_err}"
            if patches is None:
                self.rounds_log.append(rec)
                if attempt < 2 and self._budget_ok():
                    continue
                return "error"
            allowed, blocked = [], []
            for op in patches:
                if not isinstance(op, dict):
                    allowed.append(op)
                    continue
                p = normalize_op(op)
                if p["op"] in ("add", "rename"):
                    allowed.append(op)
                else:
                    blocked.append(
                        {
                            "index": None, "op": p["op"], "id": p["id"],
                            "parsed": {k: p.get(k) for k in _PARSE_KEYS},
                            "accepted": False, "reason": "not_allowed_in_add_pass",
                            "detail": "only add/rename allowed in add pass",
                        }
                    )
            accepted, rejected = self.apply_batch(allowed, rnd)
            rejected = rejected + blocked
            self.accepted_log.extend(accepted)
            self.rejected_log.extend(rejected)
            rec["accepted"] = len(accepted)
            rec["rejected"] = len(rejected)
            self.rounds_log.append(rec)
            if not rejected or attempt == 2 or not self._budget_ok():
                return "ok" if not rejected else "ok_with_rejections"
            lines = []
            for rj in rejected[:12]:
                ps = rj.get("parsed") or {}
                if rj.get("op") == "add":
                    s = f'add "{ps.get("title")}" L{ps.get("level")} p{ps.get("page")}'
                else:
                    s = f'{rj.get("op")} id={rj.get("id")} -> "{ps.get("title")}"'
                lines.append(f'- {s} [REJECTED: {rj.get("reason")}] {str(rj.get("detail", ""))[:180]}')
            rejected_text = "Previous add-pass patches rejected (fix or omit; do not resubmit unchanged):\n" + "\n".join(lines) + "\n"
        return "done"

    # ------------------------------------------------------------------ main loop
    def _run_core(self) -> str:
        if self.n <= 0:
            return "no_pages"
        if not self.rows and not self.lines:
            return "empty_input"
        self._emit_progress(f"start: {len(self.rows)} seed entries, {self.n} pages")
        prev_rejected: list[dict] = []
        prev_accepted: list[dict] = []
        prev_reject_sig = None
        stop_reason = "max_rounds"
        for rnd in range(self.max_rounds):
            self._check_cancel()
            if not self._budget_ok():
                stop_reason = "budget_exhausted"
                break
            rows_text = self.rows_block()
            cand_text, _cands = self.candidates_block(max_n=28)
            if rnd == 0:
                prompt = self._initial_prompt(rows_text, cand_text)
            else:
                prompt = self._retry_prompt(rnd, prev_accepted, prev_rejected, rows_text, cand_text)
            tag = "patch-r00" if rnd == 0 else f"patch-r{rnd:02d}(retry{len(prev_rejected)})"
            self._emit_progress(f"round {rnd + 1}/{self.max_rounds}")
            r = self._chat(
                [
                    {"role": "system", "content": "You are a precise document-structure analyst. Reply with JSON only."},
                    {"role": "user", "content": prompt},
                ],
                tag=tag,
            )
            ok = bool(r.get("ok"))
            content = str(r.get("content") or "") if ok else ""
            patches, parse_err = self._parse_patches(content, ok, r)
            round_rec = {
                "round": rnd, "tag": tag, "phase": "patch", "prompt_chars": len(prompt),
                "ok": ok, "elapsed_s": _elapsed_s(r), "parse_error": parse_err,
                "n_patches": len(patches) if isinstance(patches, list) else None,
                "accepted": 0, "rejected": 0,
            }
            if not ok:
                # ProviderClient already retried/classified; respect the failure and stop.
                self.rounds_log.append(round_rec)
                stop_reason = f"provider_error:{parse_err}"
                break
            if patches is None:
                self.rounds_log.append(round_rec)
                # Unparseable model output: allow another attempt if budget remains (no state change).
                if rnd + 1 < self.max_rounds and self._budget_ok():
                    prev_accepted, prev_rejected = [], []
                    continue
                stop_reason = f"parse_error:{parse_err}"
                break
            accepted, rejected = self.apply_batch(patches, rnd)
            self.accepted_log.extend(accepted)
            self.rejected_log.extend(rejected)
            round_rec["accepted"] = len(accepted)
            round_rec["rejected"] = len(rejected)
            self.rounds_log.append(round_rec)
            prev_accepted, prev_rejected = accepted, rejected
            reject_sig = tuple(sorted(json.dumps(r.get("parsed") or {}, sort_keys=True, ensure_ascii=False) for r in rejected))
            # stop when the model asks for no changes, or when nothing was rejected (clean finish)
            if len(patches) == 0:
                stop_reason = "no_more_patches" if rnd == 0 else "empty_patches"
                break
            if not accepted and rejected and reject_sig == prev_reject_sig:
                stop_reason = "no_progress_repeated_rejections"
                break
            prev_reject_sig = reject_sig
            if not rejected:
                # all proposed patches accepted: stop the correction loop; the focused add-scan pass handles additions
                stop_reason = "accepted_all_rounds"
                break
            # rejected patches -> retry (loop continues) if budget and rounds remain
            if rnd + 1 >= self.max_rounds:
                stop_reason = "max_rounds_with_rejections"
            elif not self._budget_ok():
                stop_reason = "budget_exhausted_with_rejections"
        else:
            stop_reason = "max_rounds"

        if stop_reason.startswith("provider_error") or stop_reason.startswith("provider_init_failed"):
            return f"{stop_reason}+add_scan:skipped_provider_error"

        self._emit_progress("add scan")
        if self._budget_ok() and self._remaining_calls() >= 1:
            add_scan_status = self.run_add_scan()
            stop_reason = f"{stop_reason}+add_scan:{add_scan_status}"
        else:
            stop_reason = f"{stop_reason}+add_scan:budget"
        return stop_reason

    def _seed_outline(self) -> list[list]:
        return [[int(r["level"]), str(r["title"]), int(r["page"])] for r in self._initial_rows]

    def _finish(self, seed_outline, stop_reason: str, *, ok: bool, fallback: bool = False) -> dict:
        rows = self._initial_rows if fallback else self.rows
        rows = sorted(rows, key=lambda r: int(r["page"]))
        outline = [[max(1, min(6, int(r["level"]))), str(r["title"]), int(r["page"])] for r in rows]
        accepted = [_compact_record(a) for a in self.accepted_log]
        rejected = [_compact_record(x) for x in self.rejected_log]
        calls = self._provider_calls()
        budget_exhausted = ("budget_exhausted" in stop_reason) or ("add_scan:budget" in stop_reason)
        if not budget_exhausted and "provider_error" in stop_reason:
            # a provider failure that used up the call/time budget still counts as exhausted
            budget_exhausted = calls >= self.max_calls or (time.monotonic() - self.t0) >= self.max_seconds
        if fallback and len(outline) == 0 and len(seed_outline) > 0:
            outline = [list(r) for r in sorted(seed_outline, key=lambda r: r[2])]
        return {
            "outline": outline,
            "seed_outline": seed_outline,
            "stats": {
                "calls": calls,
                "max_calls": self.max_calls,
                "rounds": len(self.rounds_log),
                "seed_count": len(seed_outline),
                "final_count": len(outline),
                "accepted": len(accepted),
                "rejected": len(rejected),
                "provider": _stats_dict(getattr(self.provider, "stats", None) if self.provider is not None else None),
            },
            "rounds": [dict(x) for x in self.rounds_log],
            "accepted": accepted,
            "rejected": rejected,
            "stop_reason": stop_reason,
            "budget_exhausted": bool(budget_exhausted),
            "ok": bool(ok),
            "seconds": round(time.monotonic() - self.t0, 2),
        }

    def run(self) -> dict:
        """Run the bounded patch-only editing loop and return a compact result dict."""
        self.rounds_log = []
        self.accepted_log = []
        self.rejected_log = []
        self._cancelled = False
        seed_outline = self._seed_outline()
        try:
            self._check_cancel()
            stop_reason = self._run_core()
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - never break the caller; fall back to the seed outline
            if self._cancelled or isinstance(exc, Cancelled):
                raise
            self.accepted_log = []
            self.rejected_log = []
            return self._finish(seed_outline, f"internal_error:{type(exc).__name__}", ok=False, fallback=True)
        return self._finish(seed_outline, stop_reason, ok=True)


# --------------------------------------------------------------------------- convenience entry point
def run_patch_only(
    seed_outline,
    lines,
    pages,
    title,
    saved,
    db,
    job,
    max_calls: int = 12,
    max_seconds: float = 900.0,
    max_rounds: int = 5,
    timeout: float = 240.0,
    progress=None,
    provider=None,
    cancel=None,
    started_at: float | None = None,
) -> dict:
    """Run the patch-only bookmark editor in memory and return its result dict.

    ``seed_outline`` is a list of ``[level, title, page]``; ``lines`` is a list
    (one per page) of text-line dicts ``{text, x0, y0, x1, y1, size, bold}``;
    ``pages`` is the page count and ``title`` the document title. Provider
    credentials/config come from ``saved``/``db``/``job`` via ``ProviderClient``.
    ``progress`` is a best-effort UI callback; ``cancel`` is a checkpoint
    callback whose exceptions (for example worker cancellation) propagate.
    """
    started = float(started_at) if started_at is not None else time.monotonic()
    try:
        agent = PatchOnlyAgent(
            seed_outline=seed_outline,
            lines=lines,
            pages=pages,
            title=title,
            saved=saved,
            db=db,
            job=job,
            max_calls=max_calls,
            max_seconds=max_seconds,
            max_rounds=max_rounds,
            timeout=timeout,
            progress=progress,
            provider=provider,
            cancel=cancel,
            started_at=started,
        )
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - defensive fallback to the seed outline
        return _fallback_result(seed_outline, f"internal_error:{type(exc).__name__}")
    return agent.run()
