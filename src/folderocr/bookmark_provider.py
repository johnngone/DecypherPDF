"""Provider-agnostic chat client for the patch and hybrid bookmark stages.

All requests go through the production assistant layer (``bookmark_agent`` /
``assistant``), so endpoint policy, cloud spending limits and key handling stay
in one place. No direct HTTP calls, URLs, model names or keys live here.
"""
from __future__ import annotations

import base64
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import assistant

__all__ = ["ProviderClient", "ProviderStats", "classify_error", "estimate_tokens", "extract_json"]

DEFAULT_MAX_TOKENS = 1600
DEFAULT_TIMEOUT = 180.0
IMAGE_ESTIMATE_TOKENS = 3600
NEAR_TIMEOUT_FRACTION = 0.9


@dataclass
class ProviderStats:
    calls: int = 0
    ok_calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    seconds: float = 0.0
    timeouts: int = 0
    images_sent: int = 0

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "ok_calls": self.ok_calls,
            "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens,
            "eval_tokens": self.eval_tokens,
            "seconds": round(self.seconds, 2),
            "timeouts": self.timeouts,
            "images_sent": self.images_sent,
        }


def _as_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def estimate_tokens(value) -> int:
    """Cheap token estimate matching bookmark_agent's estimator."""
    if isinstance(value, dict):
        kind = value.get("type")
        if (isinstance(kind, str) and kind in {"input_image", "image_url"}) or "image_url" in value:
            return IMAGE_ESTIMATE_TOKENS
        if kind == "reasoning":
            return 500
        return 8 + sum(estimate_tokens(part) for part in value.values())
    if isinstance(value, (list, tuple)):
        return 4 + sum(estimate_tokens(part) for part in value)
    if isinstance(value, str):
        return math.ceil(len(value.encode()) / 3)
    return 4


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        part
        if isinstance(part, str)
        else part["text"]
        for part in content
        if isinstance(part, str) or (isinstance(part, dict) and isinstance(part.get("text"), str))
    )


def _thinking_text(message: dict) -> str:
    for key in ("thinking", "reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, dict):
            text = value.get("content") or value.get("text")
            if isinstance(text, str) and text:
                return text
    return ""


def _image_mime(raw: bytes, suffix: str) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/png")


def _data_url(image) -> str:
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        suffix = ""
    else:
        path = Path(image)
        raw = path.read_bytes()
        suffix = path.suffix.lower()
    mime = _image_mime(raw, suffix)
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def _chat_content_parts(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [
            dict(part) if isinstance(part, dict) else {"type": "text", "text": str(part)}
            for part in content
        ]
    if content is None:
        return []
    return [{"type": "text", "text": str(content)}]


def _chat_messages(messages: list[dict], image_urls: list[str]) -> list[dict]:
    msgs = [dict(m) for m in messages if isinstance(m, dict)]
    if not image_urls:
        return msgs
    image_parts = [{"type": "image_url", "image_url": {"url": url}} for url in image_urls]
    for msg in reversed(msgs):
        if msg.get("role") == "user":
            msg["content"] = _chat_content_parts(msg.get("content")) + image_parts
            return msgs
    msgs.append({"role": "user", "content": [{"type": "text", "text": ""}, *image_parts]})
    return msgs


def _endpoint_host(config: dict) -> str:
    try:
        return (urlsplit(str(config.get("url") or "")).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def chat_payload(
    config: dict,
    messages: list[dict],
    image_urls: list[str] | None = None,
    fmt: str | dict | None = None,
    num_predict: int | None = None,
) -> dict:
    """Build an OpenAI-compatible chat-completions payload."""
    payload = {
        "model": config.get("model") or "",
        "messages": _chat_messages(messages, list(image_urls or [])),
        "max_tokens": int(num_predict or DEFAULT_MAX_TOKENS),
        "temperature": 0,
    }
    host = _endpoint_host(config)
    if host == "api.deepseek.com":
        payload["thinking"] = {"type": "disabled"}
    elif (
        config.get("mode") == "local"
        and str(config.get("model") or "").lower().startswith(("qwen3.5", "qwen3-vl"))
    ):
        payload["reasoning_effort"] = "none"
    if fmt == "json" or isinstance(fmt, dict):
        payload["response_format"] = {"type": "json_object"}
    return payload


def responses_payload(
    config: dict,
    messages: list[dict],
    image_urls: list[str] | None = None,
    fmt: str | dict | None = None,
    num_predict: int | None = None,
) -> dict:
    """Build an OpenAI Responses API payload for Sol."""
    instructions: list[str] = []
    items: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        text = _message_text(message.get("content"))
        if role == "system":
            if text:
                instructions.append(text)
            continue
        mapped = role if role in {"user", "assistant"} else "user"
        part_type = "output_text" if mapped == "assistant" else "input_text"
        items.append({"role": mapped, "content": [{"type": part_type, "text": text}]})
    urls = list(image_urls or [])
    if urls:
        image_parts = [{"type": "input_image", "image_url": url} for url in urls]
        target = next((item for item in reversed(items) if item.get("role") == "user"), None)
        if target is None:
            target = {"role": "user", "content": [{"type": "input_text", "text": ""}]}
            items.append(target)
        target["content"].extend(image_parts)
    payload = {
        "model": config.get("model") or assistant.OPENAI_SOL,
        "store": False,
        "instructions": "\n\n".join(instructions),
        "input": items,
        "max_output_tokens": int(num_predict or DEFAULT_MAX_TOKENS),
    }
    if fmt == "json" or isinstance(fmt, dict):
        payload["text"] = {"format": {"type": "json_object"}}
    return payload


def _response_output_text(response: dict) -> str:
    parts: list[str] = []
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and isinstance(part.get("text"), str)
                        and part.get("type") in {"output_text", "text"}
                    ):
                        parts.append(part["text"])
    if not parts and isinstance(response.get("output_text"), str):
        parts.append(response["output_text"])
    return "".join(parts)


def classify_error(exc, elapsed: float = 0.0, timeout: float | None = None) -> str:
    """Classify a provider failure as ``timeout``, ``transient`` or ``permanent``."""
    if isinstance(exc, (assistant.SpendingLimit, assistant.LocalGpuBusy)):
        return "permanent"
    if isinstance(exc, TimeoutError):
        return "timeout"
    message = str(exc or "").lower()
    if "gpu busy" in message:
        return "permanent"
    if any(
        token in message
        for token in (
            "timed out",
            "timeout",
            "time out",
            "deadline exceeded",
            "deadline exhausted",
            "deadline_exhausted",
        )
    ):
        return "timeout"
    status = getattr(exc, "status", None)
    if isinstance(status, bool) or not isinstance(status, int):
        status = None
    if status is not None:
        if status == 408:
            return "timeout"
        if status == 429 or status >= 500:
            return "transient"
        if status >= 400:
            return "permanent"
    # ProviderError wraps a socket timeout as a generic connection error; the
    # wall clock near the configured timeout is the remaining signal.
    if timeout and timeout > 0 and elapsed >= timeout * NEAR_TIMEOUT_FRACTION:
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "transient"
    if any(
        token in message
        for token in (
            "unavailable",
            "connection error",
            "connection refused",
            "connection reset",
            "rate limit",
            "too many requests",
            "temporarily",
            "try again",
            "overloaded",
            "bad gateway",
            "gateway timeout",
            "service unavailable",
            "broken pipe",
            "server error",
            "capacity",
            "busy",
        )
    ):
        return "transient"
    return "permanent"


def _rejects_response_format(exc) -> bool:
    status = getattr(exc, "status", None)
    if status in {401, 402, 403}:
        return False
    message = str(exc or "").lower()
    if any(
        token in message
        for token in (
            "response_format",
            "response format",
            "json_object",
            "json object",
            "json mode",
            "text.format",
        )
    ):
        return True
    # The assistant layer strips provider bodies from HTTP errors, so a 400/422
    # while a JSON response format was requested is the only remaining signal.
    return isinstance(status, int) and status in {400, 422}


def _safe_error(exc, saved: dict | None = None) -> str:
    """Describe an error without leaking keys, endpoints or model inputs."""
    if exc is None:
        return "Provider request failed."
    name = type(exc).__name__
    message = str(exc) or ""
    text = f"{name}: {message}" if message else name
    key = saved.get("key") if isinstance(saved, dict) else None
    if hasattr(key, "get_secret_value"):
        key = key.get_secret_value()
    if key:
        text = text.replace(str(key), "***")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1***", text)
    text = re.sub(r"(?i)\bsk-[A-Za-z0-9_\-]{4,}", "***", text)
    text = re.sub(r"https?://\S+", "<endpoint>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:400]


class ProviderClient:
    """Small synchronous chat client backed by the production assistant layer."""

    def __init__(
        self,
        saved,
        db,
        job,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 1,
        *,
        deadline: float | None = None,
        cancel=None,
        attempt_limit: int | None = None,
    ):
        self.saved = saved
        self.db = db
        self.job = job
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        # Absolute monotonic deadline shared by every HTTP attempt/retry.
        self.deadline = float(deadline) if deadline is not None else None
        self.cancel = cancel
        # Hard cap on HTTP attempts across stages, retries and format
        # fallbacks. ``stats.calls`` is the single shared attempt counter.
        self.attempt_limit = None if attempt_limit is None else max(0, int(attempt_limit))
        self.stats = ProviderStats()

    def _invoke_chat(self, payload: dict, timeout_s: float):
        message, used = assistant.chat_bookmark_response(
            self.saved,
            self.db,
            self.job,
            payload,
            estimate_tokens(payload),
            timeout=timeout_s,
        )
        if not isinstance(message, dict):
            raise ValueError("Unexpected provider response")
        return (
            _message_text(message.get("content")),
            _thinking_text(message),
            dict(used) if isinstance(used, dict) else {},
            message,
        )

    def _invoke_sol(self, payload: dict, timeout_s: float):
        response, used = assistant.openai_bookmark_response(
            self.saved,
            self.db,
            self.job,
            payload,
            estimate_tokens(payload),
            timeout=timeout_s,
        )
        if not isinstance(response, dict):
            raise ValueError("Unexpected OpenAI response")
        if response.get("status") not in (None, "completed"):
            raise ValueError("OpenAI returned an incomplete response.")
        return (
            _response_output_text(response),
            "",
            dict(used) if isinstance(used, dict) else {},
            response,
        )

    def chat(
        self,
        messages: list[dict],
        tag: str = "",
        images: list | None = None,
        fmt: str | dict | None = None,
        timeout: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        deadline: float | None = None,
        cancel=None,
    ) -> dict:
        """Send one chat turn, retrying transient failures within ``max_retries``.

        ``tag`` and ``num_ctx`` are accepted for compatibility with the
        experiment client; they are not sent to the provider.  ``deadline`` is
        an absolute ``time.monotonic()`` value; every attempt and retry uses
        ``min(timeout, remaining)`` and no attempt starts after it passes.
        """
        del tag, num_ctx
        started = time.monotonic()
        timeout_s = float(timeout if timeout is not None else self.timeout)
        cancel_fn = cancel if cancel is not None else self.cancel
        deadlines = [float(x) for x in (self.deadline, deadline) if x is not None]
        deadline_at = min(deadlines) if deadlines else None
        stopped_by_deadline = False
        stopped_by_limit = False
        image_urls = [_data_url(image) for image in (images or [])]
        chat_messages = [dict(m) for m in (messages or []) if isinstance(m, dict)]
        saved = self.saved if isinstance(self.saved, dict) else {}
        config = saved.get("config") if isinstance(saved.get("config"), dict) else {}
        sol = bool(assistant.uses_openai_sol(config))
        if sol:
            payload = responses_payload(config, chat_messages, image_urls, fmt, num_predict)
            format_key = "text" if "text" in payload else None
            invoke = self._invoke_sol
        else:
            payload = chat_payload(config, chat_messages, image_urls, fmt, num_predict)
            format_key = "response_format" if "response_format" in payload else None
            invoke = self._invoke_chat

        transient_retries = 0
        format_fallback_used = False
        last_err = None
        last_kind = "permanent"
        attempts = 0
        max_attempts = self.max_retries + 2  # initial + transient retries + one format fallback
        while attempts < max_attempts:
            if cancel_fn is not None:
                cancel_fn()
            attempt_timeout = timeout_s
            if deadline_at is not None:
                remaining = deadline_at - time.monotonic()
                if remaining <= 0:
                    stopped_by_deadline = True
                    last_kind = "timeout"
                    break
                attempt_timeout = min(timeout_s, remaining)
                if attempt_timeout <= 0:
                    stopped_by_deadline = True
                    last_kind = "timeout"
                    break
            if self.attempt_limit is not None and self.stats.calls >= self.attempt_limit:
                stopped_by_limit = True
                last_kind = "permanent"
                last_err = ValueError("call limit exhausted")
                break
            attempts += 1
            attempt_started = time.monotonic()
            self.stats.calls += 1
            try:
                content, thinking, usage, raw = invoke(payload, attempt_timeout)
            except assistant.Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - every provider failure becomes a result
                if isinstance(exc, assistant.Cancelled):
                    raise
                attempt_elapsed = time.monotonic() - attempt_started
                self.stats.failed_calls += 1
                self.stats.seconds += attempt_elapsed
                last_err = exc
                last_kind = classify_error(exc, attempt_elapsed, attempt_timeout)
                if last_kind == "timeout":
                    self.stats.timeouts += 1
                if format_key and not format_fallback_used and _rejects_response_format(exc):
                    format_fallback_used = True
                    payload = {k: v for k, v in payload.items() if k != format_key}
                    continue
                if last_kind in {"timeout", "transient"} and transient_retries < self.max_retries:
                    transient_retries += 1
                    continue
                break
            if cancel_fn is not None:
                cancel_fn()
            finished_at = time.monotonic()
            attempt_elapsed = finished_at - attempt_started
            if deadline_at is not None and finished_at >= deadline_at:
                # A slow/trickling response that completed after the absolute
                # deadline is a timeout, never a successful provider result.
                self.stats.failed_calls += 1
                self.stats.seconds += attempt_elapsed
                self.stats.timeouts += 1
                last_kind = "timeout"
                stopped_by_deadline = True
                last_err = TimeoutError("deadline exhausted")
                break
            self.stats.ok_calls += 1
            self.stats.seconds += attempt_elapsed
            self.stats.prompt_tokens += _as_int(usage.get("input"))
            self.stats.eval_tokens += _as_int(usage.get("output"))
            self.stats.images_sent += len(image_urls)
            return {
                "ok": True,
                "content": content,
                "thinking": thinking,
                "usage": usage,
                "elapsed": finished_at - started,
                "raw": raw,
                "error": None,
            }
        if stopped_by_deadline:
            error = "deadline_exhausted"
            last_kind = "timeout"
            if last_err is None:
                last_err = TimeoutError("deadline exhausted")
        elif stopped_by_limit:
            error = "call_limit_exhausted"
            last_kind = "permanent"
        else:
            error = _safe_error(last_err, saved)
        return {
            "ok": False,
            "content": "",
            "thinking": "",
            "usage": {},
            "elapsed": time.monotonic() - started,
            "error": error,
            "error_kind": last_kind,
            "raw": None,
        }


def extract_json(text: str):
    """Best-effort JSON extraction from model output."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    # strip code fences
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    # find first { or [ and try progressive trimming
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None
    start = min(starts)
    # try decode with raw_decode
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(s[start:])
        return obj
    except Exception:
        pass
    # last resort: trim trailing junk
    for end in range(len(s), start, -1):
        if s[end - 1] in "}]":
            try:
                return json.loads(s[start:end])
            except Exception:
                continue
    return None
