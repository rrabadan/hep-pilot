"""Output, token/cost usage, and error parsers for CLI agent adapters."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from orchestrator.harness_adapter.base import AgentResult

_RATE_LIMIT_RE = re.compile(
    r"usage_limit_reached|out of usage credits|hit your .*?limit|usage limit|"
    r"rate[ _-]?limit|quota exceeded|resource_exhausted|too many requests|\bhttp\s*429\b",
    re.IGNORECASE,
)


class RateLimitedError(RuntimeError):
    """Transient LLM provider usage or rate limit."""


def _dict_is_rate_limited(payload: dict[str, Any]) -> bool:
    if payload.get("api_error_status") == 429:
        return True
    if payload.get("api_error_type") in ("rate_limit_error", "overloaded_error"):
        return True
    if payload.get("api_error") in ("usage_limit_reached", "rate_limit_exceeded"):
        return True
    err = payload.get("error")
    if isinstance(err, dict):
        if err.get("code") == 429:
            return True
        if str(err.get("status", "")).upper() in ("RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED"):
            return True
    return False


def is_rate_limit_text(text: str | None) -> bool:
    """Return True if an error/message string looks like a provider quota/rate limit."""
    return bool(text and _RATE_LIMIT_RE.search(text))


def is_rate_limit_result(res: AgentResult) -> bool:
    """Return True when a failed `AgentResult` failed due to LLM provider rate/usage limits."""
    if res.success:
        return False
    if res.metadata.get("rate_limited"):
        return True
    return any(is_rate_limit_text(field) for field in (res.error, res.summary, res.raw_stderr))


def _coerce_subprocess_text(value: str | bytes | None) -> str:
    """Safely convert subprocess stdout/stderr (str, bytes, or None) to str."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _parse_claude_json_output(
    stdout: str,
    duration: float,
    cost_fn: Callable[[int, int], float],
) -> AgentResult:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return AgentResult(
            success=True,
            summary=stdout.strip() or "Completed",
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "raw_text_fallback"},
        )
    if not isinstance(payload, dict):
        return AgentResult(
            success=True,
            summary=stdout.strip() or "Completed",
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "raw_text_fallback"},
        )

    usage = payload.get("usage", {}) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    cost = float(payload.get("total_cost_usd", 0.0) or 0.0) or cost_fn(in_tok, out_tok)
    text = str(payload.get("result") or payload.get("message") or "").strip()
    is_error = bool(payload.get("is_error", False))
    meta: dict[str, Any] = {"usage_source": "parsed_json"}
    if is_error and (_dict_is_rate_limited(payload) or is_rate_limit_text(text)):
        meta["rate_limited"] = True
        if payload.get("api_error_status") is not None:
            meta["api_error_status"] = payload["api_error_status"]
        if payload.get("api_error"):
            meta["api_error"] = payload["api_error"]
    return AgentResult(
        success=not is_error,
        summary=text or "Completed",
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost,
        duration_seconds=duration,
        raw_output=stdout,
        error=text if is_error else None,
        metadata=meta,
    )


def _extract_usage_from_dict(payload: dict[str, Any]) -> tuple[int, int, float | None, bool]:
    """Extract `(input_tokens, output_tokens, explicit_cost_usd, found_usage)` from JSON output."""
    in_tok = 0
    out_tok = 0
    found_usage = False

    usage = payload.get("usage")
    if isinstance(usage, dict):
        in_tok = int(
            usage.get("input_tokens") or usage.get("prompt_tokens") or usage.get("input") or 0
        )
        out_tok = int(
            usage.get("output_tokens") or usage.get("completion_tokens") or usage.get("output") or 0
        )
        found_usage = True
    elif isinstance(payload.get("stats"), dict) and isinstance(
        payload["stats"].get("models"), dict
    ):
        models = payload["stats"]["models"]
        for model_stats in models.values():
            if not isinstance(model_stats, dict):
                continue
            tokens = model_stats.get("tokens")
            if not isinstance(tokens, dict):
                continue
            in_tok += int(tokens.get("input") or tokens.get("prompt") or 0)
            out_tok += int(tokens.get("candidates") or 0) + int(tokens.get("thoughts") or 0)
            found_usage = True
    elif isinstance(payload.get("usageMetadata"), dict):
        um = payload["usageMetadata"]
        in_tok = int(um.get("promptTokenCount") or 0)
        out_tok = int(um.get("candidatesTokenCount") or 0) + int(um.get("thoughtsTokenCount") or 0)
        found_usage = True

    explicit_cost: float | None = None
    if payload.get("total_cost_usd") is not None:
        explicit_cost = float(payload["total_cost_usd"])
    elif payload.get("cost_usd") is not None:
        explicit_cost = float(payload["cost_usd"])

    return in_tok, out_tok, explicit_cost, found_usage


def _extract_text_from_dict(payload: dict[str, Any]) -> str:
    """Extract assistant response text from a structured CLI JSON object."""
    for key in ("response", "result", "message", "text", "output", "content"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict) and isinstance(val.get("text"), str) and val["text"].strip():
            return val["text"].strip()
    item = payload.get("item")
    if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
        return item["text"].strip()
    return ""


def _extract_error_from_dict(payload: dict[str, Any]) -> str | None:
    err = payload.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    if isinstance(err, dict):
        msg = err.get("message") or err.get("detail") or err.get("code")
        if msg:
            return str(msg).strip()
        return json.dumps(err)
    return None


def _parse_generic_cli_output(
    stdout: str,
    output_format: str,
    full_prompt: str,
    duration: float,
    cost_fn: Callable[[int, int], float],
) -> AgentResult:
    """Parse text, JSON, or JSONL output from `GenericCLIAdapter` with char-estimate fallback."""
    est_in = max(1, len(full_prompt) // 4)
    est_out = max(1, len(stdout) // 4)

    if output_format == "text":
        return AgentResult(
            success=True,
            summary=stdout.strip() or "Completed",
            input_tokens=est_in,
            output_tokens=est_out,
            cost_usd=cost_fn(est_in, est_out),
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "estimated_chars"},
        )

    if output_format == "json":
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return AgentResult(
                success=True,
                summary=stdout.strip() or "Completed",
                input_tokens=est_in,
                output_tokens=est_out,
                cost_usd=cost_fn(est_in, est_out),
                duration_seconds=duration,
                raw_output=stdout,
                metadata={"usage_source": "estimated_chars_fallback"},
            )
        if not isinstance(payload, dict):
            return AgentResult(
                success=True,
                summary=stdout.strip() or "Completed",
                input_tokens=est_in,
                output_tokens=est_out,
                cost_usd=cost_fn(est_in, est_out),
                duration_seconds=duration,
                raw_output=stdout,
                metadata={"usage_source": "estimated_chars_fallback"},
            )

        in_tok, out_tok, explicit_cost, found_usage = _extract_usage_from_dict(payload)
        text = _extract_text_from_dict(payload) or stdout.strip()
        err_msg = _extract_error_from_dict(payload)
        is_error = bool(payload.get("is_error", False)) or (
            err_msg is not None and not _extract_text_from_dict(payload)
        )
        if found_usage:
            cost = explicit_cost if explicit_cost is not None else cost_fn(in_tok, out_tok)
            usage_source = "parsed_json"
        else:
            in_tok, out_tok = est_in, est_out
            cost = explicit_cost if explicit_cost is not None else cost_fn(in_tok, out_tok)
            usage_source = "estimated_chars"
        meta_json: dict[str, Any] = {"usage_source": usage_source}
        if is_error and (
            _dict_is_rate_limited(payload)
            or is_rate_limit_text(err_msg)
            or is_rate_limit_text(text)
        ):
            meta_json["rate_limited"] = True
        return AgentResult(
            success=not is_error,
            summary=text or "Completed",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            duration_seconds=duration,
            raw_output=stdout,
            error=(err_msg or text) if is_error else None,
            metadata=meta_json,
        )

    # output_format == "jsonl"
    events: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)

    if not events:
        return AgentResult(
            success=True,
            summary=stdout.strip() or "Completed",
            input_tokens=est_in,
            output_tokens=est_out,
            cost_usd=cost_fn(est_in, est_out),
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "estimated_chars_fallback"},
        )

    total_in = 0
    total_out = 0
    found_any_usage = False
    latest_total_cost: float | None = None
    summed_turn_cost: float = 0.0
    has_turn_cost = False
    latest_text = ""
    is_error = False
    last_error: str | None = None

    for ev in events:
        in_tok, out_tok, ev_cost, found_usage = _extract_usage_from_dict(ev)
        if found_usage:
            total_in += in_tok
            total_out += out_tok
            found_any_usage = True
        if ev.get("total_cost_usd") is not None:
            latest_total_cost = float(ev["total_cost_usd"])
        elif ev_cost is not None:
            summed_turn_cost += ev_cost
            has_turn_cost = True

        txt = _extract_text_from_dict(ev)
        if txt:
            latest_text = txt

        ev_err = _extract_error_from_dict(ev)
        if bool(ev.get("is_error", False)) or ev.get("type") in ("error", "turn.failed"):
            is_error = True
            if ev_err:
                last_error = ev_err
            elif txt:
                last_error = txt

    if found_any_usage:
        final_in, final_out = total_in, total_out
        usage_source = "parsed_jsonl"
    else:
        final_in, final_out = est_in, est_out
        usage_source = "estimated_chars"

    if latest_total_cost is not None:
        final_cost = latest_total_cost
    elif has_turn_cost:
        final_cost = summed_turn_cost
    else:
        final_cost = cost_fn(final_in, final_out)

    summary_text = latest_text or (last_error or stdout.strip())
    meta_jsonl: dict[str, Any] = {"usage_source": usage_source}
    if is_error and (
        any(_dict_is_rate_limited(ev) for ev in events)
        or is_rate_limit_text(last_error)
        or is_rate_limit_text(summary_text)
    ):
        meta_jsonl["rate_limited"] = True
    return AgentResult(
        success=not is_error,
        summary=summary_text or "Completed",
        input_tokens=final_in,
        output_tokens=final_out,
        cost_usd=final_cost,
        duration_seconds=duration,
        raw_output=stdout,
        error=(last_error or summary_text) if is_error else None,
        metadata=meta_jsonl,
    )
