"""Alan Code glue: construct the ``alancode`` agent and normalize its events.

The only module that imports ``alancode``. The ``alan`` backend runs the agent in
a sandboxable child process (:mod:`regact.agent.alan_subprocess` spawns
:mod:`regact.agent.alan_runner`); the child calls :func:`build_alan_agent` to
configure the backend and :func:`map_alan_events` to translate its
``query_events_async`` stream into the normalized event union. Imports of
``alancode`` are deferred so this module loads without it installed.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from regact.agent.events import (
    AgentError,
    AgentEvent,
    IterationComplete,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolResult,
    tool_result_images,
)
from regact.obs.errors import ErrorCategory

# Cap a truncation-recovery completion (alancode escalates the output budget to this on a
# length-truncation; its own default is 64000). ONE value for every arm on purpose: the output
# budget is part of the measurement, not a per-serve knob - an arm allowed 16000 and one allowed
# 4096 differ in how often a turn dies truncated and in cost per call, so they are not running the
# same benchmark. Hardware differences belong in the walltime, not here.
#
# The VALUE is an open trade-off, deliberately left at 12000 rather than tuned. Measured on a
# 1.2 tok/s serve: 2.3% of completions ran to this cap and consumed 46% of ALL decode time, one
# taking 142min, and 23 of those 24 still ended in finish_reason=length - so the escalation is
# mostly failing at the job it exists for. But lowering it is not free: 79 completions across the
# fleet SUCCEED above 6000 (one arm's median success is ~9000), and a cap truncates those too.
# Cheaper serves make the waste affordable; the number cannot be chosen from one arm's data.


# alancode's result for a call it refused to run: every call of a reply cut at the output cap.
_NOT_EXECUTED = "was NOT executed"


def _usage_dict(usage: Any) -> dict[str, Any] | None:
    """Coerce a native usage record into a plain JSON-able dict (``None`` if opaque)."""
    if usage is None or isinstance(usage, dict):
        return usage
    if dataclasses.is_dataclass(usage) and not isinstance(usage, type):
        return dataclasses.asdict(usage)
    return None


def _result_text(content: Any) -> str:
    """Flatten a tool-result payload (plain string or list of text blocks) into a string."""
    if isinstance(content, list):
        return "".join(
            str(getattr(block, "text", block))
            for block in content
            if (block.get("type") if isinstance(block, dict) else getattr(block, "type", None))
            != "image"
        )
    return str(content)


def _as_bool(value: Any) -> bool:
    """Coerce a config/env value to bool (Hydra/env pass e.g. the string ``"true"``)."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def build_alan_agent(
    *,
    cwd: str,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    system_prompt: str | None,
    extra_tools: list[Any],
    args: dict[str, Any],
) -> Any:
    """Construct an ``alancode.AlanCodeAgent`` from regact's parameters.

    Called by the subprocess runner (in the child); deferred import, alancode is
    optional.
    """
    from alancode import AlanCodeAgent
    from alancode.tools.registry import find_tool_by_name, get_all_builtin_tools

    # Bash-only agent (Mini-SWE-Agent style): the model is given ONE tool and does all
    # file operations (read/write/edit) through shell commands. ``tools=[...]``
    bash = find_tool_by_name(get_all_builtin_tools(), "Bash")
    tools = [bash] if bash is not None else None
    if args.get("vision"):  # agent.vision: the model also gets alancode's image tool
        view = find_tool_by_name(get_all_builtin_tools(), "ViewImage")
        if view is None or tools is None:
            raise RuntimeError("agent.vision=true needs alancode >= 1.3.19 (the ViewImage tool)")
        tools.append(view)

    extra: dict[str, Any] = {}
    if args.get("context_window") is not None:
        extra["context_window"] = int(args["context_window"])  # env interp can yield a str
    if args.get("session_id"):
        # Continue this session: alancode reloads its transcript from <cwd>/.alan/sessions/<id>.
        extra["session_id"] = str(args["session_id"])
    agent = AlanCodeAgent(
        backend=args.get("backend"),  # e.g. "scripted" (+ model=remote → HTTP-driven provider)
        model=model,
        base_url=base_url,
        api_key=api_key,
        cwd=cwd,
        programmatic=True,
        custom_system_prompt=system_prompt,
        tools=tools,  # Bash, and ViewImage for a model that reads images
        extra_tools=extra_tools,
        permission_mode=args.get("permission_mode"),
        max_iterations_per_turn=args.get("max_iterations_per_turn"),
        max_output_tokens=args.get("max_output_tokens"),
        memory=args.get("memory"),
        tool_call_format=args.get("tool_call_format"),
        **extra,
    )
    # Optional session settings: applied ONLY when the bench sets them, so a default run still
    # works on an older alancode (bash_timeout_ms needs >= 1.3.18). Settings (not ctor kwargs) - an unknown
    # ctor kwarg would silently become an LLM API param; a
    # rejected setting raises loudly, which is right (a requested sweep arm must not run wrong).
    for name, cast in (
        ("empty_response_retries", int),
        ("persist_thinking", _as_bool),
        ("bash_timeout_ms", int),
        ("compaction_threshold_percent", int),
        ("vision", _as_bool),
        ("stop_at_first_call", _as_bool),
        ("run_reasoning_closing_call", _as_bool),
        ("carry_reasoning_until_call", _as_bool),
        ("inserted_example_bash_use", _as_bool),  # needs alancode >= 1.3.30
        ("bash_memory_limit_mb", int),  # needs alancode >= 1.5.2
    ):
        raw = args.get(name)
        if raw is None:
            continue
        err = agent.update_session_setting(name, cast(raw))
        if err is not None:
            raise RuntimeError(f"alancode rejected {name}={raw!r}: {err}")
    return agent


def map_alan_events(native: Any) -> list[AgentEvent]:
    """Translate one ``alancode`` stream item into zero or more normalized events.

    ``query_events_async`` yields whole messages, NOT individual blocks:

    - streaming display deltas: ``AssistantMessage`` with ``hide_in_api=True``,
      re-carried verbatim by the assembled message — dropped here so text and
      thinking appear exactly once;
    - assembled ``AssistantMessage`` (a ``.content`` list of TextBlock/ThinkingBlock/
      ToolUseBlock) - unpacked into its events and closed with an ``IterationComplete`` that
      marks the completion boundary (one completion = one iteration) and carries its usage;
    - ``UserMessage`` — tool results come back as a ``.content`` list holding
      ``ToolResultBlock`` items, unpacked into ``ToolResult`` events; plain-string
      user messages are model-facing context and map to nothing.

    A message flagged as an API error becomes an ``AgentError``. Falls back to
    :func:`_map_legacy` for any single-block/legacy item so older alancode builds
    still work. Dispatch is by class name to avoid importing alancode's types here.
    """
    kind = type(native).__name__
    if kind == "AssistantMessage":
        events: list[AgentEvent] = []
        if getattr(native, "is_api_error_message", False):
            detail = getattr(native, "error_details", None) or getattr(native, "api_error", "")
            events.append(
                AgentError(
                    category=ErrorCategory.AGENT_API,
                    message=str(detail or getattr(native, "text", "") or "assistant API error"),
                )
            )
            return events
        if getattr(native, "hide_in_api", False):
            return []
        texts: list[str] = []
        synthetic = getattr(native, "model", None) == "<synthetic>"  # alancode's own example turn
        for block in getattr(native, "content", []) or []:
            bkind = type(block).__name__
            if bkind == "TextBlock":
                text = getattr(block, "text", "")
                if text:
                    texts.append(text)
                    events.append(TextDelta(text=text))
            elif bkind in ("ThinkingBlock", "RedactedThinkingBlock"):
                events.append(
                    ThinkingDelta(text=getattr(block, "thinking", getattr(block, "text", "")))
                )
            elif bkind == "ToolUseBlock":
                events.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        input=getattr(block, "input", {}) or {},
                        synthetic=synthetic,
                    )
                )
        # One completion = one iteration: close every assembled message with an IterationComplete
        # (carrying its own usage), so the viewer groups per completion and per-iteration usage
        # is accurate. A bash-only agent calls a tool every completion, so gating this on
        # "no tool call" (the old behaviour) emitted almost none and the viewer collapsed
        # the whole run into a single group.
        events.append(
            IterationComplete(
                final_text="".join(texts),
                usage=_usage_dict(getattr(native, "usage", None)),
            )
        )
        return events
    if kind == "UserMessage":
        content = getattr(native, "content", None)
        if not isinstance(content, list):
            return []
        results = []
        for block in content:
            if type(block).__name__ != "ToolResultBlock":
                continue
            output = _result_text(getattr(block, "content", ""))
            is_error = bool(getattr(block, "is_error", False))
            results.append(
                ToolResult(
                    id=getattr(block, "tool_use_id", ""),
                    output=output,
                    is_error=is_error,
                    images=tool_result_images(getattr(block, "content", "")),
                    executed=not (is_error and _NOT_EXECUTED in output),
                )
            )
        return results
    one = _map_legacy(native)
    return [one] if one is not None else []


def _map_legacy(native: Any) -> AgentEvent | None:
    """Translate one single ``alancode`` block/message into the normalized union.

    Handles legacy per-block streams and terminal messages; unknown items map to
    ``None`` and are dropped. Whole messages are unpacked by :func:`map_alan_events`,
    not here.
    """
    kind = type(native).__name__
    if kind == "TextBlock":
        return TextDelta(text=getattr(native, "text", ""))
    if kind in ("ThinkingBlock", "RedactedThinkingBlock"):
        return ThinkingDelta(text=getattr(native, "thinking", getattr(native, "text", "")))
    if kind == "ToolUseBlock":
        return ToolCall(
            id=getattr(native, "id", ""),
            name=getattr(native, "name", ""),
            input=getattr(native, "input", {}) or {},
        )
    if kind == "ToolResultBlock":
        return ToolResult(
            id=getattr(native, "tool_use_id", getattr(native, "id", "")),
            output=_result_text(getattr(native, "content", "")),
            is_error=bool(getattr(native, "is_error", False)),
            images=tool_result_images(getattr(native, "content", "")),
        )
    if kind in ("ResultMessage", "TurnComplete"):  # native alancode terminal-message class names
        return IterationComplete(
            final_text=getattr(native, "result", getattr(native, "final_text", "")) or "",
            usage=_usage_dict(getattr(native, "usage", None)),
        )
    if kind in ("ErrorMessage", "APIError"):
        return AgentError(
            category=ErrorCategory.AGENT_API,
            message=str(getattr(native, "message", native)),
        )
    return None
