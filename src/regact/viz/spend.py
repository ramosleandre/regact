"""Output tokens and API cost of a run: its totals, and what it had spent by each tool call.

Output tokens include thinking. The totals come from the run's ``agent_usage``; what was spent
by a given tool call needs the responses one by one, which a run keeps only in its Claude Code
conversation (logs/claude_projects), its Codex rollouts (logs/codex_rollouts) or its alan
transcript (one usage per completion). Without them, the output tokens by each call are rebuilt from
the exact total (method validated by Magos on 146 runs with exact logs: mean error of the cumulative
curve 5.7 % of the total): each call weighs its visible tokens (text since the previous call and
its input, at CHARS_PER_TOKEN) plus an equal share of the rest (mostly thinking). The API cost by
each call stays exact-only.
"""

from __future__ import annotations

import glob
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from regact.viz.reader import GameView

# USD per million tokens (input, output, cache read), Anthropic first-party API price list of
# 2026-11-03. A cache write costs 1.25x input (5-minute cache) or 2x input (1-hour cache).
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
# Prompts longer than the threshold are billed at the second price triple.
LONG_PROMPT_PRICES: dict[str, tuple[int, tuple[float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
}
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
_PER_TOKEN = 1e-6
CHARS_PER_TOKEN = 3.5
_PROMPT_KEYS = ("input", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h")


def cost(model: str, usage: dict[str, int]) -> float | None:
    """USD of one response (or a total, billed at the short-prompt price), None if unpriced.

    ``usage`` keys: input, output, cache_read, cache_write_5m, cache_write_1h; a plain
    ``cache_write`` is billed as the 1-hour cache, the one Claude Code writes."""
    if model not in PRICES:
        return None
    prices = PRICES[model]
    if model in LONG_PROMPT_PRICES:
        threshold, long_prices = LONG_PROMPT_PRICES[model]
        prompt = sum(usage.get(k, 0) for k in _PROMPT_KEYS)
        if prompt > threshold:
            prices = long_prices
    price_in, price_out, price_read = prices
    write_1h = usage.get("cache_write_1h", 0) + usage.get("cache_write", 0)
    written = CACHE_WRITE_5M * usage.get("cache_write_5m", 0) + CACHE_WRITE_1H * write_1h
    return _PER_TOKEN * (
        price_in * (usage.get("input", 0) + written)
        + price_out * usage.get("output", 0)
        + price_read * usage.get("cache_read", 0)
    )


def run_spend(task: Path, game: GameView) -> dict[str, Any]:
    """``output_tokens`` and ``api_cost`` totals (None when unknown or unpriced), and
    ``by_call``: [output tokens, cost] spent by the response that made each tool call, index k
    for the k-th call (index 0: before any), None when the run kept no per-response record."""
    responses = _responses(task, game)
    if responses is not None:
        by_call, (output, dollars) = _by_call(responses, game)
        return {"output_tokens": output, "api_cost": dollars, "by_call": by_call}
    usage = game.state.get("agent_usage") or {}
    models = usage.get("models") or {}
    if not models:
        return {"output_tokens": None, "api_cost": None, "by_call": None}
    costs = [cost(model, counts) for model, counts in models.items()]
    output = sum(int(counts.get("output", 0)) for counts in models.values())
    return {
        "output_tokens": output,
        "api_cost": None if None in costs else sum(c for c in costs if c is not None),
        "by_call": _rebuilt_by_call(game, output),
    }


def _rebuilt_by_call(game: GameView, total: int) -> list[list[Any]] | None:
    visible: list[float] = []  # visible tokens of each tool call
    text = 0
    for turn in game.turns:
        for item in turn.items:
            if item.kind == "text":
                text += len(item.text or "")
            elif item.kind == "tool" and item.tool is not None and not item.tool.synthetic:
                visible.append((text + len(json.dumps(item.tool.input or {}))) / CHARS_PER_TOKEN)
                text = 0
    if not visible or total <= 0:
        return None
    rest = max(total - sum(visible), 0) / len(visible)
    weights = [v + rest for v in visible]
    scale = total / sum(weights)
    by_call: list[list[Any]] = [[0, None]]
    spent = 0.0
    for weight in weights:
        spent += weight * scale
        by_call.append([round(spent), None])
    return by_call


# Agents whose transcript carries one usage per completion; Claude Code's carries one per session.
_PER_COMPLETION_AGENTS = ("alan",)
# A response: (time, ids of the tool calls it made, output tokens, cost or None).
_Response = tuple[float, list[str], int, float | None]


def _responses(task: Path, game: GameView) -> list[_Response] | None:
    claude = sorted(glob.glob(str(task / "logs/claude_projects/**/*.jsonl"), recursive=True))
    if claude:
        return _claude_responses(claude)
    codex = sorted(glob.glob(str(task / "logs/codex_rollouts/*.jsonl")))
    if codex:
        return _codex_responses(codex)
    per_completion = (game.config.get("agent") or {}).get("name") in _PER_COMPLETION_AGENTS
    if per_completion and any(turn.usage for turn in game.turns):
        return _transcript_responses(game)
    return None


def _lines(paths: list[str]) -> Iterator[dict[str, Any]]:
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    yield record


def _epoch(stamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _claude_responses(paths: list[str]) -> list[_Response]:
    # One response is logged once per content block, each line repeating its usage
    # (deduplicated as in regact.agent.usage.claude_usage).
    found: dict[tuple[Any, Any], list[Any]] = {}
    for record in _lines(paths):
        message = record.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("usage"), dict):
            continue
        model = str(message.get("model") or "unknown")
        if model == "<synthetic>":
            continue
        key = (message.get("id"), record.get("requestId"))
        calls = [
            str(block.get("id"))
            for block in message.get("content") or []
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        if key in found and key != (None, None):
            found[key][1].extend(calls)
            continue
        usage = message["usage"]
        split = usage.get("cache_creation") or {}
        counts = {
            "input": int(usage.get("input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
            "cache_read": int(usage.get("cache_read_input_tokens") or 0),
        }
        if split:
            counts["cache_write_5m"] = int(split.get("ephemeral_5m_input_tokens") or 0)
            counts["cache_write_1h"] = int(split.get("ephemeral_1h_input_tokens") or 0)
        else:
            counts["cache_write"] = int(usage.get("cache_creation_input_tokens") or 0)
        at = _epoch(record.get("timestamp")) or 0.0
        found[key] = [at, calls, counts["output"], cost(model, counts)]
    return sorted((tuple(r) for r in found.values()), key=lambda r: r[0])  # type: ignore[misc]


def _codex_responses(paths: list[str]) -> list[_Response]:
    # A rollout reports its cumulative usage after each response; GPT models carry no price.
    out: list[_Response] = []
    for path in paths:
        before = 0
        for record in _lines([path]):
            payload = record.get("payload")
            if not isinstance(payload, dict) or payload.get("type") != "token_count":
                continue
            total = (payload.get("info") or {}).get("total_token_usage")
            if not isinstance(total, dict):
                continue
            output = int(total.get("output_tokens") or 0)
            out.append((_epoch(record.get("timestamp")) or 0.0, [], output - before, None))
            before = output
    return sorted(out, key=lambda r: r[0])


def _transcript_responses(game: GameView) -> list[_Response]:
    model = str((game.config.get("agent") or {}).get("model") or "")
    out: list[_Response] = []
    for turn in game.turns:
        usage = turn.usage or {}
        counts = {
            "input": int(usage.get("input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
            "cache_read": int(usage.get("cache_read_input_tokens") or 0),
            "cache_write": int(usage.get("cache_creation_input_tokens") or 0),
        }
        calls = [tool.id for tool in turn.tools if not tool.synthetic]
        out.append((0.0, calls, counts["output"], cost(model, counts)))
    return out


def _by_call(
    responses: list[_Response], game: GameView
) -> tuple[list[list[Any]], tuple[int, float | None]]:
    """Spent by each tool call: through the response that made it when the response names its
    calls (Claude, alan), else through the last response logged before the call started (Codex)."""
    spent_at: dict[str, tuple[int, float | None]] = {}
    times: list[float] = []
    totals: list[tuple[int, float | None]] = []
    output, dollars = 0, 0.0
    priced = True
    for at, calls, out, price in responses:
        output += out
        priced = priced and price is not None
        dollars += price or 0.0
        now = (output, dollars if priced else None)
        for call in calls:
            spent_at[call] = now
        times.append(at)
        totals.append(now)
    by_call: list[list[Any]] = [[0, 0.0 if priced else None]]
    for turn in game.turns:
        for tool in turn.tools:
            if tool.synthetic:
                continue
            if tool.id in spent_at:
                now = spent_at[tool.id]
            elif not spent_at and tool.started is not None:
                k = sum(1 for at in times if at <= tool.started)
                now = totals[k - 1] if k else (0, 0.0 if priced else None)
            else:
                now = tuple(by_call[-1])  # type: ignore[assignment]
            by_call.append(list(now))
    if not priced:
        for entry in by_call:
            entry[1] = None
    return by_call, (output, dollars if priced else None)
