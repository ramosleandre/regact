import json
from pathlib import Path

import pytest

from regact.viz import spend
from regact.viz.reader import load_game


def _run(tmp_path: Path, transcript: list[dict], state: dict | None = None) -> Path:
    task = tmp_path / "exp" / "g"
    (task / "logs").mkdir(parents=True)
    (task / "logs" / "experiment_state.json").write_text(json.dumps(state or {}))
    (task / "logs" / "transcript.jsonl").write_text("\n".join(json.dumps(e) for e in transcript))
    return task


def _claude_line(msg_id: str, at: str, usage: dict, tools: list[str]) -> str:
    content = [{"type": "tool_use", "id": t, "name": "Bash", "input": {}} for t in tools]
    message = {"id": msg_id, "model": "claude-sonnet-5-5", "usage": usage, "content": content}
    return json.dumps({"timestamp": at, "requestId": "r" + msg_id, "message": message})


def test_cost_prices_cache_writes_reads_and_long_haiku_prompts() -> None:
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000}
    assert spend.cost("claude-sonnet-5-5", usage) == pytest.approx(2.0 + 10.0 + 0.10)
    assert spend.cost("claude-sonnet-5-5", {"cache_write_5m": 1_000_000}) == pytest.approx(2.5)
    assert spend.cost("claude-sonnet-5-5", {"cache_write": 1_000_000}) == pytest.approx(4.0)
    short = spend.cost("claude-haiku-5-5", {"input": 100_000, "output": 1_000_000})
    long = spend.cost("claude-haiku-5-5", {"input": 100_001, "output": 1_000_000})
    assert short == pytest.approx(0.01 + 0.50) and long == pytest.approx(0.0500005 + 2.50)
    assert spend.cost("gpt-5.6-sol", usage) is None


def test_claude_responses_give_the_spend_at_each_tool_call(tmp_path: Path) -> None:
    transcript = [
        {"type": "ToolCall", "id": "a", "name": "Bash", "input": {}},
        {"type": "ToolCall", "id": "b", "name": "Bash", "input": {}},
        {"type": "ToolCall", "id": "c", "name": "Bash", "input": {}},
    ]
    task = _run(tmp_path, transcript)
    saved = task / "logs" / "claude_projects" / "-workspace"
    saved.mkdir(parents=True)
    first = {"output_tokens": 100, "input_tokens": 1_000_000}
    second = {"output_tokens": 50}
    lines = [
        _claude_line("m1", "2026-12-08T10:00:00Z", first, ["a"]),
        _claude_line("m1", "2026-12-08T10:00:00Z", first, ["b"]),  # same response, next block
        _claude_line("m2", "2026-12-08T10:01:00Z", second, ["c"]),
    ]
    (saved / "s.jsonl").write_text("\n".join(lines))
    run = spend.run_spend(task, load_game(str(tmp_path / "exp"), "g"))
    assert run["output_tokens"] == 150
    assert [calls for calls, _ in run["by_call"]] == [0, 100, 100, 150]
    assert run["by_call"][1][1] == pytest.approx(2.0 + 100 * 10e-6)
    assert run["api_cost"] == pytest.approx(2.0 + 150 * 10e-6)


def test_a_run_without_per_response_records_has_totals_only(tmp_path: Path) -> None:
    usage = {"models": {"claude-opus-5-5": {"output": 1_000_000, "cache_write": 1_000_000}}}
    task = _run(tmp_path, [], {"agent_usage": usage})
    run = spend.run_spend(task, load_game(str(tmp_path / "exp"), "g"))
    assert run == {"output_tokens": 1_000_000, "api_cost": pytest.approx(28.0), "by_call": None}


def test_an_unpriced_model_has_tokens_but_no_cost(tmp_path: Path) -> None:
    transcript = [
        {"type": "ToolCall", "id": "a", "name": "Bash", "input": {}},
        {"type": "IterationComplete", "usage": {"output_tokens": 7}},
        {"type": "ToolCall", "id": "b", "name": "Bash", "input": {}},
        {"type": "IterationComplete", "usage": {"output_tokens": 5}},
    ]
    task = _run(tmp_path, transcript, {})
    (task / "config.json").write_text(json.dumps({"agent": {"name": "alan", "model": "qwen"}}))
    run = spend.run_spend(task, load_game(str(tmp_path / "exp"), "g"))
    assert run["output_tokens"] == 12 and run["api_cost"] is None
    assert run["by_call"] == [[0, None], [7, None], [12, None]]


def test_a_claude_session_total_is_not_read_as_one_response(tmp_path: Path) -> None:
    transcript = [
        {"type": "ToolCall", "id": "a", "name": "Bash", "input": {}},
        {"type": "ToolCall", "id": "b", "name": "Bash", "input": {}},
        {"type": "IterationComplete", "usage": {"output_tokens": 9}},
    ]
    usage = {"models": {"claude-sonnet-5-5": {"output": 9}}}
    task = _run(tmp_path, transcript, {"agent_usage": usage})
    (task / "config.json").write_text(json.dumps({"agent": {"name": "claude"}}))
    run = spend.run_spend(task, load_game(str(tmp_path / "exp"), "g"))
    assert run["output_tokens"] == 9 and run["by_call"] == [[0, None], [4, None], [9, None]]


def test_without_per_response_logs_the_total_is_spread_over_the_calls(tmp_path: Path) -> None:
    long_input = {"command": "x" * 685}  # 700 chars as JSON: 200 visible tokens
    transcript = [
        {"type": "ToolCall", "id": "a", "name": "Bash", "input": long_input},
        {"type": "ToolCall", "id": "b", "name": "Bash", "input": {}},  # 2 chars
    ]
    usage = {"models": {"claude-sonnet-5-5": {"output": 1000}}}
    task = _run(tmp_path, transcript, {"agent_usage": usage})
    run = spend.run_spend(task, load_game(str(tmp_path / "exp"), "g"))
    assert len(json.dumps(long_input)) == 700
    rest = (1000 - 200 - 2 / 3.5) / 2  # the rest, mostly thinking, split evenly
    assert run["by_call"] == [[0, None], [round(200 + rest), None], [1000, None]]
    assert run["api_cost"] == pytest.approx(0.01)  # the total stays exact
