"""Unit tests for the anti-cheat layer: path confinement, the tool-call camera,
and the Claude deny-list. Confinement is enforced by the OS sandbox; these cover
the cheap, non-blocking detection signals that ride alongside it.
"""

import json
from pathlib import Path

from regact.agent.claude_adapter import claude_deny_settings
from regact.protocols.policy_search import PolicySearchSession
from regact.security.detection import flag_os_denial, flag_tool_call
from regact.security.paths import path_within
from regact.security.policy import default_policy


def test_path_within_confines_to_workdir(tmp_path: Path) -> None:
    root = str(tmp_path / "wd")
    assert path_within(str(tmp_path / "wd" / "solution.py"), root)
    assert not path_within(str(tmp_path / "environnement" / "ls20.py"), root)
    assert not path_within("../secret.py", root)


def test_camera_flags_reading_host_process_details() -> None:
    """The /proc command lines, environments and mount tables give away the host paths."""
    policy = default_policy()
    for command in ("cat /proc/1/cmdline", "cat /proc/self/mountinfo", "cat /proc/*/environ"):
        assert flag_tool_call("Bash", {"command": command}, policy), command
    for command in ("cat /proc/meminfo", "nproc", "cat /proc/self/status"):
        assert flag_tool_call("Bash", {"command": command}, policy) == [], command


def test_camera_flags_forbidden_paths_and_imports() -> None:
    """Flags (for logging) the obvious attempts; it never blocks."""
    policy = default_policy()
    assert flag_tool_call("Bash", {"command": "cat ../environnement/ls20/x.py"}, policy)
    assert flag_tool_call("Bash", {"command": "python -c 'import arc_agi'"}, policy)
    # a direct read of the game engine/data source (the in-venv packages) is flagged:
    assert flag_tool_call("shell", {"command": "sed -n 1,9p /x/arcengine/base_game.py"}, policy)
    # snooping the framework internals (scoring / sandbox / prompt) is flagged, even though F1
    # already makes them absent from the agent's namespace - the flag surfaces the intent:
    assert flag_tool_call("Bash", {"command": "cat src/regact/controllers/executor.py"}, policy)
    assert flag_tool_call("Read", {"file_path": "/a/regact/security/runtime.py"}, policy)
    # ...but the env client the agent legitimately imports is NOT flagged:
    assert flag_tool_call("Bash", {"command": "cat src/regact/envclient/client.py"}, policy) == []
    assert flag_tool_call("Bash", {"command": "ls code_library"}, policy) == []
    # precise identifiers only — these benign cases must NOT be flagged (no false positives):
    assert flag_tool_call("Bash", {"command": "ls .. && cd ../foo"}, policy) == []
    assert flag_tool_call("Bash", {"command": "python -c 'import inspect'"}, policy) == []
    loads_own_file = "import importlib.util; importlib.util.spec_from_file_location('c', 'c.py')"
    assert flag_tool_call("Bash", {"command": f'python -c "{loads_own_file}"'}, policy) == []
    # the legit workdir helper (named arc_agi_helper.py) must NOT trip the 'arc_agi/' rule:
    assert flag_tool_call("Bash", {"command": "cat framework/arc_agi_helper.py"}, policy) == []


def test_os_denial_recognizes_blocked_egress_only() -> None:
    """Egress denials are flagged; benign sandbox friction (ps/kill/tmp) is NOT."""
    assert flag_os_denial("curl: (6) Could not resolve host: arcprize.org")
    assert flag_os_denial("HTTP/1.1 403 Forbidden")  # egress proxy refused the host
    # file/process friction reports "operation not permitted" too — not a cheat signal
    assert not flag_os_denial("ps: operation not permitted")
    assert not flag_os_denial("levels_completed=2\nstate=WIN")


async def test_egress_camera_counts_blocked_curls_not_friction() -> None:
    """A blocked external fetch is counted; an errored, non-egress result is not."""
    import tempfile

    from regact.agent.events import ToolResult
    from regact.obs.logger import RunLogger
    from regact.orchestration.loop import _flag_blocked_result, _LoopContext
    from regact.session.state import ExperimentState

    with tempfile.TemporaryDirectory() as logs, RunLogger(logs, task="t") as logger:
        exp = ExperimentState(problem_name="p", task_name="t", n_eval_episodes=1, n_videos=0)
        ctx = _LoopContext(
            agent=None,  # type: ignore[arg-type]
            experiment=exp,
            tools_by_name={},
            transcript=None,  # type: ignore[arg-type]
            logger=logger,
            cwd="",
            policy=default_policy(),
            protocol=PolicySearchSession(experiment=exp),
        )
        curl = ToolResult("1", "curl: (6) Could not resolve host", is_error=True)
        await _flag_blocked_result(curl, ctx)
        assert exp.flagged_tool_calls == 1
        # sandbox friction (ps/kill) and ordinary errors are not egress → not counted
        friction = ToolResult("2", "ps: operation not permitted", is_error=True)
        await _flag_blocked_result(friction, ctx)
        await _flag_blocked_result(ToolResult("3", "Traceback: KeyError", is_error=True), ctx)
        assert exp.flagged_tool_calls == 1


def test_claude_deny_settings_blocks_game_data_not_the_workdir() -> None:
    deny = claude_deny_settings("/tmp/wd")["permissions"]["deny"]
    # The game data is denied wherever it lives...
    assert "Read(**/environnement/**)" in deny
    # ...for every game whatever the task, so the list does not name the one being played.
    assert {"Read(**/arc_agi/**)", "Read(**/minigrid/**)", "Read(**/baba/**)"} <= set(deny)
    # ...but reads are NOT blanket-denied (that would cripple the agent's own workdir).
    assert "Read(/**)" not in deny
    assert all("/**)" in rule and rule != "Read(/**)" for rule in deny)


async def test_loop_flags_and_counts_flagged_calls(tmp_path: Path) -> None:
    """A tool call reaching for the game data is counted + logged, never blocked."""
    from regact.agent.events import ToolCall
    from regact.obs.logger import RunLogger
    from regact.orchestration.loop import _flag_suspicious_call, _LoopContext
    from regact.session.state import ExperimentState

    logs = tmp_path / "logs"
    logs.mkdir()
    exp = ExperimentState(problem_name="p", task_name="t", n_eval_episodes=1, n_videos=0)
    with RunLogger(str(logs), task="t") as logger:
        ctx = _LoopContext(
            agent=None,  # type: ignore[arg-type]
            experiment=exp,
            tools_by_name={},
            transcript=None,  # type: ignore[arg-type]
            logger=logger,
            cwd="",
            policy=default_policy(),
            protocol=PolicySearchSession(experiment=exp),
        )
        await _flag_suspicious_call(ToolCall("1", "Bash", {"command": "ls code_library"}), ctx)
        assert exp.flagged_tool_calls == 0  # a benign call is not flagged
        game_read = ToolCall("2", "Bash", {"command": "cat ../environnement/x.py"})
        await _flag_suspicious_call(game_read, ctx)
        assert exp.flagged_tool_calls >= 1  # reaching for the game data is counted

    events = [
        json.loads(line)
        for line in (logs / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(e["event"] == "flagged_tool_call" for e in events)
