"""What an agent started is found by its marker or its process tree, wherever it went, and is
killed at the end."""

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
import uuid

from regact.security import processes
from regact.security.processes import (
    MARK_VAR,
    AgentProcess,
    AgentProcesses,
    ListedProcess,
    agent_pids,
    marked_pids,
    parse_ps,
    watch_agent_processes,
)

_SLEEP = "import time; time.sleep(60)"
# Starts a child with an empty environment, as macOS hides a system binary's, and prints its pid.
_HIDDEN_CHILD = (
    "import subprocess, sys; "
    f"c = subprocess.Popen([sys.executable, '-c', {_SLEEP!r}], env={{}}, "
    "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
    "print(c.pid, flush=True)"
)


def _marked(mark: str, code: str = _SLEEP, **kw) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code], env={**os.environ, MARK_VAR: mark}, **kw)


def _dies(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_kill_reaches_a_detached_orphan_and_spares_the_rest() -> None:
    mark = uuid.uuid4().hex
    # A child that leaves a process in its own session and exits, as a CLI's background task does.
    leave = (
        "import subprocess, sys; "
        f"p = subprocess.Popen([sys.executable, '-c', {_SLEEP!r}], start_new_session=True, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(p.pid)"
    )
    launched = subprocess.run(
        [sys.executable, "-c", leave],
        env={**os.environ, MARK_VAR: mark},
        capture_output=True,
        text=True,
        check=True,
    )
    orphan = int(launched.stdout)
    other = _marked(uuid.uuid4().hex)
    try:
        assert orphan in {p.pid for p in AgentProcesses(mark).find()}
        assert AgentProcesses(mark).kill() >= 1
        assert AgentProcesses(mark).find() == []
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_a_child_hiding_its_environment_is_killed_after_its_parent_exits() -> None:
    mark = uuid.uuid4().hex
    parent = _marked(
        mark, _HIDDEN_CHILD + "; sys.stdin.read()", stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert parent.stdin is not None and parent.stdout is not None
    child = int(parent.stdout.readline())
    try:
        tracked = AgentProcesses(mark)
        assert child in {p.pid for p in tracked.find()}
        parent.stdin.close()
        parent.wait()
        assert child not in {p.pid for p in AgentProcesses(mark).find()}  # nothing marks it now
        assert tracked.kill() >= 1
        assert _dies(child)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_an_orphan_in_a_process_group_the_agent_led_is_killed() -> None:
    """Started and orphaned between two listings: only its process group tells it is the agent's."""
    mark = uuid.uuid4().hex
    parent = _marked(
        mark,
        "import sys; sys.stdin.readline(); " + _HIDDEN_CHILD,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert parent.stdin is not None and parent.stdout is not None
    tracked = AgentProcesses(mark)
    assert {p.pid for p in tracked.find()} == {parent.pid}
    parent.stdin.write("go\n")
    parent.stdin.flush()
    child = int(parent.stdout.readline())
    try:
        parent.wait()
        assert tracked.kill() >= 1
        assert _dies(child)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def _listed(pid: int, ppid: int, pgid: int, start: str = "t0", marked: bool = False):
    return ListedProcess(pid, ppid, pgid, start, marked)


def test_the_agent_tree_stops_at_groups_it_does_not_lead_and_at_reused_pids() -> None:
    running = {
        50: _listed(50, 1, 50),  # the launcher's shell, leading regact's group
        60: _listed(60, 50, 50),  # regact
        70: _listed(70, 60, 70, marked=True),  # the CLI, in its own session
        71: _listed(71, 60, 50, marked=True),  # an agent process left in regact's group
        80: _listed(80, 70, 80),  # a detached shell the CLI started, its environment hidden
        81: _listed(81, 80, 80),  # what that shell runs
        90: _listed(90, 1, 90, start="t9"),  # an unrelated process that got a known pid
    }
    assert agent_pids(running, known={(90, "t1")}, groups=set()) == {70, 71, 80, 81}
    after = {81: _listed(81, 1, 80), 95: _listed(95, 1, 95)}  # the CLI and the shell exited
    assert agent_pids(after, known=set(), groups=set()) == set()
    assert agent_pids(after, known=set(), groups={80}) == {81}
    assert agent_pids(after, known={(81, "t0")}, groups=set()) == {81}


def test_an_agent_process_memory_is_counted_in_full() -> None:
    """Linux: resident + swapped; macOS: the physical footprint (RSS leaves compressed out)."""
    mark = uuid.uuid4().hex
    big = _marked(mark, "import time; b = bytearray(b'1') * (150 * 2**20); time.sleep(60)")
    try:
        memory = 0
        for _ in range(100):
            memory = sum(p.memory_bytes for p in AgentProcesses(mark).find())
            if memory >= 150 * 2**20:
                break
            time.sleep(0.05)
        assert memory >= 150 * 2**20
    finally:
        big.kill()
        big.wait()


def test_a_bsd_ps_listing_is_read_without_its_environment() -> None:
    needle = f"{MARK_VAR}=abc"
    with_env = (
        f"  101 /usr/bin/python3 brute.py HOME=/Users/x {needle} OPENAI_API_KEY=sk-1\n"
        f"  102 /bin/zsh HOME=/Users/x {MARK_VAR}=abcd\n"
    )
    assert marked_pids(with_env, needle) == {101}
    plain = (
        "  101     1   101 34000 Thu Dec 18 10:00:00 2026 /usr/bin/python3 brute.py\n"
        "  102   101   101    12 Thu Dec  4 09:05:01 2026 /bin/zsh\n"
    )
    assert parse_ps(plain, {101}) == {
        101: ListedProcess(
            101, 1, 101, "Thu Dec 18 10:00:00 2026", True, 34000 * 1024, "/usr/bin/python3 brute.py"
        ),
        102: ListedProcess(102, 101, 101, "Thu Dec 4 09:05:01 2026", False, 12 * 1024, "/bin/zsh"),
    }


async def test_the_watch_kills_the_largest_agent_process_above_the_cap(monkeypatch) -> None:
    monkeypatch.setattr(processes, "_WATCH_INTERVAL_S", 0.05)
    mark = uuid.uuid4().hex
    small = _marked(mark)
    big = _marked(mark, "import time; b = bytearray(b'1') * (200 * 2**20); time.sleep(60)")
    killed: list[int] = []
    watch = asyncio.create_task(
        watch_agent_processes(AgentProcesses(mark), 100, lambda p, total: killed.append(p.pid))
    )
    try:
        for _ in range(200):
            if killed:
                break
            await asyncio.sleep(0.05)
        assert killed == [big.pid]
        assert big.wait(timeout=5) < 0 and small.poll() is None
    finally:
        watch.cancel()
        for process in (small, big):
            process.kill()
            process.wait()


async def test_a_process_growing_between_listings_is_killed_before_the_next(monkeypatch) -> None:
    monkeypatch.setattr(processes, "_WATCH_INTERVAL_S", 0.5)
    monkeypatch.setattr(processes, "_SAMPLE_INTERVAL_S", 0.01)
    monkeypatch.setattr(processes, "_memory", lambda pid: 200 * 2**20)
    child = subprocess.Popen([sys.executable, "-c", _SLEEP])
    listings: list[int] = []

    class Listed:
        def find(self) -> list[AgentProcess]:
            listings.append(child.pid)
            return [AgentProcess(child.pid, 0, "search.py")]

    killed: list[tuple[int, int]] = []
    watch = asyncio.create_task(
        watch_agent_processes(Listed(), 100, lambda p, total: killed.append((p.pid, len(listings))))
    )
    try:
        for _ in range(200):
            if killed:
                break
            await asyncio.sleep(0.05)
        assert killed == [(child.pid, 1)]
        assert child.wait(timeout=5) < 0
    finally:
        watch.cancel()
        child.kill()
        child.wait()
