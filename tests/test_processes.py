"""What an agent started is found by its marker, wherever it went, and is killed at the end."""

import asyncio
import os
import subprocess
import sys
import time
import uuid

from regact.security import processes
from regact.security.processes import (
    MARK_VAR,
    MarkedProcess,
    guard_memory,
    kill_marked,
    marked_pids,
    marked_processes,
    parse_ps,
)


def _marked(mark: str, code: str = "import time; time.sleep(60)") -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code], env={**os.environ, MARK_VAR: mark})


def test_kill_marked_reaches_a_detached_orphan_and_spares_the_rest() -> None:
    mark = uuid.uuid4().hex
    # A child that leaves a process in its own session and exits, as a CLI's background task does.
    leave = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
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
        assert orphan in {p.pid for p in marked_processes(mark)}
        assert kill_marked(mark) >= 1
        assert marked_processes(mark) == []
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_a_marked_process_memory_is_counted_in_full() -> None:
    """Linux: resident + swapped; macOS: the physical footprint (RSS leaves compressed out)."""
    mark = uuid.uuid4().hex
    big = _marked(mark, "import time; b = bytearray(b'1') * (150 * 2**20); time.sleep(60)")
    try:
        memory = 0
        for _ in range(100):
            memory = sum(p.memory_bytes for p in marked_processes(mark))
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
    plain = "  101 34000 /usr/bin/python3 brute.py\n  102    12 /bin/zsh\n"
    assert parse_ps(plain) == [
        MarkedProcess(101, 34000 * 1024, "/usr/bin/python3 brute.py"),
        MarkedProcess(102, 12 * 1024, "/bin/zsh"),
    ]


async def test_the_memory_guard_kills_the_largest_marked_process_above_the_cap(
    monkeypatch,
) -> None:
    monkeypatch.setattr(processes, "_GUARD_INTERVAL_S", 0.05)
    mark = uuid.uuid4().hex
    small = _marked(mark)
    big = _marked(mark, "import time; b = bytearray(b'1') * (200 * 2**20); time.sleep(60)")
    killed: list[int] = []
    guard = asyncio.create_task(guard_memory(mark, 100, lambda p, total: killed.append(p.pid)))
    try:
        for _ in range(200):
            if killed:
                break
            await asyncio.sleep(0.05)
        assert killed == [big.pid]
        assert big.wait(timeout=5) < 0 and small.poll() is None
    finally:
        guard.cancel()
        for process in (small, big):
            process.kill()
            process.wait()
