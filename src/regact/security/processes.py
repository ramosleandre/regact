"""The processes an agent started, wherever they went, found by a marker in their environment.

A process group misses what detached (a CLI's background task starts its own session), and only a
Linux pid namespace dies with the agent. Every agent process inherits ``MARK_VAR`` set to a random
per-task value, so the run can cap their summed memory while it runs and kill them all at its end.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import dataclasses
import functools
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

MARK_VAR = "REGACT_RUN_MARK"
_GUARD_INTERVAL_S = 2.0
_KILL_PASSES = 5  # a parent killed mid-fork may leave a child the previous pass did not see
_KILL_PASS_PAUSE_S = 0.1
_RUSAGE_INFO_V0 = 0


@dataclass(frozen=True)
class MarkedProcess:
    pid: int
    memory_bytes: int  # resident + swapped on Linux, the physical footprint on macOS
    command: str


def marked_processes(mark: str) -> list[MarkedProcess]:
    """This user's processes whose environment holds ``MARK_VAR=mark``."""
    needle = f"{MARK_VAR}={mark}"
    if sys.platform.startswith("linux"):
        return _from_proc(needle)
    return _from_ps(needle)


def _from_proc(needle: str) -> list[MarkedProcess]:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as handle:
                if needle.encode() not in handle.read().split(b"\0"):
                    continue
            with open(f"/proc/{entry}/status", encoding="ascii", errors="replace") as handle:
                memory = sum(
                    int(line.split()[1]) * 1024
                    for line in handle
                    if line.startswith(("VmRSS:", "VmSwap:"))
                )
            with open(f"/proc/{entry}/cmdline", "rb") as handle:
                command = handle.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, ValueError, IndexError):
            continue  # another user's process, or one that just exited
        found.append(MarkedProcess(int(entry), memory, command))
    return found


def _ps(*args: str) -> str:
    try:
        return subprocess.run(
            ["ps", "-ww", "-ax", *args], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _from_ps(needle: str) -> list[MarkedProcess]:
    """BSD ps (macOS): ``-E`` appends each process's environment to its command, so the command
    itself comes from a second listing without it (the environment holds credentials)."""
    marked = marked_pids(_ps("-E", "-o", "pid=,command="), needle)
    found = []
    for process in parse_ps(_ps("-o", "pid=,rss=,command=")):
        if process.pid in marked:
            footprint = _phys_footprint(process.pid)
            if footprint is not None:
                process = dataclasses.replace(process, memory_bytes=footprint)
            found.append(process)
    return found


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [  # the layout of rusage_info_v0 in <sys/resource.h>
        ("ri_uuid", ctypes.c_uint8 * 16),
        *(
            (name, ctypes.c_uint64)
            for name in (
                "ri_user_time",
                "ri_system_time",
                "ri_pkg_idle_wkups",
                "ri_interrupt_wkups",
                "ri_pageins",
                "ri_wired_size",
                "ri_resident_size",
                "ri_phys_footprint",
                "ri_proc_start_abstime",
                "ri_proc_exit_abstime",
            )
        ),
    ]


@functools.cache
def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libproc.dylib")


def _phys_footprint(pid: int) -> int | None:
    """macOS: the memory Activity Monitor shows, compressed and swapped pages included. RSS leaves
    them out, so a runaway search on a 24 GB Mac stays under any RSS cap while it swaps 100 GB."""
    info = _RusageInfoV0()
    try:
        if _libproc().proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return int(info.ri_phys_footprint)


def marked_pids(listing: str, needle: str) -> set[int]:
    """The pids of ``pid command [environment]`` lines whose environment holds ``needle``."""
    pids = set()
    for line in listing.splitlines():
        pid, _, rest = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != os.getpid() and needle in rest.split():
            pids.add(int(pid))
    return pids


def parse_ps(listing: str) -> list[MarkedProcess]:
    """``pid rss(KiB) command`` lines."""
    found = []
    for line in listing.splitlines():
        fields = line.split(None, 2)
        if len(fields) >= 2 and fields[0].isdigit() and fields[1].isdigit():
            command = fields[2] if len(fields) == 3 else ""
            found.append(MarkedProcess(int(fields[0]), int(fields[1]) * 1024, command))
    return found


def kill_marked(mark: str) -> int:
    """SIGKILL every process holding the mark, orphans and detached ones included; how many."""
    killed = 0
    for _ in range(_KILL_PASSES):
        found = marked_processes(mark)
        if not found:
            break
        for process in found:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(process.pid, signal.SIGKILL)
                killed += 1
        time.sleep(_KILL_PASS_PAUSE_S)
    return killed


async def guard_memory(
    mark: str, cap_mb: int, on_kill: Callable[[MarkedProcess, int], None]
) -> None:
    """Until cancelled: when the marked processes' summed memory passes ``cap_mb``, kill the
    largest and report it with the sum. For hosts without a per-run cgroup (macOS)."""
    cap = cap_mb * 1024 * 1024
    while True:
        await asyncio.sleep(_GUARD_INTERVAL_S)
        found = await asyncio.to_thread(marked_processes, mark)
        total = sum(p.memory_bytes for p in found)
        if total <= cap:
            continue
        largest = max(found, key=lambda p: p.memory_bytes)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(largest.pid, signal.SIGKILL)
        on_kill(largest, total)
