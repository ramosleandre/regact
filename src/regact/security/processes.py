"""The processes an agent started, wherever they went: found by a marker in their environment and
by the process tree.

A process group misses what detached (a CLI's background task starts its own session), and only a
Linux pid namespace dies with the agent. Every agent process inherits ``MARK_VAR`` set to a random
per-task value. macOS hides the environment of its own binaries (``/bin/bash``, ``sleep``,
``/usr/bin/python3``), so the children and process groups of the agent's processes count too, and
the run lists them every few seconds to remember those whose parent has since exited. With that it
caps their summed memory while it runs and kills them all at its end.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import functools
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

MARK_VAR = "REGACT_RUN_MARK"
_WATCH_INTERVAL_S = 2.0
_SAMPLE_INTERVAL_S = 0.25  # between two listings, the processes found are measured again
_KILL_PASSES = 5  # a parent killed mid-fork may leave a child the previous pass did not see
_KILL_PASS_PAUSE_S = 0.1
_RUSAGE_INFO_V0 = 0
_PS_START_FIELDS = 5  # lstart in the C locale: "Thu Dec 18 10:00:00 2026"


@dataclass(frozen=True)
class AgentProcess:
    pid: int
    memory_bytes: int  # resident + swapped on Linux, the physical footprint on macOS
    command: str


@dataclass(frozen=True)
class ListedProcess:
    pid: int
    ppid: int
    pgid: int
    start: str  # with the pid, names one process: pids are reused
    marked: bool
    rss_bytes: int = 0  # ps listings only
    command: str = ""


def agent_pids(
    listing: dict[int, ListedProcess], known: set[tuple[int, str]], groups: set[int]
) -> set[int]:
    """The agent's processes in ``listing``: those holding the mark or ``known`` from an earlier
    listing, their descendants, and the members of the process groups they lead or led
    (``groups``)."""
    found = {p.pid for p in listing.values() if p.marked or (p.pid, p.start) in known}
    while True:
        led = groups | {pid for pid in found if listing[pid].pgid == pid}
        grown = found | {p.pid for p in listing.values() if p.ppid in found or p.pgid in led}
        if grown == found:
            return found
        found = grown


class AgentProcesses:
    """One task's agent processes. Each ``find`` remembers what it found, so a later one still
    reaches a process whose parent exited (it then has ppid 1) though its environment is hidden."""

    def __init__(self, mark: str) -> None:
        self._needle = f"{MARK_VAR}={mark}"
        self._known: set[tuple[int, str]] = set()
        self._groups: set[int] = set()  # kept while one of their members is still listed
        self._lock = threading.Lock()  # the watch's last listing may still run during the kill

    def find(self) -> list[AgentProcess]:
        with self._lock:
            listing = _listing(self._needle)
            found = agent_pids(listing, self._known, self._groups)
            self._known = {(pid, listing[pid].start) for pid in found}
            self._groups = {
                listing[pid].pgid
                for pid in found
                if listing[pid].pgid in found or listing[pid].pgid in self._groups
            }
        return [process for pid in found if (process := _details(listing[pid])) is not None]

    def kill(self) -> int:
        """SIGKILL them all, orphans and detached ones included; how many."""
        killed = 0
        for _ in range(_KILL_PASSES):
            found = self.find()
            if not found:
                break
            for process in found:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(process.pid, signal.SIGKILL)
                    killed += 1
            time.sleep(_KILL_PASS_PAUSE_S)
        return killed


async def watch_agent_processes(
    processes: AgentProcesses,
    cap_mb: int | None,
    on_kill: Callable[[AgentProcess, int], None],
) -> None:
    """Until cancelled, list the agent's processes every few seconds. Above ``cap_mb`` summed,
    kill the largest and report it with the sum. A script can grow by gigabytes between two
    listings, so under a cap the processes found are measured again in between. For hosts without
    a per-run cgroup (macOS)."""
    found: list[AgentProcess] = []
    listed_at = time.monotonic()
    while True:
        await asyncio.sleep(_WATCH_INTERVAL_S if cap_mb is None else _SAMPLE_INTERVAL_S)
        if time.monotonic() - listed_at >= _WATCH_INTERVAL_S:
            found = await asyncio.to_thread(processes.find)
            listed_at = time.monotonic()
        elif found:
            found = await asyncio.to_thread(_measured_again, found)
        if cap_mb is not None:
            found = _kill_above_cap(found, cap_mb, on_kill)


def _kill_above_cap(
    found: list[AgentProcess], cap_mb: int, on_kill: Callable[[AgentProcess, int], None]
) -> list[AgentProcess]:
    total = sum(p.memory_bytes for p in found)
    if total <= cap_mb * 2**20:
        return found
    largest = max(found, key=lambda p: p.memory_bytes)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(largest.pid, signal.SIGKILL)
    on_kill(largest, total)
    return [p for p in found if p is not largest]


def _measured_again(found: list[AgentProcess]) -> list[AgentProcess]:
    """``found`` measured now, without those that exited."""
    return [
        replace(p, memory_bytes=memory) for p in found if (memory := _memory(p.pid)) is not None
    ]


def _listing(needle: str) -> dict[int, ListedProcess]:
    """This user's processes, except this one."""
    listing = _from_proc(needle) if sys.platform.startswith("linux") else _from_ps(needle)
    listing.pop(os.getpid(), None)
    return listing


def _details(process: ListedProcess) -> AgentProcess | None:
    if not sys.platform.startswith("linux"):
        footprint = phys_footprint(process.pid)
        memory = process.rss_bytes if footprint is None else footprint
        return AgentProcess(process.pid, memory, process.command)
    memory = _memory(process.pid)
    try:
        with open(f"/proc/{process.pid}/cmdline", "rb") as handle:
            command = handle.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return None  # it just exited
    return None if memory is None else AgentProcess(process.pid, memory, command)


def _memory(pid: int) -> int | None:
    """Resident + swapped on Linux, the physical footprint on macOS; None if it exited."""
    if not sys.platform.startswith("linux"):
        return phys_footprint(pid)
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as handle:
            return sum(
                int(line.split()[1]) * 1024
                for line in handle
                if line.startswith(("VmRSS:", "VmSwap:"))
            )
    except (OSError, ValueError, IndexError):
        return None


def _from_proc(needle: str) -> dict[int, ListedProcess]:
    listing = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as handle:
                marked = needle.encode() in handle.read().split(b"\0")
            with open(f"/proc/{entry}/stat", "rb") as handle:
                fields = handle.read().rpartition(b")")[2].split()  # the name may hold spaces
            ppid, pgid, start = int(fields[1]), int(fields[2]), fields[19].decode()
        except (OSError, ValueError, IndexError):
            continue  # another user's process, or one that just exited
        listing[int(entry)] = ListedProcess(int(entry), ppid, pgid, start, marked)
    return listing


def _ps(*args: str) -> str:
    try:
        return subprocess.run(
            ["ps", "-ww", "-ax", *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _from_ps(needle: str) -> dict[int, ListedProcess]:
    """BSD ps (macOS): ``-E`` appends each process's environment to its command, so the command
    itself comes from a second listing without it (the environment holds credentials)."""
    marked = marked_pids(_ps("-E", "-o", "pid=,command="), needle)
    return parse_ps(_ps("-o", "pid=,ppid=,pgid=,rss=,lstart=,command="), marked)


def marked_pids(listing: str, needle: str) -> set[int]:
    """The pids of ``pid command [environment]`` lines whose environment holds ``needle``."""
    pids = set()
    for line in listing.splitlines():
        pid, _, rest = line.strip().partition(" ")
        if pid.isdigit() and needle in rest.split():
            pids.add(int(pid))
    return pids


def parse_ps(listing: str, marked: set[int]) -> dict[int, ListedProcess]:
    """``pid ppid pgid rss(KiB) lstart command`` lines."""
    parsed = {}
    for line in listing.splitlines():
        fields = line.split(None, 4 + _PS_START_FIELDS)
        if len(fields) < 4 + _PS_START_FIELDS or not all(f.isdigit() for f in fields[:4]):
            continue
        pid, ppid, pgid, rss = (int(f) for f in fields[:4])
        start = " ".join(fields[4 : 4 + _PS_START_FIELDS])
        command = fields[-1] if len(fields) > 4 + _PS_START_FIELDS else ""
        parsed[pid] = ListedProcess(pid, ppid, pgid, start, pid in marked, rss * 1024, command)
    return parsed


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


def phys_footprint(pid: int) -> int | None:
    """macOS: the memory Activity Monitor shows, compressed and swapped pages included. RSS leaves
    them out, so a runaway search on a 24 GB Mac stays under any RSS cap while it swaps 100 GB."""
    info = _RusageInfoV0()
    try:
        if _libproc().proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return int(info.ri_phys_footprint)
