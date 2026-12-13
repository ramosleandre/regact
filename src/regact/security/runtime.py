"""Select and apply an OS sandbox around the agent's subprocess.

Defends against an agent that runs arbitrary code (e.g.
``python3 -c "open('/abs/path').read()"``) to read files outside its workdir. The
defense is a filesystem allowlist (paths outside the workdir are absent from the
agent's view) rather than a blocklist of techniques (which cannot enumerate every
trick). :func:`wrap_argv` is the single integration point; it prepends the right
per-platform launcher and the rest of regact does not depend on which backend runs.

Agnostic: this module takes only paths and an argv -- no agent, environment, or
feature types -- so it never couples to a backend or a problem.

Backends:
  ``none``       no sandbox: used when none is configured or available.
  ``seatbelt``   macOS ``sandbox-exec``: deny paths outside the workdir, allow the workdir.
  ``bwrap``      Linux bubblewrap mount namespace: bind only the allowed paths.
  ``apptainer``  an Apptainer container binding the same paths, for Linux hosts without user
                 namespaces (JUPITER); never auto-detected, since it needs an image.

``wrap_argv`` is pure (``argv -> argv``), so each backend's command is unit-testable
without running a sandbox; ``seatbelt`` is also exercised end-to-end by the probe on
macOS.
"""

from __future__ import annotations

import contextlib
import functools
import glob
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zlib
from collections.abc import Callable, Iterator, Sequence
from enum import StrEnum

logger = logging.getLogger(__name__)

Argv = list[str]
Wrapper = Callable[[Argv], Argv]
# Where bwrap shows the agent its workdir: the host path names the experiment, the model and the
# task, which the agent must not see.
AGENT_WORKDIR = "/workspace"
# Variable names that carry credentials (an agent that prints its environment would copy them into
# transcripts and logs) or reach a credential helper (ssh-agent, git askpass, the keyring).
_SECRET_NAME = re.compile(
    r"TOKEN|SECRET|PASSW|API_KEY|_KEY$|CREDENTIAL|COOKIE"
    r"|^SSH_AUTH_SOCK$|ASKPASS|_IPC_|^GPG_AGENT|^DBUS_SESSION_BUS_ADDRESS$"
)


class SandboxRuntime(StrEnum):
    AUTO = "auto"  # probe the host, pick the strongest backend available
    NONE = "none"  # no sandbox: when none is configured or available
    SEATBELT = "seatbelt"  # macOS sandbox-exec
    BWRAP = "bwrap"  # Linux bubblewrap (mount namespace)
    APPTAINER = "apptainer"  # Apptainer/Singularity container (sandbox_opts.apptainer_image)


# Backends that build the agent's filesystem from scratch: they can mount the workdir at
# AGENT_WORKDIR and give it a private network namespace.
NAMESPACED = frozenset({SandboxRuntime.BWRAP, SandboxRuntime.APPTAINER})


# Variables that describe the launch (its command line, the batch job): they can name the task.
_LAUNCH_NAME = re.compile(
    r"^(ARGS|MAKEFLAGS|MAKEOVERRIDES|MFLAGS|_)$|^(SLURM|SBATCH|SALLOC|HYDRA)_"
)
# Variables a process cannot run without: never dropped for containing a hidden word (an experiment
# named "local" is in "/usr/local/bin").
_ESSENTIAL_NAME = re.compile(
    r"^(PATH|HOME|USER|LOGNAME|SHELL|TERM|LANG|TZ|TMPDIR|LD_LIBRARY_PATH)$|^LC_"
)
_hidden_words: set[str] = set()
_apptainer_image: str | None = None


def set_apptainer_image(path: str | None) -> None:
    """The image (a .sif) every ``apptainer`` wrap of this process runs in."""
    global _apptainer_image
    _apptainer_image = os.path.abspath(os.path.expanduser(path)) if path else None


def hide_from_agents(*words: str | None) -> None:
    """Drop from every agent environment the variables whose value contains one of ``words`` (the
    task, the problem, the experiment): the agent must discover the game, not read its name."""
    _hidden_words.update(word.lower() for word in words if word and len(word) >= 3)


def agent_environ(keep: Sequence[str] = ()) -> dict[str, str]:
    """The launcher's environment for a process that runs the agent or its code: without credential
    variables, except ``keep`` (what the agent's own backend authenticates with), and without the
    variables that could name the task (see hide_from_agents)."""
    return {
        name: value
        for name, value in os.environ.items()
        if name in keep
        or not (
            _SECRET_NAME.search(name)
            or _LAUNCH_NAME.search(name)
            or (
                not _ESSENTIAL_NAME.search(name)
                and any(word in value.lower() for word in _hidden_words)
            )
        )
    }


def detect() -> SandboxRuntime:
    """Pick the strongest sandbox actually available on this host."""
    if sys.platform == "darwin":
        return SandboxRuntime.SEATBELT if shutil.which("sandbox-exec") else SandboxRuntime.NONE
    if sys.platform.startswith("linux") and shutil.which("bwrap") and userns_ok():
        return SandboxRuntime.BWRAP
    return SandboxRuntime.NONE


def userns_ok() -> bool:
    """True iff unprivileged user namespaces work here (bwrap needs them).

    Public because a present ``bwrap`` is not a usable one: distributions such as
    Ubuntu 23.10+ ship AppArmor's ``kernel.apparmor_restrict_unprivileged_userns=1``,
    which makes ``detect()`` fall back to ``none``. Diagnostics report that reason
    instead of leaving "bwrap installed" and "sandbox: none" side by side.
    """
    try:
        result = subprocess.run(
            ["unshare", "-Urm", "true"], capture_output=True, timeout=5, check=False
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def resolve(runtime: SandboxRuntime) -> SandboxRuntime:
    """Resolve ``auto`` to a concrete backend; pass concrete values through."""
    return detect() if runtime is SandboxRuntime.AUTO else runtime


def _log_resolved(requested: SandboxRuntime, resolved: SandboxRuntime) -> None:
    """Record which backend a run actually got — the run is unconfined on ``none``.

    ``auto`` silently degrades to ``none`` on a host with no backend, so a run can be
    unsandboxed without asking for it. Log it (WARNING when unconfined, INFO otherwise)
    so the choice is visible in the run's log rather than assumed from the config.
    """
    if resolved is SandboxRuntime.NONE:
        auto = requested is SandboxRuntime.AUTO
        reason = "no backend detected on this host" if auto else "configured"
        logger.warning("sandbox: NOT confined (requested=%s, %s)", requested.value, reason)
    else:
        logger.info("sandbox: %s (requested=%s)", resolved.value, requested.value)


def make_wrapper(
    runtime: SandboxRuntime,
    *,
    workdir: str,
    allow_read: Sequence[str] = (),
    deny_egress: bool = False,
    deny_read: Sequence[str] = (),
    allow_write_prefixes: Sequence[str] = (),
    allow_rw: Sequence[str] = (),
    workdir_alias: str | None = None,
) -> Wrapper:
    """Return a pure ``argv -> argv`` wrapper that runs argv inside the sandbox.

    Deny-by-default on every backend: only the workdir, the interpreter, and ``allow_read``
    (the regact source + the loaded agent's own host dirs) are reachable; everything else —
    every copy of the game, sibling experiments — is absent. We never enumerate the game's
    locations; we allow what the agent needs and deny the rest. ``deny_read`` carves specific
    subtrees (the game engine/data packages) back out of the allowed interpreter prefix.
    ``allow_rw`` grants full access to extra paths — including connecting to unix sockets
    there, which is how bridged host services stay reachable when egress is denied.
    ``workdir_alias`` is the path at which bwrap mounts the workdir (other backends cannot move it).
    """
    resolved = resolve(runtime)
    _log_resolved(runtime, resolved)

    def wrap(argv: Argv) -> Argv:
        wrapped = wrap_argv(
            resolved,
            argv,
            workdir=workdir,
            allow_read=allow_read,
            deny_egress=deny_egress,
            deny_read=deny_read,
            allow_write_prefixes=allow_write_prefixes,
            allow_rw=allow_rw,
            workdir_alias=workdir_alias,
        )
        return _hidden_bwrap_args(wrapped) if resolved is SandboxRuntime.BWRAP else wrapped

    return wrap


def _hidden_bwrap_args(cmd: Argv) -> Argv:
    """Run bwrap with its arguments read from a file descriptor. bwrap is PID 1 of the sandbox, so
    any agent running ``ps`` reads its command line, which holds the workdir's host path (the
    experiment and the task); through ``--args`` it shows only ``bwrap --args 3 -- <command>``.
    The file is deleted once open, before bwrap starts."""
    split = cmd.index("--")
    fd, path = tempfile.mkstemp(prefix="regact-bwrap-")
    with os.fdopen(fd, "w") as handle:
        handle.write("".join(arg + "\0" for arg in cmd[1:split]))
    script = 'f=$1; shift; exec 3<"$f" && rm -f -- "$f" && exec bwrap --args 3 "$@"'
    return ["/bin/sh", "-c", script, "sh", path, *cmd[split:]]


def renames_into(root: str, directory: str) -> bool:
    """Whether a directory under ``root`` can be renamed into ``directory``. Tried, not inferred
    from ``st_dev``: two bind mounts of one filesystem share it yet refuse a rename between them
    (Grid'5000 workers mount ``experiments/`` and ``~/.regact`` separately)."""
    try:
        os.makedirs(root, exist_ok=True)
        probe = tempfile.mkdtemp(prefix=".probe-", dir=root)
    except OSError:
        return False
    target = os.path.join(directory, os.path.basename(probe))
    try:
        os.rename(probe, target)
    except OSError:
        os.rmdir(probe)
        return False
    os.rmdir(target)
    return True


@contextlib.contextmanager
def neutral_workdir(workdir: str, root: str | None) -> Iterator[None]:
    """Keep the workdir's files under ``root`` at a random name while the task runs, ``workdir``
    being a symlink to them, and move them back after. bwrap mounts the resolved path, and the
    agent can read a mount's source in ``/proc/self/mountinfo``: the task's own path names the
    experiment, the model and the task. ``root`` should allow a rename into the task's folder
    (``renames_into``); the files are copied otherwise. ``None`` leaves the workdir in place."""
    if root is None:
        yield
        return
    if os.path.islink(workdir):  # a launch that ended before moving the files back
        real = os.path.realpath(workdir)
        if not os.path.isdir(real):
            raise FileNotFoundError(f"{workdir} links to {real}, which is gone")
    else:
        os.makedirs(root, exist_ok=True)
        real = os.path.join(root, uuid.uuid4().hex)
        if os.path.isdir(workdir):
            shutil.move(workdir, real)
        else:
            os.makedirs(os.path.dirname(workdir), exist_ok=True)
            os.mkdir(real)
        os.symlink(real, workdir)
    try:
        yield
    finally:
        os.unlink(workdir)
        shutil.move(real, workdir)


def wrap_argv(
    runtime: SandboxRuntime,
    argv: Sequence[str],
    *,
    workdir: str,
    allow_read: Sequence[str] = (),
    deny_egress: bool = False,
    deny_read: Sequence[str] = (),
    allow_write_prefixes: Sequence[str] = (),
    allow_rw: Sequence[str] = (),
    workdir_alias: str | None = None,
) -> Argv:
    """Prepend the per-platform launcher so ``argv`` runs inside the sandbox (deny-by-default)."""
    resolved = resolve(runtime)
    if resolved is SandboxRuntime.NONE:
        return list(argv)
    if resolved is SandboxRuntime.SEATBELT:
        return _seatbelt(
            argv, workdir, allow_read, deny_egress, deny_read, allow_write_prefixes, allow_rw
        )
    if resolved is SandboxRuntime.BWRAP:
        return _bwrap(argv, workdir, allow_read, deny_egress, deny_read, allow_rw, workdir_alias)
    if resolved is SandboxRuntime.APPTAINER:
        return _apptainer(
            argv, workdir, allow_read, deny_egress, deny_read, allow_rw, workdir_alias
        )
    return list(argv)


def cpu_cap_prefix(max_cpus: int | None, key: str) -> Argv:
    """An argv prefix pinning a process tree to at most ``max_cpus`` of the cores this process may
    use (a Slurm allocation included), or ``[]`` when no cap applies or ``taskset`` is missing.

    ``key`` picks where the window of cores starts, so concurrent runs spread over the machine.
    """
    if max_cpus is None or not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        return []
    cores = sorted(os.sched_getaffinity(0))
    if int(max_cpus) >= len(cores):
        return []
    start = zlib.crc32(key.encode()) % len(cores)
    chosen = sorted(cores[(start + i) % len(cores)] for i in range(int(max_cpus)))
    return ["taskset", "-c", ",".join(map(str, chosen))]


def symlink_chain_dirs(path: str) -> list[str]:
    """Parent dirs of every hop of ``path``'s symlink chain, unresolved.

    Binding only the final realpath is not enough for execvp: a chain like
    ``venv/bin/python -> <module alias>/bin/python -> <install tree>/bin/python``
    dies inside the namespace when the intermediate alias dir was never bound
    (typical on HPC, where module trees alias padded Spack paths).
    """
    dirs: list[str] = []
    current = path
    for _ in range(40):  # cycle guard
        if not os.path.islink(current):
            break
        target = os.readlink(current)
        current = os.path.normpath(os.path.join(os.path.dirname(current), target))
        dirs.append(os.path.dirname(current))
    return dirs


def interpreter_chain_prefixes(executable: str) -> list[str]:
    """Chain-hop dirs of ``executable``, each ``<prefix>/bin`` lifted to ``<prefix>``.

    The dynamic loader resolves RPATH (``$ORIGIN/../lib``) against the hop path it
    executed through, so binding a hop's ``bin`` alone leaves the sibling ``lib``
    tree missing inside the namespace.
    """
    return sorted(
        {
            os.path.dirname(d) if os.path.basename(d) == "bin" else d
            for d in symlink_chain_dirs(executable)
        }
    )


def _parse_ldd_lib_paths(output: str) -> set[str]:
    """Resolved library paths from ``ldd`` output (``name => /path (addr)`` lines)."""
    paths: set[str] = set()
    for line in output.splitlines():
        if " => " not in line:
            continue
        target = line.split(" => ", 1)[1].strip()
        if not target.startswith("/"):
            continue  # "not found" and vdso-style entries
        paths.add(target.split(" (", 1)[0].strip())
    return paths


@functools.lru_cache(maxsize=1)
def _interpreter_lib_dirs() -> tuple[str, ...]:
    """Dirs of every shared library the interpreter and its stdlib extensions load.

    A relocated interpreter (HPC module/Spack trees) resolves its RPATH to lib dirs
    scattered across many install prefixes; each must exist inside the namespace or
    startup dies on the first missing ``.so``. ``ldd`` yields the transitive closure
    up front instead of one ENOENT round-trip per library. Host dirs already in the
    system allowlist are skipped; empty where ``ldd`` is absent (macOS).
    """
    if shutil.which("ldd") is None:
        return ()
    targets = [os.path.realpath(sys.executable)]
    targets += glob.glob(
        os.path.join(os.path.realpath(sys.base_prefix), "lib", "python*", "lib-dynload", "*.so")
    )
    try:
        proc = subprocess.run(["ldd", *targets], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ()
    dirs: set[str] = set()
    for path in _parse_ldd_lib_paths(proc.stdout):
        for candidate in (os.path.normpath(path), os.path.realpath(path)):
            parent = os.path.dirname(candidate)
            if not parent.startswith(("/usr/", "/lib", "/bin", "/sbin", "/etc")):
                dirs.add(parent)
    return tuple(sorted(dirs))


def _python_prefixes() -> list[str]:
    """The interpreter dirs the agent always needs to start Python at all."""
    return sorted(
        {
            os.path.realpath(sys.prefix),
            os.path.realpath(sys.base_prefix),
            *interpreter_chain_prefixes(sys.executable),
            *_interpreter_lib_dirs(),
        }
    )


def _sbpl_target(path: str) -> str:
    """An SBPL path target: ``subpath`` for a directory, ``literal`` for a file."""
    return f'(subpath "{path}")' if os.path.isdir(path) else f'(literal "{path}")'


def _seatbelt(
    argv: Sequence[str],
    workdir: str,
    allow_read: Sequence[str],
    deny_egress: bool,
    deny_read: Sequence[str] = (),
    allow_write_prefixes: Sequence[str] = (),
    allow_rw: Sequence[str] = (),
) -> Argv:
    """macOS: deny-by-default; allow only the system layer, interpreter, and ``allow_read``.

    File *metadata* (stat) is allowed anywhere (harmless — it reveals only that a path
    exists, not its contents — and avoids chasing non-fatal stat denials); file-read *data*
    is allowed only on the system layer + interpreter + ``allow_read``. The workdir, /dev and
    the user cache dir are read-write. Everything else — the game (wherever its many copies
    live), sibling experiments, the shared temp dir — is absent. The agent's scratch is kept
    in its workdir via ``TMPDIR`` (set by the orchestrator).

    NOTE: codex (Node) and CPython run fine here, and so does ``claude.exe`` (a Bun binary).
    Bun additionally reads the ICU timezone DB and a POSIX shm region at startup and *SIGTRAPs*
    (not a graceful error) if either is denied, so the profile allows both below. Subscription
    auth keeps its token in the macOS Keychain, so claude's ``host_read_paths`` add
    ``~/Library/Keychains`` (API-key mode via ``ANTHROPIC_API_KEY`` needs neither). Verified on
    macOS: claude runs a real authed turn fully confined, and a read outside the allowlist stays
    denied (R2).
    """
    home = os.path.expanduser("~")
    system_ro = (
        "/usr",
        "/bin",
        "/sbin",
        "/System",
        "/Library",
        "/private/var/db/dyld",
        "/private/etc",
        "/opt",
        "/private/var/db/timezone",
    )
    read_only = [*_python_prefixes(), *(d for d in system_ro if os.path.exists(d))]
    read_write = [os.path.realpath(workdir), "/dev", os.path.join(home, "Library/Caches")]
    read_write += [os.path.realpath(p) for p in allow_read]
    read_write += [os.path.realpath(p) for p in allow_rw]
    rules = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow file-read-metadata)",
        "(allow ipc-posix-shm*)",
        '(allow file-read* (literal "/") ' + " ".join(_sbpl_target(p) for p in read_only) + ")",
        "(allow file* " + " ".join(_sbpl_target(p) for p in read_write) + ")",
    ]
    for prefix in allow_write_prefixes:
        # Files whose leaf name is random per call (e.g. Claude Code's /tmp/claude-<rand>-cwd);
        # a subpath rule can't name them, so allow the prefix. Prefixes must be plain paths.
        rules.append(f'(allow file* (regex #"^{prefix}"))')
    if deny_read:  # carve the game packages back out of the allowed venv (last match wins)
        targets = " ".join(_sbpl_target(os.path.realpath(p)) for p in deny_read)
        rules.append(f"(deny file-read* {targets})")
    if deny_egress:  # keep loopback (env server + local LLM), block external
        rules.append('(allow network* (local ip "localhost:*") (remote ip "localhost:*"))')
        # The loopback-ip filter above excludes unix sockets, so sockets in an
        # ``allow_rw`` path need their own connect rule to stay reachable.
        for path in (os.path.realpath(p) for p in allow_rw):
            rules.append(f"(allow network-outbound (remote unix-socket {_sbpl_target(path)}))")
    else:
        rules.append("(allow network*)")
    return ["sandbox-exec", "-p", "".join(rules), *argv]


def _bwrap(
    argv: Sequence[str],
    workdir: str,
    allow_read: Sequence[str],
    deny_egress: bool,
    deny_read: Sequence[str] = (),
    allow_rw: Sequence[str] = (),
    workdir_alias: str | None = None,
) -> Argv:
    """Linux: a mount namespace that contains ONLY the allowlist (deny-default).

    The games/repo are simply never bound, so they are absent from the agent's
    filesystem — an allowlist by construction, not a blocklist of techniques.
    """
    wd = os.path.realpath(workdir)
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-uts",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for system_dir in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"):
        if os.path.isdir(system_dir):
            cmd += ["--ro-bind", system_dir, system_dir]
    for path in _python_prefixes():
        if os.path.isdir(path):
            cmd += ["--ro-bind", path, path]
    # Keep symlink aliases intact on the destination side.  ``executable_paths``
    # deliberately includes every unresolved hop (for example Codex's
    # ``standalone/current/bin``); realpath-ing those here collapses all hops to the
    # versioned install dir and leaves the PATH entry's symlink dangling inside the
    # namespace.  Make relative inputs absolute without resolving symlinks instead.
    for path in (os.path.abspath(os.path.expanduser(p)) for p in allow_read):
        cmd += ["--ro-bind-try", path, path]
    inside = workdir_alias or wd
    cmd += ["--bind", wd, inside, "--chdir", inside]
    for path in (os.path.realpath(p) for p in allow_rw):
        cmd += ["--bind", path, path]
    for path in (os.path.realpath(p) for p in deny_read):
        if os.path.isdir(path):
            cmd += ["--tmpfs", path]
    if deny_egress:
        # A fresh network namespace: only a private loopback exists, so every host
        # route (including the host's own 127.0.0.1) is gone by construction.
        # Sanctioned services come back through socket files in ``allow_rw``
        # (see :mod:`regact.security.netbridge`).
        cmd += ["--unshare-net"]
    cmd += ["--", *argv]
    return cmd


# PATH, HOME and LD_LIBRARY_PATH do not cross into an Apptainer container (it sets its own), so the
# host side passes them under other names and the container side restores them.
_CARRIED = ("PATH", "HOME", "LD_LIBRARY_PATH")
_CARRY_OUT = (
    "export "
    + " ".join(f'REGACT_SANDBOX_{name}="${{{name}-}}"' for name in _CARRIED)
    + '; exec "$@"'
)
_CARRY_IN = (
    "".join(
        f'if [ -n "$REGACT_SANDBOX_{name}" ]; then export {name}="$REGACT_SANDBOX_{name}"; fi; '
        for name in _CARRIED
    )
    + "unset "
    + " ".join(f"REGACT_SANDBOX_{name}" for name in _CARRIED)
    + '; exec "$@"'
)


@functools.lru_cache(maxsize=1)
def _empty_dir() -> str:
    """A read-only empty directory, bound over the paths a container must not show."""
    path = tempfile.mkdtemp(prefix="regact-empty-")
    os.chmod(path, 0o555)
    return path


def _apptainer(
    argv: Sequence[str],
    workdir: str,
    allow_read: Sequence[str],
    deny_egress: bool,
    deny_read: Sequence[str] = (),
    allow_rw: Sequence[str] = (),
    workdir_alias: str | None = None,
) -> Argv:
    """Linux without user namespaces: bwrap's allowlist, bound into an Apptainer container.

    The image provides the system layer, so no host system directory is bound. ``--contain``
    leaves ``/tmp`` and the home empty, and ``--no-mount`` drops the site's configured bind paths
    (the project and scratch filesystems, which hold every other run). Without a network namespace
    (``deny_egress`` false) the container shares the host's network, loopback included.
    """
    if _apptainer_image is None:
        raise RuntimeError("sandbox_opts.backend=apptainer needs sandbox_opts.apptainer_image")
    executable = shutil.which("apptainer") or shutil.which("singularity") or "apptainer"
    wd = os.path.realpath(workdir)
    inside = workdir_alias or wd
    binds = [(path, path, "ro") for path in ("/etc/hosts",) if os.path.exists(path)]
    binds += [(path, path, "ro") for path in _python_prefixes() if os.path.isdir(path)]
    # Unresolved, as in _bwrap: a PATH entry may be a symlink hop that must exist inside.
    binds += [
        (path, path, "ro")
        for path in (os.path.abspath(os.path.expanduser(p)) for p in allow_read)
        if os.path.exists(path)
    ]
    binds.append((wd, inside, "rw"))
    binds += [(path, path, "rw") for path in (os.path.realpath(p) for p in allow_rw)]
    denied = sorted({os.path.realpath(p) for p in deny_read if os.path.isdir(p)})
    # A path inside another denied one is already hidden, and binding over it would make Apptainer
    # mkdir its mount point inside the read-only empty dir (regact.problems holds grid_games).
    denied = [p for p in denied if not any(p.startswith(q + os.sep) for q in denied)]
    binds += [(_empty_dir(), path, "ro") for path in denied]
    cmd = [executable, "exec", "--contain", "--pid", "--ipc"]
    cmd += ["--no-mount", "hostfs,bind-paths,cwd"]
    for source, target, mode in dict.fromkeys(binds):
        cmd += ["--bind", f"{source}:{target}:{mode}"]
    cmd += ["--pwd", inside]
    if deny_egress:
        cmd += ["--net", "--network", "none"]
    cmd += [_apptainer_image, "/bin/sh", "-c", _CARRY_IN, "sh", *argv]
    return ["/bin/sh", "-c", _CARRY_OUT, "sh", *cmd]
