"""Run one task end-to-end: the session builder.

Ties every layer together for a single game: build the env session + server,
front it over the right transport, bootstrap the agent's workdir, wire the
selected protocol's tools/hooks, build its prompt, drive the
keep-alive loop, and write the canonical artifacts under ``output_dir``.

The function stays short; each responsibility is a small helper. The entry
points (Block 9.3) build a problem from config and call this per task via the
Scheduler.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, cast
from urllib.parse import urlparse

from regact.agent.base import CodeAgent, build_agent
from regact.agent.capabilities import uses_control_cli
from regact.agent.events import SystemPrompt, UserMessage
from regact.config.schema import (
    AgentConfig,
    AgentName,
    Lifecycle,
    LimitsConfig,
    RunConfig,
    redacted_config_dict,
)
from regact.env.lifecycle import EnvLifecyclePolicy, MultiInstancePolicy, SingleInstancePolicy
from regact.env.server import AGENT_GAME_ID, EnvServer
from regact.env.session import EnvSession
from regact.features.base import FeatureContext
from regact.obs.errors import LogComponent
from regact.obs.logger import RunLogger
from regact.obs.transcript import TranscriptWriter
from regact.orchestration.env_transport import EnvConnection, serve_env
from regact.orchestration.loop import run_session
from regact.orchestration.signals import StopSignal
from regact.problems.base import BaseProblem, all_secret_modules
from regact.prompt.builder import PromptBuilder
from regact.protocols.base import ExperimentProtocol, ProtocolContext
from regact.protocols.registry import build_protocol
from regact.security.egress_proxy import EgressProxy
from regact.security.netbridge import LoopbackMirror
from regact.security.processes import (
    MARK_VAR,
    AgentProcess,
    AgentProcesses,
    watch_agent_processes,
)
from regact.security.runtime import (
    AGENT_WORKDIR,
    SandboxRuntime,
    Wrapper,
    cpu_cap_prefix,
    hide_from_agents,
    make_wrapper,
    neutral_workdir,
    renames_into,
    resolve,
)
from regact.session.state import ExperimentState
from regact.tools.base import LoggingTool, Tool
from regact.workspace.bootstrap import Workspace

_DEFAULT_MAX_CPUS = 16  # high: only a runaway parallel search reaches it


def _warmup_problem(problem: BaseProblem) -> None:
    """Import the game lib off the agent's critical path (best-effort, runs in a bg thread)."""
    try:
        problem.warmup()
    except Exception as exc:  # best-effort; the real error, if any, surfaces at make_env
        logging.getLogger(__name__).debug("problem warmup failed: %s", exc)


def _regact_src_dir() -> str:
    """Absolute path of the dir containing the ``regact`` package (for subprocess imports)."""
    import regact

    return os.path.dirname(os.path.dirname(os.path.abspath(regact.__file__)))


def _agent_regact_read_paths(src_dir: str) -> list[str]:
    """The regact source the agent's namespace needs. Two things import in-namespace: the env client
    the workdir uses (framework.make_env -> regact.envclient.client/obs) and the netbridge launcher,
    run as python -m regact.security.netbridge INSIDE the namespace to relay the loopback bridge.
    Binding just these - not all of src - keeps scoring (regact.controllers) and the sandbox policy
    (regact.security.runtime) out of the agent's filesystem; the eval subprocess uses a separate
    wrapper with full src. Closure pinned by test_sandbox.py; add a module here, not all of src."""
    regact_pkg = os.path.join(src_dir, "regact")
    security = os.path.join(regact_pkg, "security")
    return [
        os.path.join(regact_pkg, "__init__.py"),
        os.path.join(regact_pkg, "envclient"),
        os.path.join(security, "__init__.py"),  # netbridge relay launcher runs in the namespace
        os.path.join(security, "netbridge.py"),
    ]


def _agent_env(agent_workdir: str, src_dir: str, agent_tmp: str, mark: str) -> dict[str, str]:
    """What every backend's agent process gets on top of the launcher's environment; ``mark``
    finds the processes it starts (see regact.security.processes)."""
    # 'python' on the agent's PATH is the interpreter that runs regact (has httpx +
    # regact); system python3 has neither, so the agent's 'python foo.py' used to die on
    # import. sys.executable's dir works on every install (venv, HPC module, cluster) and is
    # already bound (under sys.prefix).
    agent_bin = os.path.dirname(sys.executable)
    # workdir first so ``import framework`` (and code_library) resolves no matter
    # which directory the agent runs a script from - Python only puts the script's
    # own dir on sys.path, so ``python code_library/probe.py`` otherwise can't see
    # the root-level framework/ package.
    return {
        "PATH": os.pathsep.join([agent_bin, os.environ.get("PATH", "")]),
        "PYTHONPATH": os.pathsep.join([agent_workdir, src_dir]),
        "TMPDIR": agent_tmp,
        "TMPPREFIX": os.path.join(agent_tmp, "zsh"),  # zsh's here-documents ignore TMPDIR
        MARK_VAR: mark,
    }


def _memory_kill_logger(
    logger: RunLogger, cap_mb: int | None
) -> Callable[[AgentProcess, int], None]:
    def report(process: AgentProcess, total: int) -> None:
        logger.log(
            LogComponent.ORCHESTRATOR,
            "WARNING",
            "agent_memory_kill",
            pid=process.pid,
            memory_mb=process.memory_bytes // 2**20,
            total_mb=total // 2**20,
            cap_mb=cap_mb,
            command=process.command[:200],
        )

    return report


@functools.cache  # resolving the installed distributions takes ~0.3 s, and every worker needs it
def _secret_module_paths(modules: tuple[str, ...]) -> tuple[str, ...]:
    """On-disk dirs of the game packages (engine/data lib) and of their installed metadata
    (``*.dist-info``, which ``pip list`` would show), to hide from the sandbox.

    Resolved via ``find_spec`` (no import) so a package the host lacks is just skipped.
    """
    import glob
    import importlib.metadata
    import importlib.util

    distributions = importlib.metadata.packages_distributions()
    paths: list[str] = []
    for module in modules:
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            continue
        if spec is None:
            continue
        if spec.submodule_search_locations:
            paths.extend(spec.submodule_search_locations)
        elif spec.origin and spec.origin not in ("built-in", "frozen"):
            paths.append(os.path.dirname(spec.origin))
        if "." not in module and paths:
            site = os.path.dirname(os.path.realpath(paths[-1]))
            for dist in distributions.get(module, []):
                name = dist.replace("-", "_").replace(".", "_")
                paths.extend(glob.glob(os.path.join(site, f"{name}-*.dist-info")))
    return tuple(os.path.realpath(p) for p in paths)


def _loopback_port(url: str | None) -> int | None:
    """The TCP port of ``url`` when it targets the local host, else ``None``."""
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    return parsed.port or (443 if parsed.scheme == "https" else 80)


def _mirror_sockets(mirror: LoopbackMirror | None, ports: Sequence[int]) -> list[str]:
    """The socket files a wrap must expose for ``ports`` (empty without a mirror)."""
    if mirror is None:
        return []
    return [mirror.socket_path(port) for port in ports]


def _cpu_capped(wrapper: Wrapper, config: RunConfig, key: str) -> Wrapper:
    """Compose ``wrapper`` with ``sandbox_opts.max_cpus`` (default 16; null = no cap): the agent's
    whole process tree runs on at most that many cores, whatever the host has."""
    prefix = cpu_cap_prefix(config.sandbox_opts.get("max_cpus", _DEFAULT_MAX_CPUS), key)
    return (lambda argv: [*prefix, *wrapper(argv)]) if prefix else wrapper


def _bridged(wrapper: Wrapper, mirror: LoopbackMirror | None, ports: Sequence[int]) -> Wrapper:
    """Compose ``wrapper`` with the in-sandbox bridge launcher for ``ports``."""
    if mirror is None or not ports:
        return wrapper
    prefix = mirror.argv_prefix(ports)
    return lambda argv: wrapper([*prefix, *argv])


def _as_int(value: Any) -> int | None:
    """Coerce a config value to int (Hydra/env interpolation can yield a str); None if it can't."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _seed_alan_iteration_budget(agent: AgentConfig, limits: LimitsConfig) -> None:
    """limits.max_tool_calls Layer 2: on the alan path, seed alancode's inner cap
    (``max_iterations_per_turn``) from the tool-call budget so a single ``query()`` yields near it,
    rather than running to walltime. The loop's ``_decide_stop`` stays the hard cap across turns;
    this only bounds one invocation (iterations ~= tool calls). An explicit override wins."""
    if agent.name is AgentName.ALAN and limits.max_tool_calls is not None:
        agent.args.setdefault("max_iterations_per_turn", limits.max_tool_calls)


def _requested_runtime(config: RunConfig) -> SandboxRuntime:
    """The runtime to hand the security layer: auto-detect when confined, unless
    ``sandbox_opts.backend`` forces one; ``NONE`` when unconfined."""
    if not config.sandbox:
        return SandboxRuntime.NONE
    backend = config.sandbox_opts.get("backend")
    return SandboxRuntime(backend) if backend else SandboxRuntime.AUTO


def _neutral_workdir_root(config: RunConfig, output_dir: str) -> str | None:
    """Where the workdir's files live while the task runs under bwrap (see neutral_workdir): the
    first of ``~/.regact/workdirs`` and ``<output_root>/.workdirs`` that renames into the task's
    folder."""
    for root in (
        os.path.expanduser("~/.regact/workdirs"),
        os.path.join(os.path.abspath(config.output_root), ".workdirs"),
    ):
        if renames_into(root, output_dir):
            return root
    logging.getLogger(__name__).warning(
        "no workdir root on the filesystem of %s: the agent can read its path in mountinfo",
        output_dir,
    )
    return None


@contextlib.asynccontextmanager
async def _in_neutral_workdir(workdir: str, root: str | None) -> AsyncIterator[None]:
    with neutral_workdir(workdir, root):
        yield


def _network_isolation(config: RunConfig) -> bool:
    """Whether to isolate the agent's network: a fresh net namespace (deny_egress ->
    ``--unshare-net``) + the loopback netbridge + the egress proxy. On by default under sandbox.

    ``sandbox_opts.network_isolation=false`` turns it OFF: the FILESYSTEM anti-cheat
    (``deny_read`` on the game engine + ``regact.problems``) stays, but the agent shares the host
    net namespace and reaches the env server on ``127.0.0.1`` directly (no bridge). SAFE ONLY
    where egress is impossible or acceptable (e.g. an offline HPC compute node) - it removes the
    egress block, so on a routable host the agent could exfiltrate or fetch answers.
    """
    return config.sandbox and bool(config.sandbox_opts.get("network_isolation", True))


def _lifecycle_policy(lifecycle: Lifecycle) -> EnvLifecyclePolicy:
    if lifecycle is Lifecycle.SINGLE_INSTANCE:
        return SingleInstancePolicy()
    return MultiInstancePolicy()


_RESUME_MESSAGE = (
    "This task was interrupted and has now been resumed. Your working directory, the recorded "
    "data and the game's position are as you left them. A command that was running when the "
    "interruption happened did not complete, and scripts you had left running were stopped."
)
_ADDRESS_MOVED = (
    "The framework's server moved from http://127.0.0.1:{old} to http://127.0.0.1:{new}: the "
    "files under framework/ use the new address, but scripts of yours that copied the old one "
    "must be updated."
)
_TAKE_OVER_MESSAGE = (
    "You are taking over a task that another agent session started and that was interrupted. "
    "That session's conversation is lost; its files in your working directory and the recorded "
    "data are intact, and the game is at the position it reached. {calls} tool calls and about "
    "{minutes} minutes of the budget are already spent. Start by reading the files in the "
    "working directory. {notice}"
)
_EXTEND_MESSAGE = (
    "The task goes on: {change}. Your working directory, the recorded data and the game's "
    "position are as you left them."
)
_TAKE_OVER_EXTENDED_MESSAGE = (
    "You are taking over a task that another agent session started under smaller limits, and that "
    "now goes on: {change}. That session's conversation is lost; its files in your working "
    "directory and the recorded data are intact, and the game is at the position it reached. "
    "{calls} tool calls and about {minutes} minutes of the budget are already spent. Start by "
    "reading the files in the working directory. {notice}"
)
# Launch settings a resume may change; anything else must equal the task's config.json.
_RESUME_MAY_CHANGE = frozenset(
    {
        "limits",
        "launch",
        "resume",
        "resume_any_version",
        "resume_fresh_agent",
        "extend",
        "output_root",
        "experiment_name",
        "parallel_workers",
        "n_attempts_per_task",
    }
)
# Where the model is served, not which model: a resumed run may reach it on another port.
_RESUME_MAY_CHANGE_AGENT = ("base_url", "api_key")


def _extension_change(before: int | None, config: RunConfig) -> str:
    """What an extension changed, for the agent: the level cap, never the budget (a plain run is
    not told its budget either)."""
    cap = config.problem.kwargs.get("max_levels")
    if cap == before:
        return "its limits are raised"
    until = "its last level" if cap is None else f"level {cap}"
    return f"the game no longer stops after level {before} but continues to {until}"


def _latest_launch_config(output_dir: str, resumes: int) -> dict[str, Any] | None:
    """The config the task's latest launch recorded (config.resumeN.json), None before a resume."""
    path = os.path.join(output_dir, f"config.resume{resumes}.json")
    if resumes == 0 or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return cast(dict[str, Any], json.load(handle))


def _address_notice(previous_port: int | None, port: int | None) -> str:
    """For a resumed agent whose env server could not get its previous port back."""
    if previous_port and port and previous_port != port:
        return " " + _ADDRESS_MOVED.format(old=previous_port, new=port)
    return ""


def _build_server(
    config: RunConfig,
    problem: BaseProblem,
    task_name: str,
    *,
    protocol: ExperimentProtocol,
    workdir: str,
    output_dir: str,
) -> EnvServer:
    """Register the task's :class:`EnvSession` (renderer + lifecycle + milestones +
    the selected protocol's trusted env wrappers)."""
    ctx = FeatureContext(
        problem_name=problem.name, task_name=task_name, workdir=workdir, output_dir=output_dir
    )
    wrappers = protocol.env_wrappers(ctx)
    session = EnvSession(
        make_native=lambda: problem.make_env(task_name),
        key=task_name,
        renderer=problem.obs_renderer(task_name, mode=config.problem.obs_mode),
        lifecycle=_lifecycle_policy(config.problem.lifecycle),
        milestone_detector=problem.milestone_detector(task_name),
        step_budget=config.limits.max_actions_per_episode,
        wrappers=wrappers,
    )
    server = EnvServer()
    server.register(task_name, session)
    protocol.configure_environment(server, session, ctx, problem)
    return server


def _bootstrap_workdir(
    config: RunConfig,
    problem: BaseProblem,
    task_name: str,
    *,
    workdir: str,
    conn: EnvConnection,
    protocol: ExperimentProtocol,
    keep_agent_files: bool = False,
) -> None:
    Workspace(workdir, keep_agent_files=keep_agent_files).bootstrap(
        [],
        templates=protocol.templates,
        expose_environment=protocol.exposes_environment,
        command_script=protocol.command_script,
        problem_name=problem.name,
        task_name=task_name,
        env_base_url=conn.base_url,
        game_id=AGENT_GAME_ID,
        lifecycle=config.problem.lifecycle,
        helper_templates=problem.helper_templates(
            task_name,
            info_mode=config.problem.info_mode,
            **({"direct_interaction": False} if not protocol.exposes_environment else {}),
        )
        if protocol.problem_helpers
        else [],
    )


async def run_task(
    config: RunConfig,
    problem: BaseProblem,
    task_name: str,
    *,
    output_dir: str,
    agent: CodeAgent | None = None,
    stop: StopSignal | None = None,
) -> str:
    """Drive ``task_name`` to completion; return the loop's exit reason.

    ``agent`` is injectable (tests pass a scripted agent); by default it is built
    from ``config.agent``.
    """
    requested_runtime = _requested_runtime(config)
    if config.sandbox and resolve(requested_runtime) is SandboxRuntime.NONE:
        raise RuntimeError(
            "sandbox=true but no sandbox backend is usable on this host; "
            "enable one (bwrap on Linux, seatbelt on macOS) or set sandbox=false"
        )
    # Warm the game library NOW, in the background, so its heavy first import (gym/minigrid
    # over Lustre on a shared HPC node) overlaps agent boot instead of blocking the agent's
    # first make_env into an EnvClient ReadTimeout. Module imports are process-global, so the
    # env server thread finds it cached.
    threading.Thread(
        target=_warmup_problem, args=(problem,), daemon=True, name="env-warmup"
    ).start()

    protocol = build_protocol(config)
    protocol.validate()
    workdir = os.path.join(output_dir, "workdir")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    state_path = os.path.join(logs_dir, "experiment_state.json")
    previous = (
        ExperimentState.load(state_path)
        if config.resume is not None and os.path.exists(state_path)
        else None
    )
    # The end this launch continues past, when it extends a finished task (config.extend).
    extended_from = (
        previous.exit_reason
        if previous is not None and config.extend and previous.extendable()
        else None
    )
    if previous is not None:
        if not previous.resumable() and extended_from is None:
            return str(previous.exit_reason)  # finished in the earlier launch
        if not protocol.resumable:
            raise RuntimeError(f"protocol {protocol.name} cannot resume a task")
        if previous.agent_resume is None and previous.turn > 0 and not config.resume_fresh_agent:
            raise RuntimeError(
                f"{output_dir}: the agent's conversation was not kept, so this task cannot be "
                "resumed; run it again from scratch, or pass resume_fresh_agent=true to continue "
                "it with a new agent"
            )
    # Before config.json is written, so the artifact records the inner cap the run used.
    _seed_alan_iteration_budget(config.agent, config.limits)
    recorded = json.loads(json.dumps(redacted_config_dict(config), default=str))
    config_name = "config.json"
    if previous is not None:
        # config.json stays the record of what the task started with; the latest launch's record
        # holds the level cap it reached.
        with open(os.path.join(output_dir, "config.json"), encoding="utf-8") as handle:
            original = json.load(handle)
        latest = _latest_launch_config(output_dir, len(previous.resumed_at)) or original
        cap_before = latest["problem"]["kwargs"].get("max_levels")
        cap = config.problem.kwargs.get("max_levels")
        if cap != cap_before:
            if not config.extend:
                raise RuntimeError(
                    f"{output_dir}: problem.kwargs.max_levels differs from the task's "
                    f"({cap} vs {cap_before}); pass extend=true to raise it"
                )
            if cap is not None and (cap_before is None or cap < cap_before):
                raise RuntimeError(
                    f"{output_dir}: extend=true only raises max_levels ({cap_before} -> {cap})"
                )
            if not protocol.extendable:
                raise RuntimeError(f"protocol {protocol.name} cannot raise a task's level cap")

        def identity(cfg: dict[str, Any], key: str) -> Any:
            value = cfg.get(key)
            if key == "agent" and isinstance(value, dict):
                return {k: v for k, v in value.items() if k not in _RESUME_MAY_CHANGE_AGENT}
            if key == "problem" and isinstance(value, dict):
                kwargs = {k: v for k, v in value.get("kwargs", {}).items() if k != "max_levels"}
                return {**value, "kwargs": kwargs}
            return value

        changed = [
            key
            for key in sorted(set(original) | set(recorded))
            if key not in _RESUME_MAY_CHANGE and identity(original, key) != identity(recorded, key)
        ]
        if changed:
            raise RuntimeError(
                f"{output_dir}: resume with a different experiment ({', '.join(changed)} "
                "differ from the task's config.json)"
            )
        config_name = f"config.resume{len(previous.resumed_at) + 1}.json"
    with open(os.path.join(output_dir, config_name), "w", encoding="utf-8") as handle:
        json.dump(recorded, handle, indent=2)

    server = _build_server(
        config, problem, task_name, protocol=protocol, workdir=workdir, output_dir=output_dir
    )
    in_process = config.agent.name is AgentName.SCRIPTED

    previous_port = previous.env_port if previous is not None else None
    bwrap = resolve(requested_runtime) is SandboxRuntime.BWRAP
    async with (
        _in_neutral_workdir(workdir, _neutral_workdir_root(config, output_dir) if bwrap else None),
        protocol,
        serve_env(server, task_name, in_process=in_process, port=previous_port) as conn,
    ):
        resuming = previous is not None
        with (
            TranscriptWriter(
                os.path.join(logs_dir, "transcript.jsonl"), append=resuming
            ) as transcript,
            RunLogger(logs_dir, task=task_name, console=True, append=resuming) as logger,
        ):
            _bootstrap_workdir(
                config,
                problem,
                task_name,
                workdir=workdir,
                conn=conn,
                protocol=protocol,
                keep_agent_files=resuming,
            )

            experiment = previous or ExperimentState(
                problem_name=problem.name,
                task_name=task_name,
                problem_kwargs=dict(config.problem.kwargs),
                base_url=config.agent.base_url,
                context_window=_as_int(config.agent.args.get("context_window")),
                context_window_source=(
                    "config" if config.agent.args.get("context_window") is not None else None
                ),
            )
            experiment.env_port = None if in_process else _loopback_port(conn.base_url)
            if extended_from is not None:
                experiment.extensions.append(
                    {
                        "at": time.time(),
                        "ended": extended_from,
                        "tool_calls": experiment.tool_calls_total,
                        "env_moves": experiment.env_moves,
                        "duration_s": experiment.duration_s,
                        "main_metrics": experiment.main_metrics,
                        "max_levels": [
                            experiment.problem_kwargs.get("max_levels"),
                            config.problem.kwargs.get("max_levels"),
                        ],
                        "max_tool_calls": config.limits.max_tool_calls,
                    }
                )
                experiment.problem_kwargs = dict(config.problem.kwargs)
            if resuming:
                experiment.exit_reason = experiment.exit_detail = None
                experiment.last_error_category = None
                experiment.exit_requested = False
                experiment.resumed_at.append(time.time())
            src_dir = _regact_src_dir()
            deny_read = _secret_module_paths(all_secret_modules())
            # Hide regact's OWN problem wrappers from the sandbox. The agent needs
            # ``regact.envclient``/``regact.controllers`` to run, but never ``regact.problems``
            # (the game-side logic + obs format); reading it leaks the game. src_dir is on
            # allow_read so the rest of regact stays importable; this carves just the games out.
            problems_dir = os.path.realpath(os.path.join(src_dir, "regact", "problems"))
            if os.path.isdir(problems_dir):
                deny_read = [*deny_read, problems_dir]

            # Network isolation (a fresh net namespace + the loopback netbridge + the egress
            # proxy) is on by default under sandbox. ``sandbox_opts.network_isolation=false``
            # keeps the FILESYSTEM anti-cheat (deny_read: minigrid/problems) but drops the
            # network namespace, so the agent reaches the env server on host 127.0.0.1 directly
            # (no netbridge). SAFE ONLY where egress is impossible/acceptable (an offline HPC
            # node): it removes the egress block, so a routable node could exfiltrate/fetch.
            net_isolation = _network_isolation(config)

            mirror: LoopbackMirror | None = None
            env_port = _loopback_port(conn.base_url)
            if (
                net_isolation
                and not in_process
                and resolve(requested_runtime) is SandboxRuntime.BWRAP
            ):
                mirror = LoopbackMirror()

            eval_ports = [port for port in (env_port,) if port]
            if mirror is not None:
                for port in eval_ports:
                    await mirror.mirror(port)
            eval_wrap = (
                None
                if in_process
                else _bridged(
                    make_wrapper(
                        requested_runtime,
                        workdir=workdir,
                        allow_read=[src_dir],
                        deny_egress=net_isolation,
                        deny_read=deny_read,
                        allow_rw=_mirror_sockets(mirror, eval_ports),
                    ),
                    mirror,
                    eval_ports,
                )
            )
            context = ProtocolContext(
                experiment=experiment,
                env_client=conn.client,
                lifecycle=config.problem.lifecycle,
                workdir=workdir,
                output_dir=output_dir,
                logger=logger,
                is_perfect=problem.is_perfect,
                main_metrics=lambda results: problem.main_scores(
                    {
                        **results.get("aggregate", {}),
                        **problem.derived_submission_metrics(
                            task_name, results.get("episodes", [])
                        ),
                    }
                ),
                failure_metrics=problem.failure_metrics,
                compute_episode_metrics=problem.compute_episode_metrics,
                aggregate_episode_metrics=problem.aggregate_episode_metrics,
                sandbox_wrap=eval_wrap,
                render_frame=lambda obs: problem.render_frame_for_viewer(obs, task_name),
                seed=config.problem.seed,
            )
            session = protocol.bind(context)
            tools: list[Tool] = [LoggingTool(tool, logger) for tool in session.tools]

            agent = agent or build_agent(config.agent)
            # A task stopped before its agent ever ran has no conversation: its agent starts anew.
            token = experiment.agent_resume if resuming else None
            if config.resume_fresh_agent == "always":
                token = None  # the kept conversation is what broke: a new agent takes over
            if token is not None:
                # Before anything asks the agent for its paths: the sandbox binds the home the
                # conversation lives in, not a fresh one.
                try:
                    agent.resume_from(token)
                except RuntimeError:
                    if not config.resume_fresh_agent:
                        raise
                    token = None  # the conversation is gone: a new agent takes over
            continued = token is not None
            took_over = resuming and not continued and experiment.turn > 0
            if took_over:
                experiment.fresh_agent_resumes += 1
            if extended_from is not None:
                experiment.extensions[-1]["agent"] = "continued" if continued else "new"
            caps = agent.capabilities()
            # Every non-native protocol reaches the framework tools over the workdir control CLI, so
            # the channel MUST be bound for it (uses_control_cli is the shared predicate the prompt
            # builder keys off too - see its docstring). Only the in-process "native" backend takes
            # the tools as loop tools directly.
            if uses_control_cli(caps.tool_protocol):
                server.bind_control(task_name, tools, cwd=workdir)
                loop_tools: list[Tool] = []
            elif caps.executes_tools:
                loop_tools = []
            else:
                loop_tools = tools

            # Under bwrap, keep the agent's scratch in the private /tmp tmpfs (out of the workdir,
            # so ``find .`` stays clean and the scratch dir name can't leak the host path), and
            # mount the workdir at a neutral path; on other backends both stay where they are.
            if resolve(requested_runtime) is SandboxRuntime.BWRAP:
                agent_tmp, agent_workdir = "/tmp", AGENT_WORKDIR
            else:
                agent_tmp, agent_workdir = os.path.join(workdir, "tmp"), workdir
                os.makedirs(agent_tmp, exist_ok=True)
            hide_from_agents(
                task_name, problem.name, config.experiment_name, *problem.secret_modules()
            )
            mark = uuid.uuid4().hex
            agent_env = _agent_env(agent_workdir, src_dir, agent_tmp, mark)
            agent_processes = AgentProcesses(mark)
            egress: EgressProxy | None = None
            egress_hosts = agent.host_egress_hosts()
            if net_isolation and egress_hosts:
                egress = EgressProxy(egress_hosts)
                proxy_url = f"http://127.0.0.1:{await egress.start()}"
                agent_env |= {
                    "HTTPS_PROXY": proxy_url,
                    "HTTP_PROXY": proxy_url,
                    "NO_PROXY": "127.0.0.1,localhost",
                }

            agent_ports: list[int] = []
            if mirror is not None:
                candidates = (
                    env_port,
                    egress.port if egress is not None else None,
                    _loopback_port(config.agent.base_url),
                )
                agent_ports = list(dict.fromkeys(port for port in candidates if port))
                for port in agent_ports:
                    await mirror.mirror(port)
            runtime_wrap = _bridged(
                make_wrapper(
                    requested_runtime,
                    workdir=workdir,
                    # Only the env client, not all of ``src`` - the agent cannot read the scoring /
                    # anti-cheat / sandbox source. The eval wrapper above keeps full ``src``.
                    allow_read=[*_agent_regact_read_paths(src_dir), *agent.host_read_paths()],
                    deny_egress=net_isolation,
                    deny_read=deny_read,
                    allow_write_prefixes=agent.host_write_prefixes(),
                    allow_rw=[*_mirror_sockets(mirror, agent_ports), *agent.host_rw_paths()],
                    workdir_alias=agent_workdir,
                ),
                mirror,
                agent_ports,
            )
            runtime_wrap = _cpu_capped(runtime_wrap, config, output_dir)

            builder = PromptBuilder()
            system_prompt = protocol.build_system_prompt(
                problem,
                task_name,
                tool_protocol=caps.tool_protocol,
                tool_names=[tool.name for tool in tools],
                # Opt-in tier-2 verbalization variant (empty_response sweep S2/S3); the bench
                # sets REGACT_VERBALIZE_STATE=v1|v2 per arm ("off"/unset adds nothing).
                verbalize_variant=os.environ.get("REGACT_VERBALIZE_STATE", "off").strip() or "off",
            )
            if config.dry_run:
                # Prompt-only: write the exact system prompt + first message to the transcript and
                # exit - no model turns, no eval, no cost. Alan is initialized for prompt assembly.
                logger.log(LogComponent.ORCHESTRATOR, "INFO", "session_start", phase="bootstrap")
                rendered = session.first_observation_text() or (
                    problem.render_obs_text(server.first_obs(task_name))
                    if config.first_obs_in_prompt
                    else None
                )
                # Alan's assembled prompt includes backend-generated text tool instructions.
                # Initialize its child to run the public builder, but never send a model turn.
                try:
                    if config.agent.name is AgentName.ALAN:
                        await agent.start(
                            cwd=workdir,
                            model=config.agent.model,
                            base_url=config.agent.base_url,
                            api_key=config.agent.api_key,
                            system_prompt=system_prompt,
                            tools=tools,
                            env=agent_env,
                            runtime_wrap=runtime_wrap,
                        )
                    transcript.write(SystemPrompt(agent.prompt_for_transcript(system_prompt)))
                finally:
                    await agent.close()
                    await asyncio.to_thread(agent_processes.kill)
                    if egress is not None:
                        await egress.close()
                    if mirror is not None:
                        await mirror.close()
                transcript.write(UserMessage(builder.build_first_message(rendered)))
                experiment.exit_reason = "dry_run"
                await session.close()
                experiment.save(os.path.join(logs_dir, "experiment_state.json"))
                logger.log(
                    LogComponent.ORCHESTRATOR,
                    "INFO",
                    "session_end",
                    phase="teardown",
                    reason="dry_run",
                )
                return "dry_run"
            process_watch: asyncio.Task[None] | None = None
            try:
                await session.prepare(stop)
                initial_reason = (
                    "interrupted" if stop is not None and stop.is_set() else session.stop_reason()
                )
                if initial_reason is not None:
                    experiment.exit_reason = initial_reason
                    experiment.env_moves = server.total_action_count(task_name)
                    experiment.save(os.path.join(logs_dir, "experiment_state.json"))
                    logger.log(
                        LogComponent.ORCHESTRATOR,
                        "INFO",
                        "session_end",
                        phase="bootstrap",
                        reason=initial_reason,
                    )
                    return initial_reason
                await agent.start(
                    cwd=workdir,
                    model=config.agent.model,
                    base_url=config.agent.base_url,
                    api_key=config.agent.api_key,
                    system_prompt=system_prompt,
                    tools=tools,
                    env=agent_env,
                    runtime_wrap=runtime_wrap,
                )
                rendered_first_obs = session.first_observation_text()
                if rendered_first_obs is None and config.first_obs_in_prompt:
                    rendered_first_obs = problem.render_obs_text(server.first_obs(task_name))
                change = (
                    _extension_change(experiment.extensions[-1]["max_levels"][0], config)
                    if extended_from is not None
                    else None
                )
                if continued:
                    resumed = (
                        _RESUME_MESSAGE if change is None else _EXTEND_MESSAGE.format(change=change)
                    )
                    first_message = f"{resumed} {session.resume_notice()}".strip()
                else:
                    first_message = builder.build_first_message(rendered_first_obs)
                if took_over:
                    first_message += "\n\n" + (
                        _TAKE_OVER_MESSAGE if change is None else _TAKE_OVER_EXTENDED_MESSAGE
                    ).format(
                        change=change,
                        calls=experiment.tool_calls_total,
                        minutes=round(experiment.duration_s / 60),
                        notice=session.resume_notice(),
                    )
                if continued or took_over:
                    first_message += _address_notice(previous_port, experiment.env_port)

                cap_mb = config.limits.max_agent_memory_mb
                process_watch = asyncio.create_task(
                    watch_agent_processes(
                        agent_processes, cap_mb, _memory_kill_logger(logger, cap_mb)
                    )
                )
                reason = await run_session(
                    agent,
                    experiment=experiment,
                    first_message=first_message,
                    tools=loop_tools,
                    transcript=transcript,
                    logger=logger,
                    limits=config.limits,
                    state_path=os.path.join(logs_dir, "experiment_state.json"),
                    cwd=workdir,
                    system_prompt=system_prompt,
                    protocol=session,
                    move_count=lambda: server.total_action_count(task_name),
                    stop=stop,
                    flagging_warning_cap=config.flagging_warning_cap,
                )
            finally:  # always release the agent subprocess + network plumbing, even on a crash
                if process_watch is not None:
                    process_watch.cancel()
                try:
                    await session.close()
                finally:
                    agent.keep_session = experiment.resumable()
                    await agent.close()
                    await asyncio.to_thread(agent_processes.kill)  # what it left, detached too
                    if (usage := agent.usage()) is not None:
                        experiment.agent_usage = usage
                        experiment.save(os.path.join(logs_dir, "experiment_state.json"))
                if egress is not None:
                    await egress.close()
                if mirror is not None:
                    await mirror.close()
            return reason
