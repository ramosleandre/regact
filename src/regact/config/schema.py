"""The typed run config both entry points build.

Hydra (run_exp) and argparse+YAML (run_kaggle) are two front-ends that produce
the same ``RunConfig``; everything downstream consumes only this object. Every
closed choice is a ``str``-valued ``Enum``.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

# Config fields whose values are secrets and must never be written to run artifacts.
_SECRET_FIELDS = frozenset({"api_key"})
_REDACTED = "***redacted***"


class AgentName(StrEnum):
    ALAN = "alan"
    CLAUDE = "claude"
    CODEX = "codex"
    ANTIGRAVITY = "antigravity"
    SCRIPTED = "scripted"  # deterministic backend for tests


class Lifecycle(StrEnum):
    MULTI_INSTANCE = "multi_instance"  # fresh env per episode
    SINGLE_INSTANCE = "single_instance"  # one env per game, level-reset only


class ObsMode(StrEnum):
    RAW = "raw"
    # ARC-AGI-3: show only the settled final grid of each step, not the intra-step animation stack.
    RAW_LAST_FRAME_ONLY = "raw_last_frame_only"
    # ascii / structured / vlm_caption land with their renderers (Later).


class InfoMode(StrEnum):
    """How much the prompt tells the agent about the task."""

    INFORMATIVE = "informative"  # full description (obs, actions, goal)
    MINIMAL = "minimal"  # the agent discovers the rules by interaction
    # informative + the env library's own upstream task docstring appended (mission, rewards,
    # termination). A problem that has no such docs falls back to plain informative.
    INFORMATIVE_DOCSTRING = "informative_docstring"


@dataclass
class AgentConfig:
    name: AgentName
    model: str | None = None
    base_url: str | None = None  # None => use the CLI's own auth (e.g. Claude subscription)
    api_key: str | None = None
    args: dict[str, Any] = field(default_factory=dict)  # backend-specific CLI params
    vision: bool = False  # can the model read images? Set by the launcher, never inferred


@dataclass
class ProblemConfig:
    name: str  # the problem family, e.g. "arc_agi" (iterates its games)
    tasks: list[str] = field(default_factory=list)  # empty = every task exposed by the problem
    lifecycle: Lifecycle = Lifecycle.MULTI_INSTANCE
    obs_mode: ObsMode = ObsMode.RAW
    info_mode: InfoMode = InfoMode.INFORMATIVE
    seed: int | None = None  # ignored by deterministic envs (ARC)
    kwargs: dict[str, Any] = field(default_factory=dict)  # problem-specific ctor args


@dataclass
class LimitsConfig:
    """Run limits; each name states its scope. None disables each configured cap."""

    max_turns_per_task: int | None = 150  # agent turns per task before the loop gives up
    # Total tool calls across the whole run (all turns), agent-agnostic + walltime-independent -
    # the primary budget. None = off. Enforced by the loop between sends; on the alan path the
    # agent's own inner cap is set from it so a single query returns near the budget (see task.py).
    max_tool_calls: int | None = None
    max_seconds_per_task: int | None = None  # wall-clock per task, from session start
    # A backend usage limit (a subscription window) ends the task with usage_limit, resumable;
    # true sleeps until the limit resets instead, with the task clock paused.
    wait_for_usage_limit: bool = False
    max_actions_per_episode: int | None = None  # env.step cap per episode (reset renews it)
    # Doom-loop breaker: end the loop after N consecutive REGACT TURNS with no tool call (a
    # degenerate model spinning garbage); 0 disables. Any tool call (framework/bash/native)
    # resets the count, and the text of a turn is never consulted - a turn full of unparseable
    # markup counts as tool-less.
    #
    # A regact turn is ONE send(), not one model call: a subprocess agent runs several internal
    # iterations inside each one (alan averages ~5, and a Kimi run measured 4). So this caps
    # roughly 5N wasted model calls, not N - set it in turns and read the cost in calls.
    max_consecutive_no_tool_turns: int | None = 0
    max_actions_per_task: int | None = None  # vanilla/CWM only: real steps, resets excluded
    # Memory (swapped included) summed over every process the agent started; above it the largest
    # is killed. For hosts with no per-run cgroup (macOS); submitted code has its own cap
    # (protocol.execution).
    max_agent_memory_mb: int | None = None
    # Absolute end of the whole experiment (UNIX seconds), e.g. the scheduler job's end minus a
    # margin; one instant shared by every task the job runs. A relative budget counts from each
    # session's start, so a slow startup pushed it past the job kill.
    experiment_deadline_unix: int | None = None

    def seconds_left(self) -> int | None:
        """The wall budget from now: max_seconds_per_task, cut to what the deadline leaves."""
        if self.experiment_deadline_unix is None:
            return self.max_seconds_per_task
        left = max(0, int(self.experiment_deadline_unix - time.time()))
        return left if self.max_seconds_per_task is None else min(self.max_seconds_per_task, left)


@dataclass
class ControllerConfig:
    """Evaluation settings for policy_search (the agent writes and submits a policy).

    The controller is core, not a feature, so its settings live here rather than under
    ``features.<name>``. They configure the controller's *evaluation*: how many episodes
    each submission is scored over, the per-rollout step cap, how many eval episodes to
    record a video of, and whether to shadow-replay (anti-cheat re-score on a trusted env).
    """

    n_episodes: int = 1  # eval episodes per submission (multi-instance: more = better stats)
    max_moves: int | None = 2500  # max env.step per controller rollout (eval)
    # Record a video of the FIRST min(n_videos, n_episodes) eval episodes; 0 = no video.
    n_videos: int = 2
    shadow_replay: bool = False  # re-score by replaying actions on a trusted env (anti-cheat)
    exit_task_enabled: bool = True  # False = agent cannot ExitTask; run ends on framework terms


@dataclass
class ProtocolConfig:
    """Workflow selection. Protocol-specific settings are validated by its factory.

    YAML/CLI fields live directly under protocol.*; the loader separates the name
    from the options. Existing controller.* settings keep their names and defaults.
    """

    name: str = "policy_search"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """The full description of one experiment (one or many tasks)."""

    agent: AgentConfig
    problem: ProblemConfig
    # Existing policy_search settings retain their public names and defaults.
    # Other protocols own their settings under ``protocol`` and do not use these fields.
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    features: dict[str, dict[str, Any]] = field(default_factory=dict)
    parallel_workers: int = 1  # 1 = sequential
    # Repeat each task this many times (interleaved: every task's attempt A before any attempt A+1),
    # so a run collects several attempts per task to aggregate over. 1 = each task once.
    n_attempts_per_task: int = 1
    first_obs_in_prompt: bool = False  # render the first observation into the first message
    # Text appended to the "Final objective" of the vanilla and CWM prompts, the same for both
    # (e.g. what is scored). None = the prompt as it is.
    objective_note: str | None = None
    # When a tool call is flagged (sandbox/security rule), inject a one-off warning to the agent
    # after tools (CLI: next outer turn), up to this many times per task. 0 disables messages.
    flagging_warning_cap: int = 3
    # Prompt-only: build the workdir + the exact system prompt + first message, write them to the
    # run's transcript, and exit WITHOUT running the agent (no LLM cost). For previewing the prompt
    # in `make viz`. See `make prompt-run`.
    dry_run: bool = False
    # Continue the interrupted tasks of an earlier launch: its stamped run directory. Same command
    # plus this; finished tasks are skipped. resume_any_version lifts the same-commit requirement.
    resume: str | None = None
    resume_any_version: bool = False
    # A task whose agent conversation was not kept is refused; true continues it with a NEW agent
    # in the old workdir, on the old recorded data and budgets (not comparable to a plain run);
    # "always" does so even when the conversation was kept (one that broke, e.g. on a truncated
    # tool call, would fail again).
    resume_fresh_agent: bool | Literal["always"] = False
    # With resume: also continue tasks that ended solved or at their tool-call limit, under raised
    # limits and problem.kwargs.max_levels (null: to the game's end). See docs/experiments.md.
    extend: bool = False
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    sandbox: bool = False  # confine agent+eval subprocesses, deny egress; fail if no backend
    sandbox_opts: dict[str, Any] = field(default_factory=dict)  # expert: backend=seatbelt|bwrap
    experiment_name: str | None = None
    output_root: str = "experiments"
    # Free-form launch record, copied verbatim into config.json: how the LAUNCHER invoked this run
    # (attempt_index, serve mode, quant, slurm job id) - facts the harness cannot know about itself.
    # Untyped on purpose, so the launcher can add a field without a schema change here.
    launch: dict[str, Any] = field(default_factory=dict)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)


def redacted_config_dict(config: RunConfig) -> dict[str, Any]:
    """Serialize a :class:`RunConfig` with secret fields masked, for run artifacts.

    ``dataclasses.asdict`` would write ``agent.api_key`` verbatim into ``config.json``;
    a configured key would then sit in the experiment dir in plaintext. This masks any
    field named in ``_SECRET_FIELDS`` (recursively) while leaving the rest untouched.
    """

    def _mask(value: Any, key: str | None = None) -> Any:
        if key in _SECRET_FIELDS and value is not None:
            return _REDACTED
        if isinstance(value, dict):
            return {k: _mask(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [_mask(v) for v in value]
        return value

    serialized = dataclasses.asdict(config)
    serialized["protocol"] = {"name": config.protocol.name, **config.protocol.options}
    return {k: _mask(v, k) for k, v in serialized.items()}
