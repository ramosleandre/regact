"""One trusted CWM coordinator per task: phases, real actions, and immutable versions."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import random
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

from fastapi import HTTPException

from regact.config.schema import Lifecycle, RunConfig
from regact.env.session import EnvSession
from regact.envclient.errors import InvalidActionError
from regact.envclient.obs import Obs
from regact.obs.errors import LogComponent
from regact.orchestration.signals import StopSignal
from regact.problems.base import BaseProblem
from regact.protocols.base import ProtocolContext, ProtocolSession
from regact.protocols.cwm import limits as budgets
from regact.protocols.cwm.bundle import description, snapshot
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.differences import describe, summarize
from regact.protocols.cwm.ids import expand_id_ranges
from regact.protocols.cwm.images import (
    clear_images,
    remove_image_file,
    save_image_file,
    save_preview,
    select_preview_ids,
)
from regact.protocols.cwm.store import (
    ExperienceStore,
    atomic_json,
    canonical,
    digest,
    info_trace,
    novel_prediction,
    regact_commit,
)
from regact.protocols.cwm.validation import diagnostic_pointer
from regact.protocols.cwm.worker import Worker, WorkerError
from regact.protocols.managed.evaluation import SKIPPED_EXITS, evaluate
from regact.protocols.managed.grants import GRANT_WAIT_LOGGED_SECONDS, CommandGrants
from regact.protocols.managed.observation_text import observation_text
from regact.protocols.managed.prompting import reset_commands
from regact.protocols.managed.resume import EXTENSION, rebuild_environment
from regact.security.runtime import SandboxRuntime
from regact.tools.base import Tool, ToolContext, ToolOutput

MODELING = "Modeling Phase"
EXPLORATION = "Acting Phase"
MISMATCHES = ("prediction_mismatch", "reconstruction_mismatch")  # comparisons of two observations

MODEL_FILES = [
    f"world_model/model_{part}.py" for part in ("state", "initial_state", "render", "transition")
]


def _short(commit: str) -> str:
    """A commit for a message, keeping its ``+dirty`` mark (uncommitted changes)."""
    return commit[:14] + ("+dirty" if commit.endswith("+dirty") else "")


# A call stopped by the agent's own code or action: scored as a failure, like before Act existed.
AGENT_ERRORS = ("controller_error", "invalid_action")


class _ActionList:
    """The controller of an Act call: the agent's own actions, played in order."""

    def __init__(self, actions: list[Any]) -> None:
        self.actions, self.played = actions, 0

    def call(self, op: str, state: Any = None) -> Any:
        if op == "is_done":
            return self.played >= len(self.actions)
        if op == "completion_reason":
            return "actions_played"
        if op == "act":
            self.played += 1
            return self.actions[self.played - 1]
        return None  # controller_init, objective


def acting_commands(options: Any) -> dict[str, str]:
    """RunController, or Act without policy programs."""
    if options.policy_programs:
        return {"RunController": "Run a fresh controller from controller.py."}
    return {"Act": "Play a JSON list of actions in order."}


class TaskStopped(Exception):
    """A known task limit reached before an environment action; history stays complete."""


class ManagedCoordinator:
    """Own the live environment and execute fresh isolated controllers.

    Subclasses specialize validation, prediction and available commands. Vanilla
    uses observations directly; CWM adds model checks through the same loop.
    """

    protocol_name = "vanilla"
    initial_phase = EXPLORATION
    uses_model = False
    gated = False  # acting needs an accepted CWM, whose State the controller reads
    compares = False  # real steps are compared with the accepted CWM's predictions
    # False when the agent calls the commands as tools of its own (tool_protocol "native").
    commands_cli = True

    def __init__(
        self,
        config: RunConfig,
        options: CwmConfig,
        env: EnvSession,
        problem: BaseProblem,
        task: str,
        output: Path,
        workdir: Path,
    ) -> None:
        self.config, self.options, self.env, self.problem, self.task = (
            config,
            options,
            env,
            problem,
            task,
        )
        self.output, self.workdir = output, workdir
        self.root = output / "cwm"
        self.root.mkdir(parents=True, exist_ok=True)
        resuming = (self.root / "experience.sqlite3").exists()
        if resuming and config.resume is None:
            raise RuntimeError(
                "this task directory already has recorded experience; "
                "continue it with resume=<run dir>"
            )
        self.store = ExperienceStore(self.root / "experience.sqlite3")
        self.lock = threading.RLock()
        self.phase = self.initial_phase
        self.phase_changes: list[dict[str, str]] = []  # this command's, reported in its result
        self._seen_milestones: set[str] = set()
        self.milestones: list[dict[str, Any]] = []
        # Where the run was each time the problem's progress first reached a new value.
        self.progress: list[dict[str, Any]] | None = []
        # Where the run was at each reset: the end of an episode on the run's x axes.
        self.resets: list[dict[str, Any]] = []
        self.started: float | None = None  # monotonic start of the agent's work, resumes included
        self.terminal: str | None = None
        self.deadline = float("inf")
        self.step_timings: dict[str, float] = {}  # per RunController call; see _note_timing
        self.context: ProtocolContext | None = None
        self.accepted: dict[str, Any] | None = None
        self.latest: dict[str, Any] | None = None
        self.best: dict[str, Any] | None = None
        self.evaluation: dict[str, Any] | None = None  # the frozen evaluation, once the task ended
        self.closed = False
        self.episode: int | None = None
        self.active_request: int | None = None
        self.grants = CommandGrants()
        self.initial: dict[str, Any] = {}
        self.initial_id = 0
        self.initial_collection: dict[str, Any] | None = None
        self.reset_actions = 0
        try:
            if resuming:
                self._restore()
            else:
                self.store.record_commit()
                self.initial = self._reset("initial_collection")
                self.initial_id = self.current_id
        except BaseException:
            self.env.close()
            self.store.close()
            raise
        self.persist()

    def event(self, kind: str, **payload: Any) -> None:
        self.store.event(kind, self.phase, payload)
        if self.context is not None:
            self.context.logger.log(
                LogComponent.ORCHESTRATOR, "INFO", kind, phase=str(self.phase), **payload
            )

    def invocation(self, name: str, args: str = "") -> str:
        return f"`python framework/commands.py {name}{args}`" if self.commands_cli else f"the `{name}` tool"

    def phase_description(self, phase: str | None = None) -> str:
        phase = self.phase if phase is None else phase
        if phase == MODELING:
            text = f"Write or repair the CWM in `world_model/` and submit it with {self.invocation('UpdateCodeWorldModel')}."
        elif self.options.policy_programs:
            text = f"Write a controller in `controller.py` and run it with {self.invocation('RunController')}."
        else:
            act = self.invocation("Act", " '<actions>'")
            text = f"Play a JSON list of actions with {act}."
        if phase == EXPLORATION and "PlanInCWM" in self.commands:
            text += f" Optionally, define a goal in `goal.py` and run {self.invocation('PlanInCWM')} first."
        return text

    def next_step(self) -> str:
        """What to do now, for reminders: only harnesses with phases name the phase."""
        if not self.gated:
            return self.phase_description()
        return f"Current phase: {self.phase}. {self.phase_description()}"

    def change_phase(self, phase: str, reason: str, **evidence: Any) -> None:
        if phase == self.phase:
            return
        before, self.phase = self.phase, phase
        self.event("phase_changed", before=before, after=phase, reason=reason, **evidence)
        self.phase_changes.append(
            {"from": before, "to": phase, "next_step": self.phase_description(phase)}
        )

    def _restore(self) -> None:
        """Continue an interrupted task: replay its store to rebuild the game, then recompute
        this object's position from the store. status.json can be one command behind after a
        process death, so it only supplies what the store does not hold."""
        recorded, running = self.store.recorded_commit(), regact_commit()
        if recorded != running and not self.config.resume_any_version:
            raise RuntimeError(
                f"this task was recorded by regact {_short(recorded) or 'of an unknown commit'}, "
                f"not {_short(running)}; check that commit out, or pass resume_any_version=true"
            )
        # Replayed under the level cap the task first ran with, raised again at each extension.
        self.max_levels = self._recorded_max_levels()
        target = self.config.problem.kwargs.get("max_levels")
        episodes = self.store.episodes()
        if self.max_levels != target or any(e["purpose"] == EXTENSION for e in episodes):
            self.problem.cap_levels(self.max_levels)
        rebuild_environment(
            self.store,
            self.env,
            seed=self.config.problem.seed,
            single_instance=self.single_instance,
            extend=self._raise_cap,
        )
        self.initial_id = episodes[0]["initial_obs_id"]
        self.initial = self.store.observation(self.initial_id)
        self.reset_actions = sum(e["purpose"].startswith("reset_") for e in episodes)
        last = episodes[-1]["episode_id"]
        self.current_id = self.store.episode_ids(last)[0][-1]
        self.episode = last if self.single_instance else None
        extending = self.max_levels != target
        # Reopening the episode an extension follows would wipe how it ended.
        self.store.reopen(None if extending else self.episode)
        for step in self.store.milestone_steps():
            for name in step.pop("milestones"):
                if name not in self._seen_milestones:
                    self._seen_milestones.add(name)
                    kind = self.problem.milestone_kind(name)
                    self.milestones.append({"name": name, "kind": kind, **step})
        status = self.root / "status.json"
        saved = json.loads(status.read_text()) if status.exists() else {}
        self.initial_collection = saved.get("initial_collection")
        self.progress = saved.get("progress")  # None: recorded before this was tracked
        self.resets = saved.get("resets", [])
        self.accepted = saved.get("accepted_cwm")
        self.latest, self.best = saved.get("latest_exploration"), saved.get("best_exploration")
        self.phase = self.store.last_phase() or self.initial_phase
        self.after_restore()
        self.event("task_resumed", episode_id=last, current_observation_id=self.current_id)
        if extending:
            self._extend(target)

    def _recorded_max_levels(self) -> int | None:
        """The level cap the task started under: config.json records its first launch."""
        path = self.output / "config.json"
        if not path.exists():
            return cast(int | None, self.config.problem.kwargs.get("max_levels"))
        return cast(int | None, json.loads(path.read_text())["problem"]["kwargs"].get("max_levels"))

    def _raise_cap(self, live: Any, max_levels: int | None) -> dict[str, Any]:
        self.problem.cap_levels(max_levels, live.native)
        self.max_levels = max_levels
        return cast(dict[str, Any], live.refresh().to_json())

    def _extend(self, max_levels: int | None) -> None:
        """config.extend: the game goes on past the cap the task ran with, from where it stands,
        in a new episode whose first observation reports the raised cap."""
        if not self.single_instance or self.env.live is None or self.episode is None:
            raise RuntimeError("raising a task's level cap needs its live single_instance game")
        before = self.current_id
        obs = self._raise_cap(self.env.live, max_levels)
        self.store.finish_episode(self.episode, EXTENSION, {})
        self.episode, self.current_id = self.store.start_episode(
            obs, EXTENSION, {"max_levels": max_levels, "previous_observation_id": before}
        )
        self.event(
            "task_extended",
            max_levels=max_levels,
            episode_id=self.episode,
            current_observation_id=self.current_id,
        )

    def after_restore(self) -> None:
        """Protocol state beyond the shared one (the accepted CWM)."""

    def trace_metrics(self) -> dict[str, Any]:
        """Everything the problem derives from the task's real actions so far."""
        return self.problem.derived_trace_metrics(
            self.task, info_trace(self.store.db, self.problem.counts_as_action)
        )

    def task_metrics(self, trace: dict[str, Any] | None = None) -> dict[str, Any]:
        """The problem's main metrics over all the task's real actions so far."""
        return self.problem.main_scores(
            {
                **(self.latest or {}).get("aggregate", {}),
                **(self.evaluation or {}).get("metrics", {}),
                **(self.trace_metrics() if trace is None else trace),
            }
        )

    def persist(self) -> None:
        trace = self.trace_metrics()
        metrics = self.task_metrics(trace)
        if self.context is not None:
            self.context.experiment.main_metrics = metrics
        atomic_json(
            self.root / "status.json",
            {
                "protocol": self.protocol_name,
                "phase": self.phase,
                "exit_reason": self.terminal,
                "initial_observation_id": self.initial_id,
                "current_observation_id": self.current_id,
                "episode_id": self.episode,
                "reset_actions": self.reset_actions,
                "initial_collection": self.initial_collection,
                "milestones": self.milestones,
                **({} if self.progress is None else {"progress": self.progress}),
                "resets": self.resets,
                **self.store.summary(),
                **(
                    {"novel_prediction": novel_prediction(self.store.db)} if self.compares else {}
                ),
                "accepted_cwm": self.accepted,
                "main_metrics": metrics,
                "trace_metrics": trace,
                "latest_exploration": self.latest,
                "best_exploration": self.best,
                **({"evaluation": self.evaluation["metrics"]} if self.evaluation else {}),
                "config": dataclasses.asdict(self.options),
            },
        )

    def _limit(self) -> str | None:
        if self.terminal:
            return self.terminal
        if time.monotonic() >= self.deadline:
            self.terminal = "walltime_limit"
        budget = self.config.limits.max_actions_per_task
        if (
            budget is not None
            and self.store.summary()["n_total_transitions"] + self.reset_actions >= budget
        ):
            self.terminal = self.terminal or "real_action_limit"
        return self.terminal

    def collect_initial(self, stop: StopSignal | None = None) -> None:
        """Trusted, bounded random prefill. No agent runs during this operation."""
        with self.lock:
            if self.initial_collection is not None:
                return
            started = time.monotonic()
            # Runs before the session clock starts (on_start), so only the task's budget from now
            # and the experiment deadline bound it.
            budget = self.config.limits.seconds_left()
            if budget is not None:
                self.deadline = min(self.deadline, started + budget)
            seed = self.config.problem.seed if self.config.problem.seed is not None else 0
            rng = random.Random(seed)
            deadline = min(
                self.deadline,
                budgets.deadline(self.options.max_seconds_per_initial_collection, start=started),
            )
            steps = 0
            reason = "target_reached"
            self.event("initial_collection_started", seed=seed, policy="uniform_complete_actions")
            try:
                while (
                    self.store.summary()["n_unique_observations"]
                    < self.options.n_unique_observations_in_initial_collection
                ):
                    if stop is not None and stop.is_set():
                        self.terminal = "interrupted"
                    if self._limit():
                        reason = self.terminal or "interrupted"
                        break
                    if budgets.reached(steps, self.options.max_actions_per_initial_collection):
                        reason = "action_cap"
                        break
                    if time.monotonic() >= deadline:
                        reason = "time_cap"
                        break
                    assert self.env.live is not None and self.env.live.last_obs is not None
                    cap = self.config.limits.max_actions_per_episode
                    if self.env.live.last_obs.is_done:
                        reason = "environment_done"
                        break
                    if cap is not None and self.env.live.episode_action_count >= cap:
                        reason = "max_actions_per_episode"
                        break
                    choices = list(self.problem.enumerate_actions(self.env.live.last_obs))
                    if not choices:
                        reason = "no_available_actions"
                        break
                    obs, _ = self._step(rng.choice(choices))
                    steps += 1
                    metrics = self.problem.compute_episode_metrics(
                        Obs.from_json(obs), steps=self.env.live.action_count
                    )
                    if self.problem.is_perfect(self.problem.aggregate_episode_metrics([metrics])):
                        self.terminal = self.terminal or "solved"
                    self._limit()
                    self.persist()
                    if self.terminal:
                        reason = self.terminal
                        break
            except Exception as exc:
                self.terminal = self.terminal or "initial_collection_failure"
                reason = self.terminal
                self.event(
                    "initial_collection_error",
                    error=budgets.truncate_error(
                        f"{type(exc).__name__}: {exc}", self.options.feedback.max_error_chars
                    ),
                )
            if not self.terminal and self.env.live.last_obs.is_done:
                reason = "environment_done"
            elapsed = time.monotonic() - started
            self.initial_collection = {
                "policy": "uniform_complete_actions",
                "seed": seed,
                "target_unique_observations": self.options.n_unique_observations_in_initial_collection,
                "target_reached": self.store.summary()["n_unique_observations"]
                >= self.options.n_unique_observations_in_initial_collection,
                "real_actions": steps,
                "stop_reason": reason,
                "elapsed_seconds": elapsed,
            }
            if self.env.live is not None and self.env.live.last_obs.is_done:
                self.store.finish_episode(self.episode, "environment_done", self.initial_collection)
            self.event("dataset_prepared", **self.initial_collection)
            self.persist()
            self._save_final_image()

    def _note_timing(self, phase: str, seconds: float) -> None:
        """Total and slowest duration per phase, so a call that overruns its deadline shows
        which uninterruptible part (native step, durable store commit) took the time."""
        total, slowest = f"{phase}_seconds", f"{phase}_max_seconds"
        self.step_timings[total] = self.step_timings.get(total, 0.0) + seconds
        self.step_timings[slowest] = max(self.step_timings.get(slowest, 0.0), seconds)

    def _reset(self, purpose: str, **metadata: Any) -> dict[str, Any]:
        if self.episode is not None:
            self.store.finish_episode(self.episode, "reset", {})
            self.resets.append({"episode_id": self.episode, **self._where()})
        env = (
            self.env.live if self.single_instance and self.env.live is not None else self.env.make()
        )
        initial = env.reset_explicit("environment", seed=self.config.problem.seed)
        obs = initial.to_json()
        self.episode, self.current_id = self.store.start_episode(
            obs, purpose, {"seed": self.config.problem.seed, "task": self.task, **metadata}
        )
        return obs

    def _where(self) -> dict[str, Any]:
        """The run's position on its x axes, now."""
        experiment = self.context.experiment if self.context is not None else None
        trace = info_trace(self.store.db, self.problem.counts_as_action)
        return {
            "env_actions": trace[-1][0] if trace else 0,
            "tool_calls": experiment.tool_calls_total if experiment is not None else 0,
            "seconds": round(time.monotonic() - self.started, 1) if self.started else 0.0,
        }

    def _note_progress(self, info: dict[str, Any]) -> None:
        value = self.problem.progress_value(info)
        if value is None or self.progress is None:
            return
        if value <= max((point["value"] for point in self.progress), default=0):
            return
        self.progress.append({"value": value, **self._where()})

    def comparison_image(self, diagnostic_id: int) -> bytes:
        from regact.protocols.cwm.viewer import comparison_png

        record = self.store.get_diagnostic(diagnostic_id)
        if not all(isinstance(record.get(k), dict) for k in ("predicted", "observed")):
            raise ValueError(f"diagnostic {diagnostic_id} does not compare two observations")
        previous = record.get("from_observation_id")
        return comparison_png(
            self.problem,
            self.store.observation(previous) if previous else None,
            record["predicted"],
            record["observed"],
        )

    def save_diagnostic_images(self, examples: list[dict[str, Any]]) -> None:
        """With vision, save each mismatch's comparison image and name it in its counterexample."""
        if not self.config.agent.vision:
            return
        for example in examples:
            if example.get("kind") not in MISMATCHES or "diagnostic_id" not in example:
                continue
            name = f"diagnostic_{example['diagnostic_id']}.png"
            try:
                save_image_file(self.workdir, name, self.comparison_image(example["diagnostic_id"]))
            except (OSError, ValueError) as exc:
                self.event("image_preview_error", error=str(exc)[:300])
                continue
            example["image"] = f"tmp/images/{name}"

    def step_progress(self, obs: dict[str, Any]) -> dict[str, Any]:
        """The problem's progress at ``obs``, keyed by its label (``levels_completed``)."""
        label = self.problem.progress_label
        value = self.problem.progress_value(obs.get("info") or {}) if label else None
        return {} if value is None else {label.lower().replace(" ", "_"): value}

    def _step(self, action: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._limit():
            raise TaskStopped(self.terminal)
        if self.env.live is None or self.env.live.last_obs is None or self.episode is None:
            raise ValueError("no active episode; reset first")
        if self.env.live.last_obs.is_done:
            raise ValueError("environment is terminal; start a fresh episode")
        cap = self.config.limits.max_actions_per_episode
        if cap is not None and self.env.live.episode_action_count >= cap:
            raise ValueError("max_actions_per_episode")
        self.problem.validate_controller_action(action)
        before = json.loads(canonical(self.env.live.last_obs.to_json()))
        try:
            started = time.monotonic()
            after = self.env.live.step(action).to_json()
            stepped = time.monotonic()
            evidence = self.store.record_step(self.episode, before, action, after)
            self._note_timing("native_step", stepped - started)
            self._note_timing("record_step", time.monotonic() - stepped)
        except InvalidActionError:
            raise
        except Exception:
            self.terminal = "environment_or_storage_failure"
            # A real action may have happened. Never retry or continue uncertain history.
            raise
        self.current_id = evidence["after_obs_id"]
        self._note_progress(after["info"])
        new_milestones = []
        for milestone in after["info"].get("milestones", []):
            if milestone not in self._seen_milestones:
                self._seen_milestones.add(milestone)
                item = {
                    "name": milestone,
                    "kind": self.problem.milestone_kind(milestone),
                    "observation_id": self.current_id,
                    "transition_id": evidence["transition_id"],
                    "episode_id": evidence["episode_id"],
                    "event_id": evidence["event_id"],
                }
                self.milestones.append(item)
                new_milestones.append(item)
                self.event("milestone_observed", milestone=item)
        evidence["new_milestones"] = new_milestones
        # a stochastic CWM expects the same history to lead to different observations
        if (
            self.gated
            and evidence["conflicting_witnesses"]
            and not getattr(self.options, "stochastic", False)
        ):
            self.terminal = "observation_determinism_violation"
            self.event("observation_determinism_violation", **evidence)
        return after, evidence

    def public_environment(self, op: str, body: dict[str, Any]) -> dict[str, Any]:
        acting = next(iter(acting_commands(self.options)))
        # Record denials even if the caller catches/suppresses the HTTP error.
        with self.lock:
            self.store.event(
                "flagged_tool_call",
                self.phase,
                {"reason": "cwm_direct_environment_access", "operation": op},
            )
            if self.context is not None:
                self.context.experiment.flagged_tool_calls += 1
                self.context.logger.log(
                    LogComponent.AGENT,
                    "WARNING",
                    "flagged_tool_call",
                    reason="cwm_direct_environment_access",
                    operation=op,
                    flags=[f"Direct environment access is forbidden; use {acting}"],
                )
        # Deny even during bootstrap and even when callers bypass workspace helpers.
        raise HTTPException(
            409,
            detail={
                "code": "cwm_direct_environment_disabled",
                "message": f"Direct environment access is unavailable; use {acting}.",
            },
        )

    def worker(
        self,
        bundle: Path,
        seconds: float | None,
        budget_label: str = "per RunController call",
        *,
        clock: budgets.AgentClock | None = None,
        load_model: bool | None = None,
    ) -> Worker:
        """``seconds`` bounds the worker's wall time, or with a ``clock`` its submitted-code time."""
        # Game modules can live inside the interpreter prefix; carve them out.
        from regact.orchestration.task import _secret_module_paths
        from regact.problems.base import all_secret_modules

        return Worker(
            bundle,
            self.options.execution,
            deadline=min(self.deadline, budgets.deadline(None if clock else seconds)),
            runtime=SandboxRuntime(self.config.sandbox_opts.get("backend", "auto")),
            deny_read=_secret_module_paths(all_secret_modules()),
            task_deadline=lambda: self.deadline,
            budget_label=budget_label,
            budget_seconds=seconds,
            load_model=self.uses_model if load_model is None else load_model,
            clock=clock,
            allow_unisolated=bool(self.config.sandbox_opts.get("allow_unisolated_workers", False)),
        )

    def data(self, body: dict[str, Any]) -> Any:
        if not self.options.exp_buffer:
            raise ValueError("this task has no experience buffer to read")
        with self.lock:
            value: Any
            op = body.get("op")
            ids = body.get("ids", [])
            if isinstance(ids, str):
                ids = expand_id_ranges(ids, max_items=self.options.data_api.max_items)
            if not isinstance(ids, list):
                raise ValueError(
                    f"ids must be a list of positive integers, not a {type(ids).__name__}"
                )
            if bad := [i for i in ids if type(i) is not int or i < 1]:
                raise ValueError(
                    f"ids must be positive integers (IDs start at 1); got {bad[0]!r}"
                )
            limit = body.get("limit", self.options.data_api.max_items)
            after_id = body.get("after_id", 0)
            if (
                (limit is not None and (type(limit) is not int or limit < 1))
                or type(after_id) is not int
                or after_id < 0
            ):
                raise ValueError(
                    "limit must be a positive integer or null; after_id must be a nonnegative integer"
                )
            if self.options.data_api.max_items is not None and (
                len(ids) > self.options.data_api.max_items
                or limit is None
                or limit > self.options.data_api.max_items
            ):
                raise ValueError(
                    f"query supports at most {self.options.data_api.max_items} items; "
                    "use pagination"
                )
            if op == "summary":
                value = {
                    **({"phase": self.phase} if self.gated else {}),
                    "lifecycle": self.config.problem.lifecycle.value,
                    "initial_observation_id": self.initial_id,
                    "current_observation_id": self.current_id,
                    "controller_start_observation_id": self.current_id
                    if self.single_instance
                    else self.initial_id,
                    "episode_id": self.episode,
                    "reset_actions": self.reset_actions,
                    **{k: v for k, v in self.store.summary().items() if k != "dataset_version"},
                    **({"milestones": self.milestones} if self.milestones else {}),
                }
            elif op == "list_observation_ids":
                value = [
                    oid
                    for oid in self.store.observation_ids()
                    if oid > int(body.get("after_id") or 0)
                ][:limit]
            elif op == "list_transition_ids":
                value = self.store.transition_ids(int(body.get("after_id") or 0), limit)
            elif op == "observations":
                value = [self.store.observation(int(i)) for i in ids]
            elif op == "transitions":
                value = [_public_transition(self.store.transition(int(i))) for i in ids]
            elif op == "episodes":
                value = [
                    {
                        "episode_id": e["episode_id"],
                        "started_by": "call" if e["purpose"] == "exploration" else e["purpose"],
                        "start_observation_id": e["initial_obs_id"],
                        "n_steps": e["n_steps"],
                        "live": e["episode_id"] == self.episode,
                    }
                    for e in self.store.episodes()
                ]
            elif op == "history":
                episode = body.get("episode_id")
                upto = body.get("step")
                if type(episode) is not int:
                    hint = (
                        "; list_episodes() returns dictionaries: pass episode['episode_id']"
                        if isinstance(episode, dict)
                        else ""
                    )
                    raise ValueError(
                        f"episode_id must be an integer, not a {type(episode).__name__}{hint}"
                    )
                if upto is not None and type(upto) is not int:
                    raise ValueError(
                        f"step must be an integer or None, not a {type(upto).__name__}"
                    )
                start = next(
                    (e for e in self.store.episodes() if e["episode_id"] == episode), None
                )
                if start is None:
                    raise ValueError(self.store.unknown("episodes", "episode", episode))
                steps = self.store.episode_steps(episode)[:upto]
                value = {
                    "observation_ids": [start["initial_obs_id"], *(i["after_obs_id"] for i in steps)],
                    "actions": [i["action"] for i in steps],
                }
            elif op == "diagnostic":
                value = self.store.get_diagnostic(int(body["id"]))
            elif op == "describe_diagnostic":
                did = int(body["id"])
                options = body.get("options") or {}
                value = describe(
                    self.store.get_diagnostic(did), did, self.options.feedback, options
                )
            elif op == "image":
                sources = [
                    key
                    for key in ("observation_id", "transition_id", "diagnostic_id")
                    if body.get(key) is not None
                ]
                if len(sources) != 1:
                    raise ValueError(
                        "save_image requires exactly one observation_id, transition_id"
                        + (" or diagnostic_id" if self.uses_model else "")
                    )
                source = sources[0]
                identifier = body[source]
                if type(identifier) is not int or identifier < 1:
                    raise ValueError(f"{source} must be a positive integer")
                which = body.get("which")
                if source == "diagnostic_id":
                    which = which or "observed"
                    if which not in ("observed", "predicted", "comparison"):
                        raise ValueError(
                            "diagnostic image side must be observed, predicted or comparison"
                        )
                    diagnostic = self.store.get_diagnostic(identifier)
                    obs = diagnostic.get("observed" if which == "comparison" else which)
                    if not isinstance(obs, dict) or "frame" not in obs:
                        raise ValueError(
                            f"diagnostic {identifier} has no {which} observation to render; use load_diagnostic to inspect its evidence"
                        )
                elif source == "observation_id":
                    if which is not None:
                        raise ValueError(
                            "which applies only to transitions"
                            + (" or diagnostics" if self.uses_model else "")
                            + "; omit it for an observation"
                        )
                    obs = self.store.observation(identifier)
                else:
                    which = which or "after"
                    if which not in ("before", "after"):
                        raise ValueError("transition image side must be before or after")
                    transition = self.store.transition(identifier)
                    obs = transition["o" if which == "before" else "o_next"]
                from regact.protocols.cwm.viewer import png

                image = (
                    self.comparison_image(identifier)
                    if source == "diagnostic_id" and which == "comparison"
                    else png(self.problem, obs)
                )
                value = {"png_base64": base64.b64encode(image).decode()}
            else:
                raise ValueError("unknown data operation")
            # Keep individual records/images readable; the byte guard bounds bulk queries.
            if (
                op in ("observations", "transitions", "list_observation_ids", "list_transition_ids")
                and len(value) > 1
                and self.options.data_api.max_response_bytes is not None
                and len(canonical(value).encode()) > self.options.data_api.max_response_bytes
            ):
                raise ValueError(
                    f"response exceeds protocol.data_api.max_response_bytes={self.options.data_api.max_response_bytes} bytes; request a smaller batch"
                )
            return value

    @property
    def single_instance(self):
        return self.config.problem.lifecycle is Lifecycle.SINGLE_INSTANCE

    @property
    def commands(self):
        return {**acting_commands(self.options), **reset_commands(self.config, self.problem)}

    def reset_environment(self, kind):
        if self._limit():
            raise ValueError(self.terminal)
        before = self.current_id
        env = self.env.live
        assert env is not None
        try:
            obs = env.reset_explicit(kind, seed=self.config.problem.seed).to_json()
            self.reset_actions += 1
            previous = self.episode
            if previous is not None:
                self.store.finish_episode(previous, "reset_" + kind, {})
                self.resets.append({"episode_id": previous, **self._where()})
            self.episode, self.current_id = self.store.start_episode(
                obs, "reset_" + kind, {"previous_observation_id": before}
            )
        except Exception:
            self.terminal = "environment_or_storage_failure"
            raise
        self.after_reset()
        return {
            "stop_reason": "reset_" + kind,
            "episode_id": self.episode,
            "current_observation_id": self.current_id,
            "observation_ids": [self.current_id],
            "real_actions": 1,
        }

    def after_reset(self):
        pass

    def begin_exploration(self):
        pass

    def exploration_model(self):
        return None

    def open_model(self, stack, model, clock):
        return None

    def controller_input(self, worker, obs):
        return obs

    def predict(self, worker, state, action):
        return None

    def check_prediction(self, predicted, obs, evidence):
        pass

    def after_valid_run(self):
        pass

    def controller_started(self, controller) -> None:
        pass

    def stop_after_step(self) -> str | None:
        """A reason to end the call after a checked step, the model still standing."""
        return None

    def annotate_run(self, result: dict[str, Any]) -> None:
        pass

    def report_contradiction(self, exc: "ModelMismatch", result: dict[str, Any]) -> None:
        """Record the contradiction as a diagnostic and put its counterexample in the result."""
        diagnostic = {
            "kind": exc.kind,
            "predicted": exc.predicted,
            "observed": exc.actual,
            **({"cwm_version": self.accepted["cwm_version"]} if self.accepted else {}),
            **exc.evidence,
        }
        if "transition_id" in exc.evidence:
            t = self.store.transition(exc.evidence["transition_id"])
            diagnostic.update(
                from_observation_id=t["before_obs_id"],
                action=t["action"],
                **self.step_progress(t["o"]),
            )
        if exc.predicted is not None:
            diagnostic["differences"] = summarize(exc.predicted, exc.actual, self.options.feedback)
        result["diagnostic_id"] = self.store.diagnostic({**diagnostic, **exc.states})
        result["counterexample"] = {
            **{
                k: v
                for k, v in diagnostic.items()
                if k not in ("predicted", "observed", "differences")
            },
            **diagnostic_pointer(result["diagnostic_id"]),
        }
        if "differences" in diagnostic:
            result["differences"] = diagnostic["differences"]
        self.save_diagnostic_images([result["counterexample"]])

    def explore(self, actions: list[Any] | None = None) -> dict[str, Any]:
        """Run controller.py, or play ``actions`` (the Act command) through the same loop."""
        model = self.exploration_model()
        bundle, manifest = snapshot(
            self.workdir,
            self.root / "bundles",
            ["controller.py"] if actions is None else [],
            model=model if self.gated else None,
        )
        goal = description(bundle / "controller.py") if actions is None else None
        known = self.store.observation_hashes()
        played = {} if actions is None else {"actions": actions}
        rid = self.store.record(
            "exploration", "running", {"goal": goal, "bundle": bundle.name, **played}
        )
        self.active_request = rid
        result: dict[str, Any] = {
            "exploration_id": rid,
            "goal": goal,
            **played,
            "bundle": bundle.name,
            "manifest": manifest,
            "model_bundle": model.name if model else None,
            **({"cwm_version": self.accepted["cwm_version"]} if self.gated else {}),
            "dataset_version": self.store.version,
            "initial_observation_id": self.initial_id,
            "current_observation_id": self.current_id,
            "episode_id": self.episode,
            "reset_actions": self.reset_actions,
            "stage": "real",
            "new_milestones": [],
            "real_actions": 0,
            "actual_novel_observations": 0,
            **({"predicted_novel_observations": 0} if self.compares else {}),
            "objective_reached": None,
        }
        # Predict immediately before each real action; no preliminary simulation.
        action = None
        if self.single_instance:
            assert self.env.live is not None and self.env.live.last_obs is not None
            obs = self.env.live.last_obs.to_json()
        else:
            obs = self._reset("exploration", exploration_id=rid, bundle=bundle.name)
        result["initial_observation_id"] = self.current_id
        result["observation_sequence"] = [self.current_id]
        result["transition_sequence"] = []
        result["episode_id"] = self.episode
        self.store.update_record(rid, "running", result)
        assert self.episode is not None and self.env.live is not None
        if (
            self.gated
            and not self.single_instance
            and canonical(obs) != canonical(self.initial)
        ):
            self.terminal = "initial_observation_mismatch"
            result["stop_reason"] = self.terminal
            result["diagnostic_id"] = self.store.diagnostic(
                {
                    "kind": self.terminal,
                    "predicted": self.initial,
                    "observed": obs,
                    "observation_id": self.current_id,
                    "initial_observation_id": self.initial_id,
                    "current_observation_id": self.current_id,
                    "episode_id": self.episode,
                    "reset_actions": self.reset_actions,
                }
            )
        else:
            reason = "max_actions_per_RunController"
            evidence: dict[str, Any] = {}
            role = "model"
            call_started = time.monotonic()
            self.step_timings = {}
            self.begin_exploration()
            worker = controller = None
            clock = budgets.AgentClock(self.options.execution.max_seconds_per_RunController)
            try:
                with ExitStack() as stack:
                    worker = self.open_model(stack, model, clock)
                    controller = (
                        stack.enter_context(
                            self.worker(
                                bundle,
                                self.options.execution.max_seconds_per_RunController,
                                clock=clock,
                                load_model=self.gated,
                            )
                        )
                        if actions is None
                        else _ActionList(actions)
                    )
                    role = "controller"
                    controller.call("controller_init")
                    self.controller_started(controller)
                    for _ in budgets.action_indices(self.options.max_actions_per_RunController):
                        if obs["is_done"]:
                            reason = "environment_done"
                            break
                        role = "model" if self.gated else "controller"
                        state = self.controller_input(worker, obs)
                        role = "controller"
                        result["objective_reached"] = controller.call("objective", state=state)
                        if self._limit():
                            reason = self.terminal or "interrupted"
                            break
                        if obs["is_done"]:
                            reason = "environment_done"
                            break
                        if controller.call("is_done", state=state):
                            reason = controller.call("completion_reason", state=state)
                            break
                        cap = self.config.limits.max_actions_per_episode
                        if cap is not None and self.env.live.episode_action_count >= cap:
                            reason = "max_actions_per_episode"
                            break
                        action = controller.call("act", state=state)
                        role = "model"
                        predicted = self.predict(worker, state, action)
                        role = "environment"
                        obs, evidence = self._step(action)
                        result["real_actions"] += 1
                        result["observation_sequence"].append(self.current_id)
                        result["transition_sequence"].append(evidence["transition_id"])
                        result["new_milestones"].extend(evidence.get("new_milestones", []))
                        fingerprint = digest(obs)
                        if fingerprint not in known:
                            known.add(fingerprint)
                            result["actual_novel_observations"] += 1
                            if predicted is not None and digest(predicted) == fingerprint:
                                result["predicted_novel_observations"] += 1
                        if self.terminal == "observation_determinism_violation":
                            reason = self.terminal or "interrupted"
                            result["counterexample"] = public_evidence(evidence)
                            result["diagnostic_id"] = self.store.diagnostic(
                                {"kind": reason, "observed": obs, **evidence}
                            )
                            break
                        role = "model"
                        self.check_prediction(predicted, obs, evidence)
                        if stop := self.stop_after_step():
                            reason = stop
                            break
                        # Always check the final real observation, even at an action cap.
                        state = self.controller_input(worker, obs)
                        role = "controller"
                        result["objective_reached"] = controller.call("objective", state=state)
                    else:
                        reason = (
                            "environment_done" if obs["is_done"] else "max_actions_per_RunController"
                        )
            except TaskStopped:
                # The limit raced with prediction computation; no real action was attempted.
                reason = self.terminal or "interrupted"
            except ModelMismatch as exc:
                reason = exc.kind
                self.report_contradiction(exc, result)
                if self.gated:
                    self.change_phase(MODELING, reason, diagnostic_id=result["diagnostic_id"])
            except (WorkerError, InvalidActionError) as exc:
                reason = (
                    "controller_error"
                    if role == "controller" or isinstance(exc, InvalidActionError)
                    else "model_error"
                )
                if actions is not None and reason == "controller_error":
                    reason = "invalid_action"
                if getattr(exc, "kind", None) == "operation_timeout":
                    reason = self._limit() or "controller_call_time_limit"
                # Controller text leaves the sandbox only through these two fields.
                cap = self.options.feedback.max_controller_error_chars
                result["error"] = budgets.truncate_error(
                    str(exc),
                    cap
                    if reason in AGENT_ERRORS
                    else self.options.feedback.max_error_chars,
                )
                result["error_type"] = getattr(exc, "kind", type(exc).__name__)
                result["error_context"] = dict(getattr(exc, "context", {}))
                if reason == "controller_call_time_limit":
                    result["error_context"]["budget"] = {
                        "value": self.options.execution.max_seconds_per_RunController,
                        "unit": "seconds of controller and CWM code per call",
                    }
                    result["error"] = (
                        "This controller call used up its submitted-code time limit."
                    )

                if (
                    isinstance(exc, InvalidActionError)
                    or result["error_context"].get("callback") == "step"
                ):
                    text = canonical(action)
                    result["error_context"]["action"] = (
                        action if cap is None or len(text) <= cap else budgets.truncate_error(text, cap)
                    )
                if self.gated and reason == "model_error":
                    self.change_phase(MODELING, reason)
            except Exception as exc:
                # Environment/storage faults are framework failures, never controller blame.
                self.terminal = self.terminal or "framework_failure"
                reason = self.terminal
                result["error"] = budgets.truncate_error(
                    f"{type(exc).__name__}: {exc}", self.options.feedback.max_error_chars
                )
                result["error_type"] = "framework_failure"
                result["history_complete"] = False
            result["elapsed_seconds"] = time.monotonic() - call_started
            result["timings"] = {
                "submitted_code_seconds": clock.used,
                **self.step_timings,
                **{
                    f"{name}_close_seconds": proc.close_seconds
                    for name, proc in (("model_worker", worker), ("controller_worker", controller))
                    if getattr(proc, "close_seconds", None) is not None
                },
            }
            result["stop_reason"] = reason
            self.annotate_run(result)
        # A single-instance episode spans several calls; its metrics count all of them.
        steps = self.env.live.episode_action_count
        metrics = self.problem.compute_episode_metrics(Obs.from_json(obs), steps=steps)
        if result["stop_reason"] in AGENT_ERRORS:
            result["observed_metrics_before_error"] = metrics
            metrics = self.problem.failure_metrics(steps=steps)
        result["metrics"] = metrics
        result["aggregate"] = self.problem.aggregate_episode_metrics([metrics])
        if self.problem.is_perfect(result["aggregate"]) and self.terminal not in (
            "observation_determinism_violation",
            "environment_or_storage_failure",
            "framework_failure",
            "initial_observation_mismatch",
        ):
            self.terminal = "solved"
        self._limit()
        if self.phase == EXPLORATION and not result.get("error") and not self.terminal:
            self.after_valid_run()
        self.latest = self._feedback(result)

        # Problem-provided aggregate keys are not universally orderable. Keep best by the
        # existing primary success/progress fields; preserve every full metric vector too.
        def score(r: dict[str, Any]) -> float:
            return self.problem.exploration_score(r.get("aggregate", {}))

        if self.best is None or score(result) > score(self.best):
            self.best = self.latest
        result["current_observation_id"] = self.current_id
        if obs["is_done"]:
            self.store.finish_episode(self.episode, "environment_done", result)
        elif not self.single_instance:
            self.store.finish_episode(self.episode, result["stop_reason"], result)
        self.store.update_record(rid, "completed", result)
        self.active_request = None
        return self._feedback(result)

    @staticmethod
    def _feedback(result: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in result.items() if k != "manifest"}

    def exploration_evidence(self, result: dict[str, Any], *, previews: bool) -> None:
        if result.get("episode_id") is None:
            return
        observations = result.get("observation_sequence", [])
        transitions = result.get("transition_sequence", [])
        result["observation_ids"] = sorted(set(observations))
        result["transition_ids"] = sorted(set(transitions))
        if not previews or not self.options.n_tmp_images_saved_per_exploration:
            return
        selected = select_preview_ids(observations, self.options.n_tmp_images_saved_per_exploration)
        from regact.protocols.cwm.viewer import png

        saved = []
        skipped: dict[str, list[int]] = {}
        for oid in selected:
            try:
                save_preview(self.workdir, oid, png(self.problem, self.store.observation(oid)))
                saved.append(oid)
            except Exception as exc:
                skipped.setdefault(str(exc), []).append(oid)
        if skipped:
            result["image_preview_error"] = budgets.truncate_error(
                "; ".join(
                    f"No preview for observation {', '.join(map(str, ids))}: {reason}"
                    for reason, ids in skipped.items()
                ),
                self.options.feedback.max_error_chars,
            )
            self.event("image_preview_error", error=result["image_preview_error"])
        if saved:
            result["image_observation_ids"] = saved

    def tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.closed:
                return {"error": "Task is closed", "exit_reason": self.terminal}
            if name not in self.commands:
                return {
                    "error": f"{name} is not enabled for this task.",
                    "error_type": "command_unavailable",
                }
            rid = args.get("request_id")
            request = {"tool": name, "args": args}
            if rid:
                try:
                    previous = self.store.request_result(str(rid), request)
                except ValueError as exc:
                    return {"error": str(exc), "error_type": "request_conflict"}
                if previous is not None:
                    return self._with_observation({**previous, "replayed": True})
            previews = False
            preview_error = None
            self.phase_changes = []
            try:
                if set(args) - {"request_id", *(["actions"] if name == "Act" else [])}:
                    raise ValueError(
                        "these tools use fixed workspace files; only request_id is accepted"
                    )
                if name == "Act":
                    self._check_actions(args.get("actions"))
                if name in ("RunController", "Act"):
                    try:
                        clear_images(self.workdir)
                        previews = True
                    except (OSError, ValueError) as exc:
                        preview_error = budgets.truncate_error(
                            f"Could not prepare tmp/images safely: {exc}",
                            self.options.feedback.max_error_chars,
                        )
                        self.event("image_preview_error", error=preview_error)
                if self._limit():
                    raise ValueError(self.terminal)
                if name in reset_commands(self.config, self.problem):
                    response = self.reset_environment(
                        "level" if name == "ResetLevel" else "environment"
                    )
                elif name == "UpdateCodeWorldModel" and self.phase in (MODELING, EXPLORATION):
                    response = self.update()
                elif name == "PlanInCWM" and self.phase == EXPLORATION:
                    response = self.plan()
                elif name == "RunController" and self.phase == EXPLORATION:
                    response = self.explore()
                elif name == "Act" and self.phase == EXPLORATION:
                    response = self.explore(list(args["actions"]))
                else:
                    raise ValueError(
                        f"{name} is unavailable in the {self.phase}: the CWM in world_model/ "
                        "must first be accepted by UpdateCodeWorldModel. If you submitted it in "
                        "the same command, its result says why it was not accepted."
                    )
            except (WorkerError, ValueError, ImportError, SyntaxError, FileNotFoundError) as exc:
                response = {
                    "error": budgets.truncate_error(
                        str(exc), self.options.feedback.max_error_chars
                    ),
                    "error_type": getattr(exc, "kind", type(exc).__name__),
                    "error_context": getattr(exc, "context", {}),
                }
                if getattr(exc, "evidence", None):
                    response["diagnostic_id"] = self.store.diagnostic(exc.evidence)
                if name == "UpdateCodeWorldModel" and self.accepted:
                    response["cwm_version"] = self.accepted["cwm_version"]
                if self.active_request is not None:
                    response = {
                        **self._feedback(self.store.record_payload(self.active_request)),
                        **response,
                    }
                    self.store.update_record(self.active_request, "failed", response)
                    self.active_request = None
            except Exception as exc:
                self.terminal = self.terminal or "framework_failure"
                response = {
                    "error": budgets.truncate_error(
                        f"{type(exc).__name__}: {exc}", self.options.feedback.max_error_chars
                    ),
                    "error_type": "framework_failure",
                }
            if self.active_request is not None:
                self.store.update_record(self.active_request, "failed", response)
                self.active_request = None
            if name in ("RunController", "Act"):
                self.exploration_evidence(response, previews=previews)
                if preview_error:
                    response["image_preview_error"] = preview_error
                if response.get("exploration_id") is not None:
                    self.store.update_record(
                        response["exploration_id"],
                        "failed" if response.get("error") else "completed",
                        response,
                    )
                if self.latest and self.latest.get("exploration_id") == response.get(
                    "exploration_id"
                ):
                    self.latest.update(response)
            self._limit()
            response.update(
                phase=self.phase, exit_reason=self.terminal, dataset_version=self.store.version
            )
            if self.phase_changes:
                response["phase_change"] = {
                    **self.phase_changes[-1],
                    "from": self.phase_changes[0]["from"],
                }
            self.event(name, result=response)
            if rid:
                self.store.remember_request(str(rid), request, response)
            self.persist()
            return self._with_observation(response)

    def _check_actions(self, actions: Any) -> None:
        if not isinstance(actions, list) or not actions:
            raise ValueError("Act takes a non-empty JSON list of actions")
        cap = self.options.max_actions_per_RunController
        if cap is not None and len(actions) > cap:
            raise ValueError(
                f"Act plays at most {cap} actions per call; this list has {len(actions)}. "
                "No action was played."
            )

    def _with_observation(self, response: dict[str, Any]) -> dict[str, Any]:
        """Without the experience buffer, a result shows the current observation (and, with
        vision, saves its image); it is never stored with the result."""
        if self.options.exp_buffer:
            return response
        error = self._save_final_image()
        if error:
            response = {**response, "image_preview_error": error}
        return {**response, "observation": self.store.observation(self.current_id)}

    def _save_final_image(self) -> str | None:
        """Without the buffer and with vision, ``tmp/images/final.png`` is the current observation,
        from the task's start on; returns why it could not be saved."""
        if self.options.exp_buffer or not self.config.agent.vision:
            return None
        from regact.protocols.cwm.viewer import png

        try:
            obs = self.store.observation(self.current_id)
            # Only RunController clears tmp/images; the image follows every command.
            remove_image_file(self.workdir, "final.png")
            save_image_file(self.workdir, "final.png", png(self.problem, obs))
        except (OSError, ValueError) as exc:
            error = f"tmp/images/final.png was not saved: {str(exc)[:300]}"
            self.event("image_preview_error", error=error)
            return error
        return None

    def note_grant(self, name: str, outcome: str, waited: float) -> None:
        with self.lock:
            if not self.closed:
                self.event(f"command_{outcome}", command=name, waited_seconds=round(waited, 3))

    async def shutdown(self, reason: str | None) -> None:
        # Signal active workers before waiting for the coordinator lock. A disconnected
        # HTTP client must not leave real exploration running until its ordinary deadline.
        self.deadline = min(self.deadline, time.monotonic())
        self.terminal = self.terminal or reason or "interrupted"
        await asyncio.to_thread(self.close, self.terminal)

    def close(self, reason: str | None) -> None:
        with self.lock:
            if self.closed:
                return
            self.terminal = self.terminal or reason or "interrupted"
            try:
                if self.episode is not None:
                    self.store.finish_episode(self.episode, self.terminal, {}, status="interrupted")
                    self.episode = None
                if self.active_request is not None:
                    self.store.update_record(
                        self.active_request, "interrupted", {"stop_reason": self.terminal}
                    )
                    self.active_request = None
                self.event("cwm_run_finished", reason=self.terminal)
                self.persist()
                if self.terminal not in SKIPPED_EXITS:
                    self.deadline = float("inf")  # shutdown brought it forward to stop the workers
                    try:
                        self.evaluation = evaluate(self)
                    except Exception as exc:
                        self.event("evaluation_failed", error=f"{type(exc).__name__}: {exc}"[:500])
                    self.persist()
                    if self.evaluation and self.context is not None:  # the loop saved it earlier
                        self.context.experiment.save(str(self.output / "logs/experiment_state.json"))
            finally:
                try:
                    self.env.close()
                finally:
                    self.store.close()
                    self.closed = True


def public_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """A recorded step as counterexamples name it, the same way validation does."""
    return {
        "episode_id": evidence["episode_id"],
        "step": evidence["step_index"] + 1,  # actions applied in that episode
        "observation_id": evidence["after_obs_id"],
        "transition_id": evidence["transition_id"],
        **(
            {"conflicting_witnesses": evidence["conflicting_witnesses"]}
            if evidence.get("conflicting_witnesses")
            else {}
        ),
    }


def _public_transition(t: dict[str, Any]) -> dict[str, Any]:
    """The data API's transition record, with the key names agents expect."""
    return {
        "transition_id": t["transition_id"],
        "observation_id": t["before_obs_id"],
        "action": t["action"],
        "next_observation_id": t["after_obs_id"],
        "observation": t["o"],
        "next_observation": t["o_next"],
    }


class ModelMismatch(Exception):
    def __init__(
        self,
        kind: str,
        predicted: Any,
        actual: Any,
        evidence: dict[str, Any],
        states: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(kind)
        self.kind, self.predicted, self.actual, self.evidence = kind, predicted, actual, evidence
        self.states = states or {}  # the model's States, kept in the diagnostic only


class ManagedTool(Tool):
    def __init__(self, name: str, coordinator: ManagedCoordinator) -> None:
        self._name, self.coordinator = name, coordinator

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self.coordinator.commands[self.name]

    @property
    def input_schema(self) -> dict[str, Any]:
        if self.name == "Act":
            return {
                "type": "object",
                "properties": {"actions": {"type": "array", "items": {}, "minItems": 1}},
                "required": ["actions"],
                "additionalProperties": False,
            }
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    async def call(self, args: dict[str, Any], context: ToolContext) -> ToolOutput:
        from regact.protocols.cwm.feedback import format_feedback, render_feedback, summary_line

        if args and (self.name != "Act" or set(args) != {"actions"}):
            return ToolOutput(
                data=format_feedback(
                    {
                        "status": "Refused",
                        "message": (
                            "PlanInCWM takes no arguments; it reads goal.py and the accepted CWM from world_model/*."
                            if self.name == "PlanInCWM"
                            else "Act takes one argument: actions, a JSON list of actions."
                            if self.name == "Act"
                            else f"{self.name} takes no arguments."
                        ),
                    }
                ),
                is_error=True,
            )
        internal_args: dict[str, Any] = dict(args)
        if context.detail.get("request_id"):
            internal_args["request_id"] = context.detail["request_id"]
        # Only shell-issued commands can be multiplied inside one tool call.
        if (
            context.detail.get("channel") == "control"
            and self.coordinator.options.one_command_per_tool_call
        ):
            outcome, waited = await self.coordinator.grants.claim(
                self.name, internal_args.get("request_id")
            )
            if outcome != "granted" or waited >= GRANT_WAIT_LOGGED_SECONDS:
                await asyncio.to_thread(
                    self.coordinator.note_grant,
                    self.name,
                    "delayed" if outcome == "granted" else outcome,
                    waited,
                )
            if outcome == "refused":
                message = (
                    f"Only one {self.name} is accepted per tool call, and one was "
                    f"already issued since your last tool call started. This "
                    f"{self.name} was NOT executed. To run it, issue {self.name} "
                    "again in a new tool call. Commands issued by a loop or a "
                    "background process are refused the same way."
                )
                return ToolOutput(
                    data=format_feedback({"status": "Refused", "message": message})
                    if self.coordinator.options.exp_buffer
                    else f"{self.name}: refused. {message}",
                    is_error=True,
                )
        job = asyncio.create_task(
            asyncio.to_thread(self.coordinator.tool, self.name, internal_args)
        )
        try:
            result = await asyncio.shield(job)
        except asyncio.CancelledError:
            # Never release ownership while its real execution is still running.
            self.coordinator.deadline = min(self.coordinator.deadline, time.monotonic())
            while not job.done():
                try:
                    await asyncio.shield(job)
                except asyncio.CancelledError:
                    continue
            raise
        options, limits = self.coordinator.options, self.coordinator.config.limits
        if "observation" in result:
            text = summary_line(self.name, result, options, limits) + "\n" + observation_text(
                result["observation"], self.coordinator.problem.frame_cells
            )
        else:
            text = render_feedback(self.name, result, options, limits)
        return ToolOutput(data=text, is_error=bool(result.get("error")))


@dataclasses.dataclass(kw_only=True)
class ManagedSession(ProtocolSession):
    coordinator: ManagedCoordinator

    def stop_reason(self) -> str | None:
        return self.coordinator.terminal

    def resume_notice(self) -> str:
        notice = self.coordinator.next_step()
        if self.coordinator.options.exp_buffer:
            return notice + " `data_api.summary()` gives the current position."
        current = self.coordinator.store.observation(self.coordinator.current_id)
        return notice + "\n\nThe current observation:\n\n" + observation_text(
            current, self.coordinator.problem.frame_cells
        )

    def first_observation_text(self) -> str | None:
        if self.coordinator.options.exp_buffer:
            return None
        return observation_text(self.coordinator.initial, self.coordinator.problem.frame_cells)

    def task_metrics(self) -> dict[str, Any] | None:
        return self.coordinator.task_metrics()

    def tool_call_started(self, call_id: str) -> None:
        self.coordinator.grants.call_started(call_id)

    def tool_call_finished(self, call_id: str) -> None:
        self.coordinator.grants.call_finished(call_id)

    def reminder(self, reminders: int) -> str:
        return self.coordinator.problem.continue_reminder(self.coordinator.task) + "\n" + self.coordinator.next_step()

    def interaction_guidance(self) -> str:
        return ""

    async def prepare(self, stop: StopSignal | None = None) -> None:
        context = self.coordinator.context
        if context is not None:
            context.experiment.save(str(self.coordinator.output / "logs/experiment_state.json"))
        await asyncio.to_thread(self.coordinator.collect_initial, stop)

    def on_start(self, start: float, seconds: float | None) -> None:
        self.coordinator.deadline = start + seconds if seconds is not None else float("inf")
        self.coordinator.started = start

    async def close(self) -> None:
        context = self.coordinator.context
        await self.coordinator.shutdown(context.experiment.exit_reason if context else None)
