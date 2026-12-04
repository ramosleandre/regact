#!/usr/bin/env python3
"""Aggregate a regact benchmark tree into a model x task table.

Walks <bench_root>/<experiment>/<stamp>/<task>/ run dirs (the layout run_exp
writes; `bench_regact.sh` makes one experiment dir per task), reads each run's
config.json + experiment_state.json + final results, and prints a success-rate
pivot (rows = tasks, columns = models) plus a per-run detail table. vanilla/CWM runs have no
final result; they are read from their own experience store (see ``_managed_metrics``).

    python scripts/bench_aggregate.py experiments/bench_2026-08-08
    python scripts/bench_aggregate.py <root> --csv out.csv --json out.json

Stdlib only, read-only; safe to run on a live tree (partial runs show as n/a).
By default only the LATEST stamp of each experiment counts; --all-stamps keeps
every rerun.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

_ATTEMPT_RE = re.compile(r"attempt_\d+")
_CONTRADICTIONS = ("prediction_mismatch", "reconstruction_mismatch", "compression_ratio")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _count_lines(path: Path, *predicates: tuple[str, str]) -> dict[str, int]:
    """Count JSONL lines per label, where a (label, needle) predicate matches when
    the line's parsed dict has that needle as its ``type``/``event`` value."""
    counts = {label: 0 for label, _ in predicates}
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = record.get("type") or record.get("event")
        for label, needle in predicates:
            if kind == needle:
                counts[label] += 1
    return counts


def _uninformative_rate(path: Path) -> float | None:
    """Share of a run's tool calls that taught it nothing, or None if it made none.

    A call is uninformative when its result comes back EMPTY, or when its (command, result)
    pair has already occurred in the run - same input, same output, no news. The empty half
    catches the silent-heredoc loop; the duplicate half catches informative-LOOKING repetition,
    which the empty test alone scores as healthy: a GLM run issuing ``ls -la`` a hundred times
    for a byte-identical listing reads as 8% blind and 72% uninformative. Deliberately
    parser-free - deciding from command text whether a call did anything defeats multi-line
    shell, and cost two people a night of contradictory numbers. Codex's file edits
    (``apply_patch``) are logged with their paths only, never their content, so two different
    edits of one file look identical: only the empty half applies to them.
    """
    if not path.exists():
        return None
    seen: set[tuple[str, str]] = set()
    calls = uninformative = 0
    pending: str | None = None
    edit = False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = record.get("type")
        if kind == "ToolCall":
            pending = json.dumps(record.get("input") or {}, sort_keys=True)
            edit = record.get("name") == "apply_patch"
        elif kind == "ToolResult" and pending is not None:
            output = record.get("output") or record.get("content") or ""
            if isinstance(output, (dict, list)):
                output = json.dumps(output, sort_keys=True)
            output = str(output).strip()
            calls += 1
            if output in ("(no output)", "") or (not edit and (pending, output) in seen):
                uninformative += 1
            seen.add((pending, output))
            pending = None
    return uninformative / calls if calls else None


def collect_runs(root: Path, *, all_stamps: bool) -> list[dict[str, Any]]:
    """One row per (experiment, stamp, task) run dir found under ``root``.

    A run dir is any directory that holds a ``config.json`` next to a ``logs/`` or
    ``workdir/``; they are found at any depth via rglob, so both a flat
    ``root/exp/stamp/task`` and a model-grouped ``root/model/exp/stamp/task``
    layout work.

    Without ``all_stamps``, repeats of one cell collapse to the newest - but only repeats that
    can be TOLD APART from separate attempts. A cell's attempts are identified by
    ``launch.attempt_index`` when the launcher recorded one, else by an ``attempt_N`` dir, else
    by the stamp itself; only a collision WITHIN one identity is a rerun. So a fan-out that gives
    each attempt its own job (``n_attempts_per_task=1``, no ``attempt_N`` dir) keeps all of them,
    and never silently reports five attempts as one.
    """
    rows: list[dict[str, Any]] = []
    for config_path in sorted(root.rglob("config.json")):
        run_dir = config_path.parent
        if not ((run_dir / "logs").is_dir() or (run_dir / "workdir").is_dir()):
            continue  # a stray config.json, not a run dir
        config = _read_json(config_path)
        if config is None:
            continue
        # n_attempts_per_task>1 nests each run one level deeper, as <task>/attempt_N: the run dir
        # holds the artifacts, but the task name is its parent's.
        task_dir = run_dir.parent if _ATTEMPT_RE.fullmatch(run_dir.name) else run_dir
        attempt = int(run_dir.name.removeprefix("attempt_")) if task_dir is not run_dir else None
        # A launcher that fans out one job per attempt knows the index the layout cannot express;
        # it wins, because it distinguishes a rerun from an attempt and nothing on disk can.
        recorded = (config.get("launch") or {}).get("attempt_index")
        if recorded is not None:
            attempt = int(recorded)
        stamp = task_dir.parent
        rows.append(
            _run_row(stamp.parent.name, stamp.name, task_dir.name, run_dir, config, attempt)
        )
    if all_stamps:
        return rows
    # Latest-stamp-wins collapses RERUNS of one cell. But a fan-out that launches one job per
    # (task, attempt) uses n_attempts_per_task=1, which writes no attempt_N dir - so its attempts are
    # distinguished ONLY by stamp and this would silently keep one and discard the rest. Nothing on
    # disk separates "a rerun" from "another attempt", so when there is no attempt marker the stamp
    # IS the identity: count them all. Over-counting a rerun is visible as a raised n; dropping
    # attempts is not visible at all.
    latest: dict[tuple[str, str, Any], dict[str, Any]] = {}
    superseded = 0
    for row in rows:
        identity = row["attempt"] if row["attempt"] is not None else row["stamp"]
        key = (row["experiment"], row["task"], identity)
        if key not in latest:
            latest[key] = row
            continue
        superseded += 1  # same identity, two stamps: a genuine rerun, newest wins
        if row["stamp"] > latest[key]["stamp"]:
            latest[key] = row
    kept = list(latest.values())
    if superseded:
        print(
            f"note: {superseded} run(s) share an attempt identity with a later stamp and were "
            "read as reruns; the newest of each was kept.",
            file=sys.stderr,
        )
    _warn_ambiguous_stamps(kept)
    return kept


def _warn_ambiguous_stamps(rows: list[dict[str, Any]]) -> None:
    """Name the cells whose repeats cannot be classified, instead of quietly picking a meaning."""
    seen: dict[tuple[str, str], int] = collections.Counter()
    for row in rows:
        if row["attempt"] is None:
            seen[(row["experiment"], row["task"])] += 1
    repeated = sorted(cell for cell, n in seen.items() if n > 1)
    if not repeated:
        return
    print(
        f"warning: {len(repeated)} cell(s) have several timestamped runs and no attempt_N marker, "
        "so a repeat cannot be told from an attempt; ALL are counted. If these are reruns rather "
        "than attempts, remove the superseded directories.",
        file=sys.stderr,
    )
    for experiment, task in repeated[:5]:
        print(f"  ambiguous: {experiment}/{task} x{seen[(experiment, task)]}", file=sys.stderr)


_RANK = {"stub": 0, "trivial": 1, "reasoned": 2}


def _classify_act(act: ast.FunctionDef) -> str:
    """``reasoned`` vs ``trivial`` for a found ``act`` body (the leaf judgement)."""
    body = [
        s for s in act.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    # Any control flow or bound state is reasoning about the situation.
    if any(isinstance(n, (ast.If, ast.For, ast.While, ast.Assign, ast.AugAssign)) for n in body):
        return "reasoned"
    # A single return: reasoned only if it reads the obs beyond the action list.
    reads = {
        n.attr
        for n in ast.walk(act)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "obs"
    }
    return "reasoned" if reads - {"available_actions"} else "trivial"


def _resolve_local_module(
    module: str | None, level: int, current_dir: Path, root: Path
) -> Path | None:
    """The workdir file an import names, or None if it isn't a local module.

    Absolute ``code_library.smart_controller`` -> ``<root>/code_library/smart_controller.py``;
    relative ``.base_controller`` -> alongside the importing file.
    """
    if level:
        base = current_dir
        for _ in range(level - 1):
            base = base.parent
        parts = module.split(".") if module else []
        return base.joinpath(*parts).with_suffix(".py") if parts else None
    if not module:
        return None
    return root.joinpath(*module.split(".")).with_suffix(".py")


def _classify_source(
    source: str, current_dir: Path, root: Path, seen: set[Path], depth: int
) -> str:
    """Classify the ``act`` a controller ultimately runs, following subclassing into
    agent-written local modules when ``solution.py`` is only a thin subclass."""
    if "raise NotImplementedError" in source:
        return "stub"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "unparsable"
    act = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "act"), None
    )
    if act is not None:
        return _classify_act(act)
    if depth <= 0:
        return "unparsable"
    # No local ``act``: the real controller lives in an agent-written module that
    # solution.py either subclasses or instantiates in get_controller. code_library/
    # is seeded empty, so every locally-importable module is the agent's - follow
    # each into the workdir and take the strongest ``act`` found (scaffold files have
    # no ``act`` and contribute nothing).
    best: str | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        path = _resolve_local_module(node.module, node.level, current_dir, root)
        if path is None or path in seen or not path.is_file():
            continue
        seen.add(path)
        found = _classify_source(
            path.read_text(encoding="utf-8"), path.parent, root, seen, depth - 1
        )
        if best is None or _RANK.get(found, -1) > _RANK.get(best, -1):
            best = found
    return best if best is not None else "unparsable"


def _classify_controller(solution_path: Path) -> str:
    """Classify the submitted controller by what its ``act`` actually does.

    The benchmark's core question is whether the agent writes a *real* policy, so
    "not the stub" is not enough - a Phase-0 baseline that returns a constant or
    ``available_actions[0]`` is a genuine edit but reads nothing from the obs.

    - ``stub``: untouched scaffold (``raise NotImplementedError``);
    - ``trivial``: a single return that ignores the observation's content
      (a constant, or ``available_actions[i]`` / a random pick over them);
    - ``reasoned``: anything that inspects the obs (``obs.frame``/``obs.info``,
      branching, loops, kept state) to choose the action;
    - ``missing`` / ``unparsable`` when the file is absent or not valid Python.

    When ``solution.py`` is a thin subclass of an agent-written ``code_library/``
    module (a common pattern for the more sophisticated agents), the real ``act``
    lives in that module - so the base-class import is followed to classify it,
    rather than reporting ``unparsable``. The follow needs the sibling modules
    present (the full workdir); a lone solution.py falls back to ``unparsable``.
    """
    try:
        source = solution_path.read_text(encoding="utf-8")
    except OSError:
        return "missing"
    root = solution_path.parent
    return _classify_source(source, root, root, {solution_path}, depth=5)


_SOLVE_THRESHOLD = 0.6
# Pre-registered on 2026-09-15 from bench-01, BEFORE any 03 number was read: the affected arms
# sat at 8/24/25% and every unaffected one at 0-1%, so 5% separates them with margin either side.
_REASONING_ONLY_DEGRADED = 0.05


# Native tool markup a bash-family extractor cannot use. Pre-registered from bench-04, where
# Kimi-K2.6 stands alone (11.5% of its fo completions, 54.5% of po, individual runs at 80-82%)
# against 0.0-0.9% for every other arm - the same 5% line the truncation rate uses, because the
# harm is identical: a completion that produced nothing the harness could act on.
_UNPARSED_MARKUP = ("<|tool_call", "<tool_call>")
_UNPARSED_MARKUP_DEGRADED = 0.05


def _unparsed_markup_rate(path: Path) -> float | None:
    """Share of a run's completions that emitted native tool markup nothing could parse.

    Disjoint from :func:`_reasoning_only_rate` by construction: that one requires EMPTY visible
    text, this one requires text carrying the markup. A model speaking its own dialect into an
    arm taught a different one loses the turn exactly as a truncated model does, so the run is a
    harness loss rather than a failure of the policy it was writing.
    """
    if not path.exists():
        return None
    calls = total = unparsed = 0
    text: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = record.get("type")
        if kind == "ToolCall":
            calls += 1
        elif kind == "TextDelta":
            text.append(record.get("text") or "")
        elif kind in ("IterationComplete", "TurnComplete"):
            total += 1
            if calls == 0 and any(m in "".join(text) for m in _UNPARSED_MARKUP):
                unparsed += 1
            calls = 0
            text = []
    return unparsed / total if total else None


def _reasoning_only_rate(path: Path) -> float | None:
    """Share of a run's completions that produced only hidden reasoning, or None if it has none.

    A completion is reasoning-only when it made NO tool call, its visible text is empty, and its
    reasoning is not. That is the shape alancode's bash-fence stop string leaves when it fires
    inside a thinking model's reasoning channel: llama.cpp strips the stop, so the fence is never
    present to search for - the reasoning simply ends where it would have opened. Counting the
    SHAPE rather than the fence is the whole trick; looking for the fence returns 0% on every
    affected arm and would clear a bug that is there (measured 2026-09-15: DeepSeek 24%, Kimi 25%,
    MiniMax 8%, against 0-1% on arms whose stop is ``</tool_call>``).
    """
    if not path.exists():
        return None
    calls = total = reasoning_only = 0
    text: list[str] = []
    think: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = record.get("type")
        if kind == "ToolCall":
            calls += 1
        elif kind == "TextDelta":
            text.append(record.get("text") or "")
        elif kind == "ThinkingDelta":
            think.append(record.get("text") or "")
        elif kind in ("IterationComplete", "TurnComplete"):  # TurnComplete = the bench-01 schema
            total += 1
            if calls == 0 and not "".join(text).strip() and "".join(think).strip():
                reasoning_only += 1
            calls = 0
            text = []
            think = []
    return reasoning_only / total if total else None


def _episodes_shortfall(row: dict[str, Any], configured: int | None) -> int | None:
    """How many episodes the reported cell is short of what the run asked for, if any.

    A final evaluation can end early, and the count it actually managed is what its error bar
    is built from - a 1.00 over 3 episodes is a 12% coincidence when the true rate is 0.5, not
    a solve. Measured in this round: 158 finals ran the configured 10, 15 ran fewer, and 8 ran
    ZERO while still recording success_rate 0.0 - a false zero indistinguishable from failure.
    """
    ran = row.get("n_episodes")
    if ran is None or configured is None or ran >= configured:
        return None
    return configured - ran


def _primary_score(aggregate: dict[str, Any]) -> float | None:
    """A cell's headline score, problem-agnostic: MiniGrid's ``success_rate``, or - for ARC, which
    renamed that away - ``mean_levels_completion_rate`` (graded mean fraction of levels cleared), so
    the pivot and outcome classification stay meaningful across both problem families.

    An evaluation that ran ZERO episodes measured nothing, and the 0.0 it records is a default
    rather than a result - reporting it as a score puts a false zero in the table, where it reads
    exactly like a model that tried and failed."""
    if aggregate.get("n_episodes") == 0:
        return None
    score = aggregate.get("success_rate")
    return score if score is not None else aggregate.get("mean_levels_completion_rate")


def _classify_outcome(
    success_rate: float | None,
    exit_reason: str | None,
    controller_crashed: bool = False,
    reasoning_only_rate: float | None = None,
    unparsed_markup_rate: float | None = None,
    exit_task_enabled: bool = True,
    submissions: int | None = None,
) -> str:
    """Whether a cell's score is a trustworthy capability signal.

    The 0.0s are not equal: a model that ended cleanly and genuinely failed is real
    data, but one the harness killed mid-run (the empty_response reasoning-only-turn
    bug -> exit ``agent_api``) or that ran out of walltime tells us nothing about
    capability. Separating them stops the reasoning-model bias (the over-thinkers are
    the ones killed) from being misread as incapacity.

    - ``solve``: scored at/above the solve threshold - reliable;
    - ``genuine-fail``: a clean ``agent_exit`` with a sub-threshold score - reliable;
    - ``harness-killed``: exited ``agent_api`` (the pre-nudge empty_response wall) - UNRELIABLE;
    - ``unparsed-markup``: exited cleanly, but that share of its completions emitted native tool
      markup the arm's extractor could not read - the model spoke a dialect it was not taught, so
      those turns are a harness loss rather than a policy failure;
    - ``truncated``: exited CLEANLY, but ``_REASONING_ONLY_DEGRADED`` or more of its completions
      were cut to reasoning alone - UNRELIABLE. The ``agent_api`` wall only catches truncation
      severe enough to kill the run; on bench-01 it caught NOTHING, and all 23 runs of the three
      affected arms exited ``agent_exit`` and were scored as clean failures with a quarter of
      their turns destroyed. Partial damage is the common case, so exit_reason alone cannot see it;
    - ``walltime``: hit the walltime before finishing - UNRELIABLE, EXCEPT where the run had no
      way to end itself. With ``exit_task_enabled=False`` a run stops only on a perfect score, so
      reaching the attempt limit is the designed ending, not a failure to finish, and a run that
      SUBMITTED carries a score it earned. One that never submitted was scored only by
      ``FinalizeControllerHook``, so that number is ours rather than the model's and stays
      unreliable under either design (the same split :func:`_walltime_bucket` draws);
    - ``no-final``: no scored result (still running, or killed before teardown);
    - ``controller-crashed``: EVERY episode raised, so the controller never ran. Distinct
      from a 0.0, which the table otherwise renders identically - one is a policy that
      loses, the other is code that does not execute, and only the first is about ability;
    - the raw exit reason for any other terminal state.
    """
    if controller_crashed:
        return "controller-crashed"
    if success_rate is not None and success_rate >= _SOLVE_THRESHOLD:
        return "solve"
    if exit_reason == "agent_api":
        return "harness-killed"
    # A budgeted run (no ExitTask) that submitted ended the only way it could, so it is read
    # exactly like a clean exit; without a submission the score is the harness's, not the model's.
    budgeted_end = (
        exit_reason == "walltime_limit" and not exit_task_enabled and (submissions or 0) > 0
    )
    if exit_reason == "walltime_limit" and not budgeted_end:
        return "walltime"
    if exit_reason == "agent_exit" or budgeted_end:
        if success_rate is None:
            return "no-final"
        if reasoning_only_rate is not None and reasoning_only_rate >= _REASONING_ONLY_DEGRADED:
            return "truncated"
        if unparsed_markup_rate is not None and unparsed_markup_rate >= _UNPARSED_MARKUP_DEGRADED:
            return "unparsed-markup"
        return "genuine-fail"
    if exit_reason:  # any other terminal state (loop_crash, interrupted, ...)
        return str(exit_reason)
    return "no-final"  # no exit reason recorded: still running / killed before teardown


# vanilla and CWM never submit a policy for independent evaluation: their evidence is the run's
# own experience store, so they get their own reader and outcome classes.
_MANAGED_PROTOCOLS = frozenset(
    {
        "vanilla",
        "cwm",
        "cwm_tool",
        "cwm_tool_with_feedback",
        "cwm_tool_with_stop",
        "cwm_tool_after_level1",
    }
)
# A native step, store commit or worker teardown takes milliseconds when healthy; one that took
# longer than this was the infrastructure stalling (a FULL-sync commit on a slow shared
# filesystem blocked for minutes on Adastra), so the run's budget went to waiting, not playing.
_INFRA_STALL_SECONDS = 10.0


def _protocol(config: dict[str, Any]) -> str:
    """The run's workflow; runs written before the protocol boundary are policy_search."""
    raw = config.get("protocol")
    name = raw.get("name") if isinstance(raw, dict) else raw
    return str(name or "policy_search")


def _managed_metrics(task_dir: Path, call_budget: float | None = None) -> dict[str, Any]:
    """Best progress and call counts of a vanilla/CWM run, read from its experience store.

    The score is the best controller call, not a final re-score (there is none): progress the
    agent's own controllers reached, so the initial random collection is never credited to it.
    """
    metrics: dict[str, Any] = {
        "success_rate": None,
        "mean_levels_completed": None,
        "controller_calls": None,
        "mismatches": None,
        "cwm_accepted": None,
        "cwm_rejected": None,
        "slowest_infra_seconds": None,
        "novel_prediction_rate": None,
    }
    store = task_dir / "cwm" / "experience.sqlite3"
    if not store.exists():
        return metrics
    try:
        with sqlite3.connect(f"file:{store}?mode=ro", uri=True) as con:
            records = con.execute("SELECT kind, status, payload FROM records").fetchall()
    except sqlite3.Error:
        return metrics
    calls = [json.loads(payload) for kind, _, payload in records if kind == "exploration"]
    validations = collections.Counter(status for kind, status, _ in records if kind == "validation")
    scored = [
        (score, (call.get("aggregate") or {}).get("mean_levels_completed"))
        for call in calls
        if (score := _primary_score(call.get("aggregate") or {})) is not None
    ]
    best = max(scored, key=lambda item: item[0]) if scored else (None, None)
    # As regact.protocols.cwm.store.novel_prediction, the lower bound included.
    met = predicted = 0
    for call in calls:
        if not call.get("model_bundle"):
            continue
        novel = call.get("actual_novel_observations") or 0
        hit = call.get("predicted_novel_observations")
        met += novel
        predicted += (
            max(0, novel - (call.get("stop_reason") in _CONTRADICTIONS)) if hit is None else hit
        )
    spans = [
        seconds
        for call in calls
        for name, seconds in (call.get("timings") or {}).items()
        if name.endswith("max_seconds") or name.endswith("close_seconds")
    ]
    if call_budget:  # runs recorded before per-step timings still show a call outliving its cap
        spans += [
            call["elapsed_seconds"] - call_budget for call in calls if call.get("elapsed_seconds")
        ]
    metrics.update(
        slowest_infra_seconds=max(spans) if spans else None,
        success_rate=best[0],
        mean_levels_completed=best[1],
        controller_calls=len(calls),
        mismatches=sum(call.get("stop_reason") == "prediction_mismatch" for call in calls),
        cwm_accepted=validations.get("accepted", 0),
        cwm_rejected=validations.get("rejected", 0),
        novel_prediction_rate=round(predicted / met, 3) if met else None,
    )
    return metrics


def _managed_controller_path(workdir: Path) -> Path:
    """The agent's controller file; runs from before the v5 rename named it exploration.py."""
    current = workdir / "controller.py"
    legacy = workdir / "exploration.py"
    return legacy if not current.exists() and legacy.exists() else current


def _classify_managed_outcome(
    success_rate: float | None,
    exit_reason: str | None,
    controller_calls: int | None,
    reasoning_only_rate: float | None = None,
    unparsed_markup_rate: float | None = None,
    slowest_infra_seconds: float | None = None,
) -> str:
    """:func:`_classify_outcome` for vanilla/CWM. These runs cannot end themselves, so every
    budget limit is the designed ending; what stays unreliable is a harness loss, and a run
    whose controllers never ran (``no-calls``) - its empty score is not a policy failing. An
    ``infra-stall`` run lost budget to the infrastructure, so even a solve is not comparable."""
    if slowest_infra_seconds is not None and slowest_infra_seconds > _INFRA_STALL_SECONDS:
        return "infra-stall"
    if success_rate is not None and success_rate >= _SOLVE_THRESHOLD:
        return "solve"
    if exit_reason == "agent_api":
        return "harness-killed"
    if not exit_reason:
        return "no-final"
    if not controller_calls:
        return "no-calls"
    if reasoning_only_rate is not None and reasoning_only_rate >= _REASONING_ONLY_DEGRADED:
        return "truncated"
    if unparsed_markup_rate is not None and unparsed_markup_rate >= _UNPARSED_MARKUP_DEGRADED:
        return "unparsed-markup"
    return "genuine-fail"


def _run_row(
    experiment: str,
    stamp: str,
    task: str,
    task_dir: Path,
    config: dict[str, Any],
    attempt: int | None = None,
) -> dict[str, Any]:
    agent = config.get("agent", {})
    model = str(agent.get("model") or "?").removeprefix("openai/")
    state = _read_json(task_dir / "logs" / "experiment_state.json") or {}
    budget_s = (config.get("limits") or {}).get("max_seconds_per_task")
    duration_s = state.get("duration_s")
    # How much of its wall budget the run actually used. On a COMPLETE tree this separates the two
    # things a `no-final` hides: ~1.0 means the run exhausted its budget and THEN died, which for
    # any tree written before the loop persisted its verdict ahead of teardown means the verdict
    # was lost in the final re-score rather than never decided; a smaller value means it died
    # early - a node, an OOM, a cancellation.
    #
    # Meaningless on a LIVE tree: a still-running cell's duration is climbing toward its budget,
    # so it is indistinguishable from one that stopped there. Read it only once a round is done.
    budget_used = round(duration_s / budget_s, 3) if budget_s and duration_s is not None else None
    reasoning_only = _reasoning_only_rate(task_dir / "logs" / "transcript.jsonl")
    unparsed_markup = _unparsed_markup_rate(task_dir / "logs" / "transcript.jsonl")
    exit_task_enabled = bool((config.get("controller") or {}).get("exit_task_enabled", True))
    final = _read_json(task_dir / "workdir" / "submissions" / "final" / "results.json") or {}
    aggregate = final.get("aggregate", {})
    transcript = _count_lines(
        task_dir / "logs" / "transcript.jsonl",
        ("tool_calls", "ToolCall"),
        ("turns", "UserMessage"),
    )
    events = _count_lines(
        task_dir / "logs" / "events.jsonl",
        ("agent_errors", "agent_error"),
        ("error_retries", "agent_error_retry"),
    )
    row = {
        "experiment": experiment,
        "stamp": stamp,
        "task": task,
        "attempt": attempt,
        "agent": agent.get("name", "?"),
        "model": model,
        "protocol": _protocol(config),
        "seed": (config.get("problem") or {}).get("seed"),
        "controller": _classify_controller(task_dir / "workdir" / "solution.py"),
        "outcome": _classify_outcome(
            _primary_score(aggregate),
            state.get("exit_reason"),
            controller_crashed=bool(aggregate.get("n_errors")) and not aggregate.get("n_episodes"),
            reasoning_only_rate=reasoning_only,
            unparsed_markup_rate=unparsed_markup,
            exit_task_enabled=exit_task_enabled,
            submissions=state.get("submission_count"),
        ),
        "exit_task_enabled": exit_task_enabled,
        "budget_used": budget_used,
        "reasoning_only_rate": reasoning_only,
        "unparsed_markup_rate": unparsed_markup,
        "success_rate": _primary_score(aggregate),  # MiniGrid success_rate or ARC completion rate
        "tail_mean": _tail_mean(task_dir)[0],  # the same controller's neighbourhood, for stability
        "episodes_asked": (config.get("controller") or {}).get("n_episodes"),
        "n_episodes": aggregate.get("n_episodes"),  # episodes SCORED; errored ones are excluded
        "n_errors": aggregate.get("n_errors"),
        "mean_levels_completed": aggregate.get("mean_levels_completed"),
        "exit_reason": state.get("exit_reason"),
        "last_error_category": state.get("last_error_category"),
        "submissions": state.get("submission_count"),
        "duration_s": state.get("duration_s"),
        "env_moves": state.get("env_moves"),
        "uninformative_rate": _uninformative_rate(task_dir / "logs" / "transcript.jsonl"),
        "tool_calls": transcript["tool_calls"],
        "turns": transcript["turns"],
        "agent_errors": events["agent_errors"],
        "error_retries": events["error_retries"],
    }
    if row["protocol"] in _MANAGED_PROTOCOLS:
        execution = (config.get("protocol") or {}).get("execution") or {}
        # Runs before the rename recorded max_seconds_per_controller_call.
        budget = execution.get(
            "max_seconds_per_RunController", execution.get("max_seconds_per_controller_call")
        )
        managed = _managed_metrics(task_dir, budget)
        row.update(
            managed,
            controller=_classify_controller(_managed_controller_path(task_dir / "workdir")),
            outcome=_classify_managed_outcome(
                managed["success_rate"],
                state.get("exit_reason"),
                managed["controller_calls"],
                reasoning_only_rate=reasoning_only,
                unparsed_markup_rate=unparsed_markup,
                slowest_infra_seconds=managed["slowest_infra_seconds"],
            ),
            tail_mean=None,
            episodes_asked=None,
            n_episodes=None,
            n_errors=None,
        )
    return row


_TAIL_SUBMISSIONS = 20


def _tail_mean(task_dir: Path, k: int = _TAIL_SUBMISSIONS) -> tuple[float | None, int]:
    """Mean score of the last ``k`` numbered submissions, and how many were averaged.

    The reported cell is one evaluation of one controller, and at ``n_episodes=10`` a
    success_rate carries a standard error near 0.15 - so a cell can land high or low by luck.
    Averaging the run's own recent submissions gives a second, independent reading of the same
    controller's neighbourhood; where the two agree the cell is trustworthy, and where they
    diverge the reader can see it rather than having to remember which cells were lucky.
    """
    subs = task_dir / "workdir" / "submissions"
    if not subs.is_dir():
        return None, 0
    scored: list[tuple[int, float]] = []
    for entry in subs.iterdir():
        if entry.name == "final" or not entry.is_dir():
            continue
        digits = "".join(ch for ch in entry.name if ch.isdigit())
        score = _primary_score((_read_json(entry / "results.json") or {}).get("aggregate", {}))
        if digits and score is not None:
            scored.append((int(digits), score))
    if not scored:
        return None, 0
    tail = [score for _, score in sorted(scored)[-k:]]
    return sum(tail) / len(tail), len(tail)


def _walltime_bucket(row: dict[str, Any]) -> str | None:
    """Which kind of walltime cut this run was, or ``None`` if it did not hit the walltime.

    One ``exit_reason`` covers two opposite outcomes. A run capped after genuinely iterating
    carries a score the model earned; one that never submitted was scored only by
    ``FinalizeControllerHook``, so the number is ours, not the model's - measured 0.003 mean
    against 0.042 for the iterating group. Reporting them in one column credits a model for a
    measurement we performed on its behalf. ``starved`` takes everything with no usable score,
    including the few that submitted something unscoreable, so the three buckets partition
    every walltime run.
    """
    if row.get("exit_reason") != "walltime_limit" or row.get("protocol") in _MANAGED_PROTOCOLS:
        return None
    if row.get("success_rate") is None:
        return "starved"
    return "capped" if (row.get("submissions") or 0) > 0 else "teardown"


def coverage_markdown(rows: list[dict[str, Any]], column: str = "model") -> str:
    """Per-model coverage, because incomplete columns here are NOT missing at random.

    A slow serve finishes the easy tasks and times out on the hard ones, so the cells a model does
    have are biased toward the ones every model passes. Averaging such a column reports the bias as
    capability. This table exists so that skew is visible next to the pivots rather than inferred.
    """
    tasks = {row["task"] for row in rows}
    models = sorted({row[column] for row in rows})
    lines = [
        f"| {column} | tasks | attempts/task | shape | solved | budget-capped "
        "| wt-capped | wt-teardown | wt-starved | missing |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in models:
        mine = [row for row in rows if row[column] == model]
        covered = {row["task"] for row in mine}
        per_task = collections.Counter(row["task"] for row in mine)
        # Count every benchmark task, missing ones as 0: that is what exposes raggedness.
        spread = sorted(per_task.get(task, 0) for task in tasks)
        low, high = spread[0], spread[-1]
        # A uniform reduced n is a clean smaller sample; a ragged n is a BIASED subset, because the
        # cells that survive are the fast ones. Averaging them the same way hides that difference.
        shape = "uniform" if low == high else "RAGGED"
        attempts = str(low) if low == high else f"{low}-{high}"
        reasons = collections.Counter(row.get("exit_reason") for row in mine)
        walltime = collections.Counter(filter(None, (_walltime_bucket(row) for row in mine)))
        lines.append(
            f"| {model} | {len(covered)}/{len(tasks)} | {attempts} | {shape} "
            f"| {reasons.get('solved', 0)} | {reasons.get('tool_call_limit', 0)} "
            f"| {walltime['capped']} | {walltime['teardown']} | {walltime['starved']} "
            f"| {len(tasks) - len(covered)} |"
        )
    return "\n".join(lines)


def stability_markdown(rows: list[dict[str, Any]]) -> str:
    """Cells whose evaluation was too short or too broken to support the score they report.

    A cell is flagged when its final evaluation ran FEWER episodes than the run asked for -
    because episodes that raised are dropped from the denominator, so a controller crashing on
    seven of ten and succeeding on the three it survives reports 1.00 (the real 480B FourRooms
    cell: honestly 0.30).

    Divergence from the run's own recent submissions is REPORTED but does not by itself flag a
    cell, and that distinction cost a real solve. A model that iterates successfully ends with a
    controller BETTER than its earlier submissions, so a final far above the tail is what
    improvement looks like, not what luck looks like: the 480B's DoorKey 1.00 came from ten
    clean episodes, ten successes, while its tail averaged 0.28 - and if 0.28 were the true rate
    that outcome has probability 3e-6. Flagging it would have talked us out of exactly the solve
    the benchmark exists to find.
    """
    flagged = []
    for row in rows:
        final = row.get("success_rate")
        if final is None:
            continue
        short = _episodes_shortfall(row, row.get("episodes_asked"))
        tail = row.get("tail_mean")
        deviation = 0.0
        if tail is not None:
            spread = (tail * (1.0 - tail) / (row.get("n_episodes") or 10)) ** 0.5
            deviation = abs(final - tail) / spread if spread > 0 else 0.0
        if short:  # divergence alone is improvement, not unreliability - see docstring
            flagged.append((deviation, short, row, final, tail))
    if not flagged:
        return "Every reported cell ran its full evaluation.\n"
    lines = [
        "| model | task | reported | if errors counted | mean(last submissions) "
        "| sigmas out | episodes scored |",
        "|---|---|---|---|---|---|---|",
    ]
    for deviation, short, row, final, tail in sorted(flagged, key=lambda item: -item[0]):
        episodes = f"{row.get('n_episodes')} of {row.get('episodes_asked')}" if short else ""
        scored, errors = row.get("n_episodes") or 0, row.get("n_errors") or 0
        attempted = scored + errors
        honest = f"{final * scored / attempted:.2f}" if errors and attempted else ""
        lines.append(
            f"| {row['model']} | {row['task']} | {final:.2f} | {honest} "
            f"| {'-' if tail is None else f'{tail:.2f}'} "
            f"| {deviation:.1f} | {episodes} |"
        )
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _cell(values: list[Any]) -> str:
    """One cell from every attempt of a (task, model): the point of running N attempts is to
    aggregate them, so numbers average and labels collapse to the majority (``value n/N`` when
    the attempts disagree)."""
    present = [v for v in values if v is not None]
    if not present:
        return "-"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        mean = sum(present) / len(present)
        return _fmt(mean) if len(present) == 1 else f"{mean:.2f} ({len(present)})"
    top, count = collections.Counter(str(v) for v in present).most_common(1)[0]
    return top if count == len(present) else f"{top} {count}/{len(present)}"


def _pivot(rows: list[dict[str, Any]], field: str, column: str = "model") -> str:
    """One row per task, one column per ``column``; each cell aggregates that pair's attempts.

    ``column="experiment"`` keys by ARM (``alan-<model>-fo`` / ``-po``) instead of pooling both
    into one model column - which is what a round comparing observability settings needs, since
    the pooled cell averages two different experiments.
    """
    models = sorted({row[column] for row in rows})
    tasks = sorted({row["task"] for row in rows})
    grouped: dict[tuple[str, str], list[Any]] = {}
    for row in rows:
        grouped.setdefault((row["task"], row[column]), []).append(row.get(field))
    lines = ["| task | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for task in tasks:
        cells = [_cell(grouped.get((task, m), [])) for m in models]
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pivot_markdown(rows: list[dict[str, Any]], column: str = "model") -> str:
    """Success-rate pivot: one row per task, one column per model."""
    return _pivot(rows, "success_rate", column)


def controller_pivot_markdown(rows: list[dict[str, Any]], column: str = "model") -> str:
    """Controller-state pivot (stub/trivial/reasoned) - the behavioral signal that,
    unlike success, is not confounded by walltime."""
    return _pivot(rows, "controller", column)


def outcome_pivot_markdown(rows: list[dict[str, Any]], column: str = "model") -> str:
    """Outcome pivot: whether each cell's score is trustworthy (solve/genuine-fail)
    or must be discounted (harness-killed/truncated/walltime/no-final). Separates the
    empty_response harness bias from real incapacity - see :func:`_classify_outcome`."""
    return _pivot(rows, "outcome", column)


def managed_markdown(rows: list[dict[str, Any]]) -> str:
    """Per-run evidence of vanilla/CWM runs: how many controller calls ran, the best progress
    one reached, and (CWM) how often the world model was accepted, rejected, or contradicted."""
    lines = [
        "| task | model | protocol | outcome | best progress | controller calls "
        "| CWM accepted | CWM rejected | mismatches | new obs predicted | exit_reason |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: (r["protocol"], r["model"], r["task"])):
        lines.append(
            f"| {row['task']} | {row['model']} | {row['protocol']} | {row['outcome']} "
            f"| {_fmt(row['success_rate'])} | {_fmt(row['controller_calls'])} "
            f"| {_fmt(row['cwm_accepted'])} | {_fmt(row['cwm_rejected'])} "
            f"| {_fmt(row['mismatches'])} | {_fmt(row['novel_prediction_rate'])} "
            f"| {_fmt(row['exit_reason'])} |"
        )
    return "\n".join(lines)


_DETAIL_COLUMNS = [
    "task",
    "model",
    "protocol",
    "seed",
    "controller",
    "outcome",
    "success_rate",
    "budget_used",
    "reasoning_only_rate",
    "unparsed_markup_rate",
    "exit_reason",
    "submissions",
    "tool_calls",
    "turns",
    "error_retries",
    "duration_s",
    "env_moves",
    "stamp",
]


def detail_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| " + " | ".join(_DETAIL_COLUMNS) + " |"]
    lines.append("|" + "---|" * len(_DETAIL_COLUMNS))
    for row in sorted(rows, key=lambda r: (r["model"], r["task"], str(r["seed"]))):
        lines.append("| " + " | ".join(_fmt(row[c]) for c in _DETAIL_COLUMNS) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench_root", type=Path)
    parser.add_argument("--csv", type=Path, help="also write every run row as CSV")
    parser.add_argument("--json", type=Path, help="also write every run row as JSON")
    parser.add_argument(
        "--all-stamps", action="store_true", help="keep reruns, not just the latest stamp"
    )
    parser.add_argument(
        "--by-arm",
        action="store_true",
        help="key the tables by ARM (alan-<model>-fo / -po) instead of pooling both into one "
        "model column - use when the round's question is the setting, not the model",
    )
    args = parser.parse_args(argv)

    if not args.bench_root.is_dir():
        print(f"not a directory: {args.bench_root}", file=sys.stderr)
        return 2
    rows = collect_runs(args.bench_root, all_stamps=args.all_stamps)
    column = "experiment" if args.by_arm else "model"
    if not rows:
        print(f"no runs found under {args.bench_root}", file=sys.stderr)
        return 1

    print(f"# Benchmark aggregate: {args.bench_root} ({len(rows)} runs)\n")
    counts = collections.Counter(row["controller"] for row in rows)
    print("Controller states: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + "\n")
    outcomes = collections.Counter(row["outcome"] for row in rows)
    print("Outcomes: " + ", ".join(f"{k}={v}" for k, v in sorted(outcomes.items())) + "\n")
    rates = collections.defaultdict(list)
    for row in rows:
        if row.get("uninformative_rate") is not None:
            rates[row["model"]].append(row["uninformative_rate"])
    if rates:
        print("## Uninformative calls - how much of a run taught it nothing\n")
        print(
            "A call is uninformative when its result is EMPTY or repeats a (command, result) "
            "pair already seen. This is the acceptance test for the self-verifying write "
            "example: it should FALL between rounds.\n"
        )
        print("| model | runs | mean uninformative |")
        print("|---|---|---|")
        for model in sorted(rates, key=lambda m: -sum(rates[m]) / len(rates[m])):
            values = rates[model]
            print(f"| {model} | {len(values)} | {100 * sum(values) / len(values):.0f}% |")
        print()
    print("## Coverage - which cells exist, and why some do not\n")
    print(
        "Incomplete columns are NOT missing at random: a slow serve completes the EASY tasks and "
        "times out on the hard ones, so a model's visible cells skew toward the tasks every model "
        "passes. Read per-task cells; never average a column into a per-model score.\n"
    )
    print(coverage_markdown(rows, column))
    print("\n## Stability - cells whose evaluation did not finish\n")
    print(
        "Episodes that RAISED are dropped from the denominator, so a controller crashing on 7 of "
        "10 and surviving 3 reports 1.00. These rows ran fewer episodes than asked; read them as "
        "unsupported, not as achievement. A cell far above its own recent submissions is NOT "
        "listed for that reason alone - after successful iteration a final controller SHOULD beat "
        "them.\n"
    )
    print(stability_markdown(rows))
    print(f"\n## Outcome - is the score trustworthy? (task x {column})\n")
    # With ExitTask disabled, reaching the attempt limit IS the ending; only a walltime end
    # with no submission stays unreliable, since that score came from teardown, not the model.
    budgeted = any(row.get("exit_task_enabled") is False for row in rows)
    walltime_note = (
        "`walltime` WITHOUT a submission (that score is the harness's, not the model's)"
        if budgeted
        else "`walltime`"
    )
    print(
        "`solve`/`genuine-fail` are reliable; `harness-killed` (empty_response), "
        f"`truncated` (turns cut to reasoning alone), `unparsed-markup` (native tool markup the "
        f"extractor could not read) and {walltime_note} must be "
        "discounted / re-run.\n"
    )
    print(outcome_pivot_markdown(rows, column))
    managed = [row for row in rows if row["protocol"] in _MANAGED_PROTOCOLS]
    if managed:
        print("\n## Vanilla / CWM runs - no final re-score\n")
        print(
            "These protocols never submit a policy for independent evaluation, so their score is "
            "the BEST controller call (never the initial random collection), and every budget "
            "limit is their designed ending. `no-calls` = no controller ever ran; `infra-stall` = "
            f"a step, store commit or worker teardown took over {_INFRA_STALL_SECONDS:g} s, so "
            "the run waited on the infrastructure - discount it. Compare them with each other, "
            "not with policy_search cells.\n"
        )
        print(managed_markdown(managed))
    print(f"\n## Controller written (task x {column})\n")
    print(controller_pivot_markdown(rows, column))
    print(f"\n## Final success rate (task x {column})\n")
    print(pivot_markdown(rows, column))
    print("\n## Runs\n")
    print(detail_markdown(rows))

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\ncsv: {args.csv}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
