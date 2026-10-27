"""ARC-AGI-3 problem.

Wraps the ``arc-agi`` arcade in OFFLINE mode: games are loaded from a local
``environnement/`` directory (committed, no API key), server-side. The agent only
ever sees the normalized :class:`Obs` over HTTP and sends JSON int/dict actions;
the gym shim here maps them to native ``GameAction`` — so the agent never imports
the game library. ``arc_agi``/``arcengine`` are imported lazily inside ``make_env``
(and the shim), so this module imports cleanly without the ``arc`` extra.

Lifecycle is enforced elsewhere: ARC runs ``single_instance`` (one make per game),
guarded by ``SingleInstancePolicy`` - not here. RESET (action 0) is an ordinary action, as
in the competition: the engine restarts the level, or the whole game when the level has no
action yet.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from regact.config.schema import InfoMode, ObsMode
from regact.env.renderer import ObsRenderer, jsonify
from regact.envclient.errors import InvalidActionError
from regact.envclient.obs import Obs
from regact.obs.errors import ErrorCategory, RegactError
from regact.problems.arc_agi.tasks import (
    ArcAgiTask,
    discover_tasks,
    discover_tasks_from_arcade,
)
from regact.problems.base import BaseProblem, observation_prompt, register_problem
from regact.problems.palette import ARC_PALETTE
from regact.workspace.templates import TemplateFile

logger = logging.getLogger(__name__)
_GLOBAL_RNG_LOCK = threading.Lock()  # numpy's global generator is shared by concurrent tasks

_PROMPT = Path(__file__).parents[1] / "prompts" / "arc_agi.md"
_DEFAULT_DIR = os.environ.get("ARC_ENVIRONMENTS_DIR", "environnement")

_PALETTE = ARC_PALETTE
_RENDER_SCALE = 8


# --------------------------------------------------------------------------- #
# Server-side gym shim: JSON int/dict actions -> native GameAction
# --------------------------------------------------------------------------- #
_CLICK_ACTION_ID = (
    6  # ACTION6: the click action, the only one that requires data (x, y coordinates)
)
_RESET_ACTION_ID = 0


def _validated_click_data(data: Any) -> dict[str, Any]:
    """The x,y payload for a click action, or a clear error. Without this guard a malformed
    ACTION6 (missing or out-of-range coordinates) raises a cryptic ``KeyError: 'x'`` deep inside
    arcengine's game code; here the agent gets an actionable message and can self-correct."""
    if not isinstance(data, dict) or "x" not in data or "y" not in data:
        raise ValueError(
            'action 6 (the click) requires "data": {"x": <column 0-63>, "y": <row 0-63>}; '
            f"got data={data!r}"
        )
    try:
        x, y = int(data["x"]), int(data["y"])
    except (TypeError, ValueError):
        raise ValueError(f"action 6 (the click): x and y must be integers 0-63; got data={data!r}") from None
    if not (0 <= x <= 63 and 0 <= y <= 63):
        raise ValueError(f"action 6 (the click): x and y must be within 0-63; got x={x}, y={y}")
    return {**data, "x": x, "y": y}


class _ArcGymShim:
    """Adapt an arc ``EnvironmentWrapper`` to the gym-like interface WrappedEnv drives.

    ``step`` accepts what the agent sends as JSON: an int action id, or a dict
    ``{"action": id, "data": {"x", "y"}}`` for the click action (ACTION6). Both are
    mapped to a native ``GameAction`` here, so the conversion stays server-side.
    """

    def __init__(self, arc_env: Any, *, max_levels: int | None = None) -> None:
        from arcengine import GameAction, GameState

        self._env = arc_env
        self._max_levels = max_levels  # the game is won at this level; None = the game's own end
        self._GameAction = GameAction
        self._GameState = GameState
        self._last: Any = getattr(arc_env, "_last_response", None)
        self._stepped = False  # whether the game moved since make() reset it

    def current(self) -> tuple[Any, dict[str, Any]] | None:
        """The observation without taking an action (the frame from creation/last step)."""
        return None if self._last is None else (self._last, self._info(self._last))

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        obs = self._env.reset()
        self._last = obs
        return obs, self._info(obs)

    def reset_explicit(self, kind: str, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        """Select a precise reset in the local engine's normal reset pipeline.

        The public wrapper's RESET chooses full/level implicitly. Bind only this
        game's handler for this call, preserving rendering and scorecard updates.
        Never toggle process-wide ONLY_RESET_LEVELS (other tasks run concurrently).
        """
        game = getattr(self._env, "_game", None)
        if game is None:
            # Online, make() already reset the game: until a move, that frame is the reset.
            if kind == "environment" and not self._stepped and self._last is not None:
                return self._last, self._info(self._last)
            raise ValueError("Explicit ARC reset modes require the local/offline engine")
        method = {"environment": "full_reset", "level": "level_reset"}.get(kind)
        if method is None:
            raise ValueError(f"Unsupported reset kind: {kind}")
        had_override = "handle_reset" in game.__dict__
        previous = game.__dict__.get("handle_reset")
        try:
            game.handle_reset = getattr(game, method)
            obs = self._env.reset()
            if obs is None:
                raise RuntimeError("ARC returned no observation after reset")
            self._last = obs
            return obs, self._info(obs)
        finally:
            if had_override:
                game.handle_reset = previous
            else:
                del game.handle_reset

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self._stepped = True
        game_action, data = self._decode(action)
        obs = self._env.step(game_action, data=data)
        if obs is not None:
            self._last = obs
        reward, terminated = self._outcome(obs)
        return obs, reward, terminated, False, self._info(obs)

    def render(self) -> Any:
        """The most recent frame grid (for video); None if unavailable."""
        frame = getattr(self._last, "frame", None)
        if not frame:
            return None
        return frame[-1] if isinstance(frame, (list, tuple)) else frame

    def close(self) -> None:
        """No-op — the Arcade owns the env lifecycle."""

    def _decode(self, action: Any) -> tuple[Any, dict[str, Any] | None]:
        try:
            action_id = action["action"] if isinstance(action, dict) else action
            if isinstance(action_id, bool) or not isinstance(action_id, int):
                raise ValueError("action id must be an integer")
            data = action.get("data") if isinstance(action, dict) else None
            if action_id == _CLICK_ACTION_ID:
                data = _validated_click_data(data)
            game_action = self._GameAction.from_id(action_id)
            if game_action is None:
                raise ValueError(f"unknown action id {action_id}")
            return game_action, data
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidActionError(str(exc)) from exc

    def _outcome(self, obs: Any) -> tuple[float, bool]:
        if obs is None:
            return 0.0, False
        if obs.state == self._GameState.WIN or self._capped_win(obs):
            return 1.0, True
        return 0.0, False  # GAME_OVER is not the end: RESET continues the game

    def _capped_win(self, obs: Any) -> bool:
        return self._max_levels is not None and getattr(obs, "levels_completed", 0) >= self._max_levels

    def _info(self, obs: Any) -> dict[str, Any]:
        if obs is None:
            return {}
        state = obs.state.name if getattr(obs, "state", None) is not None else None
        levels, total = getattr(obs, "levels_completed", 0), getattr(obs, "win_levels", 0)
        if self._max_levels is not None:  # the game has max_levels levels and nothing after
            total = min(total, self._max_levels) if total else self._max_levels
            if self._capped_win(obs):
                state, levels = self._GameState.WIN.name, total
        # RESET is always accepted, and after GAME_OVER it is the only action that does anything.
        actions = [a for a in getattr(obs, "available_actions", []) if a != _RESET_ACTION_ID]
        return {
            "available_actions": [_RESET_ACTION_ID]
            + ([] if state == self._GameState.GAME_OVER.name else actions),
            "state": state,
            "levels_completed": levels,
            "win_levels": total,
        }


# --------------------------------------------------------------------------- #
# Renderer: native FrameDataRaw -> JSON-safe Obs (no arc import needed)
# --------------------------------------------------------------------------- #
class ArcRenderer(ObsRenderer):
    """Turn the native frame (list of 64x64 int grids) into a JSON-safe ``Obs``.

    Import-free: it reads ``native_obs.frame`` and the scalar metadata the shim
    already placed in ``info``, so it needs no arc library to construct.

    ``last_frame_only`` collapses the intra-step animation stack to just its final grid (kept as a
    one-element list so ``obs.frame[-1]`` stays valid) - the settled, game-logic-relevant state.
    """

    def __init__(self, *, last_frame_only: bool = True) -> None:
        self._last_frame_only = last_frame_only

    def render(self, native_obs: object, info: dict[str, Any] | None) -> Obs:
        info = dict(info or {})
        frame = getattr(native_obs, "frame", native_obs)
        if self._last_frame_only and isinstance(frame, (list, tuple)) and frame:
            frame = [frame[-1]]
        return Obs(
            frame=jsonify(frame),
            available_actions=list(info.get("available_actions", [])),
            info=info,
        )


def _milestone_detector(env: Any) -> list[str]:
    """Emit a milestone on level completion / WIN / GAME_OVER (reads the wrapper's obs)."""
    last_info = (getattr(env, "last_obs", None) and env.last_obs.info) or {}
    prev_info = (getattr(env, "prev_obs", None) and env.prev_obs.info) or {}
    out: list[str] = []
    cur = last_info.get("levels_completed", 0)
    if cur > prev_info.get("levels_completed", 0):
        out.append(f"level completed ({cur}/{last_info.get('win_levels', '?')})")
    state = last_info.get("state")
    if state == "WIN":
        out.append("game won")
    elif state == "GAME_OVER":
        out.append("game over")
    return out


# Per-action description blocks, assembled from the ids a game actually exposes (see
# _actions_for_ids); ACTION5/7 are special and not always present.
_KEYBOARD_ACTIONS = (
    "Directional actions are integer ids (see `obs.available_actions`): typically "
    "ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right."
)
_CLICK_ACTIONS = (
    "The click action ACTION6 takes x,y coordinates (0-63), passed as "
    '`{"action": 6, "data": {"x": 32, "y": 32}}` — or use `complex_action(x, '
    "y)` from `framework/arc_agi_helper.py`."
)
_ACTION5 = (
    "ACTION5 is a special action whose effect is game-specific (often an interact/"
    "space-like action) — discover what it does by interaction."
)
_ACTION7 = (
    "ACTION7 is a special action whose effect is game-specific (sometimes it undoes "
    "the last move) — discover what it does by interaction."
)
_DIRECTIONAL_IDS = frozenset({1, 2, 3, 4})

# `{frame_desc}` in arc_agi.md, filled per the `last_frame_only` problem kwarg.
_FRAME_DESC_SINGLE = (
    "`obs.frame`: a one-element list holding the current 64x64 grid of integer cells (0-15) - "
    "read it as `obs.frame[-1]`. Only the final, settled grid of each step is shown."
)
_FRAME_DESC_STACK = (
    "`obs.frame`: the current frame(s), a list of 64x64 grids of integer cells (0-15). The last "
    "grid is the current state (you can receive multiple frames after an action if something moved "
    "during it)."
)


def _actions_for_ids(available: Iterable[int]) -> str:
    """Action text for exactly the ids a game exposes — each block included only when its
    action is present in ``available`` (the live ``obs.available_actions``)."""
    ids = set(available)
    blocks: list[str] = []
    if ids & _DIRECTIONAL_IDS:
        blocks.append(_KEYBOARD_ACTIONS)
    if 5 in ids:
        blocks.append(_ACTION5)
    if 6 in ids:
        blocks.append(_CLICK_ACTIONS)
    if 7 in ids:
        blocks.append(_ACTION7)
    return "\n\n".join(blocks)


_DIRECT_INTERACTION_EXAMPLE = """\
Use these with the env client in your scripts and controller, e.g.::

    from framework.make_env import make_env
    from framework.arc_agi_helper import ACTION4, complex_action
    env = make_env()
    obs = env.step(ACTION4)              # a directional action
    obs = env.step(complex_action(32, 32))  # a click at (x=32, y=32)"""


_HELPER = '''\
"""ARC-AGI helpers (import-free): action ids + the click-action builder.

{interaction_example}

Valid ids for the current game are in ``obs.available_actions``. ACTION6 is the click
action, when it is available.
"""

RESET = 0
ACTION1 = 1
ACTION2 = 2
ACTION3 = 3
ACTION4 = 4
ACTION5 = 5
ACTION6 = 6  # click — needs coordinates
ACTION7 = 7


def complex_action(x: int, y: int) -> dict:
    """Payload for the click action: ``env.step(complex_action(x, y))``."""
    return {"action": ACTION6, "data": {"x": x, "y": y}}
'''


_HEX = "0123456789abcdef"


def _current_grid(frame: Any) -> list[list[int]] | None:
    """The current 64x64 grid from an ``Obs.frame``: the last grid if a stack is given."""
    if not isinstance(frame, list) or not frame:
        return None
    if isinstance(frame[0], list) and frame[0] and isinstance(frame[0][0], list):
        frame = frame[-1]  # a stack of grids -> the current (last) one
    if isinstance(frame, list) and frame and isinstance(frame[0], list):
        return frame
    return None


class ArcAgiProblem(BaseProblem):
    """ARC-AGI-3 as a regact problem (offline, local game data)."""

    name = "arc_agi"
    frame_cells = "hex"
    main_metrics = ("rhae", "lrhae_uncapped", "mean_relative_actions")
    progress_label = "Levels completed"

    def __init__(
        self,
        *,
        environments_dir: str = _DEFAULT_DIR,
        operation_mode: str = "offline",
        max_levels: int | None = None,
    ) -> None:
        if max_levels is not None and int(max_levels) < 1:
            raise ValueError("max_levels must be a positive integer or null")
        self._dir = environments_dir
        self._operation_mode = operation_mode
        # Every game is treated as having at most this many levels: completing the last one is
        # the win, and the baseline, the scores and the prompt know no level after it.
        self._max_levels = int(max_levels) if max_levels is not None else None
        self._env_max_levels = self._max_levels  # what new games stop at; see cap_levels
        self._arcade: Any = None
        if self._is_online:
            # Online (Kaggle gateway): no local metadata — the served arcade
            # enumerates the games. Build it (dotenv/env-driven) and discover live.
            self._tasks = discover_tasks_from_arcade(self._arcade_instance())
            logger.info(
                "ArcAgiProblem: %d games discovered from the arcade (mode=%s)",
                len(self._tasks),
                operation_mode,
            )
        else:
            self._tasks = discover_tasks(environments_dir)
            logger.info(
                "ArcAgiProblem: %d games discovered in %r (mode=%s)",
                len(self._tasks),
                environments_dir,
                operation_mode,
            )
        if self._max_levels is not None:
            self._tasks = {
                key: dataclasses.replace(
                    task,
                    win_levels=min(task.win_levels or self._max_levels, self._max_levels),
                    baseline_actions=(task.baseline_actions or ())[: self._max_levels] or None,
                )
                for key, task in self._tasks.items()
            }

    @property
    def _is_online(self) -> bool:
        return self._operation_mode in ("online", "normal", "competition")

    def _arcade_instance(self) -> Any:
        if self._arcade is None:
            import arc_agi

            mode = arc_agi.OperationMode(self._operation_mode)
            if self._is_online:
                self._arcade = arc_agi.Arcade(operation_mode=mode)
            else:
                self._arcade = arc_agi.Arcade(
                    operation_mode=mode,
                    environments_dir=self._dir,
                )
        return self._arcade

    def _task(self, task_name: str) -> ArcAgiTask:
        try:
            return self._tasks[task_name]
        except KeyError:
            raise RegactError(
                ErrorCategory.EVAL_HARNESS,
                f"unknown ARC game {task_name!r}; known: {sorted(self._tasks)}",
            ) from None

    def make_env(self, task_name: str) -> Any:
        task = self._task(task_name)
        import numpy as np

        # lf52 draws its dissolve animation from numpy's global generator when the game is made:
        # seeded per game, so every run (and a resumed task's rebuilt game) sees the same animation.
        with _GLOBAL_RNG_LOCK:
            np.random.seed(zlib.crc32(task.game_id.encode()))
            arc_env = self._arcade_instance().make(task.game_id)
        if arc_env is None:
            raise RegactError(
                ErrorCategory.ENV_RUNTIME,
                f"Arcade.make({task.game_id!r}) returned None (check environments_dir)",
            )
        return _ArcGymShim(arc_env, max_levels=self._env_max_levels)

    def cap_levels(self, max_levels: int | None, native_env: Any = None) -> None:
        self._env_max_levels = max_levels
        if native_env is not None:
            native_env._max_levels = max_levels

    def get_task_names(self) -> list[str]:
        return list(self._tasks)

    def reset_commands(self) -> dict[str, str]:
        return {}  # RESET is a game action

    def action_format(self) -> str:
        return (
            "An action is an integer from `available_actions`, except the click (action 6), which "
            'also takes a cell: `{"action": 6, "data": {"x": <column 0-63>, "y": <row 0-63>}}`. '
            "Action 0 restarts the current level and is not counted; played before any other "
            "action in a level, it restarts the whole game."
        )

    def counts_as_action(self, action: Any) -> bool:
        # The competition's scorecard counts actions 1-7, not RESET.
        return (action.get("action") if isinstance(action, dict) else action) != 0

    def obs_renderer(self, task_name: str, *, mode: ObsMode) -> ObsRenderer:
        if mode not in (ObsMode.RAW, ObsMode.RAW_LAST_FRAME_ONLY):
            raise RegactError(
                ErrorCategory.ENV_RUNTIME, f"arc_agi: obs_mode {mode!r} not supported yet"
            )
        return ArcRenderer(last_frame_only=mode is ObsMode.RAW_LAST_FRAME_ONLY)

    def progress_value(self, info: dict[str, Any]) -> float | None:
        return int(info.get("levels_completed", 0) or 0)

    def progress_reference(self, task_name: str) -> list[tuple[float, float]]:
        """The human baseline: its cumulative actions at each completed level, up to the win."""
        points, total = [], 0
        baselines = self._task(task_name).baseline_actions or ()
        for level, actions in enumerate(baselines[: self._max_levels], start=1):
            total += actions
            points.append((float(total), float(level)))
        return points

    def milestone_kind(self, milestone: str) -> str:
        if milestone == "game over":
            return "failure"
        if milestone == "game won" or milestone.startswith("level completed ("):
            return "progress"
        return "event"

    def milestone_detector(self, task_name: str) -> Any:
        return _milestone_detector

    def helper_templates(
        self,
        task_name: str,
        *,
        info_mode: InfoMode = InfoMode.INFORMATIVE,
        direct_interaction: bool = True,
    ) -> list[TemplateFile]:
        # The ARC helper is the action-construction interface (not a rules spoiler), so it ships
        # under every info_mode.
        example = (
            _DIRECT_INTERACTION_EXAMPLE
            if direct_interaction
            else (
                "Use these to construct actions returned by your exploration controller.\n"
                "For example: ACTION4 for a directional action, complex_action(32, 32) for a click."
            )
        )
        content = _HELPER.replace("{interaction_example}", example)
        return [TemplateFile("framework/arc_agi_helper.py", content)]

    @classmethod
    def secret_modules(cls) -> tuple[str, ...]:
        return ("arcengine", "arc_agi")

    def render_frame(self, obs: Obs) -> Any | None:
        """Colorize the current 64x64 grid into an upscaled RGB frame for video."""
        grid = _current_grid(obs.frame)
        if grid is None:
            return None
        import numpy as np

        cells = np.clip(np.asarray(grid, dtype=np.int64), 0, len(_PALETTE) - 1)
        rgb = np.asarray(_PALETTE, dtype=np.uint8)[cells]
        s = _RENDER_SCALE
        return np.repeat(np.repeat(rgb, s, axis=0), s, axis=1)

    def render_obs_text(self, obs: Obs) -> str | None:
        """A compact text view of the current frame: a header (state, levels, available
        actions) over the 64x64 grid rendered one hex char per cell (0-f)."""
        grid = _current_grid(obs.frame)
        if grid is None:
            return None
        info = obs.info or {}
        header = (
            f"state={info.get('state', '?')}  "
            f"levels_completed={info.get('levels_completed', 0)}/{info.get('win_levels', '?')}  "
            f"available_actions={obs.available_actions}"
        )
        rows = [
            "".join(_HEX[c] if isinstance(c, int) and 0 <= c < 16 else "?" for c in row)
            for row in grid
        ]
        body = f"{header}\n\n" + "\n".join(rows)
        actions = _actions_for_ids(obs.available_actions)
        return f"{body}\n\nActions available now:\n\n{actions}" if actions else body

    def enumerate_actions(self, obs: Obs) -> Iterable[Any]:
        for action in obs.available_actions:
            if type(action) is not int:
                raise ValueError("ARC available actions must be integer IDs")
            if action == 6:
                for y in range(64):
                    for x in range(64):
                        yield {"action": 6, "data": {"x": x, "y": y}}
            else:
                yield action

    def exploration_score(self, aggregate: dict[str, Any]) -> float:
        return float(aggregate.get("mean_levels_completed", 0) or 0)

    def compute_episode_metrics(self, final_obs: Obs, *, steps: int) -> dict[str, Any]:
        info = final_obs.info or {}
        completed = info.get("levels_completed", 0)
        total = info.get("win_levels", 0)
        return {
            "success": info.get("state") == "WIN",
            "steps": steps,
            "levels_completed": completed,
            "win_levels": total,
            # Graded score for this episode: the fraction of the game's levels it cleared (0..1).
            "level_completion_rate": (completed / total) if total else 0.0,
        }

    def failure_metrics(self, *, steps: int) -> dict[str, Any]:
        return {
            "success": False,
            "steps": steps,
            "levels_completed": 0,
            "win_levels": 0,
            "level_completion_rate": 0.0,
        }

    def is_perfect(self, aggregate: dict[str, Any]) -> bool:
        return float(aggregate.get("win_rate", 0.0)) >= 1.0

    def aggregate_episode_metrics(self, episodes: list[dict[str, Any]]) -> dict[str, Any]:
        if not episodes:
            return {
                "n_episodes": 0,
                "mean_levels_completion_rate": 0.0,
                "win_rate": 0.0,
                "mean_levels_completed": 0.0,
            }
        n = len(episodes)
        return {
            "n_episodes": n,
            # The mean PROPORTION of levels cleared (graded), not the all-or-nothing win: 3/6 levels
            # scores 0.5, so partial progress is visible. (ARC has no binary "success_rate" - that
            # would be win_rate below, the fraction of episodes that cleared EVERY level.)
            "mean_levels_completion_rate": sum(
                e.get("level_completion_rate", 0.0) for e in episodes
            )
            / n,
            "win_rate": sum(bool(e.get("success")) for e in episodes) / n,
            "mean_levels_completed": sum(e.get("levels_completed", 0) for e in episodes) / n,
        }

    def derived_submission_metrics(
        self, task_name: str, raw_episodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """RHAE (the competition's own efficiency metric) and LRHAE-Uncapped, from a
        submission's episodes + the game's per-level human baseline. Absent baseline (or no usable
        episode) yields no key, so a game without a benchmark simply shows none."""
        from regact.problems.arc_agi.scoring import rhae_from_results

        baseline = self._task(task_name).baseline_actions
        if not baseline:
            return {}
        rhae = rhae_from_results({"episodes": raw_episodes}, baseline_actions=baseline)
        if rhae is None:
            return {}
        return rhae.scores()

    def derived_trace_metrics(
        self, task_name: str, trace: list[tuple[int, dict[str, Any]]]
    ) -> dict[str, Any]:
        """RHAE/LRHAE-Uncapped over all the task's real actions, exploration included."""
        from regact.problems.arc_agi.scoring import actions_per_level_from_trace, rhae_score

        baseline = self._task(task_name).baseline_actions
        if not baseline:
            return {}
        levels = [(actions, int(info.get("levels_completed", 0) or 0)) for actions, info in trace]
        per_level = actions_per_level_from_trace(levels)
        rhae = rhae_score(
            baseline_actions=baseline,
            actions_per_level=per_level,
            levels_completed=len(per_level),
            total_levels=max([int(info.get("win_levels", 0) or 0) for _, info in trace] or [0])
            or None,
        )
        return rhae.scores()

    def build_prompt(
        self,
        task_name: str,
        *,
        info_mode: InfoMode,
        obs_mode: ObsMode = ObsMode.RAW,
        direct_interaction: bool = True,
    ) -> str:
        task = self._task(task_name)
        if info_mode is InfoMode.MINIMAL:
            return observation_prompt(
                "# Game: ARC-AGI-3\n\n"
                "Discover the rules by interaction. Inspect `obs.frame` and "
                "`obs.available_actions` "
                + (
                    "from your own scripts with `make_env()`; "
                    if direct_interaction
                    else "in recorded experience from `framework.data_api`; "
                )
                + "the framework tells you nothing more about this task.",
                direct_interaction=direct_interaction,
            )
        last_frame_only = obs_mode is ObsMode.RAW_LAST_FRAME_ONLY
        # Show the level target when known; game names, IDs and efficiency baselines stay hidden.
        levels_to_win = f"Levels to win: {task.win_levels}" if task.win_levels is not None else ""
        body = (
            _PROMPT.read_text(encoding="utf-8")
            .replace("{levels_to_win}", levels_to_win)
            .replace(
                "{interaction_note}",
                (
                    "`make_env()` gives you an isolated client with a gym-like interface "
                    "(importable with `from framework.make_env import make_env`). Each `obs` "
                    "is:"
                )
                if direct_interaction
                else (
                    "Recorded experience is accessible through `framework.data_api`. Each "
                    "observation is:"
                ),
            )
            .replace("{frame_desc}", _FRAME_DESC_SINGLE if last_frame_only else _FRAME_DESC_STACK)
            .replace(
                "{goal_note}",
                "You must figure out the goal of the game by yourself. Levels share similar goals. Complete as many levels as possible. As soon as you make progress in terms of levels, submit a solution (`python framework/control.py SubmitSolution`), then keep working on solving the next levels."
                if direct_interaction
                else (
                    "Discover the goal of the game from recorded experience and your experiments. "
                    "Levels share related goals. Complete all levels to win; real progress is "
                    "recorded automatically when your exploration controller plays the game."
                ),
            )
            .rstrip()
        )
        return observation_prompt(body, direct_interaction=direct_interaction)

    def config_kwargs(self) -> dict[str, Any]:
        return {"environments_dir": self._dir, "operation_mode": self._operation_mode}


register_problem("arc_agi", lambda kwargs: ArcAgiProblem(**kwargs))
