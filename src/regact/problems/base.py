"""The game/problem interface.

A problem owns everything game-specific: how to build the native env, the task
list, the obs renderers it supports, metrics, milestones, and its prompt
fragment. The native env it returns must be gym-like (``reset()`` -> obs or
``(obs, info)``; ``step(action)`` -> a 4- or 5-tuple), since the server-side
``WrappedEnv`` drives it. New games register via :func:`build_problem`; each
backend is imported lazily so this module needs no game library installed.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from regact.config.schema import InfoMode, ObsMode
from regact.env.renderer import ObsRenderer

if TYPE_CHECKING:
    from regact.envclient.obs import Obs
    from regact.workspace.templates import TemplateFile


class BaseProblem(ABC):
    """Base class for all problems (games)."""

    name: str
    # The score metrics the viewer shows as Main and graphs by default (aggregate or derived keys).
    main_metrics: tuple[str, ...] = ("success_rate",)

    def main_scores(self, values: dict[str, Any]) -> dict[str, Any]:
        """The entries of ``values`` (aggregate and derived metrics) named in ``main_metrics``."""
        return {key: values[key] for key in self.main_metrics if key in values}

    # A frame cell, for printing observations: "hex" (an integer 0-15), "scalar" or "list".
    frame_cells: str = "scalar"

    # What progress_value counts ("Levels completed"); None = the problem reports no progress.
    progress_label: str | None = None

    def progress_value(self, info: dict[str, Any]) -> float | None:
        """How far the task is after an observation with this ``info``; never decreases within
        an episode. Runs record when each new value was first reached."""
        return None

    def cap_levels(self, max_levels: int | None, native_env: Any = None) -> None:
        """Make the games made from now on, and ``native_env`` (one of them) at once, stop after
        ``max_levels`` levels (None: at the game's end). An extended task (config.extend) replays
        its recorded part under the cap it ran with, then raises the cap on the live game."""
        raise NotImplementedError(f"problem {self.name} has no level cap to raise")

    def progress_reference(self, task_name: str) -> list[tuple[float, float]]:
        """A reference player's ``(env actions, progress value)`` points, when one exists."""
        return []

    def progress_curves(
        self, trace: list[tuple[int, dict[str, Any]]]
    ) -> dict[str, list[tuple[int, float]]]:
        """Readings of the progress over a run for the viewer to offer, by name and in that
        order: ``(step of the trace, counted from 1, value)`` each time the value changes."""
        return {}

    def reset_commands(self) -> dict[str, str]:
        """Explicit reset capabilities for externally managed controller protocols."""
        return {"ResetEnvironment": "Reset the whole environment from its initial state."}

    def environment_prompt(self, task_name: str) -> str | None:
        """This problem's own Environment section for the managed protocols, when the common one
        (a deterministic game with levels, scored on actions) does not describe it."""
        return None

    def objective_prompt(self, task_name: str) -> str:
        """The final objective, as the managed protocols state it."""
        return (
            "Complete the game. Keep working until it is solved or the framework ends the task "
            "for budget reasons."
        )

    def continue_reminder(self, task_name: str | None = None) -> str:
        """What an agent that stopped early is told."""
        return "Continue your work until the game is fully solved."

    def action_format(self) -> str:
        """The game-agnostic prompt line saying how to write an action."""
        return "An action is an integer from `available_actions`."

    def validate_controller_action(self, action: Any) -> None:
        """Reject protocol-control actions that require an explicit command instead."""

    @abstractmethod
    def make_env(self, task_name: str) -> Any:
        """Construct the native env for a task (gym.Env, ARC arcade env, ...)."""
        ...

    @abstractmethod
    def get_task_names(self) -> list[str]:
        """The games/levels this problem iterates."""
        ...

    @abstractmethod
    def obs_renderer(self, task_name: str, *, mode: ObsMode) -> ObsRenderer:
        """The server-side renderer for the requested obs mode."""
        ...

    def milestone_detector(self, task_name: str) -> Callable[[Any], list[str]] | None:
        """Optional per-step milestone detector for the wrapper."""
        return None

    def counts_as_action(self, action: Any) -> bool:
        """Whether a real step counts as an action in the problem's scores (the task's action
        budget counts every step)."""
        return True

    def milestone_kind(self, milestone: str) -> str:
        """Classify an event for CWM notices; unknown events are not assumed successes."""
        return "event"

    def helper_templates(
        self,
        task_name: str,
        *,
        info_mode: InfoMode = InfoMode.INFORMATIVE,
        direct_interaction: bool = True,
    ) -> list[TemplateFile]:
        """Game-specific helper files dropped into the agent's workdir.

        Distinct from a feature's templates: these are problem-specific (e.g. ARC's
        action-id constants + ``complex_action`` builder). They must never import the game
        library (that would spoil the rules). ``info_mode`` lets a problem withhold
        game-revealing helpers under ``minimal`` (discover-it-yourself). Default: none.
        """
        return []

    @classmethod
    def secret_modules(cls) -> tuple[str, ...]:
        """Importable packages that ARE the game (its engine / data library).

        These are pip-installed in the same venv as the framework, so the OS sandbox —
        which allows the whole interpreter prefix for Python to run — would otherwise
        expose their source. The agent reaches the env only over HTTP and never needs
        them, so the sandbox hides their on-disk source (closing the read-the-engine
        cheat, e.g. ``sed .../arcengine/base_game.py``). Default: none.
        """
        return ()

    def warmup(self) -> None:
        """Import the game library ONCE, up front, so the first ``make_env`` is fast.

        ``make_env`` imports the game lib lazily, so the FIRST call pays the whole import
        (heavy on a shared HPC node: gym/minigrid over Lustre). The orchestrator runs this in
        a background thread at run start so the import overlaps agent boot; because module
        imports are process-global, the env server thread then finds the library cached and
        the agent's first ``make_env`` no longer risks an EnvClient ReadTimeout. Best-effort:
        a failure here is swallowed (the real error, if any, surfaces at ``make_env``).
        Default: nothing to warm.
        """
        return None

    def render_frame(self, obs: Obs) -> Any | None:
        """Colorize one observation into an RGB frame, or ``None``.

        This is the agent's picture: the managed protocols save it into the workspace and serve it
        through the data API, so it must show nothing the observation does not. Default: none.
        """
        return None

    def render_frame_for_viewer(self, obs: Obs, task_name: str) -> Any | None:
        """The picture for people only (the viewer, videos, task icons), never shown to the agent,
        so it may use the game's own art. Default: the agent's picture."""
        return self.render_frame(obs)

    def render_obs_text(self, obs: Obs) -> str | None:
        """A compact, human-readable text rendering of one observation, or ``None``.

        Game-specific (the game knows its frame). Distinct from ``render_frame`` (RGB,
        for video).
        """
        return None

    @abstractmethod
    def compute_episode_metrics(self, final_obs: Obs, *, steps: int) -> dict[str, Any]:
        """Per-episode metrics from generic episode data only.

        Takes the universal :class:`Obs` (carrying ``reward``/``is_done``/``info``)
        and the step count — never a controller-specific rollout type — so the
        problem layer stays agnostic of how the episode was produced.
        """
        ...

    @abstractmethod
    def aggregate_episode_metrics(self, episodes: list[dict[str, Any]]) -> dict[str, Any]:
        """Roll per-episode metrics into a run aggregate."""
        ...

    def enumerate_actions(self, obs: Obs) -> Iterable[Any]:
        """Public finite action space for CWM planning; no engine introspection.

        Problems with parameterized actions must override this method explicitly.
        """
        for action in obs.available_actions:
            if type(action) is not int:
                raise ValueError(
                    "planner action enumeration requires a problem-specific implementation"
                )
            yield action

    def exploration_score(self, aggregate: dict[str, Any]) -> float:
        """Rank observed CWM progress for the best-exploration summary only."""
        return float(aggregate.get("success_rate", 0) or 0)

    def failure_metrics(self, *, steps: int) -> dict[str, Any]:
        """Zero credit for a controller-caused failure; steps remain diagnostic.

        Override for problems with additional score fields (e.g. ARC levels).
        """
        return {"success": False, "reward": 0.0, "steps": steps}

    def is_perfect(self, aggregate: dict[str, Any]) -> bool:
        """Whether a submission's aggregate is a PERFECT solve - the loop may then stop the run
        early. Default: ``success_rate >= 1.0``. Override where 'perfect' is a different metric
        (e.g. ARC's full level-completion)."""
        return float(aggregate.get("success_rate", 0.0)) >= 1.0

    def derived_submission_metrics(
        self, task_name: str, raw_episodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Extra scores a game derives offline from a submission's serialized episodes.

        Distinct from :meth:`aggregate_episode_metrics` (which sees only per-episode
        ``metrics``): this receives the raw episode dicts — including ``milestones`` —
        so a game whose real score needs step-level data + external baselines (ARC's
        RHAE, from its per-level human benchmark) can compute it here. Read by the
        viewer to display the game's own metric without the viz naming any key. Plain
        dict of numbers; empty by default (most games score fully in the aggregate).
        """
        return {}

    def derived_trace_metrics(
        self, task_name: str, trace: list[tuple[int, dict[str, Any]]]
    ) -> dict[str, Any]:
        """Like :meth:`derived_submission_metrics`, for a vanilla/CWM task: ``trace`` is
        ``(real actions so far, observation info)`` after every real step of the whole task."""
        return {}

    def evaluation_tasks(self, task_name: str) -> list[str]:
        """Held-out tasks the final controller of ``task_name`` plays once each when the task
        ends, with no agent (see ``protocols.managed.evaluation``). Empty: no such evaluation."""
        return []

    def evaluation_max_actions(self) -> int | None:
        """The most actions of one evaluation episode."""
        return None

    def evaluation_trajectories(self, task_name: str) -> list[tuple[str, list[Any]]]:
        """Reference action lists, each on a held-out task, that the accepted CWM alone is
        replayed on: how much of what happens there it explains."""
        return []

    def evaluation_metrics(self, episodes: list[dict[str, Any]]) -> dict[str, Any]:
        """Scores of a frozen evaluation; each episode carries its last observation's ``info``."""
        return {}

    @abstractmethod
    def build_prompt(
        self,
        task_name: str,
        *,
        info_mode: InfoMode,
        obs_mode: ObsMode = ObsMode.RAW,
        direct_interaction: bool = True,
    ) -> str:
        """The game prompt for the first message, built per task, info level and obs mode."""
        ...

    @abstractmethod
    def config_kwargs(self) -> dict[str, Any]:
        """Kwargs needed to rebuild this problem on the trusted eval side."""
        ...


# Problem names live in the config (a free string); classes live here, imported
# lazily on first build so a base install needs no gymnasium / arc library.
_REGISTRY: dict[str, Callable[[dict[str, Any]], BaseProblem]] = {}


def register_problem(name: str, factory: Callable[[dict[str, Any]], BaseProblem]) -> None:
    """Bind a problem name to a factory taking its config kwargs."""
    _REGISTRY[name] = factory


def build_problem(name: str, kwargs: dict[str, Any]) -> BaseProblem:
    """Instantiate a registered problem by name."""
    _load_builtins()
    try:
        return _REGISTRY[name](kwargs)
    except KeyError:
        raise ValueError(f"unknown problem {name!r}; registered: {sorted(_REGISTRY)}") from None


@functools.cache
def all_secret_modules() -> tuple[str, ...]:
    """Every built-in problem's secret modules. Sandboxes hide all of them whatever the task, so
    the set of masked packages does not tell the agent which game it plays."""
    _load_builtins()
    found: list[str] = []
    classes = list(BaseProblem.__subclasses__())
    while classes:
        cls = classes.pop()
        classes.extend(cls.__subclasses__())
        found.extend(cls.secret_modules())
    return tuple(sorted(set(found)))


def _load_builtins() -> None:
    """Import built-in problem modules so they self-register (no game lib needed to import)."""
    from regact.problems import arc_agi, crafter, grid_games, minigrid  # noqa: F401


def observation_prompt(text: str, *, direct_interaction: bool) -> str:
    """Use object fields for EnvClient, dictionary fields for recorded experience."""
    if direct_interaction:
        return text
    for name in ("frame", "available_actions", "is_done", "reward", "info"):
        text = text.replace(f"obs.{name}", f'obs["{name}"]')
    return text
