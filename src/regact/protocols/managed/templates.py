"""Data API and command transport shared by externally managed protocols."""

import re

from regact.env.server import AGENT_GAME_ID
from regact.workspace.templates import TemplateFile

HELPER = '''"""Controllers built from actions; simulation and reality each use a fresh instance."""


class ActionListController:
    """Execute actions in order, optionally stopping when achieved(state) is true.

    Example in controller.py:
        from framework.action_list_controller import ActionListController
        def get_controller():
            actions = [1, 2, 1]  # Replace with actions valid for your experiment.
            return ActionListController(actions)

    Pass a list/iterable of problem-format actions, not a filename. Optionally
    pass achieved=your_predicate to stop early and report objective attainment.
    Without achieved, list exhaustion stops execution but does not establish
    that any goal was reached.
    """
    def __init__(self, actions, achieved=None):
        self.actions = list(actions)
        self.index = 0
        self.achieved = achieved

    def is_done(self, state):
        """Stop before another action if the list ended or the goal predicate holds."""
        return self.index >= len(self.actions) or bool(self.achieved and self.achieved(state))

    def act(self, state):
        """Return the next action and advance private controller memory."""
        if self.is_done(state):
            raise RuntimeError("action list already finished")
        action = self.actions[self.index]
        self.index += 1
        return action

    def objective_reached(self, state):
        """True/False when a goal predicate exists; otherwise None (not evaluated)."""
        return bool(self.achieved(state)) if self.achieved is not None else None

    def completion_reason(self, state):
        """Distinguish attaining the goal from merely exhausting the action list."""
        return "goal_achieved" if self.objective_reached(state) else "plan_exhausted"
'''
DATA = '''"""Read recorded real experience. Reading never resets or steps the environment.

Do not call this API inside submitted code (controller.py and what the framework runs with it):
it runs without dataset access.

- An observation is a dictionary: frame, reward, is_done, available_actions, info, exactly as the
  environment returns it. Its values are plain Python lists and dictionaries, not numpy (use
  np.array(...) to get an array); the Environment section of your instructions describes them.
- A transition is one recorded step: observation --action--> next_observation.
- Each distinct observation and transition has a positive integer ID. A repeated step adds no new
  ID, so IDs are not a time order. For what happened in what order, use list_episodes() and
  load_history(episode_id).

Example:
    from framework import data_api
    print(data_api.summary())
    for t in data_api.load_transitions(data_api.list_transition_ids()):
        print(t["observation_id"], t["action"], t["next_observation_id"])__IMAGE_EXAMPLE__
"""
import base64
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

_BASE_URL = __BASE_URL__
_GAME_ID = __GAME_ID__
_BATCH = __BATCH__  # the server's per-query cap; batching is done here, never by the caller


def _query(op: str, **args: Any) -> Any:
    with httpx.Client(timeout=120, limits=httpx.Limits(max_keepalive_connections=0)) as http:
        response = http.post(f"{_BASE_URL}/data/{_GAME_ID}", json={"op": op, **args})
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ValueError(f"Dataset query failed: {detail}") from None
        return response.json()


def _ids(ids: int | str | Iterable[int]) -> list[int]:
    if isinstance(ids, int):
        return [ids]
    if isinstance(ids, str):
        out: list[int] = []
        for part in ids.strip().strip("[]").split(","):
            if part.strip():
                start, _, end = part.partition(":")
                out.extend(range(int(start), int(end or start) + 1))
        return out
    return [int(i) for i in ids]


def _fetch(op: str, ids: list[int]) -> list[Any]:
    try:
        return _query(op, ids=ids)
    except ValueError as error:
        if len(ids) == 1 or "exceeds" not in str(error):
            raise
        half = len(ids) // 2  # over the byte cap: split until it fits (one record always fits)
        return _fetch(op, ids[:half]) + _fetch(op, ids[half:])


def _load(op: str, ids: int | str | Iterable[int]) -> list[Any]:
    ids = _ids(ids)
    size = _BATCH or max(1, len(ids))
    return [item for i in range(0, len(ids), size) for item in _fetch(op, ids[i : i + size])]


def _all(op: str) -> list[int]:
    ids: list[int] = []
    while page := _query(op, after_id=ids[-1] if ids else 0, limit=_BATCH):
        ids += page
        if not _BATCH:
            break
    return ids


def summary() -> dict[str, Any]:
    """The dataset summary, a dictionary with these keys:

    __PHASE_KEY__initial_observation_id; current_observation_id (the live environment);
    controller_start_observation_id (where the next RunController starts);
    episode_id (the live episode); reset_actions;
    n_unique_observations, n_unique_transitions (number of IDs);
    n_total_observations, n_total_transitions (occurrences, repeats included);
    n_started_episodes; milestones (first occurrences of game events, when any).
    """
    return _query("summary")


def list_observation_ids() -> list[int]:
    """All observation IDs, ascending."""
    return _all("list_observation_ids")


def list_transition_ids() -> list[int]:
    """All transition IDs, ascending."""
    return _all("list_transition_ids")


def load_observations(ids: int | str | Iterable[int]) -> list[dict[str, Any]]:
    """Observation dictionaries, in the same order as ids.

    ids: a list of IDs, one ID, or a range string from command feedback: "[1:4, 8]" = 1, 2, 3, 4, 8.
    The dictionaries do not contain their ID: zip(ids, load_observations(ids)) pairs them.
    """
    return _load("observations", ids)


def load_transitions(ids: int | str | Iterable[int]) -> list[dict[str, Any]]:
    """Transition dictionaries, in the same order as ids (same ids formats as load_observations).

    Keys: transition_id, observation_id, action, next_observation_id,
    observation (full dictionary before the action), next_observation (full dictionary after).
    """
    return _load("transitions", ids)


def list_episodes() -> list[dict[str, Any]]:
    """Every episode in start order. Keys: episode_id; started_by ("initial_collection",
    "call", "reset_environment"); start_observation_id; n_steps; live
    (True for the episode the environment is in now)."""
    return _query("episodes")


def load_history(episode_id: int, step: int | None = None) -> tuple[list[dict[str, Any]], list[Any]]:
    """(observations, actions) of one episode in time order, up to `step` actions (default: all).
    observations[0] is the episode's first observation and observations[t] the one after
    actions[t - 1]."""
    history = _query("history", episode_id=episode_id, step=step)
    ids = history["observation_ids"]
    distinct = sorted(set(ids))
    by_id = dict(zip(distinct, load_observations(distinct)))
    return [by_id[i] for i in ids], history["actions"]


def describe_diagnostic(diagnostic_id: int, **options: int | None) -> dict[str, Any]:
    """One diagnostic returned by a framework command, readable and bounded: where it happened,
    the differences between predicted and observed (see "Reading a contradiction" in
    docs/acting_phase.md), and the model's States before and after the step. options
    raise or lower the display limits: max_diff_items, max_diff_regions, max_diff_changes,
    max_crop_cells, max_state_chars (None = no limit). Print it with json.dumps(..., indent=2)."""
    return _query("describe_diagnostic", id=diagnostic_id, options=options)


def load_diagnostic(diagnostic_id: int) -> dict[str, Any]:
    """The complete diagnostic record, including the full predicted and observed observations;
    it can be very large. describe_diagnostic is the readable version."""
    return _query("diagnostic", id=diagnostic_id)
'''
SAVE_IMAGE = '''

def save_image(path, *, observation_id=None, transition_id=None, diagnostic_id=None, which=None):
    """Save a PNG, print its source and path, and return None; no real action occurs.

    Supply EXACTLY ONE source:
      observation_id: its frame (omit which).
      transition_id: which="before" or "after"; default "after".
      diagnostic_id: which="predicted", "observed" or "comparison" (both with the step's previous
        observation and the differences); default "observed".
    Examples:
      save_image("obs.png", observation_id=1)
      save_image("before.png", transition_id=2, which="before")
      save_image("predicted.png", diagnostic_id=3, which="predicted")
    Use IDs returned by the API. Missing/ambiguous sources, invalid sides and
    absent diagnostic observations raise ValueError. Not all diagnostics have
    both sides. PNGs show the frame, not differences in reward/info/etc.
    The parent folder must exist. Then open the file with your image-reading tool
    if available; printing the filename alone does not show the image to you.
    """
    value = _query("image", observation_id=observation_id, transition_id=transition_id,
                   diagnostic_id=diagnostic_id, which=which)
    Path(path).write_bytes(base64.b64decode(value["png_base64"]))
    if observation_id is not None:
        source = f"observation {observation_id}"
    elif transition_id is not None:
        source = f"transition {transition_id} ({which or 'after'})"
    else:
        source = f"diagnostic {diagnostic_id} ({which or 'observed'})"
    print(f"Image of {source} saved at {path}")
'''
CONTROL = '''"""Run a framework command with its fixed workspace files; no positional arguments.

__COMMAND_HELP__
"""
import sys
import uuid
import httpx
_BASE_URL = __BASE_URL__
_GAME_ID = __GAME_ID__

if __name__ == "__main__":
    names = __COMMAND_NAMES__
    if sys.argv[1:] in ([], ["--help"], ["-h"]):
        print(__doc__)
        raise SystemExit(0)
    if len(sys.argv) != 2 or sys.argv[1] not in names:
        raise SystemExit("usage: python framework/commands.py " + "|".join(names) + " (no arguments)")
    with httpx.Client(timeout=None, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        response = client.post(f"{_BASE_URL}/control/{_GAME_ID}/tool",
            json={"name": sys.argv[1], "input": {}},
            headers={"X-Regact-Request-ID": str(uuid.uuid4())})
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise SystemExit(f"Framework command failed: {detail}")
        result = response.json()
    print(result["output"], flush=True)
    for notice in result.get("messages", []):
        print("\\n" + notice, flush=True)
    raise SystemExit(1 if result.get("is_error") else 0)
'''


IMAGE_EXAMPLE = """
    data_api.save_image("observation.png", observation_id=data_api.list_observation_ids()[0])

Open observation.png with your image-reading tool. Saving a PNG prints its path and returns None; it does not display the image to you automatically. The function docstrings also cover transition and diagnostic images."""


# Without a CWM nothing produces a diagnostic: its functions and options leave data_api.py.
_DIAGNOSTIC_ONLY = (
    (DATA[DATA.index("\n\ndef describe_diagnostic(") :], "\n"),
    (
        "docstrings also cover transition and diagnostic images",
        "docstring also covers transition images",
    ),
    (
        "transition_id=None, diagnostic_id=None, which=None",
        "transition_id=None, which=None",
    ),
    (
        '''      diagnostic_id: which="predicted", "observed" or "comparison" (both with the step's previous
        observation and the differences); default "observed".
''',
        "",
    ),
    ('''      save_image("predicted.png", diagnostic_id=3, which="predicted")
''', ""),
    (
        """Missing/ambiguous sources, invalid sides and
    absent diagnostic observations raise ValueError. Not all diagnostics have
    both sides. PNGs""",
        """Missing/ambiguous sources and invalid sides
    raise ValueError. PNGs""",
    ),
    (
        "                   diagnostic_id=diagnostic_id, which=which)",
        "                   which=which)",
    ),
    (
        """    elif transition_id is not None:
        source = f"transition {transition_id} ({which or 'after'})"
    else:
        source = f"diagnostic {diagnostic_id} ({which or 'observed'})"
""",
        """    else:
        source = f"transition {transition_id} ({which or 'after'})"
""",
    ),
)


# Act is the one command with an argument (its actions, as JSON).
_ACT_CLI = (
    (
        '"""Run a framework command with its fixed workspace files; no positional arguments.',
        '"""Run a framework command. Act takes one argument, a JSON list of actions; the others none.',
    ),
    ("import sys\n", "import json\nimport sys\n"),
    (
        """    if len(sys.argv) != 2 or sys.argv[1] not in names:
        raise SystemExit("usage: python framework/commands.py " + "|".join(names) + " (no arguments)")
""",
        """    command, *arguments = sys.argv[1:]
    if command not in names or len(arguments) != (command == "Act"):
        others = "|".join(n for n in names if n != "Act")
        raise SystemExit("usage: python framework/commands.py Act '<JSON list of actions>' | "
                         + others + " (no arguments)")
    payload = {}
    if command == "Act":
        try:
            payload = {"actions": json.loads(arguments[0])}
        except ValueError as exc:
            raise SystemExit(
                f"Act: the actions are not valid JSON ({exc}). No action was played."
            )
""",
    ),
    ('json={"name": sys.argv[1], "input": {}},', 'json={"name": command, "input": payload},'),
)


def templates(ctx, options, commands, *, vision, gated=None):
    """``gated``: the controller reads the CWM's State and the task has phases (the default with
    a CWM); false when a CWM is checked but controllers still receive observations."""
    if gated is None:
        gated = "UpdateCodeWorldModel" in commands
    data = DATA.replace("__IMAGE_EXAMPLE__", IMAGE_EXAMPLE if vision else "")
    data += SAVE_IMAGE if vision else ""
    if "UpdateCodeWorldModel" not in commands:
        for old, new in _DIAGNOSTIC_ONLY:
            data = data.replace(old, new)
    if "Act" in commands:
        data = data.replace("(controller.py and what", "(your CWM and what").replace(
            "where the next RunController starts", "where the next Act call starts"
        )
    control = CONTROL
    if "Act" in commands:
        for old, new in _ACT_CLI:
            assert old in control, old
            control = control.replace(old, new)
    files = [("framework/commands.py", control)]
    if options.exp_buffer:
        files.append(("framework/data_api.py", data))
    for filename, body in files:
        yield TemplateFile(
            filename,
            body.replace("__BASE_URL__", repr(ctx.env_base_url))
            .replace("__GAME_ID__", repr(AGENT_GAME_ID))
            .replace(
                "__COMMAND_HELP__", "\n".join(f"{name}: {text}" for name, text in commands.items())
            )
            .replace("__COMMAND_NAMES__", repr(tuple(commands)))
            .replace("__BATCH__", repr(options.data_api.max_items))
            .replace("__PHASE_KEY__", "phase; " if gated else ""),
        )
    helper = HELPER
    if not gated:  # its controllers receive observations
        helper = re.sub(r"\bstate\b", "obs", helper).replace(
            "simulation and reality each use a fresh instance", "each call uses a fresh instance"
        )
    if "Act" not in commands:
        yield TemplateFile("framework/action_list_controller.py", helper)
