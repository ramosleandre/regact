"""CWM-specific content; shared PromptBuilder owns agent dialect and assembly."""

from collections.abc import Iterator
from pathlib import Path

from regact.agent.capabilities import ToolProtocol
from regact.config.schema import RunConfig
from regact.features.base import FeatureContext
from regact.problems.base import BaseProblem
from regact.protocols.cwm.commands import enabled_commands
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.limits import describe
from regact.protocols.managed.prompting import act_wording, action_cap_sentence, reset_commands
from regact.protocols.managed.prompting import build_prompt as build_managed_prompt
from regact.workspace.templates import TemplateFile

_PROMPTS = Path(__file__).with_name("prompts")
_DOCS = {
    "modeling_phase.md": "docs/modeling_phase.md",
    "acting_phase.md": "docs/acting_phase.md",
    "plan_in_CWM.md": "docs/plan_in_CWM.md",
}
_DESCRIPTIONS = {
    "docs/modeling_phase.md": "how to implement, validate and repair the CWM",
    "docs/acting_phase.md": "how to act in the environment with an accepted CWM",
    "docs/plan_in_CWM.md": "(optional) how to use the CWM-dependent planner tool",
    "framework/cwm_env.py": "EnvCWM, to run your CWM like an environment",
    "goal.py": "the file to write goals before using the PlanInCWM command",
    "world_model/model_initial_state.py": (
        'define your "get_initial_state: observation (dictionary) -> State"'
    ),
    "world_model/model_render.py": 'define your "render: State -> observation (dictionary)"',
    "world_model/model_state.py": 'define your class "State"',
    "world_model/model_transition.py": 'define your "step: State, action -> State"',
}
_LOCAL_HELPERS = """
## Local simulation helpers

`framework/cwm_env.py` provides `EnvCWM` and `make_cwm_env`. Read their docstrings for arguments and examples. They use the current workspace CWM; they do not validate or submit it, update the dataset, or perform real actions.

`EnvCWM(initial_state=state)` requires an explicit State and never queries the dataset. `make_cwm_env()` instead starts where the next controller starts: in single-instance mode it rebuilds the current State from the live episode with your workspace CWM (`get_initial_state` on its first observation, then `step` through every recorded action); in multi-instance mode it uses `get_initial_state` on the original initial observation. Passing initial_state skips that lookup. Both return States from reset()/step(action), or full observation dictionaries with obs_mode=True. Reset restores the starting State without taking a real action.

`serialized_size(value)` returns the bytes the compactness check counts for a State or an observation, and `serialize(value)` the JSON text it measures.

Local execution uses the shell tool's timeout, not isolated-callback limits. Start a new script after edits. Validate changed CWM files with UpdateCodeWorldModel before running a controller. Submitted callbacks must supply a State explicitly, not load data through the factory.
"""

_IMAGE_PREVIEWS = """Up to __IMAGE_COUNT__ PNG previews are saved in `tmp/images/obs_id_<ID>.png`, selected from the first and last distinct observations encountered. `observation_images` lists the saved paths. Read them with your image tool. This folder is emptied at the start of every call; copy images elsewhere if needed. The dataset itself remains available regardless of preview cleanup.

"""
_DIAGNOSTIC_IMAGES = """ `save_image(diagnostic_id=..., which="observed", path=...)` and `which="predicted"` help compare images, when the diagnostic contains them. Size errors and code exceptions may have no image; inspect their structured data."""


_DIAGNOSTIC_IMAGE = """\n- `image`: a picture of the mismatch with four panels: Previous (the observation the step started from), Predicted, Observed, and Differences (the observed picture, dimmed where it matches the prediction and outlined in red where it does not). Open it with your image-reading tool. `save_image(path, diagnostic_id=..., which="comparison")` saves the same picture for any diagnostic."""


# Without policy programs (the Act command), per rendered document; see act_wording.
_ACT_WORDING = {
    "workflow.md": (
        (
            "it describes how to write and run controllers with an accepted CWM. Write a "
            "controller and run it with `RunController` (below).",
            "it describes how to act with an accepted CWM. Play actions with `Act` (below).",
        ),
    ),
    "acting_phase.md": (
        ("encountered in this controller call", "encountered in this call"),
        (
            "- `goal_achieved`: your controller's optional goal check, not necessarily game "
            "completion. Finishing an action list also does not imply its goal was achieved.\n",
            "",
        ),
        ("## 3. Read the call's feedback", "## 2. Read the call's feedback"),
        ("## 4. Follow the next phase", "## 3. Follow the next phase"),
        ("stops the controller call and returns you", "stops the call and returns you"),
        (
            "A controller error keeps the actions already played and their recorded experience.",
            "An invalid action keeps the actions already played and their recorded experience; "
            "the rest of the list is not played.",
        ),
    ),
    "modeling_phase.md": (
        (
            "Your controller receives the State carried this way. A hidden field that is wrong "
            "but has not yet shown up on screen misleads the controller until a contradiction "
            "reveals it.",
            "Every Act call carries the State this way. A hidden field that is wrong but has not "
            "yet shown up on screen goes unnoticed until a contradiction reveals it.",
        ),
        ("Controllers run only in the Acting Phase.", "Act runs only in the Acting Phase."),
        ("otherwise RunController is refused", "otherwise Act is refused"),
        ("a contradiction during a controller call", "a contradiction during an Act call"),
        ("Submitted CWM and controller callbacks", "Submitted CWM callbacks"),
        (" (including the provided action helpers)", ""),
        (", controller creation and `act`/`is_done`", ""),
    ),
}
_ACT_LOCAL_HELPERS = (
    ("starts where the next controller starts", "starts where the next Act call starts"),
    ("before running a controller", "before using Act"),
)
_ACT_HELPERS = (
    ("starts where the next controller starts", "starts where the next Act call starts"),
    ("before using RunController", "before using Act"),
    ("where the next RunController will start", "where the next Act call will start"),
)


def act_helpers(source: str) -> str:
    """framework/cwm_env.py for a run without policy programs."""
    return act_wording(source, _ACT_HELPERS)


def _render(name: str, options: CwmConfig, *, vision: bool = False, **extra: str) -> str:
    """Render only named markers; Python braces inside Markdown remain literal."""
    planner = "PlanInCWM" in enabled_commands(options)
    values = {
        "IMAGE_PREVIEWS": _IMAGE_PREVIEWS.replace(
            "__IMAGE_COUNT__", str(options.n_tmp_images_saved_per_exploration)
        )
        if vision and options.n_tmp_images_saved_per_exploration
        else "",
        "DIAGNOSTIC_IMAGES": _DIAGNOSTIC_IMAGES if vision else "",
        "DIAGNOSTIC_IMAGE": _DIAGNOSTIC_IMAGE if vision else "",
        "PLANNING_WORKFLOW": (
            "- **Optional planning.** In the Acting Phase, define a goal in `goal.py` and "
            "use `PlanInCWM` to find an action list in the accepted CWM. You can then use "
            "that list in your controller. See `docs/plan_in_CWM.md`.\n"
            if planner
            else ""
        ),
        "ACTION_LIST_GUIDANCE": (
            "For a controller built from a planned action list, see `docs/plan_in_CWM.md`."
            if planner
            else "For a fixed sequence of actions, use `ActionListController` "
            "from `framework/action_list_controller.py`; see its docstring."
        ),
        "CALLBACK_KINDS": "CWM, controller and goal" if planner else "CWM and controller",
        "CONTROLLER_KINDS": "Controllers and goals" if planner else "Controllers",
        "GOAL_CALLBACK_LIMIT": ", and a goal's `achieved` plus `utility` together"
        if planner
        else "",
        "INITIAL_TARGET": options.n_unique_observations_in_initial_collection,
        "SIZE_RATIO": options.threshold_max_state_obs_size_ratio,
        "STATE_ALLOWANCE": f" A State of at most {options.max_state_bytes_always_allowed} serialized bytes always passes."
        if options.max_state_bytes_always_allowed is not None
        else "",
        "EXPLORATION_ACTIONS": options.max_actions_per_RunController,
        "CALL_SECONDS": options.execution.max_seconds_per_call,
        "VALIDATION_SECONDS": options.execution.max_seconds_per_UpdateCodeWorldModel,
        "MEMORY_MB": options.execution.max_memory_mb,
        "COUNTEREXAMPLES": options.feedback.max_counterexamples,
        "DIFF_ITEMS": options.feedback.max_diff_items,
        "DIFF_REGIONS": options.feedback.max_diff_regions,
        "DIFF_CHANGES": options.feedback.max_diff_changes,
        "ERROR_CHARS": options.feedback.max_error_chars,
        "DATA_ITEMS": options.data_api.max_items,
        "DATA_BYTES": options.data_api.max_response_bytes,
        "PLANNER_ALGORITHM": options.planner.algorithm,
        "PLANNER_SECONDS": options.planner.max_seconds_per_planner_call,
        "PLANNER_CALLS": options.planner.max_cwm_calls_per_planner_call,
        "PLANNER_NODES": options.planner.max_nodes_per_planner_call,
        "PLANNER_DEPTH": options.planner.max_depth_per_planner_call,
        "LOCAL_HELPERS": _LOCAL_HELPERS if options.workspace_helpers_enabled else "",
        "ACTION_CAP": action_cap_sentence(options),
        **extra,
    }
    text = (_PROMPTS / name).read_text(encoding="utf-8")
    if not options.policy_programs and name == "acting_phase.md":
        start, end = text.index("## 1. Write"), text.index("## 3. Read")
        text = text[:start] + (_PROMPTS / "acting_act.md").read_text(encoding="utf-8") + text[end:]
    for key, value in values.items():
        text = text.replace(f"__{key}__", str(value) if isinstance(value, str) else describe(value))
    if not options.policy_programs and name in _ACT_WORDING:
        helpers = name == "modeling_phase.md" and options.workspace_helpers_enabled
        text = act_wording(text, [*_ACT_WORDING[name], *(_ACT_LOCAL_HELPERS if helpers else ())])
    return text


def workspace_docs(options: CwmConfig, *, vision: bool) -> Iterator[TemplateFile]:
    for source, destination in _DOCS.items():
        if source == "plan_in_CWM.md" and "PlanInCWM" not in enabled_commands(options):
            continue
        yield TemplateFile(destination, _render(source, options, vision=vision))


def build_prompt(
    problem: BaseProblem,
    task_name: str,
    config: RunConfig,
    options: CwmConfig,
    *,
    tool_protocol: ToolProtocol,
    tool_names: list[str],
    verbalize_variant: str,
    command_script: str,
) -> str:
    from regact.protocols.cwm.templates import templates

    context = FeatureContext(problem_name=problem.name, task_name=task_name, workdir="")
    planner = "PlanInCWM" in enabled_commands(options)
    workspace_notes = "It also reads your CWM from `world_model/`."
    if planner:
        workspace_notes += (
            " The planner reads goals from `goal.py` and saves action lists under `plans/`."
        )
    return build_managed_prompt(
        problem,
        task_name,
        config,
        options,
        files=templates(
            context,
            options,
            commands={**enabled_commands(options), **reset_commands(config, problem)},
            vision=config.agent.vision,
        ),
        descriptions=_DESCRIPTIONS,
        commands={**enabled_commands(options), **reset_commands(config, problem)},
        workspace_extensions=workspace_notes,
        phase_steps=_render("workflow.md", options),
        workflow_intro=_render("intro.md", options),
        initial_guidance="You begin in the **Modeling Phase**.",
        uses_model=True,
        tool_protocol=tool_protocol,
        tool_names=tool_names,
        verbalize_variant=verbalize_variant,
        command_script=command_script,
    )
