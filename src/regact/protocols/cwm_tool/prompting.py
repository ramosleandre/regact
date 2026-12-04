"""What the cwm_tool protocols tell the agent: the + Exp. Buffer brief, plus the optional CWM."""

from collections.abc import Callable, Iterator
from pathlib import Path

from regact.agent.capabilities import ToolProtocol, uses_control_cli
from regact.config.schema import RunConfig
from regact.features.base import FeatureContext
from regact.problems.base import BaseProblem
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.prompting import _DESCRIPTIONS, _PROMPTS, fill
from regact.protocols.cwm.templates import model_stubs
from regact.protocols.cwm.workspace_helpers import CWM_ENV
from regact.protocols.managed.prompting import build_prompt as build_managed_prompt
from regact.protocols.managed.templates import templates as common_templates
from regact.protocols.vanilla import CONTROLLER
from regact.workspace.templates import TemplateFile

_TOOL_PROMPTS = Path(__file__).with_name("prompts")
_DOC = "docs/world_model.md"
_WORKSPACE_NOTE = "`UpdateCodeWorldModel` reads a CWM from `world_model/`, if you write one."
_ON_CONTRADICTION = {
    False: "A contradiction does not stop the call: it is reported when the call ends.",
    True: "A contradiction ends the call at that step, with its action played and recorded.",
}
# cwm_env.py's own text tells a cwm agent to submit before acting; here acting never needs it.
_ENV_NOTE = (
    "Submit changed CWM code with\nUpdateCodeWorldModel before using RunController.",
    "UpdateCodeWorldModel checks\nit; RunController never needs it.",
)


def _read(name: str) -> str:
    return (_TOOL_PROMPTS / name).read_text(encoding="utf-8")


def _invocation(command: str, tool_protocol: ToolProtocol | None) -> str:
    if tool_protocol is None or uses_control_cli(tool_protocol):
        return f"`python framework/commands.py {command}`"
    return f"the `{command}` tool"


def world_model_doc(options: CwmConfig, *, vision: bool, compares: bool, stops: bool) -> str:
    acting = (_PROMPTS / "acting_phase.md").read_text(encoding="utf-8")
    contradiction = acting[
        acting.index("### Reading a contradiction") : acting.index("__IMAGE_PREVIEWS__")
    ]
    comparison = (
        _read("comparison_section.md").replace("__ON_CONTRADICTION__", _ON_CONTRADICTION[stops])
        if compares
        else ""
    )
    text = (
        _read("world_model.md")
        .replace("__READING_A_CONTRADICTION__", contradiction.replace("### ", "## "))
        .replace("__COMPARISON__", comparison)
        .replace("__UPDATE__", _invocation("UpdateCodeWorldModel", None))
    )
    return fill(text, options, vision=vision)


def templates(
    ctx: FeatureContext,
    options: CwmConfig,
    commands: dict[str, str],
    *,
    vision: bool,
    compares: bool,
    stops: bool,
) -> Iterator[TemplateFile]:
    yield from common_templates(ctx, options, commands, vision=vision, gated=False)
    if options.workspace_helpers_enabled:
        yield TemplateFile("framework/cwm_env.py", CWM_ENV.replace(*_ENV_NOTE))
    yield TemplateFile(
        _DOC, world_model_doc(options, vision=vision, compares=compares, stops=stops)
    )
    yield from model_stubs(options)
    yield TemplateFile("controller.py", CONTROLLER)


def build_prompt(
    problem: BaseProblem,
    task_name: str,
    config: RunConfig,
    options: CwmConfig,
    commands: dict[str, str],
    *,
    compares: bool,
    stops: bool,
    tool_protocol: ToolProtocol,
    tool_names: list[str],
    verbalize_variant: str,
    command_script: str,
) -> str:
    context = FeatureContext(problem_name=problem.name, task_name=task_name, workdir="")
    steps = (
        _read("workflow.md")
        .replace("__UPDATE__", _invocation("UpdateCodeWorldModel", tool_protocol))
        .replace("__RUN__", "`RunController`")
    )
    if compares:
        steps += _read("comparison_stop.md" if stops else "comparison_report.md")
    return build_managed_prompt(
        problem,
        task_name,
        config,
        options,
        files=templates(
            context, options, commands, vision=config.agent.vision, compares=compares, stops=stops
        ),
        descriptions={**_DESCRIPTIONS, _DOC: "(optional) how to write, check and use a CWM"},
        commands=commands,
        workspace_extensions=_WORKSPACE_NOTE,
        closing_steps=steps,
        tool_protocol=tool_protocol,
        tool_names=tool_names,
        verbalize_variant=verbalize_variant,
        command_script=command_script,
    )


def switch_message(invocation: Callable[[str], str]) -> str:
    """What the result of the call that completes level 1 tells the agent, for
    cwm_tool_after_level1."""
    return (
        _read("switch_after_level1.md")
        .strip()
        .replace("__RUN__", invocation("RunController"))
        .replace("__UPDATE__", invocation("UpdateCodeWorldModel"))
    )
