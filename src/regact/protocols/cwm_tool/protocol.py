"""protocol=cwm_tool, cwm_tool_with_feedback, cwm_tool_with_stop: the CWM as an optional tool."""

from collections.abc import Iterator

from regact.agent.capabilities import ToolProtocol, uses_control_cli
from regact.config.schema import RunConfig
from regact.features.base import FeatureContext
from regact.problems.base import BaseProblem
from regact.protocols.cwm.protocol import CwmProtocol
from regact.protocols.cwm_tool.prompting import build_prompt, templates
from regact.protocols.cwm_tool.session import (
    FeedbackCoordinator,
    StopCoordinator,
    ToolCoordinator,
    commands,
)
from regact.protocols.managed.prompting import reset_commands
from regact.workspace.templates import TemplateFile


class CwmToolProtocol(CwmProtocol):
    name = "cwm_tool"
    coordinator_type = ToolCoordinator

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        for option in ("stochastic", "allow_unknown_cells"):
            if getattr(self.options, option):
                raise ValueError(f"protocol={self.name} does not support protocol.{option} yet")
        if self.options.planner.enabled:
            raise ValueError(
                f"protocol={self.name} has no planner: set protocol.planner.enabled=false"
            )

    def commands(self, problem: BaseProblem | None = None) -> dict[str, str]:
        if self.coordinator is not None:
            return self.coordinator.commands
        kind = self.coordinator_type
        run, check = commands(kind.compares, kind.stops).items()
        resets = reset_commands(self.config, problem) if problem else {}
        return dict([run, *resets.items(), check])

    def templates(self, ctx: FeatureContext) -> Iterator[TemplateFile]:
        kind = self.coordinator_type
        yield from templates(
            ctx,
            self.options,
            self.commands(),
            vision=self.config.agent.vision,
            compares=kind.compares,
            stops=kind.stops,
        )

    def build_system_prompt(
        self,
        problem: BaseProblem,
        task_name: str,
        *,
        tool_protocol: ToolProtocol,
        tool_names: list[str],
        verbalize_variant: str,
    ) -> str:
        if self.coordinator is not None:
            self.coordinator.commands_cli = uses_control_cli(tool_protocol)
        kind = self.coordinator_type
        return build_prompt(
            problem,
            task_name,
            self.config,
            self.options,
            self.commands(problem),
            compares=kind.compares,
            stops=kind.stops,
            tool_protocol=tool_protocol,
            tool_names=tool_names,
            verbalize_variant=verbalize_variant,
            command_script=self.command_script,
        )


class CwmToolWithFeedbackProtocol(CwmToolProtocol):
    name = "cwm_tool_with_feedback"
    coordinator_type = FeedbackCoordinator


class CwmToolWithStopProtocol(CwmToolProtocol):
    name = "cwm_tool_with_stop"
    coordinator_type = StopCoordinator
