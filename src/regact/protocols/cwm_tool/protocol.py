"""protocol=cwm_tool, cwm_tool_with_feedback, cwm_tool_with_stop: the CWM as an optional tool;
protocol=cwm_tool_after_level1: cwm until the first level is completed, then the second."""

from collections.abc import Iterator
from functools import partial
from pathlib import Path

from regact.agent.capabilities import ToolProtocol, uses_control_cli
from regact.config.schema import RunConfig
from regact.env.server import EnvServer
from regact.env.session import EnvSession
from regact.features.base import FeatureContext
from regact.problems.base import BaseProblem
from regact.protocols.cwm.protocol import CwmProtocol
from regact.protocols.cwm_tool.prompting import build_prompt, templates
from regact.protocols.cwm_tool.session import (
    AfterLevelOneCoordinator,
    FeedbackCoordinator,
    StopCoordinator,
    ToolCoordinator,
    commands,
)
from regact.protocols.managed.prompting import reset_commands
from regact.workspace.bootstrap import Workspace
from regact.workspace.templates import TemplateFile


def refuse_unsupported_options(protocol: CwmProtocol) -> None:
    for option in ("stochastic", "allow_unknown_cells"):
        if getattr(protocol.options, option):
            raise ValueError(f"protocol={protocol.name} does not support protocol.{option} yet")
    if protocol.options.planner.enabled:
        raise ValueError(
            f"protocol={protocol.name} has no planner: set protocol.planner.enabled=false"
        )


class CwmToolProtocol(CwmProtocol):
    name = "cwm_tool"
    coordinator_type = ToolCoordinator

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        refuse_unsupported_options(self)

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


class CwmToolAfterLevelOneProtocol(CwmProtocol):
    """cwm's prompt and workspace; once level 1 is completed, the framework's files become
    cwm_tool_with_feedback's and the agent's own files stay as they are."""

    name = "cwm_tool_after_level1"
    coordinator_type = AfterLevelOneCoordinator

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        refuse_unsupported_options(self)

    def configure_environment(
        self, server: EnvServer, session: EnvSession, ctx: FeatureContext, problem: BaseProblem
    ) -> None:
        if problem.progress_label != "Levels completed":
            raise ValueError(f"protocol={self.name} needs a game with levels, not {problem.name}")
        super().configure_environment(server, session, ctx, problem)

    def templates(self, ctx: FeatureContext) -> Iterator[TemplateFile]:
        c = self.coordinator
        if c is not None:
            c.rewrite_workspace = partial(self._switch_workspace, ctx)
        if c is None or not c.switched:
            yield from super().templates(ctx)
        else:
            yield from self._tool_templates(ctx)

    def _tool_templates(self, ctx: FeatureContext) -> Iterator[TemplateFile]:
        commands = self.coordinator.commands
        vision = self.config.agent.vision
        return templates(ctx, self.options, commands, vision=vision, compares=True, stops=False)

    def _switch_workspace(self, ctx: FeatureContext) -> None:
        files = list(self._tool_templates(ctx))
        gone = {f.relpath for f in CwmProtocol.templates(self, ctx)} - {f.relpath for f in files}
        for relpath in gone:  # the phase documents
            (Path(ctx.workdir) / relpath).unlink(missing_ok=True)
        Workspace(ctx.workdir, keep_agent_files=True).write(files)
