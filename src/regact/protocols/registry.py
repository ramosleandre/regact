"""Protocol selection, independent of the runner and of the optional feature registry."""

from collections.abc import Callable

from regact.config.schema import RunConfig
from regact.protocols.base import ExperimentProtocol

_REGISTRY: dict[str, Callable[[RunConfig], ExperimentProtocol]] = {}
_BUILT_IN = (
    "policy_search",
    "cwm",
    "vanilla",
    "cwm_tool",
    "cwm_tool_with_feedback",
    "cwm_tool_with_stop",
    "cwm_tool_after_level1",
)


def register_protocol(name: str, factory: Callable[[RunConfig], ExperimentProtocol]) -> None:
    """Register a task-local protocol factory; accidental replacement is an error."""
    if name in _BUILT_IN or name in _REGISTRY:
        raise ValueError(f"protocol {name!r} is already registered")
    _REGISTRY[name] = factory


def build_protocol(config: RunConfig) -> ExperimentProtocol:
    """Resolve the selected workflow. Factory exceptions retain their original meaning."""
    from regact.protocols.cwm.protocol import CwmProtocol
    from regact.protocols.cwm_tool.protocol import (
        CwmToolAfterLevelOneProtocol,
        CwmToolProtocol,
        CwmToolWithFeedbackProtocol,
        CwmToolWithStopProtocol,
    )
    from regact.protocols.policy_search import PolicySearchProtocol
    from regact.protocols.vanilla import VanillaProtocol

    built_in = (
        PolicySearchProtocol,
        CwmProtocol,
        VanillaProtocol,
        CwmToolProtocol,
        CwmToolWithFeedbackProtocol,
        CwmToolWithStopProtocol,
        CwmToolAfterLevelOneProtocol,
    )
    factories = {**{protocol.name: protocol for protocol in built_in}, **_REGISTRY}
    if config.protocol.name not in factories:
        raise ValueError(
            f"unknown experiment protocol {config.protocol.name!r}; available: {sorted(factories)}"
        )
    return factories[config.protocol.name](config)
