"""Small, documented agent workspace. Enforcement remains in the trusted coordinator."""

from collections.abc import Iterator

from regact.features.base import FeatureContext
from regact.protocols.cwm.commands import enabled_commands
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.workspace_helpers import CWM_ENV
from regact.protocols.managed.templates import templates as common_templates
from regact.workspace.templates import TemplateFile


def model_stubs(options: CwmConfig) -> Iterator[TemplateFile]:
    """The world_model/ files, each holding the definition the agent has to write."""
    yield TemplateFile("world_model/__init__.py", "")
    yield TemplateFile(
        "world_model/model_state.py",
        '''"""Define a compact state that preserves all information needed to render and predict."""
from dataclasses import dataclass

@dataclass(frozen=True)
class State:
    """Replace this stub with your learned fields; serialized field names also cost bytes."""
    pass
''',
    )
    for name, signature, doc in [
        (
            "initial_state",
            "get_initial_state(obs)",
            "Build the State from the first observation of an episode. Do not mutate obs.",
        ),
        (
            "render",
            "render(state)",
            "Reconstruct the complete observation dictionary: frame, reward, is_done, available_actions and info. Do not mutate state.",
        ),
        (
            "transition",
            "step(state, action, choose)" if options.stochastic else "step(state, action)",
            "Predict the State after one problem-format action, without real interaction. Carry everything later observations depend on, including what the screen does not show. Do not mutate either input."
            + (" Ask choose(name, dist) for every outcome the State and action do not decide." if options.stochastic else ""),
        ),
    ]:
        yield TemplateFile(
            f"world_model/model_{name}.py",
            f'from world_model.model_state import State\n\ndef {signature}:\n    """{doc}"""\n    raise NotImplementedError("Implement using recorded experience")\n',
        )
    if options.stochastic:
        yield TemplateFile(
            "world_model/model_explain.py",
            'def explain(state, action, obs):\n    """Optional. Values for some of step\'s choices, by name, read from the observed next\n    observation obs; the framework searches the others. Do not mutate the inputs."""\n    return {}\n',
        )
        yield TemplateFile(
            "world_model/model_reset.py",
            'from world_model.model_initial_state import get_initial_state\n\n\ndef reset(state, obs):\n    """Optional. The State after a reset: state is the State the previous life ended in, obs\n    the first observation of the new one. Keep what is still true. Do not mutate the inputs."""\n    return get_initial_state(obs)\n',
        )


def templates(
    ctx: FeatureContext, options: CwmConfig | None = None, *, commands=None, vision: bool = False
) -> Iterator[TemplateFile]:
    options = options or CwmConfig()
    commands = commands or enabled_commands(options)
    yield from common_templates(ctx, options, commands, vision=vision)
    from regact.protocols.cwm.prompting import act_helpers, workspace_docs

    if options.workspace_helpers_enabled and not options.stochastic:
        yield TemplateFile(
            "framework/cwm_env.py", CWM_ENV if options.policy_programs else act_helpers(CWM_ENV)
        )

    yield from workspace_docs(options, vision=vision)
    yield from model_stubs(options)
    if options.stochastic and options.workspace_helpers_enabled:
        from regact.protocols.cwm.workspace_helpers import CWM_STOCHASTIC

        yield TemplateFile("framework/cwm_stochastic.py", CWM_STOCHASTIC)
    if "PlanInCWM" in commands:
        yield TemplateFile(
            "goal.py",
            '''"""Replace this docstring with the experimental goal (used for logging)."""

def achieved(state):
    """Return bool: has this predicted state achieved your chosen goal? Must be repeatable."""
    raise NotImplementedError("Define the goal in the CWM state space")

# Optional: utility(state) -> float in [0, 1], with 1 whenever achieved(state).
# Without it, the planner uses float(achieved(state)). Do not mutate state.
''',
        )
    if not options.policy_programs:
        return
    yield TemplateFile(
        "controller.py",
        '''"""Replace this docstring with the experimental goal (used for logging)."""

class Controller:
    """Acts on the State carried by the accepted CWM; each RunController call gets a fresh instance."""
    def act(self, state):
        """Return one action in the problem's format. Private memory is allowed."""
        raise NotImplementedError("Choose an action for this state")

    def is_done(self, state):
        """Return True to stop this call early; framework limits still apply."""
        return False

    # Optional: objective_reached(self, state) -> bool for a distinct goal-achieved signal.


def get_controller():
    """Return a new controller. Do not read the data API inside submitted callbacks."""
    return Controller()
''',
    )
