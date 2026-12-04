"""protocol=cwm_tool_after_level1: cwm until the first level is completed, then
cwm_tool_with_feedback."""

import dataclasses

import pytest

from regact.config.schema import (
    AgentConfig,
    AgentName,
    Lifecycle,
    ProblemConfig,
    ProtocolConfig,
    RunConfig,
)
from regact.features.base import FeatureContext
from regact.protocols.cwm.feedback import present
from regact.protocols.registry import build_protocol
from test_cwm_hidden_state import (  # noqa: F401
    HiddenNative,
    HiddenProblem,
    hidden_model,
    hidden_rig,
)
from test_cwm_protocol import exploration
from test_managed_resume import fresh_session, killed

pytestmark = pytest.mark.integration

PROTOCOL = "cwm_tool_after_level1"
# The fake game completes its first level at n = 4, its fourth action.
RENDER = (
    'def render(s): return {"frame":[s.n//2]*30, "reward":float(s.n>=20),"is_done":s.n>=20,'
    '"available_actions":[1],"info":{"milestones":[],"levels_completed":int(s.n>=__AT__)}}\n'
)
OBS_CONTROLLER = (
    '"""Check the input."""\n'
    "class C:\n"
    "    def act(self, obs):\n"
    "        assert set(obs) == {'frame', 'reward', 'is_done', 'available_actions', 'info'}\n"
    "        self.done = True\n"
    "        return 1\n"
    "    def is_done(self, obs): return getattr(self, 'done', False)\n"
    "def get_controller(): return C()\n"
)


class LevelNative(HiddenNative):
    def reset(self, seed=None):
        frame, info = super().reset(seed)
        return frame, {**info, "levels_completed": 0}

    def step(self, a):
        frame, reward, done, truncated, info = super().step(a)
        return frame, reward, done, truncated, {**info, "levels_completed": int(self.n >= 4)}


class LevelProblem(HiddenProblem):
    progress_label = "Levels completed"

    def make_env(self, task):
        return LevelNative()

    def progress_value(self, info):
        return int(info.get("levels_completed", 0))


@pytest.fixture
def rig(hidden_rig):  # noqa: F811
    def make():
        return hidden_rig(
            lifecycle=Lifecycle.SINGLE_INSTANCE, target=1, protocol=PROTOCOL, problem=LevelProblem()
        )

    return make


def accept(c, level_at=4, **model):
    hidden_model(c.workdir, **model)
    (c.workdir / "world_model" / "model_render.py").write_text(
        RENDER.replace("__AT__", str(level_at))
    )
    result = c.tool("UpdateCodeWorldModel", {})
    assert result["accepted"], result
    return result


def run(c, actions):
    exploration(c, actions)
    return c.tool("RunController", {})


def reopened(c):
    cfg = dataclasses.replace(c.config, resume=str(c.output))
    session = fresh_session(Lifecycle.SINGLE_INSTANCE, native=LevelNative)
    return type(c)(cfg, c.options, session, c.problem, c.task, c.output, c.workdir)


def test_level_one_is_played_under_cwm_and_the_rest_with_the_cwm_as_a_tool(rig):
    c = rig()
    assert c.phase == "Modeling Phase"
    assert "unavailable" in c.tool("RunController", {})["error"]
    accept(c)
    before = run(c, (1, 1))
    assert before["real_actions"] == 2 and not c.switched
    assert "protocol_change" not in before and "world_model" not in before
    assert (c.workdir / "docs" / "acting_phase.md").is_file()

    switching = run(c, (1, 1, 1))  # the level is completed by the second of these
    controller = (c.workdir / "controller.py").read_text()
    assert switching["real_actions"] == 3 and switching["stop_reason"] == "plan_exhausted"
    assert c.switched and c.phase == "Acting Phase" and "phase_change" not in switching
    assert switching["world_model"] == {
        "status": "consistent",
        "cwm_version": 1,
        "steps_compared": 3,
    }
    shown = present("RunController", switching, c.options, c.config.limits)
    assert "Level 1 is completed" in shown["protocol_change"]
    assert "python framework/commands.py RunController" in shown["protocol_change"]

    docs = c.workdir / "docs"
    assert (docs / "world_model.md").is_file()
    assert not (docs / "acting_phase.md").exists() and not (docs / "modeling_phase.md").exists()
    helper = (c.workdir / "framework" / "action_list_controller.py").read_text()
    assert "def act(self, obs)" in helper
    assert (c.workdir / "controller.py").read_text() == controller  # the agent's own

    (c.workdir / "controller.py").write_text(OBS_CONTROLLER)
    after = c.tool("RunController", {})
    assert after["real_actions"] == 1 and "error" not in after, after
    assert after["world_model"] == {"status": "consistent", "cwm_version": 1, "steps_compared": 1}
    assert "protocol_change" not in after


def test_a_contradiction_at_the_level_change_leaves_the_cwm_out_of_date_and_blocks_nothing(rig):
    c = rig()
    accept(c, level_at=99)
    switching = run(c, (1, 1, 1, 1, 1))
    assert switching["real_actions"] == 4 and switching["stop_reason"] == "prediction_mismatch"
    assert c.switched and c.phase == "Acting Phase" and "phase_change" not in switching
    status = switching["world_model"]
    assert (status["status"], status["cwm_version"], status["steps_compared"]) == (
        "out_of_date",
        1,
        3,
    )
    assert status["since"]["reason"] == "prediction_mismatch"
    assert status["since"]["transition_id"] == switching["counterexample"]["transition_id"]
    assert "`counterexample`" in status["message"] and "protocol_change" in switching

    later = run(c, (1, 1))  # cwm would refuse it in the Modeling Phase
    assert later["real_actions"] == 2 and "error" not in later, later
    assert later["world_model"]["status"] == "out_of_date" and "counterexample" not in later
    assert "steps_compared" not in later["world_model"]

    assert accept(c)["cwm_version"] == 2
    result = run(c, (1,))
    assert result["world_model"] == {"status": "consistent", "cwm_version": 2, "steps_compared": 1}


def test_a_cwm_error_after_the_level_points_to_the_error(rig):
    c = rig()
    accept(c, step="State(s.n+1) if s.n < 5 else 1/0")
    switching = run(c, (1, 1, 1, 1, 1, 1))
    assert switching["stop_reason"] == "model_error" and "error" in switching
    assert c.switched and c.phase == "Acting Phase"
    status = switching["world_model"]
    assert status["status"] == "out_of_date" and status["since"]["reason"] == "model_error"
    assert "`error`" in status["message"] and "counterexample" not in switching


@pytest.mark.parametrize("switched", [True, False])
def test_a_resumed_task_keeps_its_stage(rig, switched):
    c = rig()
    accept(c, level_at=99)
    run(c, (1, 1, 1, 1, 1) if switched else (1,))
    status = (c.switched, c.phase, c.out_of_date)
    assert (c.out_of_date is not None) is switched
    c.persist()
    killed(c)
    r = reopened(c)
    try:
        assert (r.switched, r.phase, r.out_of_date) == status
        assert r.gated is not switched
    finally:
        r.close("test_finished")


def _config(name, **options):
    return RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake", seed=0, lifecycle=Lifecycle.SINGLE_INSTANCE),
        protocol=ProtocolConfig(name, options),
    )


def test_before_the_switch_the_agent_gets_exactly_cwm(tmp_path):
    ctx = FeatureContext(problem_name="fake", task_name="counter", workdir=str(tmp_path))
    built = {name: build_protocol(_config(name)) for name in ("cwm", PROTOCOL)}
    files = {
        name: [(f.relpath, f.content) for f in protocol.templates(ctx)]
        for name, protocol in built.items()
    }
    assert files["cwm"] == files[PROTOCOL]
    prompts = {
        name: protocol.build_system_prompt(
            LevelProblem(),
            "counter",
            tool_protocol="client_cli",
            tool_names=[],
            verbalize_variant="off",
        )
        for name, protocol in built.items()
    }
    assert prompts["cwm"] == prompts[PROTOCOL]


def test_games_without_levels_and_unsupported_options_are_refused(tmp_path):
    ctx = FeatureContext(problem_name="fake", task_name="counter", workdir=str(tmp_path))
    with pytest.raises(ValueError, match="needs a game with levels"):
        build_protocol(_config(PROTOCOL)).configure_environment(None, None, ctx, HiddenProblem())
    with pytest.raises(ValueError, match=PROTOCOL):
        build_protocol(_config(PROTOCOL, stochastic=True))
