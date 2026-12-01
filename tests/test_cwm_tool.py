"""protocol=cwm_tool, cwm_tool_with_feedback, cwm_tool_with_stop: the CWM as an optional tool."""

import pytest

from regact.config.schema import (
    AgentConfig,
    AgentName,
    Lifecycle,
    ProblemConfig,
    ProtocolConfig,
    RunConfig,
)
from regact.protocols.cwm.feedback import present
from regact.protocols.registry import build_protocol
from test_cwm_hidden_state import hidden_model, hidden_rig  # noqa: F401
from test_cwm_protocol import exploration
from test_managed_resume import killed, reopened

pytestmark = pytest.mark.integration

TOOL, FEEDBACK, STOP = "cwm_tool", "cwm_tool_with_feedback", "cwm_tool_with_stop"
ALL = (TOOL, FEEDBACK, STOP)
# Right for the first two steps of the fake game, wrong from the third.
WRONG_AT_THREE = "State(s.n+1) if s.n < 2 else State(s.n+2)"


@pytest.fixture
def rig(hidden_rig):  # noqa: F811
    def make(protocol, **options):
        return hidden_rig(
            lifecycle=Lifecycle.SINGLE_INSTANCE, target=1, protocol=protocol, **options
        )

    return make


def run(c, actions=(1, 1, 1, 1, 1)):
    exploration(c, actions)
    return c.tool("RunController", {})


def accept(c, **model):
    hidden_model(c.workdir, **model)
    result = c.tool("UpdateCodeWorldModel", {})
    assert result["accepted"], result
    return result


@pytest.mark.parametrize("protocol", ALL)
def test_acting_needs_no_cwm_and_the_controller_reads_the_observation(rig, protocol):
    c = rig(protocol)
    assert c.phase == "Acting Phase"
    (c.workdir / "controller.py").write_text(
        '"""Check the input."""\n'
        "class C:\n"
        "    def act(self, obs):\n"
        "        assert set(obs) == {'frame', 'reward', 'is_done', 'available_actions', 'info'}\n"
        "        return 1\n"
        "    def is_done(self, obs): return obs['frame'][0] >= 1\n"
        "def get_controller(): return C()\n"
    )
    result = c.tool("RunController", {})
    assert result["real_actions"] == 2 and "error" not in result, result
    assert "cwm_version" not in result and "phase_change" not in result
    assert result.get("world_model") == (None if protocol == TOOL else {"status": "none_checked"})


@pytest.mark.parametrize("protocol", ALL)
def test_a_refused_cwm_blocks_nothing(rig, protocol):
    c = rig(protocol)
    assert run(c, (1, 1))["real_actions"] == 2
    hidden_model(c.workdir, step="State(s.n+2)")
    refused = c.tool("UpdateCodeWorldModel", {})
    assert not refused["accepted"] and refused["failures"] == {"prediction_mismatch": 1}
    assert c.phase == "Acting Phase"
    assert run(c, (1, 1))["real_actions"] == 2


def test_on_demand_the_accepted_cwm_is_never_compared_or_mentioned(rig):
    c = rig(TOOL)
    assert accept(c, step=WRONG_AT_THREE)["cwm_version"] == 1
    result = run(c)
    assert result["real_actions"] == 5 and result["stop_reason"] == "plan_exhausted"
    shown = present("RunController", result, c.options, c.config.limits)
    assert not {"world_model", "cwm_version", "counterexample"} & set(shown)
    # the check still answers, on demand
    assert not c.tool("UpdateCodeWorldModel", {})["accepted"]


def test_feedback_reports_the_first_contradiction_and_lets_the_call_finish(rig):
    c = rig(FEEDBACK)
    accept(c, step=WRONG_AT_THREE)
    result = run(c)
    assert result["real_actions"] == 5 and result["stop_reason"] == "plan_exhausted"
    status = result["world_model"]
    assert (status["status"], status["cwm_version"], status["steps_compared"]) == (
        "out_of_date",
        1,
        2,
    )
    assert status["since"]["reason"] == "prediction_mismatch"
    assert result["counterexample"]["step"] == 3 and "frame" in result["differences"]
    assert c.phase == "Acting Phase" and "phase_change" not in result
    shown = present("RunController", result, c.options, c.config.limits)
    assert shown["status"] == "Completed" and shown["world_model"] == status
    assert "counterexample" in shown

    later = run(c, (1, 1))
    assert later["real_actions"] == 2 and "counterexample" not in later
    assert later["world_model"]["status"] == "out_of_date"
    assert later["world_model"]["since"] == status["since"]
    assert "steps_compared" not in later["world_model"]


def test_feedback_starts_again_with_the_next_accepted_version(rig):
    c = rig(FEEDBACK)
    accept(c, step=WRONG_AT_THREE)
    assert run(c)["world_model"]["status"] == "out_of_date"
    assert accept(c)["cwm_version"] == 2
    result = run(c, (1, 1, 1))
    assert result["world_model"] == {"status": "consistent", "cwm_version": 2, "steps_compared": 3}
    assert "counterexample" not in result


def test_stop_ends_the_call_at_the_contradicted_step_and_blocks_nothing(rig):
    c = rig(STOP)
    accept(c, step=WRONG_AT_THREE)
    result = run(c)
    assert result["real_actions"] == 3 and result["stop_reason"] == "prediction_mismatch"
    assert result["world_model"]["status"] == "out_of_date"
    assert result["counterexample"]["step"] == 3
    assert c.phase == "Acting Phase" and "phase_change" not in result
    later = run(c, (1, 1))
    assert later["real_actions"] == 2 and later["stop_reason"] == "plan_exhausted"
    assert later["world_model"]["status"] == "out_of_date"


def test_a_cwm_that_fails_on_a_step_is_out_of_date_and_the_action_is_played(rig):
    c = rig(FEEDBACK)
    accept(c, step="State(s.n+1) if s.n < 2 else 1/0")
    result = run(c)
    assert result["real_actions"] == 5 and "error" not in result, result
    assert result["world_model"]["status"] == "out_of_date"
    assert result["world_model"]["since"]["reason"] == "model_error"
    assert "ZeroDivisionError" in result["counterexample"]["error"]


@pytest.mark.parametrize("protocol", ALL)
def test_editing_the_cwm_after_acceptance_does_not_refuse_acting(rig, protocol):
    c = rig(protocol)
    accept(c)
    hidden_model(c.workdir, step="State(s.n+7)")  # unchecked edit, in the workspace only
    result = run(c, (1, 1))
    assert result["real_actions"] == 2 and "error" not in result, result
    if protocol != TOOL:  # the accepted version is the one compared
        assert result["world_model"]["status"] == "consistent"


def test_a_controller_may_import_the_workspace_cwm(rig):
    c = rig(TOOL)
    hidden_model(c.workdir)  # never checked
    exploration(c, (1, 1), extra="from world_model.model_transition import step\n")
    result = c.tool("RunController", {})
    assert result["real_actions"] == 2 and "error" not in result, result


def test_a_contradiction_on_a_step_played_outside_a_call_stops_nothing(rig):
    c = rig(STOP)
    accept(c, step=WRONG_AT_THREE)
    assert run(c, (1,))["world_model"]["status"] == "consistent"
    for _ in range(2):  # recorded with no CWM beside them, as when a call is cut short
        c._step(1)
    result = run(c, (1, 1))
    assert result["real_actions"] == 2 and result["stop_reason"] == "plan_exhausted"
    assert result["world_model"]["status"] == "out_of_date"
    assert result["world_model"]["steps_compared"] == 0 and "counterexample" in result


@pytest.mark.parametrize("consistent", [True, False])
def test_a_resumed_task_keeps_its_accepted_cwm_and_whether_it_stands(rig, consistent):
    c = rig(FEEDBACK)
    accept(c, **({} if consistent else {"step": WRONG_AT_THREE}))
    first = run(c)["world_model"]
    c.persist()
    killed(c)
    r = reopened(c, Lifecycle.SINGLE_INSTANCE)
    try:
        assert r.phase == "Acting Phase" and r.accepted["cwm_version"] == 1
        result = run(r, (1, 1))
        assert result["real_actions"] == 2 and "error" not in result, result
        assert result["world_model"]["status"] == first["status"]
        if not consistent:
            assert result["world_model"]["since"] == first["since"]
            assert "counterexample" not in result
    finally:
        r.close("test_finished")


def test_a_resumed_task_without_a_cwm_stays_in_the_acting_phase(rig):
    c = rig(TOOL)
    assert run(c, (1, 1))["real_actions"] == 2
    c.persist()
    killed(c)
    r = reopened(c, Lifecycle.SINGLE_INSTANCE)
    try:
        assert r.phase == "Acting Phase" and r.accepted is None
        assert run(r, (1,))["real_actions"] == 1
    finally:
        r.close("test_finished")


@pytest.mark.parametrize("protocol", ALL)
def test_the_workspace_describes_an_optional_cwm_without_phases(rig, protocol):
    c = rig(protocol)
    doc = (c.workdir / "docs" / "world_model.md").read_text()
    assert "Phase" not in doc and "__" not in doc.replace("__init__", "")
    assert ("## 5. Comparison while acting" in doc) is (protocol != TOOL)
    assert ("ends the call at that step" in doc) is (protocol == STOP)
    assert "def act(self, obs)" in (c.workdir / "controller.py").read_text()
    assert "RunController never needs it" in (c.workdir / "framework" / "cwm_env.py").read_text()
    assert next(iter(c.commands)) == "RunController" and "UpdateCodeWorldModel" in c.commands


@pytest.mark.parametrize(
    "options",
    [{"stochastic": True}, {"allow_unknown_cells": True}, {"planner": {"enabled": True}}],
)
def test_unsupported_combinations_are_refused_at_launch(options):
    config = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake", seed=0, lifecycle=Lifecycle.SINGLE_INSTANCE),
        protocol=ProtocolConfig(TOOL, options),
    )
    with pytest.raises(ValueError, match="cwm_tool"):
        build_protocol(config)
