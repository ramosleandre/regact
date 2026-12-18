"""protocol.policy_programs=false: the agent plays JSON action lists with Act, no controller."""

import json
import re
from types import SimpleNamespace

import pytest

from regact.config.schema import (
    AgentConfig,
    AgentName,
    ProblemConfig,
    ProtocolConfig,
    RunConfig,
)
from regact.orchestration.task import _bootstrap_workdir
from regact.protocols.cwm.feedback import present
from regact.protocols.managed.session import ManagedSession, ManagedTool
from regact.protocols.registry import build_protocol
from regact.tools.base import ToolContext
from test_cwm_protocol import Problem, model
from test_managed_protocol import make_rig  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_act_plays_the_list_in_order_through_the_controller_path(make_rig, protocol):  # noqa: F811
    c = make_rig(protocol, policy_programs=False)
    assert "Act" in c.commands and "RunController" not in c.commands
    assert not (c.workdir / "controller.py").exists()
    assert not (c.workdir / "framework" / "action_list_controller.py").exists()
    start = c.env.live.last_obs.frame[0]
    result = c.tool("Act", {"actions": [1, 1]})
    assert result["stop_reason"] == "actions_played" and result["real_actions"] == 2
    assert c.env.live.last_obs.frame[0] == start + 2
    assert result["actions"] == [1, 1] and len(result["transition_sequence"]) == 2
    assert c.tool("RunController", {})["error_type"] == "command_unavailable"



@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_the_reminder_and_the_plan_point_to_act(make_rig, protocol):  # noqa: F811
    c = make_rig(protocol, policy_programs=False)
    if protocol == "cwm":
        model(c.workdir)
        assert c.tool("UpdateCodeWorldModel", {}).get("accepted")
        for found in (True, False):
            plan = {"candidate_found": found, "n_actions": 3, "path": "tmp/plan.json"}
            plan.update(achieved=True, utility=1.0, optimality_proven=True)
            message = present("PlanInCWM", plan, c.options, c.config.limits)["message"]
            assert "controller" not in message.lower()
    reminder = ManagedSession(coordinator=c, tools=[]).reminder(1)
    assert "Act" in reminder and "RunController" not in reminder and "controller" not in reminder

@pytest.mark.parametrize(
    "args, refusal",
    [
        ({"actions": []}, "non-empty"),
        ({"actions": 1}, "non-empty"),
        ({"actions": [1, 1, 1]}, "at most 2 actions"),
        ({"actions": [1], "extra": 0}, "only request_id"),
    ],
)
def test_act_refuses_a_bad_list_before_any_action(make_rig, args, refusal):  # noqa: F811
    c = make_rig(policy_programs=False, max_actions_per_RunController=2)
    start = c.env.live.last_obs.frame[0]
    result = c.tool("Act", args)
    assert refusal in result["error"] and c.env.live.last_obs.frame[0] == start


def test_an_invalid_action_stops_the_list_and_keeps_what_was_played(make_rig):  # noqa: F811
    c = make_rig(policy_programs=False)
    start = c.env.live.last_obs.frame[0]
    result = c.tool("Act", {"actions": [1, 2, 1]})
    assert result["stop_reason"] == "invalid_action" and result["real_actions"] == 1
    assert c.env.live.last_obs.frame[0] == start + 1
    assert "observed_metrics_before_error" in result  # scored like a controller error


def test_a_contradiction_stops_act_and_returns_to_modeling(make_rig):  # noqa: F811
    c = make_rig("cwm", policy_programs=False)
    model(c.workdir, bad=True)
    assert c.tool("UpdateCodeWorldModel", {}).get("accepted")
    start = c.env.live.last_obs.frame[0]
    result = c.tool("Act", {"actions": [1, 1, 1]})
    assert result["stop_reason"] == "prediction_mismatch" and result["real_actions"] == 1
    assert c.env.live.last_obs.frame[0] == start + 1 and c.phase == "Modeling Phase"
    assert "unavailable in the Modeling Phase" in c.tool("Act", {"actions": [1]})["error"]


@pytest.mark.asyncio
async def test_act_takes_its_actions_as_a_tool_argument(make_rig):  # noqa: F811
    c = make_rig(policy_programs=False, exp_buffer=False)
    tool = ManagedTool("Act", c)
    assert tool.input_schema["required"] == ["actions"]
    output = await tool.call({"actions": [1]}, ToolContext(cwd=str(c.workdir)))
    assert output.data.startswith("Act 1: all actions played after 1 action\n")
    refused = await tool.call({"actions": [1], "other": 1}, ToolContext(cwd=str(c.workdir)))
    assert refused.is_error and "one argument" in refused.data


@pytest.mark.parametrize("tool_protocol", ["client_cli", "bash_block", "hermes_xml", "glm"])
@pytest.mark.parametrize("protocol_name", ["vanilla", "cwm"])
def test_an_act_brief_never_mentions_a_controller(tmp_path, protocol_name, tool_protocol):
    config = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake"),
        protocol=ProtocolConfig(
            protocol_name,
            {"policy_programs": False, "workspace_helpers_enabled": True}
            if protocol_name == "cwm"
            else {"policy_programs": False, "exp_buffer": False},
        ),
    )
    protocol = build_protocol(config)
    protocol.validate()
    _bootstrap_workdir(
        config,
        Problem(),
        "counter",
        workdir=str(tmp_path),
        conn=SimpleNamespace(base_url="http://unused"),
        protocol=protocol,
    )
    prompt = protocol.build_system_prompt(
        Problem(),
        "counter",
        tool_protocol=tool_protocol,
        tool_names=["Act"],
        verbalize_variant="off",
    )
    assert "python framework/commands.py Act '[1, 1, 3]'" in prompt
    texts = [prompt] + [p.read_text() for p in tmp_path.rglob("*.md")]
    assert not any(re.search("controller", text, re.IGNORECASE) for text in texts)


def test_the_act_command_line_sends_the_json_list(tmp_path):
    from regact.protocols.managed.templates import templates

    files = {
        f.relpath: f.content
        for f in templates(
            SimpleNamespace(env_base_url="http://unused"),
            SimpleNamespace(exp_buffer=False, data_api=SimpleNamespace(max_items=1)),
            {"Act": "Play actions."},
            vision=False,
        )
    }
    cli = files["framework/commands.py"]
    assert '{"actions": json.loads(arguments[0])}' in cli
    assert "framework/action_list_controller.py" not in files
    assert json.loads('[1, {"action": 6, "data": {"x": 3, "y": 4}}]')  # the documented shape


@pytest.mark.parametrize(
    "protocol_name, options", [("cwm_tool", {}), ("cwm", {"stochastic": True})]
)
def test_act_is_refused_where_it_is_not_built(protocol_name, options):
    config = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake"),
        protocol=ProtocolConfig(protocol_name, {"policy_programs": False, **options}),
    )
    with pytest.raises(ValueError, match="vanilla and cwm only"):
        build_protocol(config).validate()
