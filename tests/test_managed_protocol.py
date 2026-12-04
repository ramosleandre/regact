"""Lifecycle, reset, fresh-controller and baseline invariants with actual isolated code."""

import concurrent.futures
import json
import time
from types import SimpleNamespace

import pytest

from regact.config.schema import (
    AgentConfig,
    AgentName,
    Lifecycle,
    LimitsConfig,
    ProblemConfig,
    ProtocolConfig,
    RunConfig,
)
from regact.env.lifecycle import MultiInstancePolicy, SingleInstancePolicy
from regact.env.session import EnvSession
from regact.features.base import FeatureContext
from regact.orchestration.task import _bootstrap_workdir
from regact.protocols.cwm.feedback import present
from regact.protocols.cwm.viewer import Playback
from regact.protocols.registry import build_protocol
from test_cwm_protocol import Native, Problem, exploration, model
from test_cwm_protocol import model as deterministic_model

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("protocol_name", ["vanilla", "cwm"])
def test_image_previews_need_a_vision_agent(protocol_name):
    options = {"n_tmp_images_saved_per_exploration": 2}
    blind = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake"),
        protocol=ProtocolConfig(protocol_name, options),
    )
    with pytest.raises(ValueError, match=r"agent\.vision"):
        build_protocol(blind).validate()
    sighted = RunConfig(
        AgentConfig(AgentName.SCRIPTED, vision=True),
        ProblemConfig("fake"),
        protocol=ProtocolConfig(protocol_name, options),
    )
    build_protocol(sighted).validate()


@pytest.mark.parametrize("protocol_name", ["vanilla", "cwm"])
@pytest.mark.parametrize("dialect", ["client_cli", "hermes_xml"])
def test_managed_workspace_and_prompt_use_renamed_files(tmp_path, protocol_name, dialect):
    config = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake"),
        protocol=ProtocolConfig(protocol_name),
    )
    protocol = build_protocol(config)
    problem = Problem()
    _bootstrap_workdir(
        config,
        problem,
        "counter",
        workdir=str(tmp_path),
        conn=SimpleNamespace(base_url="http://unused"),
        protocol=protocol,
    )
    prompt = protocol.build_system_prompt(
        problem,
        "counter",
        tool_protocol=dialect,
        tool_names=["RunController", "ResetEnvironment"],
        verbalize_variant="off",
    )
    for name in ("controller.py", "framework/commands.py"):
        assert (tmp_path / name).is_file()
        assert name in prompt
    for name in ("exploration.py", "framework/control.py"):
        assert not (tmp_path / name).exists()
        assert name not in prompt
    assert "python framework/commands.py RunController" in prompt
    assert "holds only the first observation" in prompt


def test_prompt_describes_a_random_initial_collection():
    config = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake"),
        protocol=ProtocolConfig("cwm", {"n_unique_observations_in_initial_collection": 20}),
    )
    prompt = build_protocol(config).build_system_prompt(
        Problem(), "counter", tool_protocol="client_cli", tool_names=[], verbalize_variant="off"
    )
    assert "random policy already filled the dataset, targeting 20 unique observations" in prompt


@pytest.fixture
def make_rig(tmp_path):
    coordinators = []

    def make(
        protocol="vanilla",
        lifecycle=Lifecycle.SINGLE_INSTANCE,
        problem=None,
        target=3,
        limits=None,
        vision=False,
        **options,
    ):
        root = tmp_path / str(len(coordinators))
        work = root / "workdir"
        work.mkdir(parents=True)
        problem = problem or Problem()
        cfg = RunConfig(
            AgentConfig(AgentName.SCRIPTED, vision=vision),
            ProblemConfig("fake", seed=0, lifecycle=lifecycle),
            protocol=ProtocolConfig(
                protocol,
                {
                    "n_unique_observations_in_initial_collection": target,
                    "n_tmp_images_saved_per_exploration": 0,
                    **options,
                },
            ),
            limits=limits or LimitsConfig(),
        )
        definition = build_protocol(cfg)
        env = EnvSession(
            make_native=lambda: problem.make_env("counter"),
            key="counter",
            renderer=problem.obs_renderer(),
            lifecycle=SingleInstancePolicy()
            if lifecycle is Lifecycle.SINGLE_INSTANCE
            else MultiInstancePolicy(),
        )
        c = definition.coordinator_type(
            cfg, definition.options, env, problem, "counter", root, work
        )
        definition.coordinator = c
        for f in definition.templates(
            FeatureContext(problem_name="fake", task_name="counter", workdir=str(work))
        ):
            p = work / f.relpath
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f.content)
        coordinators.append(c)
        c.collect_initial()
        if protocol == "cwm":
            model(work)
            assert c.tool("UpdateCodeWorldModel", {}).get("accepted")
        return c

    yield make
    for c in coordinators:
        c.close("test_finished")


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_continuation_fresh_controller_and_exact_call_evidence(make_rig, protocol):
    c = make_rig(protocol)
    assert c.env.live.last_obs.frame[0] == 2
    # Each call's private iterator starts at zero, but the real env keeps advancing.
    exploration(c, (1,))
    first = c.tool("RunController", {})
    second = c.tool("RunController", {})
    assert first["real_actions"] == second["real_actions"] == 1, (first, second)
    assert first["episode_id"] == second["episode_id"] == 1
    assert c.env.live.last_obs.frame[0] == 4
    assert first["observation_sequence"] == [3, 4]
    assert second["observation_sequence"] == [4, 5]
    assert first["transition_ids"] == [3]
    assert second["transition_ids"] == [4]
    assert c.data({"op": "summary"})["current_observation_id"] == 5
    assert c.store.summary()["n_started_episodes"] == 1


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_multi_starts_fresh(make_rig, protocol):
    c = make_rig(protocol, Lifecycle.MULTI_INSTANCE)
    exploration(c, (1,))
    first = c.tool("RunController", {})
    second = c.tool("RunController", {})
    assert first["episode_id"] != second["episode_id"]
    assert c.env.live.last_obs.frame[0] == 1
    assert first["observation_sequence"] == second["observation_sequence"] == [1, 2]


class FailureNative(Native):
    def step(self, a):
        frame, reward, done, trunc, info = super().step(a)
        return frame, 0.0, self.n >= 3, trunc, info


class FailureProblem(Problem):
    def make_env(self, task):
        return FailureNative()

    def compute_episode_metrics(self, obs, steps):
        return {"success": False, "steps": steps}


def test_done_stops_prefill_and_allows_reset(make_rig):
    c = make_rig(problem=FailureProblem(), target=20)
    assert c.initial_collection["stop_reason"] == "environment_done"
    assert c.terminal is None
    exploration(c, (1,))
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "environment_done" and result["real_actions"] == 0
    assert c.terminal is None
    reset = c.tool("ResetEnvironment", {"request_id": "reset-1"})
    assert reset["real_actions"] == 1 and c.env.live.last_obs.frame[0] == 0
    assert c.store.summary()["n_started_episodes"] == 2
    again = c.tool("ResetEnvironment", {"request_id": "reset-1"})
    assert again["replayed"] and c.reset_actions == 1
    assert c.tool("RunController", {})["real_actions"] == 1


def test_info_trace_counts_real_steps_and_explicit_resets(make_rig):
    from regact.protocols.cwm.store import info_trace as store_info_trace
    from regact.protocols.cwm.viewer import database, info_trace

    c = make_rig(target=3)  # initial collection: 2 real steps
    exploration(c, (1,))
    c.tool("RunController", {})
    c.tool("ResetEnvironment", {})
    c.tool("RunController", {})
    assert [actions for actions, _ in info_trace(c.output, c.problem)] == [1, 2, 3, 5]
    # Steps a problem does not count as actions (ARC's RESET) leave the counter as it was.
    with database(c.output) as db:
        assert [actions for actions, _ in store_info_trace(db, lambda a: False)] == [0, 0, 0, 1]


def test_experiment_deadline_bounds_the_initial_collection(make_rig):
    c = make_rig(target=20, limits=LimitsConfig(experiment_deadline_unix=int(time.time()) - 1))
    assert c.terminal == "walltime_limit"
    assert c.initial_collection["stop_reason"] == "walltime_limit"
    assert c.store.summary()["n_total_transitions"] == 0


def test_reset_budget_is_task_wide(make_rig):
    c = make_rig(target=1)
    c.config.limits.max_actions_per_task = 2
    c.tool("ResetEnvironment", {})
    c.tool("ResetEnvironment", {})
    assert c.terminal == "real_action_limit"
    assert c.reset_actions == 2
    assert c.tool("ResetEnvironment", {}).get("error")
    assert c.reset_actions == 2


def test_concurrent_retry_runs_once(make_rig):
    c = make_rig()
    exploration(c, (1,))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(lambda _: c.tool("RunController", {"request_id": "same"}), range(2))
        )
    assert sum(bool(x.get("replayed")) for x in results) == 1
    assert c.env.live.last_obs.frame[0] == 3


def test_cwm_mismatch_preserves_position_and_repairs(make_rig):
    c = make_rig("cwm")
    model(c.workdir, bad=True)
    assert c.tool("UpdateCodeWorldModel", {}).get("accepted")
    exploration(c, (1, 1))
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "prediction_mismatch"
    assert result["real_actions"] == 1 and c.env.live.last_obs.frame[0] == 3
    assert c.phase == "Modeling Phase"
    model(c.workdir)
    assert c.tool("UpdateCodeWorldModel", {}).get("accepted")
    exploration(c, (1,))
    result = c.tool("RunController", {})
    assert result["real_actions"] == 1 and c.env.live.last_obs.frame[0] == 4
    assert c.episode == 1


def test_cwm_starts_from_the_reset_observation_alone(make_rig):
    c = make_rig("cwm", target=1)
    assert c.initial_collection["real_actions"] == 0
    assert c.store.summary()["n_total_transitions"] == 0
    exploration(c, (1,))
    assert c.tool("RunController", {})["real_actions"] == 1


def test_vanilla_has_no_cwm_requirements_or_files(make_rig):
    c = make_rig()
    assert not (c.workdir / "world_model").exists()
    assert not (c.workdir / "simulate.py").exists()
    assert set(c.commands) == {"RunController", "ResetEnvironment"}
    assert c.tool("UpdateCodeWorldModel", {})["error_type"] == "command_unavailable"
    # Repeated observation/action conflicts do not impose the CWM determinism assumption.
    assert c.uses_model is False


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_action_cap_survives_multiple_calls(make_rig, protocol):
    c = make_rig(protocol)
    c.config.limits.max_actions_per_episode = 3
    exploration(c, (1,))
    assert c.tool("RunController", {})["real_actions"] == 1
    result = c.tool("RunController", {})
    assert result["real_actions"] == 0 and result["stop_reason"] == "max_actions_per_episode"
    assert c.terminal is None
    c.tool("ResetEnvironment", {})
    assert c.env.live.episode_action_count == 0


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_controller_timeout_preserves_episode_and_next_call_gets_fresh_budget(make_rig, protocol):
    c = make_rig(protocol, execution={"max_seconds_per_RunController": 1})
    (c.workdir / "controller.py").write_text(
        '\"\"\"Try one slow action.\"\"\"\n'
        "import time\n"
        "class Controller:\n"
        " def act(self, obs):\n"
        "  time.sleep(3)\n"
        "  return 1\n"
        " def is_done(self, obs): return False\n"
        "def get_controller(): return Controller()\n"
    )
    episode = c.episode
    result = c.tool("RunController", {})
    assert result.get("real_actions") == 0 and result.get("stop_reason") == "controller_call_time_limit", result
    assert result["error_type"] == "operation_timeout"
    feedback = present("RunController", result, c.options, c.config.limits)
    assert feedback["budget"] == {"value": 1, "unit": "seconds of controller and CWM code per call"}
    assert feedback["error"]["budget"] == feedback["budget"]
    assert "reset" not in feedback["message"].lower()
    assert c.terminal is None and c.env.live.last_obs.frame[0] == 2
    # Time consumed by the failed call does not require a reset or reduce the next cap.
    exploration(c, (1,))
    result = c.tool("RunController", {})
    assert result["real_actions"] == 1 and result["stop_reason"] == "plan_exhausted", result
    assert c.episode == episode and c.env.live.last_obs.frame[0] == 3


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_controller_budget_charges_submitted_code_not_framework_time(
    make_rig, protocol, monkeypatch
):
    c = make_rig(protocol, execution={"max_seconds_per_RunController": 1})
    exploration(c, (1, 1, 1))
    step = c._step

    def slow_step(action):  # a slow environment or store, i.e. framework time
        time.sleep(0.5)
        return step(action)

    monkeypatch.setattr(c, "_step", slow_step)
    result = c.tool("RunController", {})
    assert result["real_actions"] == 3 and result["stop_reason"] == "plan_exhausted", result
    assert result["timings"]["submitted_code_seconds"] < 1 < result["elapsed_seconds"]


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_controller_budget_sums_submitted_code_across_callbacks(make_rig, protocol):
    c = make_rig(protocol, execution={"max_seconds_per_RunController": 1})
    (c.workdir / "controller.py").write_text(
        '\"\"\"Each action is slow, none alone reaches the budget.\"\"\"\n'
        "import time\n"
        "class Controller:\n"
        " def act(self, obs):\n"
        "  time.sleep(0.4)\n"
        "  return 1\n"
        " def is_done(self, obs): return False\n"
        "def get_controller(): return Controller()\n"
    )
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "controller_call_time_limit", result
    assert result["real_actions"] == 2


def test_call_playback_retains_order_and_repeated_ids(make_rig):
    c = make_rig()
    exploration(c, (1, 1))
    first = c.tool("RunController", {})
    player = Playback()
    loaded = player.load(c.output, "controller", first["exploration_id"])
    assert loaded["frames"] == 3
    assert [
        player.frame(c.output, "controller", first["exploration_id"], i)["obs"]["frame"][0]
        for i in range(3)
    ] == [2, 3, 4]
    assert player.frame(c.output, "controller", first["exploration_id"], 1)["action"] == 1


def test_arc_explicit_resets_preserve_or_clear_level_progress():
    from regact.problems.arc_agi.problem import ArcAgiProblem

    problem = ArcAgiProblem(
        environments_dir="/home/tboulet/projects/regact/environnement", operation_mode="offline"
    )
    native = problem.make_env("ls20")
    game = native._env._game
    game.set_level(1)
    game._score = 1
    _, info = native.reset_explicit("level")
    assert info["levels_completed"] == 1
    assert game._current_level_index == 1
    _, info = native.reset_explicit("level")
    assert info["levels_completed"] == 1 and game._current_level_index == 1
    _, info = native.reset_explicit("environment")
    assert info["levels_completed"] == 0 and game._current_level_index == 0
    assert "handle_reset" not in game.__dict__


def test_arc_reset_handler_restored_on_failure():
    from regact.problems.arc_agi.problem import _ArcGymShim

    class Game:
        def handle_reset(self):
            pass

        def level_reset(self):
            pass

    class Wrapper:
        _game = Game()

        def reset(self):
            raise RuntimeError("oops")

    shim = _ArcGymShim(Wrapper())
    with pytest.raises(RuntimeError):
        shim.reset_explicit("level")
    assert "handle_reset" not in shim._env._game.__dict__


@pytest.mark.asyncio
async def test_vanilla_feedback_transport_and_limits(make_rig):
    import json

    from regact.protocols.managed.session import ManagedTool
    from regact.tools.base import ToolContext

    c = make_rig()
    c.options.max_actions_per_RunController = 1
    exploration(c, (1, 1))
    response = await ManagedTool("RunController", c).call({}, ToolContext(cwd=str(c.workdir)))
    value = json.loads(response.data)
    assert value["real_actions"] == 1
    assert value["budget"] == {"value": 1, "unit": "actions per call"}
    assert value["message"] == "The call stopped at its limit of 1 actions per call."
    assert value["current_observation_id"] == 4
    reset = await ManagedTool("ResetEnvironment", c).call({}, ToolContext(cwd=str(c.workdir)))
    assert json.loads(reset.data)["current_observation_id"] == 1


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_controller_call_reports_where_its_time_went(make_rig, protocol):
    """A call that overran its deadline on a cluster could not say whether the native step,
    the durable store commit or the worker teardown held it; each call now records them."""
    c = make_rig(protocol)
    exploration(c, (1, 1))
    timings = c.tool("RunController", {})["timings"]
    for phase in ("native_step", "record_step"):
        assert timings[f"{phase}_seconds"] >= timings[f"{phase}_max_seconds"] >= 0
    assert timings["controller_worker_close_seconds"] >= 0


def test_a_run_records_the_problems_main_metrics(make_rig, monkeypatch):
    c = make_rig("vanilla")
    monkeypatch.setattr(type(c.problem), "main_metrics", ("steps_seen", "absent"), raising=False)
    monkeypatch.setattr(
        type(c.problem),
        "derived_trace_metrics",
        lambda self, task, trace: {"steps_seen": len(trace), "other": 1},
    )
    c.persist()
    status = json.loads((c.root / "status.json").read_text())
    recorded = status["main_metrics"]
    assert recorded == {"steps_seen": c.store.summary()["n_total_transitions"]}
    assert status["trace_metrics"] == {**recorded, "other": 1}
    assert c.task_metrics() == recorded


def test_a_run_records_where_it_was_at_each_progress(make_rig, monkeypatch):
    c = make_rig("vanilla")
    calls = iter(range(1, 1000))
    monkeypatch.setattr(type(c.problem), "progress_label", "Steps", raising=False)
    monkeypatch.setattr(type(c.problem), "progress_value", lambda self, info: next(calls) // 2)
    exploration(c, (1, 1, 1, 1))
    c.tool("RunController", {})
    points = c.progress
    assert len(points) >= 2
    assert [p["value"] for p in points] == sorted({p["value"] for p in points})
    assert [p["env_actions"] for p in points] == sorted({p["env_actions"] for p in points})
    assert points[-1]["env_actions"] <= c.store.summary()["n_total_transitions"] + c.reset_actions
    assert all(p["tool_calls"] >= 0 and p["seconds"] >= 0 for p in points)
    assert json.loads((c.root / "status.json").read_text())["progress"] == points

    # A run recorded before the points were tracked gets them from its store: here every second
    # recorded step, initial collection included, is a progress.
    from regact.protocols.cwm import viewer

    calls = iter(range(1, 1000))
    shown = viewer.progress(c.output, c.problem, c.task, None)
    assert shown["label"] == "Steps" and len(shown["points"]) >= 2
    assert all(p["env_actions"] == 2 * p["value"] for p in shown["points"])
    assert viewer.progress(c.output, c.problem, c.task, points)["points"] is points

    # The problem's other readings are placed on the same axes, step by step of the trace.
    trace = viewer.info_trace(c.output, c.problem)
    assert "curves" not in viewer.progress(c.output, c.problem, c.task, points, trace)
    monkeypatch.setattr(
        type(c.problem), "progress_curves", lambda self, trace: {"now": [(1, 0), (len(trace), 3)]}
    )
    first, last = viewer.progress(c.output, c.problem, c.task, points, trace)["curves"]["now"]
    assert (first["value"], first["env_actions"]) == (0, trace[0][0])
    assert (last["value"], last["env_actions"]) == (3, trace[-1][0])
    assert first["tool_calls"] <= last["tool_calls"] and first["seconds"] <= last["seconds"]


@pytest.mark.parametrize("protocol_name", ["vanilla", "cwm"])
def test_workers_without_an_os_sandbox_need_an_explicit_opt_in(protocol_name):
    def config(**opts):
        return RunConfig(
            AgentConfig(AgentName.SCRIPTED),
            ProblemConfig("fake"),
            protocol=ProtocolConfig(protocol_name, {}),
            sandbox_opts={"backend": "none", **opts},
        )

    with pytest.raises(ValueError, match="allow_unisolated_workers"):
        build_protocol(config()).validate()
    build_protocol(config(allow_unisolated_workers=True)).validate()


class SkippingNative(Native):
    def step(self, a):
        self.n += 1  # two per action: not what a CWM learned on Native predicts
        return super().step(a)


class HeldOutProblem(Problem):
    def make_env(self, task):
        return SkippingNative() if task == "held_skipping" else Native()

    def evaluation_tasks(self, task):
        return ["held_same", "held_skipping"]

    def evaluation_max_actions(self):
        return 2

    def evaluation_trajectories(self, task):
        return [("held_same", [1, 1, 1]), ("held_skipping", [1, 1])]

    def evaluation_metrics(self, episodes):
        return {"eval_actions": sum(e["actions"] for e in episodes)}


@pytest.mark.parametrize("protocol", ["vanilla", "cwm"])
def test_frozen_evaluation_plays_the_final_controller_on_held_out_tasks(make_rig, protocol):
    c = make_rig(protocol, problem=HeldOutProblem())
    exploration(c, (1,))
    c.tool("RunController", {})
    (c.workdir / "final_controller.py").write_text(
        (c.workdir / "controller.py").read_text().replace("[1]", "[1, 1, 1]")
    )
    before = c.store.summary()
    c.close("tool_call_limit")
    result = json.loads((c.root / "evaluation.json").read_text())
    assert result["controller"] == "final_controller.py"
    same, skipping = result["episodes"]
    assert (same["task"], same["actions"], same["stop_reason"]) == ("held_same", 2, "max_actions")
    assert skipping["action_list"] == [1, 1]
    if protocol == "cwm":  # an unexplained step rebuilds the State from the observation
        assert (same["regrounded"], skipping["regrounded"]) == (0, 2)
    status = json.loads((c.root / "status.json").read_text())
    if protocol == "cwm":  # the CWM alone explains the three steps it learned, not the other two
        assert [r["explained"] for r in result["model_replays"]] == [3, 0]
        scores = status["evaluation"]
        assert scores["eval_model_explained_rate"] == 0.6 and scores["eval_time_limit_stops"] == 0
        assert scores["eval_no_model_bits_per_step"] > 0 and "eval_model_bits_per_step" not in scores
    else:
        assert status["evaluation"] == {"eval_actions": 4, "eval_time_limit_stops": 0}
        assert result["model_replays"] == []
    assert {k: status[k] for k in before} == before  # nothing recorded as experience


def test_a_step_reached_through_an_impossible_choice_is_a_mismatch(make_rig, monkeypatch):
    deterministic = model

    def stochastic_model(root):
        deterministic(root)
        (root / "world_model/model_transition.py").write_text(
            "from world_model.model_state import State\n"
            "def step(s, a, choose):\n"
            "    choose('k', {'one': 1.0})\n"
            "    return State(s.n + 1)\n"
        )

    monkeypatch.setitem(globals(), "model", stochastic_model)
    c = make_rig("cwm", stochastic=True)
    package = c.workdir / "world_model"
    (package / "model_explain.py").write_text("def explain(state, action, obs): return {'k': 'two'}\n")
    result = c.tool("UpdateCodeWorldModel", {})
    assert not result.get("accepted") and result.get("error_type") != "framework_failure", result
    assert result["failures"] == {"prediction_mismatch": result["failures"]["prediction_mismatch"]}
    note = result["counterexamples"][0]["explanation"]
    assert note["choices_given_probability_0"] == ["k"]


LOOK_AHEAD = (
    '"""Look ahead in the accepted CWM."""\n'
    "import random\n"
    "from framework.cwm_stochastic import rollout\n"
    "class C:\n"
    "    def act(self, state):\n"
    "        likeliest = rollout(state, [1, 1], 5)\n"
    "        assert [a for a, _ in likeliest] == [1, 1] and likeliest[-1][1].n == state.n + 2\n"
    "        futures = [rollout(state, lambda s: 1, 2, random.Random(i)) for i in range(200)]\n"
    "        assert {f[-1][1].n - state.n for f in futures} == {2, 3, 4}\n"
    "        self.done = True\n"
    "        return 1\n"
    "    def is_done(self, state): return getattr(self, 'done', False)\n"
    "def get_controller(): return C()\n"
)


def test_a_controller_samples_futures_of_the_accepted_stochastic_cwm(make_rig, monkeypatch):
    deterministic = model

    def stochastic_model(root):
        deterministic(root)
        (root / "world_model/model_transition.py").write_text(
            "from world_model.model_state import State\n"
            "def step(s, a, choose):\n"
            "    return State(s.n + choose('d', {1: 0.75, 2: 0.25}))\n"
        )

    monkeypatch.setitem(globals(), "model", stochastic_model)
    c = make_rig("cwm", problem=HeldOutProblem(), stochastic=True)
    (c.workdir / "controller.py").write_text(LOOK_AHEAD)
    result = c.tool("RunController", {})
    assert result["real_actions"] == 1 and "error" not in result, result
    assert "predicted_novel_observations" not in result  # a stochastic CWM predicts nothing
    assert result["cwm_calls_in_controller"] == ["rollout"]
    assert result["cwm_helper_scripts"] == {"controller.py": ["rollout"]}
    (c.workdir / "try_offline.py").write_text(
        "from framework.cwm_stochastic import current_state, sample_step\n"
        "sample_step(current_state(), 1)\n"
    )
    result = c.tool("RunController", {})
    assert result["cwm_helper_scripts"] == {
        "controller.py": ["rollout"],
        "try_offline.py": ["current_state", "sample_step"],
    }
    shown = present("RunController", result, c.options, c.config.limits)
    assert "cwm_calls_in_controller" not in shown and "cwm_helper_scripts" not in shown
    (c.workdir / "final_controller.py").write_text(LOOK_AHEAD)
    c.close("tool_call_limit")
    episodes = json.loads((c.root / "evaluation.json").read_text())["episodes"]
    assert [e["actions"] for e in episodes] == [1, 1], episodes
    status = json.loads((c.root / "status.json").read_text())
    assert "novel_prediction" not in status
    bits = status["accepted_cwm"]["validation"]["bits"]
    assert set(bits["references_per_step"]) == {"no_model"}


def _stochastic(root, rule="s.n + choose('d', {1: 0.75, 2: 0.25})"):
    deterministic_model(root)
    (root / "world_model/model_transition.py").write_text(
        "from world_model.model_state import State\n"
        f"def step(s, a, choose):\n    return State({rule})\n"
    )


def _played_lives(make_rig, **execution):
    """Four lives with a stochastic CWM; the game is solved at n = 6, so three steps per call."""
    c = make_rig("cwm", stochastic=True, execution=execution)
    for _ in range(3):
        exploration(c, (1, 1, 1))
        c.tool("RunController", {})
        c.tool("ResetEnvironment", {})
    return c


def _check(c, rule):
    _stochastic(c.workdir, rule)
    result = c.tool("UpdateCodeWorldModel", {})
    drop = {"seconds", "model_seconds", "dataset_version"}
    return {k: v for k, v in result.items() if k not in drop}


# Wrong from n = 2: each of the first three lives fails once, the fourth has no step.
WRONG_LATE = "s.n + choose('d', {1: 0.75, 2: 0.25}) if s.n < 2 else s.n + 5"


def test_several_workers_check_stochastic_lives_with_the_same_result(make_rig, monkeypatch):
    monkeypatch.setitem(globals(), "model", _stochastic)
    one, four = (_played_lives(make_rig, n_validation_workers=n) for n in (1, 4))
    assert len(one.store.episodes()) == 4
    raises = "1 // 0 if s.n == 2 else s.n + choose('d', {1: 0.75, 2: 0.25})"
    for rule in ("s.n + choose('d', {1: 0.75, 2: 0.25})", WRONG_LATE, raises):
        assert _check(one, rule) == _check(four, rule)
    assert "ZeroDivisionError" in _check(four, raises)["error"]
    refused = _check(four, WRONG_LATE)
    assert refused["failures"] == {"prediction_mismatch": 3}
    assert "stopped_at_first_episodes" not in refused


def test_a_counterexample_that_still_fails_is_reported_first_and_alone(make_rig, monkeypatch):
    monkeypatch.setitem(globals(), "model", _stochastic)
    c = _played_lives(make_rig, n_validation_workers=2, recheck_counterexamples_first=True)
    first = _check(c, WRONG_LATE)  # the last check accepted: everything is checked
    assert first["episodes_checked"] == 4 and first["failures"] == {"prediction_mismatch": 3}
    again = _check(c, WRONG_LATE)
    assert again["stopped_at_first_episodes"] and again["episodes_checked"] == 1
    assert again["counterexamples"][0]["episode_id"] == first["counterexamples"][0]["episode_id"]
    shown = present("UpdateCodeWorldModel", again, c.options, c.config.limits)
    assert "stopped" in shown["message"]
    assert _check(c, "s.n + choose('d', {1: 0.75, 2: 0.25})")["accepted"]


def test_several_validation_workers_need_a_stochastic_cwm():
    with pytest.raises(ValueError, match="n_validation_workers"):
        build_protocol(
            RunConfig(
                AgentConfig(AgentName.SCRIPTED),
                ProblemConfig("fake"),
                protocol=ProtocolConfig("cwm", {"execution": {"n_validation_workers": 2}}),
            )
        )


class UnseenNative(Native):
    def step(self, a):
        frame, *rest = super().step(a)
        return [*frame[:-1], -1], *rest  # a frame the CWM cannot render


def test_frozen_evaluation_keeps_the_state_a_cwm_cannot_rebuild(make_rig, monkeypatch):
    held_out = lambda self, task: UnseenNative() if task.startswith("held") else Native()  # noqa: E731
    monkeypatch.setattr(HeldOutProblem, "make_env", held_out)
    c = make_rig("cwm", problem=HeldOutProblem())
    exploration(c, (1,))
    c.tool("RunController", {})
    (c.workdir / "final_controller.py").write_text(
        (c.workdir / "controller.py").read_text().replace("[1]", "[1, 1, 1]")
    )
    c.close("tool_call_limit")
    episode = json.loads((c.root / "evaluation.json").read_text())["episodes"][0]
    assert (episode["actions"], episode["stop_reason"]) == (2, "max_actions")
    assert (episode["regrounded"], episode["ungrounded"]) == (2, 2)


def test_frozen_evaluation_falls_back_and_skips_resumable_exits(make_rig):
    c = make_rig("vanilla", problem=HeldOutProblem())
    exploration(c, (1,))
    c.tool("RunController", {})
    (c.workdir / "final_controller.py").write_text("def get_controller(:\n")
    c.close("walltime_limit")
    result = json.loads((c.root / "evaluation.json").read_text())
    assert result["controller"] == "last RunController call"
    assert [e["stop_reason"] for e in result["episodes"]] == ["controller_done"] * 2

    never_ran = make_rig("vanilla", problem=HeldOutProblem())
    never_ran.close("tool_call_limit")
    result = json.loads((never_ran.root / "evaluation.json").read_text())
    assert [e["stop_reason"] for e in result["episodes"]] == ["no_controller"] * 2

    interrupted = make_rig("vanilla", problem=HeldOutProblem())
    interrupted.close("interrupted")
    assert not (interrupted.root / "evaluation.json").exists()
