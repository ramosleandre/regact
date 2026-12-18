import concurrent.futures
import errno
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from regact.config.schema import (
    AgentConfig,
    AgentName,
    Lifecycle,
    ProblemConfig,
    ProtocolConfig,
    RunConfig,
    redacted_config_dict,
)
from regact.env.renderer import RawRenderer
from regact.orchestration.task import _build_server
from regact.problems.base import BaseProblem, register_problem
from regact.protocols.cwm import worker as cwm_worker
from regact.protocols.cwm.config import ExecutionConfig
from regact.protocols.cwm.feedback import present
from regact.protocols.cwm.limits import deadline
from regact.protocols.cwm.store import ExperienceStore
from regact.protocols.cwm.viewer import Playback
from regact.protocols.cwm.worker import Worker, WorkerError
from regact.protocols.registry import build_protocol
from regact.security.runtime import SandboxRuntime, detect
from regact.workspace.bootstrap import Workspace


class Native:
    def reset(self, seed=None):
        self.n = 0
        return [0] * 30, {"available_actions": [1]}

    def step(self, a):
        from regact.envclient.errors import InvalidActionError

        if a != 1:
            raise InvalidActionError("only action 1")
        self.n += 1
        return [self.n] * 30, float(self.n >= 6), self.n >= 6, False, {"available_actions": [1]}

    def close(self):
        pass


class Problem(BaseProblem):
    name = "fake"

    def make_env(self, task):
        return Native()

    def get_task_names(self):
        return ["counter"]

    def obs_renderer(self, *a, **k):
        return RawRenderer()

    def build_prompt(self, *a, **k):
        return "Advance to 6."

    def config_kwargs(self):
        return {}

    def compute_episode_metrics(self, obs, steps):
        return {"success": obs.is_done, "steps": steps}

    def aggregate_episode_metrics(self, e):
        return {"success_rate": sum(x["success"] for x in e) / len(e)}


def model(root, bad=False):
    d = root / "world_model"
    d.mkdir(exist_ok=True, parents=True)
    (d / "model_state.py").write_text(
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass State:\n n:int\n"
    )
    (d / "model_initial_state.py").write_text(
        'from world_model.model_state import State\ndef get_initial_state(o): return State(o["frame"][0])\n'
    )
    (d / "model_render.py").write_text(
        'def render(s): return {"frame":[s.n]*30, "reward":float(s.n>=6),'
        '"is_done":s.n>=6,"available_actions":[1],"i'
        'nfo":{"milestones":[]}}\n'
    )
    (d / "model_transition.py").write_text(
        "from world_model.model_state import State\ndef step(s,a): return State(s.n+"
        + (" (2 if s.n>=2 else 1)" if bad else "1")
        + ")\n"
    )


pytestmark = pytest.mark.integration


@pytest.fixture
def rig(tmp_path, request):
    if detect() is SandboxRuntime.NONE:
        pytest.skip("CWM requires an OS sandbox")
    cfg = RunConfig(
        AgentConfig(AgentName.SCRIPTED, vision=True),  # the image tests read save_image
        ProblemConfig("fake", seed=0),
        protocol=ProtocolConfig(
            "cwm",
            {
                "n_unique_observations_in_initial_collection": 3,
                "planner": {"enabled": getattr(request, "param", True)},
            },
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(redacted_config_dict(cfg)))
    register_problem("fake", lambda _: Problem())
    protocol = build_protocol(cfg)
    server = _build_server(
        cfg,
        Problem(),
        "counter",
        protocol=protocol,
        workdir=str(tmp_path / "workdir"),
        output_dir=str(tmp_path),
    )
    Workspace(str(tmp_path / "workdir")).bootstrap(
        [],
        templates=protocol.templates,
        expose_environment=False,
        command_script=protocol.command_script,
        problem_name="fake",
        task_name="counter",
        env_base_url="http://unused",
        game_id="counter",
        lifecycle=Lifecycle.MULTI_INSTANCE,
    )
    c = protocol.coordinator
    try:
        yield c, server
    finally:
        c.close("test_finished")


def collect(c):
    c.collect_initial()


def accept(c, bad=False):
    collect(c)
    model(c.workdir, bad)
    result = c.tool("UpdateCodeWorldModel", {})
    assert result.get("accepted"), result


def exploration(c, actions=(1, 1, 1, 1), extra=""):
    (c.workdir / "controller.py").write_text(
        (
            '"""Reach a new position."""\n'
            "from framework.action_list_controller import ActionListController\n"
        )
        + extra
        + ("\ndef get_controller(): return ActionListController(")
        + repr(list(actions))
        + ")\n"
    )


def test_prefill_and_direct_environment_denial(rig):
    c, server = rig
    for filename in ("make_env.py", "cwm_client.py"):
        assert not (c.workdir / "framework" / filename).exists()
    with TestClient(server.app) as http:
        for _ in range(2):
            assert c.phase == "Modeling Phase"
            for op, body in (("step", {"action": 1}), ("reset", {})):
                reply = http.post(f"/env/counter/{op}", json=body)
                assert reply.status_code == 409
                assert reply.json()["detail"]["code"] == "cwm_direct_environment_disabled"
            collect(c)
    assert c.store.summary()["n_unique_observations"] == 3
    assert c.store.summary()["n_total_transitions"] == 2
    assert c.store.summary()["n_started_episodes"] == 1
    assert c.initial_collection["target_reached"]


def test_concurrent_prefill_executes_once(rig):
    c, _ = rig
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: c.collect_initial(), range(4)))
    assert c.store.summary()["n_total_transitions"] == 2


def test_prefill_action_cap_allows_modelling_with_less_data(rig):
    c, _ = rig
    c.options.max_actions_per_initial_collection = 1
    collect(c)
    assert c.phase == "Modeling Phase" and c.terminal is None
    assert c.initial_collection["stop_reason"] == "action_cap"
    assert not c.initial_collection["target_reached"]
    assert c.store.summary()["n_unique_observations"] == 2


def test_prefill_respects_global_budget(rig):
    c, _ = rig
    c.config.limits.max_actions_per_task = 1
    collect(c)
    assert c.terminal == "real_action_limit"
    assert c.env.live.action_count == 1


def test_prefill_interrupt_before_first_action(rig):
    from regact.orchestration.signals import StopSignal

    c, _ = rig
    stop = StopSignal()
    stop.set()
    c.collect_initial(stop)
    assert c.terminal == "interrupted"
    assert c.store.summary()["n_total_transitions"] == 0


def test_plan_real_exploration_and_replay(rig):
    c, _ = rig
    accept(c)
    (c.workdir / "goal.py").write_text('"""Reach 4."""\ndef achieved(s): return s.n==4\n')
    before = c.store.summary()
    result = c.tool("PlanInCWM", {"request_id": "plan"})
    assert result["achieved"], result
    assert c.store.summary() == before
    assert c.tool("PlanInCWM", {"request_id": "plan"}) == {**result, "replayed": True}
    # Historic execution settings do not prevent replay with the current viewer.
    status_path = c.root / "status.json"
    status = json.loads(status_path.read_text())
    status["config"]["execution"]["max_seconds_per_episode"] = 0.001
    status_path.write_text(json.dumps(status))
    playback = Playback()
    assert playback.load(c.output, "plan", result["plan_id"])["frames"] == 5
    assert playback.frame(c.output, "plan", result["plan_id"], 4)["obs"]["frame"][0] == 4
    exploration(c)
    result = c.tool("RunController", {})
    assert result["real_actions"] == 4 and "simulation_actions" not in result, result
    assert result["actual_novel_observations"] == 2
    assert result["objective_reached"] is None
    assert result["stop_reason"] == "plan_exhausted"
    assert playback.load(c.output, "episode", result["episode_id"])["frames"] == 5
    assert playback.frame(c.output, "episode", result["episode_id"], 4)["obs"]["frame"][0] == 4
    assert c.phase == "Acting Phase"


def test_cwm_versions_count_accepted_models_without_gaps(rig):
    c, _ = rig
    accept(c)
    assert c.accepted["cwm_version"] == 1
    exploration(c, (1,))
    c.tool("RunController", {})  # its record sits between the two validations
    assert c.tool("UpdateCodeWorldModel", {})["cwm_version"] == 2


def test_first_mismatch_recorded_then_requires_repair(rig):
    c, _ = rig
    accept(c, bad=True)
    exploration(c)
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "prediction_mismatch", result
    assert result["real_actions"] == 3
    assert c.phase == "Modeling Phase"
    diagnostic = c.store.get_diagnostic(result["diagnostic_id"])
    assert diagnostic["predicted"]["frame"][0] == 4 and diagnostic["observed"]["frame"][0] == 3
    # Named like validation counterexamples; internal store fields stay hidden.
    assert {"episode_id", "step", "observation_id", "transition_id"} <= set(result["counterexample"])
    assert result["counterexample"]["step"] == 3 and "history_hash" not in result["counterexample"]
    assert "error" in c.tool("PlanInCWM", {})
    model(c.workdir)
    repaired = c.tool("UpdateCodeWorldModel", {})
    # Two episodes: the initial collection (2 steps) and the exploration (3 steps, the first two
    # shared with the collection and reused).
    assert repaired["accepted"] and repaired["episodes_checked"] == 2
    assert repaired["steps_checked"] == 5


def test_familiar_outcomes_still_run_real_experiments(rig):
    c, _ = rig
    accept(c)
    exploration(c, (1, 1))
    before = c.store.summary()
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "plan_exhausted"
    assert result["real_actions"] == 2 and result["actual_novel_observations"] == 0
    after = c.store.summary()
    assert after["n_unique_observations"] == before["n_unique_observations"]
    assert after["n_total_transitions"] == before["n_total_transitions"] + 2
    assert after["n_started_episodes"] == before["n_started_episodes"] + 1


def test_invalid_controller_action_gets_worst_metrics(rig):
    c, _ = rig
    accept(c)
    exploration(c, (1, 99, 1))
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "controller_error", result
    assert result["real_actions"] == 1
    assert result["metrics"]["success"] is False
    assert result["error_type"] == "InvalidActionError"
    assert c.phase == "Acting Phase"


def test_a_controller_error_shows_the_agent_the_game_progress_not_the_zero_score(rig, monkeypatch):
    c, _ = rig
    accept(c)
    zero = {"success": False, "steps": 0, "zero_credit": True}
    monkeypatch.setattr(c.problem, "failure_metrics", lambda *, steps: zero)
    exploration(c, (1, 99, 1))
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "controller_error" and result["metrics"] == zero
    public = present("RunController", result, c.options, c.config.limits)
    assert "zero_credit" not in public["metrics"] and public["metrics"]["steps"] == 1


def test_controller_cannot_monkeypatch_model(rig):
    c, _ = rig
    accept(c)
    exploration(
        c,
        extra=(
            "from world_model import model_transition\nmodel_transition.step=lambda s,a: (_ for "
            '_ in ()).throw(RuntimeError("tampered"))\n'
        ),
    )
    result = c.tool("RunController", {})
    assert result["real_actions"] == 4, result


def test_changed_cwm_refused_before_reset_and_revalidation_unblocks(rig):
    c, _ = rig
    accept(c)
    source = c.workdir / "world_model/model_transition.py"
    source.write_text(source.read_text() + "\n# CWM source changed\n")
    exploration(c)
    before = c.store.summary()
    result = c.tool("RunController", {})
    assert result["error_type"] == "cwm_source_changed", result
    assert "UpdateCodeWorldModel" in result["error"]
    assert c.store.summary() == before and c.terminal is None
    assert c.phase == "Acting Phase"
    assert c.tool("UpdateCodeWorldModel", {})["accepted"]
    assert c.tool("RunController", {})["real_actions"] == 4


def test_callback_timeout_is_recorded_and_not_accepted(rig):
    c, _ = rig
    collect(c)
    model(c.workdir)
    c.options.execution.max_seconds_per_call = 0.15
    (c.workdir / "world_model/model_transition.py").write_text(
        "def step(s,a):\n while True: pass\n"
    )
    started = time.monotonic()
    result = c.tool("UpdateCodeWorldModel", {})
    assert time.monotonic() - started < 4
    assert result["error_type"] == "code_timeout", result
    assert result["steps_checked"] == 1 and not result["complete"]
    assert c.phase == "Modeling Phase" and c.accepted is None
    assert c.store.db.execute("SELECT status FROM records").fetchone()[0] == "rejected"


def test_bad_reconstruction_and_compression_are_rejected(rig):
    c, _ = rig
    collect(c)
    model(c.workdir)
    p = c.workdir / "world_model/model_render.py"
    p.write_text(p.read_text().replace("[s.n]*30", "[s.n+1]*30"))
    result = c.tool("UpdateCodeWorldModel", {})
    assert not result["accepted"] and result["complete"]
    # The episode's first screen is not reproduced, so the episode stops there.
    assert result["failures"] == {"reconstruction_mismatch": 1}
    assert result["counterexamples"][0]["details"].startswith("data_api.describe_diagnostic(")
    model(c.workdir)
    c.options.threshold_max_state_obs_size_ratio = 0.01
    c.options.max_state_bytes_always_allowed = None  # the toy States are small enough to pass
    assert "compression_ratio" in c.tool("UpdateCodeWorldModel", {})["failures"]


def test_exploration_action_budget_and_global_real_budget(rig):
    c, _ = rig
    accept(c)
    exploration(c)
    c.options.max_actions_per_RunController = 4
    result = c.tool("RunController", {})
    assert result["real_actions"] == 4
    # The next controller would take five actions, but only two real actions remain.
    exploration(c, (1, 1, 1, 1, 1))
    c.options.max_actions_per_RunController = 5
    c.config.limits.max_actions_per_task = 8
    result = c.tool("RunController", {})
    assert result["real_actions"] == 2, result
    assert c.terminal == "real_action_limit"


def test_observation_determinism_preserves_both_witnesses(tmp_path):
    store = ExperienceStore(tmp_path / "experience.sqlite3")
    try:
        first, _ = store.start_episode({"x": 0}, "test", {})
        a = store.record_step(first, {"x": 0}, 1, {"x": 1})
        # Same screen and action again, but later in the episode: hidden state may differ.
        later = store.record_step(first, {"x": 1}, 0, {"x": 0})
        hidden = store.record_step(first, {"x": 0}, 1, {"x": 2})
        assert later["conflicting_witnesses"] == hidden["conflicting_witnesses"] == []
        # Same start and same action from a fresh episode, a different result: genuine randomness.
        second, _ = store.start_episode({"x": 0}, "test", {})
        b = store.record_step(second, {"x": 0}, 1, {"x": 3})
        assert b["conflicting_witnesses"][0]["event_id"] == a["event_id"]
        assert store.summary()["n_unique_transitions"] == 4
    finally:
        store.close()


def test_worker_cannot_read_database_or_network(rig):
    c, _ = rig
    collect(c)
    model(c.workdir)
    parser = c.workdir / "world_model/model_initial_state.py"
    parser.write_text(
        "import os\nfrom pathlib import Path\nimport socket\n"
        + parser.read_text()
        # Absent under bwrap; on macOS seatbelt lets stat through, never the data or a listing.
        + f"\ndb = Path({str(c.root / 'experience.sqlite3')!r})\n"
        + "for read in (db.read_bytes, lambda: os.listdir(db.parent)):\n"
        + ' try:\n  read()\n except OSError:\n  pass\n else:\n  raise RuntimeError("run read")\n'
        + 's=socket.socket()\ns.settimeout(.1)\ntry:\n s.connect(("127.0.0.1",8030))\n'
        + 'except OSError:\n pass\nelse:\n raise RuntimeError("network reachable")\n'
    )
    result = c.tool("UpdateCodeWorldModel", {})
    assert result["accepted"], result


def test_code_errors_name_workspace_files_not_host_paths(rig):
    c, _ = rig
    collect(c)
    model(c.workdir)
    (c.workdir / "world_model/model_render.py").write_text("from world_model.model_state import Nope\n")
    error = json.dumps(c.tool("UpdateCodeWorldModel", {}))
    assert "world_model/model_state.py" in error and str(c.root) not in error


def test_partial_plan_and_utility_not_goal(rig):
    c, _ = rig
    accept(c)
    c.options.planner.max_depth_per_planner_call = 3
    (c.workdir / "goal.py").write_text(
        '"""Reach 100."""\ndef achieved(s): return s.n==100\ndef utility(s):'
        " return min(s.n/100,1)\n"
    )
    result = c.tool("PlanInCWM", {})
    assert result["candidate_found"] and not result["achieved"]
    assert not result["optimality_proven"]
    assert result["search_stop_reason"] == "max_depth_per_planner_call"


def test_full_solve_closes_run_without_submission(rig):
    c, _ = rig
    accept(c)
    exploration(c, (1,) * 6)
    result = c.tool("RunController", {})
    assert result["exit_reason"] == "solved" and result["metrics"]["success"], result
    assert not (c.workdir / "submissions").exists()


def test_a_controller_error_after_the_win_still_solves(rig, monkeypatch):
    c, _ = rig
    accept(c)
    won_at_3 = lambda obs, steps: {"success": steps >= 3, "steps": steps}  # noqa: E731
    monkeypatch.setattr(c.problem, "compute_episode_metrics", won_at_3)
    exploration(c, (1, 1, 1, 99))
    result = c.tool("RunController", {})
    assert result["stop_reason"] == "controller_error" and not result["metrics"]["success"]
    assert result["exit_reason"] == "solved", result


def test_submitted_symlinks_and_plan_output_symlinks_are_rejected(rig, tmp_path):
    c, _ = rig
    collect(c)
    model(c.workdir)
    target = tmp_path / "outside.py"
    target.write_text("SECRET")
    source = c.workdir / "world_model/model_initial_state.py"
    source.unlink()
    source.symlink_to(target)
    result = c.tool("UpdateCodeWorldModel", {})
    assert "error" in result and not c.accepted
    source.unlink()
    model(c.workdir)
    assert c.tool("UpdateCodeWorldModel", {})["accepted"]
    (c.workdir / "goal.py").write_text('"""Reach 4."""\ndef achieved(s): return s.n==4\n')
    outside = tmp_path / "outside"
    outside.mkdir()
    (c.workdir / "plans").symlink_to(outside, target_is_directory=True)
    result = c.tool("PlanInCWM", {})
    assert "error" in result
    assert not list(outside.iterdir())


def test_storage_failure_blocks_retry_of_uncertain_action(rig, monkeypatch):
    c, _ = rig

    def failed_record(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(c.store, "record_step", failed_record)
    collect(c)
    assert c.terminal == "environment_or_storage_failure"
    assert c.env.live.action_count == 1
    collect(c)
    assert c.env.live.action_count == 1


async def test_shutdown_interrupts_active_worker(rig):
    import asyncio

    from regact.protocols.cwm.session import CwmTool
    from regact.tools.base import ToolContext

    c, _ = rig
    collect(c)
    model(c.workdir)
    (c.workdir / "world_model/model_transition.py").write_text(
        "def step(s,a):\n while True: pass\n"
    )
    job = asyncio.create_task(
        CwmTool("UpdateCodeWorldModel", c).call({}, ToolContext(cwd=str(c.workdir)))
    )
    await asyncio.sleep(0.2)
    start = time.monotonic()
    await c.shutdown("test_abort")
    output = await job
    assert time.monotonic() - start < 2
    assert c.closed and output.is_error


def test_planner_time_budget_returns_best_partial_candidate(rig):
    c, _ = rig
    collect(c)
    model(c.workdir)
    p = c.workdir / "world_model/model_render.py"
    p.write_text(p.read_text().replace("s.n>=6", "s.n>=600"))
    assert c.tool("UpdateCodeWorldModel", {})["accepted"]
    (c.workdir / "goal.py").write_text(
        '"""Reach 100."""\nimport time\ndef achieved(s):\n time.sleep(.1)\n re'
        "turn s.n==100\ndef utility(s): return min(s.n/100,1)\n"
    )
    c.options.planner.max_seconds_per_planner_call = 0.75
    result = c.tool("PlanInCWM", {})
    assert result["candidate_found"] and not result["achieved"], result
    assert result["search_stop_reason"] == "max_seconds_per_planner_call"


def test_real_playback_and_frozen_source_without_simulation(rig):
    from regact.protocols.cwm.viewer import source

    c, _ = rig
    accept(c)
    exploration(c)
    result = c.tool("RunController", {})
    playback = Playback()
    assert playback.load(c.output, "episode", result["episode_id"])["frames"] == 5
    with pytest.raises(ValueError, match="no completed simulation trajectory"):
        playback.load(c.output, "simulation", result["exploration_id"])
    listing = source(c.output, result["bundle"])
    assert "controller.py" in listing["files"]
    assert "Reach a new position" in source(c.output, result["bundle"], "controller.py")["source"]
    with pytest.raises(ValueError):
        source(c.output, result["bundle"], "../config.json")


@pytest.mark.parametrize(
    "options",
    [
        {"n_unique_observations_in_initial_collection": "15"},
        {"max_actions_per_RunController": False},
        {"planner": {"algorithm": "astar"}},
        {"execution": {"max_seconds_per_call": 0}},
    ],
)
def test_invalid_protocol_options_rejected(options):
    from regact.protocols.cwm.config import CwmConfig

    with pytest.raises(ValueError):
        CwmConfig.from_mapping(options)


async def test_cwm_runner_dry_run_has_only_its_own_tools(tmp_path):
    from regact.agent.scripted_agent import ScriptedAgent
    from regact.orchestration.task import run_task

    if detect() is SandboxRuntime.NONE:
        pytest.skip("OS sandbox required")
    cfg = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake", seed=0),
        protocol=ProtocolConfig("cwm"),
        dry_run=True,
    )
    agent = ScriptedAgent()
    assert (
        await run_task(cfg, Problem(), "counter", output_dir=str(tmp_path), agent=agent)
        == "dry_run"
    )
    transcript = (tmp_path / "logs/transcript.jsonl").read_text()
    assert "RunController" in transcript and "SubmitSolution" not in transcript
    assert "ExitTask" not in transcript
    assert json.loads((tmp_path / "cwm/status.json").read_text())["exit_reason"] == "dry_run"


def test_prefill_time_cap(rig, monkeypatch):
    from regact.protocols.managed import session

    c, _ = rig
    clock = iter([0, 0, 2, 2])
    monkeypatch.setattr(session.time, "monotonic", lambda: next(clock))
    c.options.max_seconds_per_initial_collection = 1
    collect(c)
    assert c.initial_collection["stop_reason"] == "time_cap"
    assert c.store.summary()["n_total_transitions"] == 0
    assert c.phase == "Modeling Phase"


def test_prefill_empty_action_space(rig, monkeypatch):
    c, _ = rig
    monkeypatch.setattr(c.problem, "enumerate_actions", lambda obs: iter(()))
    collect(c)
    assert c.initial_collection["stop_reason"] == "no_available_actions"
    assert c.phase == "Modeling Phase"


def test_prefill_stops_at_episode_limit(rig):
    c, _ = rig
    c.config.limits.max_actions_per_episode = 1
    c.options.max_actions_per_initial_collection = 4
    collect(c)
    assert c.initial_collection["stop_reason"] == "max_actions_per_episode"
    assert c.initial_collection["real_actions"] == 1
    assert c.store.summary()["n_started_episodes"] == 1


def test_prediction_replay_with_relative_output_root(rig, monkeypatch):
    from pathlib import Path

    c, _ = rig
    accept(c)
    (c.workdir / "goal.py").write_text('"""Reach 4."""\ndef achieved(s): return s.n==4\n')
    result = c.tool("PlanInCWM", {})
    monkeypatch.chdir(c.output.parent)
    relative = Path(c.output.name)
    playback = Playback()
    assert playback.load(relative, "plan", result["plan_id"])["frames"] == 5
    assert playback.frame(relative, "plan", result["plan_id"], 4)["obs"]["frame"][0] == 4


def test_noop_after_reset_does_not_create_artificial_dataset_novelty(rig, monkeypatch):
    c, _ = rig
    monkeypatch.setattr(
        c.env.live._native,
        "step",
        lambda action: ([0] * 30, 0, False, False, {"available_actions": [1]}),
    )
    c._step(1)
    assert c.current_id == c.initial_id
    assert c.store.summary()["n_unique_observations"] == 1
    assert c.store.summary()["n_total_observations"] == 2


def test_unisolated_workers_validate_a_model_where_no_sandbox_exists(tmp_path):
    """sandbox_opts.allow_unisolated_workers runs the workers as plain subprocesses (Kaggle)."""
    cfg = RunConfig(
        AgentConfig(AgentName.SCRIPTED),
        ProblemConfig("fake", seed=0),
        protocol=ProtocolConfig("cwm", {"n_unique_observations_in_initial_collection": 3}),
        sandbox_opts={"backend": "none", "allow_unisolated_workers": True},
    )
    (tmp_path / "config.json").write_text(json.dumps(redacted_config_dict(cfg)))
    register_problem("fake", lambda _: Problem())
    protocol = build_protocol(cfg)
    protocol.validate()
    _build_server(
        cfg,
        Problem(),
        "counter",
        protocol=protocol,
        workdir=str(tmp_path / "workdir"),
        output_dir=str(tmp_path),
    )
    Workspace(str(tmp_path / "workdir")).bootstrap(
        [],
        templates=protocol.templates,
        expose_environment=False,
        command_script=protocol.command_script,
        problem_name="fake",
        task_name="counter",
        env_base_url="http://unused",
        game_id="counter",
        lifecycle=Lifecycle.MULTI_INSTANCE,
    )
    c = protocol.coordinator
    try:
        accept(c)
    finally:
        c.close("test_finished")


def test_a_worker_that_dies_at_start_reports_its_own_error(tmp_path, monkeypatch):
    """macOS answers EPERM to killpg on a group of zombies; the cleanup must not mask the cause."""

    def killpg(pid, sig):
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "killpg", killpg)
    (tmp_path / "world_model").mkdir()
    (tmp_path / "world_model" / "model_state.py").write_text("raise RuntimeError('broken')\n")
    with pytest.raises(WorkerError, match="RuntimeError: broken"):
        Worker(
            tmp_path,
            ExecutionConfig(),
            deadline=deadline(30),
            runtime=SandboxRuntime.NONE,
            allow_unisolated=True,
        )


def test_a_worker_over_its_memory_limit_is_stopped_where_rlimit_as_is_unusable(
    tmp_path, monkeypatch
):
    """macOS: no RLIMIT_AS, so the parent stops a worker whose footprint exceeds the limit."""
    monkeypatch.setattr(cwm_worker, "_POLL_MEMORY", True)
    monkeypatch.setattr(cwm_worker, "phys_footprint", lambda pid: 3 * 1024**3)  # limit: 2 GiB
    (tmp_path / "world_model").mkdir()
    (tmp_path / "world_model" / "model_state.py").write_text("import time\ntime.sleep(5)\n")
    started = time.monotonic()
    with pytest.raises(WorkerError, match="MemoryError"):
        Worker(
            tmp_path,
            ExecutionConfig(),
            deadline=deadline(30),
            runtime=SandboxRuntime.NONE,
            allow_unisolated=True,
        )
    assert time.monotonic() - started < 4
