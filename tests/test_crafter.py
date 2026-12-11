"""Crafter as a regact problem: the observation is the picture's content, written as names."""

import json

import pytest

from regact.config.schema import InfoMode, ObsMode
from regact.envclient.errors import InvalidActionError
from regact.obs.errors import RegactError
from regact.problems.base import build_problem

pytest.importorskip("crafter")
from regact.problems import crafter as cr  # noqa: E402


def _play(problem, actions, task=cr.TASK):
    env = problem.make_env(task)
    frames = [env.reset()[0]]
    for action in actions:
        frame, _, dead, _, info = env.step(action)
        frames.append(frame)
        if dead:
            break
    return env, frames, info


def test_crafter_observation_and_actions():
    problem = build_problem("crafter", {})
    env = problem.make_env(cr.TASK)
    obs = problem.obs_renderer(cr.TASK, mode=ObsMode.RAW).render(*env.reset())
    view = obs.frame["view"]
    assert (len(view[0]), len(view)) == cr.VIEW and view[3][4] == "player"
    assert obs.available_actions == list(cr.ACTIONS) and obs.info["achievements"] == []
    json.dumps(obs.frame)
    assert problem.render_frame(obs).shape == (9 * 48, 9 * 48, 3)  # 7 map rows + 2 of inventory
    frame, _, dead, over, _ = env.step("move_left")
    assert frame["facing"] == "left" and not dead and not over
    for bad in (5, True, "jump", None):
        with pytest.raises(InvalidActionError):
            env.step(bad)


def test_crafter_metrics_per_life_and_on_held_out_worlds():
    problem = build_problem("crafter", {"seeds": [0, 7], "eval_seeds": [100, 101]})
    assert problem.get_task_names() == ["crafter_s0", "crafter_s7", "crafter_u", "crafter_c"]
    for played in ("crafter_s0", "crafter_u"):  # only a synthesis task is scored by a program
        assert problem.evaluation_tasks(played) == []
        assert problem.evaluation_trajectories(played) == []
    assert problem.evaluation_tasks("crafter_c") == ["crafter_s100", "crafter_s101"]
    replays = problem.evaluation_trajectories("crafter_c")
    assert [name for name, _ in replays] == ["crafter_s100"] * 2 + ["crafter_s101"] * 2
    assert set(replays[0][1]) <= set(cr.ACTIONS)
    wood, both = ["collect_wood"], ["collect_wood", "wake_up"]
    trace = [  # a reset counts as one action: lives end at 2 (death), 5 (abandoned) and 8
        (1, {"achievements": []}),
        (2, {"achievements": wood, "milestones": ["the player died"]}),
        (4, {"achievements": ["wake_up"]}),
        (5, {"achievements": ["wake_up"]}),
        (7, {"achievements": wood}),
        (8, {"achievements": both, "milestones": ["the player died"]}),
    ]
    assert problem.derived_trace_metrics(cr.TASK, trace) == {
        "achievements": 2,
        "actions_to_last": 4,
        "lives": [[2, 1, 1], [5, 1, 0], [8, 2, 1]],
        "first_life_achievements": 1,
        "best_life_achievements": 2,
        "mean_life_achievements": 1.33,
        "worst_life_achievements": 1,
    }
    curves = problem.progress_curves(trace)  # (step of the trace, value) at each change
    assert list(curves) == ["current", "per life", "best so far", "cumulative"]
    assert curves == {
        "current": [(1, 0), (2, 1), (6, 2)],  # the later lives start on the count of the last one
        "per life": [(1, 1), (3, 1), (5, 2)],
        "best so far": [(2, 1), (6, 2)],
        "cumulative": [(2, 1), (3, 2)],
    }
    assert problem.is_perfect({"success_rate": 1.0}, "crafter_s3")  # the same map every life
    assert not problem.is_perfect({"success_rate": 0.0}, "crafter_s3")
    assert not problem.is_perfect({"success_rate": 1.0}, "crafter_u")  # one good map is not the game
    assert not problem.is_perfect({"success_rate": 1.0}, "crafter_c")
    scores = problem.evaluation_metrics([{"info": {"achievements": both}}, {"info": {}}])
    assert scores["eval_progress"] == pytest.approx(100 / 22)
    assert scores["eval_success_rates"]["wake_up"] == 50
    # two achievements at 50 %, twenty at 0: exp(2 ln(51) / 22) - 1
    assert scores["eval_crafter_score"] == pytest.approx(51 ** (2 / 22) - 1)
    assert cr.crafter_score([100] * 22) == pytest.approx(100)


def test_crafter_lives_share_the_map_and_start_with_nothing():
    problem = build_problem("crafter", {})
    env, frames, _ = _play(problem, ["noop"], task="crafter_s3")
    first = frames[0]["view"]
    env._env._player.achievements["collect_wood"] += 1
    env._env._player.inventory["wood"] = 5
    _, _, _, _, info = env.step("noop")
    assert info["achievements"] == ["collect_wood"]
    frame, info = env.reset()
    terrain = lambda view: [[c for c in row if c not in ("cow", "zombie")] for row in view]  # noqa: E731
    assert terrain(frame["view"]) == terrain(first) and frame["inventory"]["wood"] == 0
    assert info["achievements"] == []
    for name in cr.ACHIEVEMENTS:
        env._env._player.achievements[name] += 1
    _, _, done, _, info = env.step("noop")
    assert not done and len(info["achievements"]) == len(cr.ACHIEVEMENTS)


def test_an_unseeded_task_gives_each_life_a_new_map():
    problem = build_problem("crafter", {"map_stream": 2})
    env = problem.make_env("crafter_u")
    first, _ = env.reset()
    second, _ = env.reset()
    assert second["view"] != first["view"]
    synthesis = problem.make_env("crafter_c")  # the same stream of maps
    assert synthesis.reset()[0] == first and synthesis.reset()[0] == second
    # life i of stream k is map 1000 (k + 1) + i; an attempt on another stream meets other maps
    assert problem.make_env("crafter_s3001").reset()[0] == second
    other = build_problem("crafter", {"map_stream": 3}).make_env("crafter_u")
    assert other.reset()[0]["view"] != first["view"]
    assert problem.config_kwargs()["map_stream"] == 2
    with pytest.raises(RegactError):
        problem.make_env("crafter_u2")


def test_a_crafter_life_ends_at_the_action_limit():
    env = build_problem("crafter", {"life_max_actions": 3}).make_env("crafter_u")
    env.reset()
    ends = [env.step("noop")[2:4] for _ in range(3)]
    assert ends == [(False, False), (False, False), (False, True)]


def test_crafter_prompts_state_its_own_rules():
    problem = build_problem("crafter", {"eval_seeds": [100, 101]})
    section = problem.environment_prompt(cr.TASK)
    assert "stochastic" in section and "{" not in section
    assert "- `make_iron_sword`: craft an iron sword" in section
    assert all(f"`{name}`" in section for name in cr.ACHIEVEMENTS)
    assert "same world" in section and "final_controller.py" not in section
    assert "final_controller.py" not in problem.objective_prompt(cr.TASK)
    unseeded = problem.environment_prompt("crafter_u")
    assert "in a new world" in unseeded and "final_controller.py" not in unseeded
    assert "after 2000 actions" in unseeded and "Every life you start counts" in unseeded
    assert "Every life you start counts" not in problem.environment_prompt("crafter_c")
    assert "final_controller.py" not in problem.continue_reminder("crafter_u")
    synthesis = problem.environment_prompt("crafter_c")
    assert "in a new world" in synthesis and "{" not in synthesis
    assert "in 2 more new worlds" in synthesis and "`final_controller.py`" in synthesis
    assert problem.objective_prompt("crafter_c").startswith("Produce a program")
    assert "`final_controller.py`" in problem.continue_reminder("crafter_c")
    prompt = problem.build_prompt(cr.TASK, info_mode=InfoMode.INFORMATIVE)
    assert "`do`" in prompt and "{" not in prompt
