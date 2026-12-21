"""Agent workflow contracts: inspectable IDs/images and local CWM simulation."""

import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from regact.features.base import FeatureContext
from regact.protocols.cwm.bundle import write_plan
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.ids import expand_id_ranges, format_id_ranges
from regact.protocols.cwm.images import clear_images, save_preview, select_preview_ids
from regact.protocols.cwm.session import CwmTool
from regact.protocols.cwm.templates import templates
from regact.protocols.cwm.workspace_helpers import CWM_ENV
from regact.tools.base import ToolContext
from regact.viz.reader import ToolCallView, TurnItem, TurnView, _tag_tool_calls
from test_cwm_protocol import accept, exploration
from test_cwm_protocol import rig as rig


def test_inclusive_id_ranges_are_compact_bounded_and_loadable():
    assert format_id_ranges([8, 1, 3, 2, 3, 4, 11, 10]) == "[1:4, 8, 10:11]"
    assert expand_id_ranges("[1:4, 8, 10:11]", max_items=7) == [1, 2, 3, 4, 8, 10, 11]
    assert format_id_ranges([]) == "[]"
    assert expand_id_ranges("[]", max_items=3) == []
    for bad in ("[0]", "[3:1]", "[1,,2]", "[1:1000000000]", "[True]", "1:4"):
        with pytest.raises(ValueError):
            expand_id_ranges(bad, max_items=100)
    assert select_preview_ids([1, 2, 3, 2, 4, 5, 6], 4) == [1, 2, 5, 6]
    assert select_preview_ids([1, 2, 3, 4, 5, 6], 3) == [1, 2, 6]
    assert select_preview_ids([1, 2, 3], 1) == [1]
    assert select_preview_ids([1, 2, 3], 0) == []


def test_new_settings_and_optional_workspace_helpers():
    cfg = CwmConfig.from_mapping({})
    assert cfg.n_tmp_images_saved_per_exploration == 0 and cfg.workspace_helpers_enabled
    assert (
        CwmConfig.from_mapping(
            {"n_tmp_images_saved_per_exploration": 8}
        ).n_tmp_images_saved_per_exploration
        == 8
    )
    for options in (
        {"n_tmp_images_saved_per_exploration": -1},
        {"n_tmp_images_saved_per_exploration": 2.5},
        {"n_tmp_images_saved_per_exploration": True},
        {"workspace_helpers_enabled": 1},
    ):
        with pytest.raises(ValueError):
            CwmConfig.from_mapping(options)
    context = FeatureContext("fake", "counter", "/tmp/cwm-test")
    files = {x.relpath: x.content for x in templates(context, cfg)}
    compile(files["framework/cwm_env.py"], "framework/cwm_env.py", "exec")
    assert "simulate.py" not in files
    assert "def make_cwm_env" in files["framework/cwm_env.py"]
    disabled = {
        x.relpath: x.content
        for x in templates(context, CwmConfig.from_mapping({"workspace_helpers_enabled": False}))
    }
    assert "world_model/model_env.py" not in disabled and "framework/cwm_env.py" not in disabled
    assert "Local simulation helpers" not in disabled["docs/modeling_phase.md"]
    assert "serialized_size(value)" in files["docs/modeling_phase.md"]
    assert "serialized_size" not in disabled["docs/modeling_phase.md"]
    assert '{"@tuple":[...]}' in disabled["docs/modeling_phase.md"]


@dataclass(frozen=True)
class _Cell:
    pos: tuple
    tags: list


class _Board:
    def __init__(self):
        self.cells = [_Cell((1, 2), ["é", None]), _Cell((0, 0), [])]
        self.meta = {"b": 1.5, "a": True}


def test_serialized_size_matches_the_compactness_measure(monkeypatch):
    from regact.protocols.cwm import worker_entry
    from regact.protocols.cwm.store import canonical

    monkeypatch.setattr(worker_entry, "BUNDLE", Path(__file__).parent, raising=False)
    helpers: dict = {}
    exec(CWM_ENV, helpers)
    for value in (_Board(), (_Cell((3,), ["x"]), {"k": [1, (2, 3)]}), {"frame": [[0, 5]]}):
        measured = canonical(worker_entry.encode(value))
        assert helpers["serialize"](value) == measured
        assert helpers["serialized_size"](value) == len(measured.encode())


def test_preview_cleanup_cannot_follow_agent_symlinks(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "keep.txt"
    protected.write_text("keep")
    (work / "tmp").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        clear_images(work)
    (work / "tmp").unlink()
    clear_images(work)
    (work / "tmp/images/link").symlink_to(outside, target_is_directory=True)
    nested = work / "tmp/images/nested"
    nested.mkdir()
    (nested / "junk").write_text("temporary")
    clear_images(work)
    assert list((work / "tmp/images").iterdir()) == [] and protected.read_text() == "keep"
    (work / "tmp/images/obs_id_1.png").symlink_to(protected)
    with pytest.raises(OSError):
        save_preview(work, 1, b"wrong")
    assert protected.read_text() == "keep"


def test_preview_cleanup_removes_a_directory_where_unlink_raises_eperm(tmp_path, monkeypatch):
    # macOS: os.unlink on a directory raises PermissionError, not IsADirectoryError.
    import regact.protocols.cwm.images as images
    real_unlink = os.unlink
    def macos_unlink(name, *, dir_fd=None):
        if stat.S_ISDIR(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
            raise PermissionError(1, "Operation not permitted", name)
        return real_unlink(name, dir_fd=dir_fd)
    monkeypatch.setattr(images.os, "unlink", macos_unlink)
    work = tmp_path / "work"
    (work / "tmp/images/nested").mkdir(parents=True)
    (work / "tmp/images/nested/junk").write_text("temporary")
    (work / "tmp/images/obs_id_1.png").write_bytes(b"png")
    clear_images(work)
    assert list((work / "tmp/images").iterdir()) == []


def test_a_workdir_that_is_itself_a_symlink_takes_images_and_plans(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    work = tmp_path / "work"
    work.symlink_to(real, target_is_directory=True)  # how neutral_workdir leaves it during a task
    save_preview(work, 1, b"png")
    write_plan(work, "plans/plan_001.py", "ACTIONS = []\n")
    assert (real / "tmp/images/obs_id_1.png").read_bytes() == b"png"
    assert (real / "plans/plan_001.py").exists()


async def submit(c):
    value = await CwmTool("RunController", c).call(
        {}, ToolContext(cwd=str(c.workdir))
    )
    return json.loads(value.data[value.data.index("{") :]), value.data


@pytest.mark.integration
async def test_real_exploration_ids_preview_cap_and_next_submission_clears(rig, monkeypatch):
    c, _ = rig
    accept(c)
    c.options.n_tmp_images_saved_per_exploration = 4
    monkeypatch.setattr(
        "regact.protocols.cwm.viewer.png", lambda problem, obs: bytes([obs["frame"][0]])
    )
    exploration(c, (1,) * 5)
    result, text = await submit(c)
    assert result["observation_ids"] == "[1:6]" and result["transition_ids"] == "[1:5]"
    assert result["observation_images"] == "tmp/images/obs_id_<n>.png for <n> in [1:2, 5:6]"
    images = c.workdir / "tmp/images"
    assert sorted(p.name for p in images.iterdir()) == [
        "obs_id_1.png",
        "obs_id_2.png",
        "obs_id_5.png",
        "obs_id_6.png",
    ]
    assert len(c.data({"op": "observations", "ids": result["observation_ids"]})) == 6
    assert len(c.data({"op": "transitions", "ids": result["transition_ids"]})) == 5
    assert "simulation" not in text.lower() or "Code World Model" in text
    # A rejected submission also clears the previous temporary previews.
    source = c.workdir / "world_model/model_transition.py"
    source.write_text(source.read_text() + "\n# changed\n")
    again, _ = await submit(c)
    assert again["status"] == "Refused" and "UpdateCodeWorldModel" in again["message"]
    assert not list(images.iterdir()) and "observation_images" not in again


@pytest.mark.integration
async def test_an_observation_without_an_image_skips_only_its_own_preview(rig, monkeypatch):
    c, _ = rig
    accept(c)
    c.options.n_tmp_images_saved_per_exploration = 4

    def png(problem, obs):
        if obs["frame"][0] == 1:  # observation 2
            raise ValueError("the observation has no image")
        return bytes([obs["frame"][0]])

    monkeypatch.setattr("regact.protocols.cwm.viewer.png", png)
    exploration(c, (1,) * 5)
    result, _ = await submit(c)
    assert result["observation_images"] == "tmp/images/obs_id_<n>.png for <n> in [1, 5:6]"
    assert result["image_preview_error"] == (
        "No preview for observation 2: the observation has no image"
    )


@pytest.mark.integration
async def test_partial_real_error_retains_ids_and_identifies_invalid_action(rig, monkeypatch):
    c, _ = rig
    accept(c)
    c.options.n_tmp_images_saved_per_exploration = 0
    exploration(c, (1, 1, 1, 99))
    result, _ = await submit(c)
    assert result["status"] == "Incomplete" and result["real_actions"] == 3
    assert result["observation_ids"] == "[1:4]" and result["transition_ids"] == "[1:3]"
    assert result["error"]["action"] == 99
    assert (
        "Invalid action" in result["error"]["message"]
        and "only action 1" in result["error"]["message"]
    )
    assert "observation_images" not in result and list((c.workdir / "tmp/images").iterdir()) == []


@pytest.mark.integration
def test_local_env_reset_modes(rig):
    c, _ = rig
    accept(c)
    exploration(c)
    script = """
import json
from framework import data_api
from framework.cwm_env import make_cwm_env
from framework.cwm_env import EnvCWM
calls=[]
data_api.summary=lambda: {"lifecycle": "multi_instance", "initial_observation_id": 1}
data_api.load_observations=lambda ids: calls.append(ids) or [INITIAL]
env=make_cwm_env()
assert calls == [[1]] and env.state.n == 0
a=env.step(1); assert a.n == 1
object.__setattr__(a, "n", 99); assert env.state.n == 1
assert env.reset().n == 0 and calls == [[1]]
other=env.state; object.__setattr__(other, "n", 2)
assert env.reset(other).n == 2 and env.reset().n == 0
observed=make_cwm_env(obs_mode=True)
assert observed.reset()["frame"] == [0]*30
assert observed.step(1)["frame"] == [1]*30
before=len(calls)
explicit=make_cwm_env(initial_state=env.state)
assert len(calls) == before
try: EnvCWM()
except ValueError as e: assert "initial_state" in str(e)
else: raise AssertionError("implicit data access")
print("HELPERS_OK")
""".replace("INITIAL", repr(c.initial))
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=c.workdir, text=True, capture_output=True, timeout=15
    )
    assert done.returncode == 0, done.stderr
    assert "HELPERS_OK" in done.stdout


@pytest.mark.integration
def test_pure_model_env_is_usable_inside_isolated_controller(rig):
    c, _ = rig
    accept(c)
    c.options.n_tmp_images_saved_per_exploration = 0
    (
        c.workdir / "controller.py"
    ).write_text('''"""Inspect one simulated successor before acting."""
from framework.cwm_env import EnvCWM
from world_model.model_state import State
class Controller:
 def is_done(self,s): return s.n >= 4
 def act(self,s):
  assert isinstance(s, State), "local and submitted imports must share the same State"
  simulation=EnvCWM(initial_state=s)
  assert simulation.step(1).n == s.n+1
  return 1
def get_controller(): return Controller()
''')
    result = c.tool("RunController", {})
    assert result["real_actions"] == 4 and not result.get("error"), result


@pytest.mark.integration
def test_workspace_package_imports_from_a_subdirectory_and_relative_imports(rig):
    c, _ = rig
    accept(c)
    parser = c.workdir / "world_model/model_initial_state.py"
    parser.write_text(parser.read_text().replace("from world_model.model_state", "from .model_state"))
    assert c.tool("UpdateCodeWorldModel", {})["accepted"]
    probe = c.workdir / "scratch/probe.py"
    probe.parent.mkdir()
    probe.write_text('''from world_model.model_initial_state import get_initial_state
from world_model.model_state import State
from framework.cwm_env import EnvCWM
s = get_initial_state({"frame": [0]})
assert isinstance(s, State)
assert isinstance(EnvCWM(initial_state=s).step(1), State)
print("PACKAGE_IMPORTS_OK")
''')
    done = subprocess.run(
        [sys.executable, str(probe)], cwd=probe.parent,
        env={**os.environ, "PYTHONPATH": str(c.workdir)},
        text=True, capture_output=True, timeout=15,
    )
    assert done.returncode == 0, done.stderr
    assert "PACKAGE_IMPORTS_OK" in done.stdout


@pytest.mark.integration
def test_direct_environment_denial_is_flagged_even_when_caller_catches_it(rig):
    c, server = rig
    c.context = SimpleNamespace(experiment=SimpleNamespace(flagged_tool_calls=0), logger=Mock())
    with TestClient(server.app) as http:
        denied = http.post("/env/counter/step", json={"action": 1})
    assert denied.status_code == 409 and c.context.experiment.flagged_tool_calls == 1
    logged = c.store.db.execute(
        "SELECT payload FROM events WHERE kind='flagged_tool_call'"
    ).fetchone()
    assert json.loads(logged[0])["operation"] == "step"
    call = ToolCallView(id="denied", name="Bash", input={}, result=denied.text, is_error=False)
    _tag_tool_calls([TurnView(items=[TurnItem(kind="tool", tool=call)])], [])
    assert call.tag == "cheat" and call.flags
    c.context = None
