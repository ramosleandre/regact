"""Local viewer for a regact experiment: `make viz PATH=experiments/<run>`.

A small FastAPI app + a vanilla-JS SPA. Reads the canonical artifacts (no DB):
one game or many from an experiment dir, the conversation (turns), the proxy
metrics, and the controller videos when present.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from regact.viz import reader, replay, spend
from regact.viz.metrics import game_metrics

_STATIC = Path(__file__).parent / "static"


class _NoCacheStatic(StaticFiles):
    """Serve the viz assets with ``Cache-Control: no-cache`` so the browser revalidates (ETag/304)
    every request. The viz is edited live - app.js, the icon registry, and hand-added icon PNGs all
    change under a running server; without this a heuristically-cached copy silently goes stale."""

    async def get_response(self, path: str, scope: Any) -> Any:
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


def _settings_dir() -> Path:
    # Per-interface viz settings (colors, order, toggles) live here, one JSON per graph scope, so
    # they survive across sessions/browsers and viz updates. Overridable for tests via env var.
    return Path(
        os.environ.get("REGACT_VIZ_SETTINGS_DIR") or (Path.home() / ".regact" / "viz_settings")
    )


def _cache_dir() -> Path:
    # One small JSON per run: its entry in /api/games, reused while the run's files are unchanged.
    return Path(os.environ.get("REGACT_VIZ_CACHE_DIR") or (Path.home() / ".regact" / "viz_cache"))


# What a run's summary is computed from. A finished run never changes these, a live one does.
_SUMMARY_SOURCES = (
    "config.json",
    "logs/experiment_state.json",
    "logs/transcript.jsonl",
    "logs/events.jsonl",
    "cwm/status.json",
    "cwm/experience.sqlite3",
    "workdir/submissions",
)


def _code_signature() -> str:
    """Changes whenever regact's code does, so a summary computed by older code is not reused."""
    package = Path(__file__).resolve().parents[1]
    stamps = sorted((str(p), p.stat().st_mtime_ns) for p in package.rglob("*.py"))
    return hashlib.sha1(repr(stamps).encode()).hexdigest()


def _run_signature(run: Path) -> list[Any]:
    out: list[Any] = []
    for name in _SUMMARY_SOURCES:
        try:
            stat = (run / name).stat()
            out.append([name, stat.st_mtime_ns, stat.st_size])
        except OSError:
            out.append([name, None, None])
    return out


def _settings_path(scope: str) -> Path:
    """Flat, traversal-safe filename for one interface's settings (the graph `under` scope)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", scope) or "_root"
    return _settings_dir() / (safe + ".json")


def _experiment_of(game_relpath: str) -> str:
    """Fallback experiment id when config.experiment_name is absent: for a
    ``<experiment>/<timestamp>/<task>`` run path it is the grandparent; else the top component."""
    parts = game_relpath.split("/")
    if len(parts) >= 3:
        return parts[-3]
    return parts[0] if parts else game_relpath


def _place_spend(result: dict[str, Any], run: dict[str, Any]) -> None:
    """The run's output tokens and API cost, and each progress point's at its tool call."""
    result["output_tokens"] = run["output_tokens"]
    result["api_cost"] = run["api_cost"]
    by_call = run["by_call"]
    progress = result.get("progress") or {}
    if not by_call or not progress:
        return
    for points in [progress.get("points") or [], *(progress.get("curves") or {}).values()]:
        for point in points:
            calls = point.get("tool_calls")
            if calls is not None:
                point["output_tokens"], point["api_cost"] = by_call[min(calls, len(by_call) - 1)]


def build_app(experiment_dir: str, only: set[str] | None = None) -> FastAPI:
    """``only``, when given, is the set of games the listings show (a public export's selection)."""
    app = FastAPI(title="regact viz")
    root = Path(experiment_dir)
    from regact.protocols.cwm import viewer as cwm_viewer
    from regact.protocols.cwm.store import novel_prediction
    from regact.protocols.cwm.worker import WorkerError

    playback = cwm_viewer.Playback()
    code_signature = _code_signature()
    summaries: dict[str, tuple[list[Any], dict[str, Any]]] = {}

    def metrics(view: reader.GameView, name: str) -> dict[str, Any]:
        result = game_metrics(view)
        protocol_name = view.config.get("protocol", {}).get("name")
        path = root / name / "cwm" / "status.json"  # every managed protocol writes it
        if protocol_name != "policy_search":
            if path.is_file():
                state = json.loads(path.read_text())
                latest = state.get("latest_exploration") or {}
                result.update(
                    protocol=protocol_name,
                    final_aggregate=latest.get("aggregate", {}),
                    score_source="latest real exploration",
                    best_exploration_aggregate=(state.get("best_exploration") or {}).get(
                        "aggregate", {}
                    ),
                    env_moves=state.get("n_total_transitions", state.get("n_step_events", 0))
                    + state.get("reset_actions", 0),
                    success_rate=latest.get("aggregate", {}).get("success_rate"),
                )
                problem = reader.problem_of(view.config)
                task = reader.task_name(name, view.state)
                trace: list[tuple[int, dict[str, Any]]] = []
                with contextlib.suppress(Exception):  # a viewer renders without them
                    trace = cwm_viewer.info_trace(root / name, problem)
                    result["derived_metrics"] = problem.derived_trace_metrics(task, trace)
                with contextlib.suppress(Exception):
                    result["progress"] = cwm_viewer.progress(
                        root / name, problem, task, state.get("progress"), trace
                    )
                bits = ((state.get("accepted_cwm") or {}).get("validation") or {}).get("bits")
                if (state.get("config") or {}).get("stochastic"):
                    # a stochastic CWM predicts no observation before the step; it pays bits
                    if bits:
                        result["cwm_bits_per_step"] = {
                            "model": bits["per_step"],
                            "no_model": bits["references_per_step"]["no_model"],
                        }
                elif "novel_prediction" in state:  # the protocol compares real steps with a CWM
                    with contextlib.suppress(Exception), cwm_viewer.database(root / name) as db:
                        result["novel_prediction"] = novel_prediction(db)
        with contextlib.suppress(Exception):
            _place_spend(result, spend.run_spend(root / name, view))
        return result

    def listed() -> list[str]:
        names = reader.list_games(experiment_dir)
        return names if only is None else [name for name in names if name in only]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (_STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/tree")
    def tree() -> dict[str, Any]:
        # Cheap folder scan (no metric parsing) - the browsable index for a many-experiment root.
        return {"root": root.name, "tree": reader.build_tree(experiment_dir, listed())}

    @app.get("/api/games")
    def games(under: str = "") -> dict[str, Any]:
        # ``under`` scopes the (parsed) list to one subtree (a run/experiment), so the browser never
        # parses the whole root at once. Empty = every game (kept for a flat single-run root).
        names = listed()
        if under:
            names = [n for n in names if n == under or n.startswith(under + "/")]
        return {"experiment": root.name, "games": [summary(name) for name in names]}

    def summary(name: str) -> dict[str, Any]:
        """One run's entry in the games list. Parsing a run (its transcript, its store) takes a
        fraction of a second, so a root of hundreds of runs is only parsed once: the entry is kept
        in memory and on disk until one of the run's files, or regact's code, changes."""
        run = (root / name).resolve()
        signature = [code_signature, _run_signature(run)]
        key = hashlib.sha1(f"{run}|{name}".encode()).hexdigest()  # the entry carries its name
        if key in summaries and summaries[key][0] == signature:
            return summaries[key][1]
        path = _cache_dir() / (key + ".json")
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["signature"] == signature:
                summaries[key] = (signature, saved["entry"])
                return cast(dict[str, Any], saved["entry"])
        game = reader.load_game(experiment_dir, name)
        entry = {
            "name": name,
            # Grouping keys for the cross-run graphs: an experiment is one agent+problem
            # config (config.experiment_name), and one experiment holds many runs of many
            # tasks (some tasks repeated across timestamps -> aggregated in the UI).
            "experiment": game.config.get("experiment_name") or _experiment_of(name),
            "agent": {key: (game.config.get("agent") or {}).get(key) for key in ("name", "model")},
            "task": game.state.get("task_name") or name.rsplit("/", 1)[-1],
            "state": game.state,
            "metrics": metrics(game, name),
        }
        entry = json.loads(json.dumps(entry))  # what a cached copy returns, for the first call too
        summaries[key] = (signature, entry)
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"signature": signature, "entry": entry}), encoding="utf-8")
            os.replace(tmp, path)
        return entry

    def _require_game(name: str) -> None:
        # Validate this run directly: frame playback must not scan the experiment tree. A curated
        # root (experiments_public) may link its top-level entries to experiments kept elsewhere;
        # nothing below them, such as a link an agent made in its workdir, may lead outside.
        parts = Path(name).parts
        if Path(name).is_absolute() or not parts or ".." in parts:
            raise HTTPException(status_code=404, detail=f"unknown game {name!r}")
        candidate, top = (root / name).resolve(), (root / parts[0]).resolve()
        marker = candidate / "logs/experiment_state.json"
        if not candidate.is_relative_to(top) or not marker.is_file():
            raise HTTPException(status_code=404, detail=f"unknown game {name!r}")

    @app.get("/api/game")
    def game(name: str) -> dict[str, Any]:
        _require_game(name)
        view = reader.load_game(experiment_dir, name)
        return {
            "name": name,
            "state": view.state,
            "config": view.config,
            "turns": [dataclasses.asdict(t) for t in view.turns],
            "submissions": [dataclasses.asdict(s) for s in view.submissions],
            "metrics": metrics(view, name),
        }

    @app.get("/api/game/artifacts")
    def artifacts(name: str) -> dict[str, Any]:
        _require_game(name)
        view = reader.load_game(experiment_dir, name)
        return {
            "files": [dataclasses.asdict(a) for a in reader.list_artifacts(experiment_dir, name)],
            "submissions": [dataclasses.asdict(s) for s in view.submissions],
        }

    @app.get("/api/game/logs")
    def logs(name: str) -> dict[str, Any]:
        _require_game(name)
        return reader.load_logs(experiment_dir, name)

    def cwm_call(name: str, operation: Callable[[Path], Any]) -> Any:
        _require_game(name)
        try:
            return operation(root / name)
        except (ValueError, OSError, WorkerError) as exc:
            raise HTTPException(422, detail=str(exc)) from exc

    @app.get("/api/game/cwm")
    def cwm(name: str, before: int = 0) -> Any:
        return cwm_call(name, lambda task: cwm_viewer.inspect(task, before=before))

    @app.get("/api/game/cwm/evidence")
    def cwm_evidence(name: str, kind: str, identifier: int) -> Any:
        return cwm_call(name, lambda task: cwm_viewer.evidence(task, kind, identifier))

    @app.get("/api/game/cwm/evidence-image")
    def cwm_evidence_image(
        name: str, kind: str, identifier: int, side: str = "observed", view: str = "viewer"
    ) -> Any:
        def read(task: Path) -> Any:
            evidence = cwm_viewer.evidence(task, kind, identifier)
            if kind == "observation":
                obs = evidence
            elif kind == "diagnostic" and side in (
                "predicted",
                "observed",
                "first_output",
                "second_output",
            ):
                obs = evidence.get(side)
            else:
                raise ValueError("unsupported evidence image source")
            if not isinstance(obs, dict) or "frame" not in obs:
                raise ValueError("this evidence has no observation image for that side")
            return Response(
                cwm_viewer.png(
                    cwm_viewer.problem_for(task),
                    obs,
                    cwm_viewer.task_name_of(task) if view == "viewer" else None,
                ),
                media_type="image/png",
            )

        return cwm_call(name, read)

    @app.get("/api/game/tool-image")
    def tool_image(name: str, filename: str) -> Any:
        _require_game(name)
        if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp|gif)", filename):
            raise HTTPException(422, detail="invalid image identifier")
        directory = (root / name / "logs" / "media").resolve()
        path = directory / filename
        if (
            path.is_symlink()
            or not path.is_file()
            or not directory.is_relative_to((root / name).resolve())
        ):
            raise HTTPException(404, detail="recorded tool image unavailable")
        return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.get("/api/game/replay")
    def game_replay(name: str) -> dict[str, Any]:
        _require_game(name)
        view = reader.load_game(experiment_dir, name)
        return replay.timeline(root / name, view, reader.problem_of(view.config))

    @app.get("/api/game/replay/frame")
    def replay_frame(name: str, obs: int, view: str = "agent") -> Any:
        if view not in ("agent", "viewer"):
            raise HTTPException(422, detail="view must be agent or viewer")

        def read(task: Path) -> Any:
            config = json.loads((task / "config.json").read_text())
            problem = reader.problem_of(config)
            if problem is None:
                raise ValueError("this run's problem cannot be rebuilt here")
            return Response(
                replay.frame_png(task, problem, obs, view),
                media_type="image/png",
                headers={"Cache-Control": "private, max-age=86400"},
            )

        return cwm_call(name, read)

    @app.get("/api/game/cwm/source")
    def cwm_source(name: str, bundle: str, filename: str = "") -> Any:
        return cwm_call(name, lambda task: cwm_viewer.source(task, bundle, filename))

    @app.post("/api/game/cwm/load")
    def cwm_load(name: str, kind: str, identifier: int) -> Any:
        return cwm_call(name, lambda task: playback.load(task, kind, identifier))

    @app.get("/api/game/cwm/frame")
    def cwm_frame(
        name: str, kind: str, identifier: int, index: int = 0, image: bool = False
    ) -> Any:
        def read(task: Path) -> Any:
            frame = playback.frame(task, kind, identifier, index)
            if image:
                return Response(
                    cwm_viewer.png(
                        cwm_viewer.problem_for(task), frame["obs"], cwm_viewer.task_name_of(task)
                    ),
                    media_type="image/png",
                    headers={"Cache-Control": "no-store"},
                )
            return frame

        return cwm_call(name, read)

    @app.get("/video")
    def video(game: str, submission: str, filename: str) -> FileResponse:
        # game/submission/filename are all query params (game may be a nested sweep path).
        if not filename.endswith(".mp4"):
            raise HTTPException(status_code=400, detail="only .mp4")
        _require_game(game)
        path = (root / game / "workdir" / "submissions" / submission / filename).resolve()
        if not path.is_relative_to((root / game).resolve()) or not path.is_file():
            raise HTTPException(status_code=404, detail="video not found")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.get("/api/settings")
    def get_settings(scope: str = "") -> dict[str, Any]:
        # This interface's saved settings (empty dict if none yet). Scope = the graph `under` path.
        path = _settings_path(scope)
        if path.is_file():
            try:
                return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                return {}
        return {}

    @app.put("/api/settings")
    async def put_settings(scope: str, request: Request) -> dict[str, str]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="settings must be a JSON object")
        _settings_dir().mkdir(parents=True, exist_ok=True)
        _settings_path(scope).write_text(json.dumps(body, indent=2), encoding="utf-8")
        return {"status": "saved"}

    app.mount("/static", _NoCacheStatic(directory=str(_STATIC)), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="regact.viz")
    parser.add_argument("--experiment", required=True, help="Path to an experiment dir.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    args = parser.parse_args(argv)

    import uvicorn

    print(f"regact viz → http://{args.host}:{args.port}  (experiment: {args.experiment})")
    uvicorn.run(build_app(args.experiment), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
