"""The HTTP env server: the env behind localhost HTTP.

Holds the game sessions and exposes them over HTTP; the agent never imports the
game, it only sees these endpoints. Sessions are registered under the real task name; the
agent's files address the server's single game as ``AGENT_GAME_ID``, so they never name the task. Inspired by arc-3-agents-baseline1 ``server.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Request, FastAPI, HTTPException

from regact.env.session import EnvSession
from regact.env.wrapped_env import WrappedEnv
from regact.envclient.errors import InvalidActionError
from regact.envclient.obs import Obs
from regact.tools.base import Tool, ToolContext

AGENT_GAME_ID = "game"


def _env_fault(op: str, exc: Exception) -> HTTPException:
    """Preserve cause: only explicit action validation failures are controller faults."""
    if op == "step" and isinstance(exc, InvalidActionError):
        return HTTPException(
            status_code=422, detail={"code": "invalid_action", "message": str(exc)}
        )
    return HTTPException(status_code=422, detail=f"env {op} failed: {type(exc).__name__}: {exc}")


class EnvServer:
    """A localhost HTTP server fronting one or more :class:`EnvSession` objects.

    Env routes (JSON envelopes ``{obs, action_count}``):
      ``POST /env/{game_id}/reset`` ``{seed?}`` · ``POST /env/{game_id}/step`` ``{action}``
      ``GET /env/{game_id}/current`` · ``GET /env/{game_id}/last-step``
      ``POST /env/{game_id}/stop``

    It also fronts a generic **control channel** so a CLI agent (Claude/codex),
    which cannot receive native Python tools, can invoke framework tools over the
    same localhost server: ``POST /control/{game_id}/tool`` ``{name, input}``. The
    tools are bound after they exist (``bind_control``); the route stays a 503
    until then. This is the only place the server touches ``Tool`` — a generic
    dispatch, no controller/feature knowledge.
    """

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._port = port
        self._sessions: dict[str, EnvSession] = {}
        self._control: dict[str, tuple[dict[str, Tool], str]] = {}
        self._environment: dict[str, Callable[..., dict[str, Any]]] = {}
        self._initial: dict[str, Callable[[], Obs]] = {}
        self._data: dict[str, Callable[..., Any]] = {}
        self.app = self._build_app()

    def register(self, game_id: str, session: EnvSession) -> str:
        """Attach a session under its real ``game_id``; return that id."""
        self._sessions[game_id] = session
        return game_id

    def bind_environment(
        self,
        game_id: str,
        handler: Callable[..., dict[str, Any]],
        initial: Callable[[], Obs],
        data: Callable[..., Any],
    ) -> None:
        """A protocol may own all public operations for its environment."""
        self._environment[game_id], self._initial[game_id], self._data[game_id] = (
            handler,
            initial,
            data,
        )

    def bind_control(self, game_id: str, tools: list[Tool], *, cwd: str) -> None:
        """Bind the framework tools a CLI agent reaches via ``/control``. Idempotent."""
        self._control[game_id] = ({tool.name: tool for tool in tools}, cwd)

    def first_obs(self, game_id: str) -> Obs:
        """The game's first observation (in-process; the loop calls this once to build
        the prompt, before the agent starts, so there is no concurrent access)."""
        if game_id in self._initial:
            return self._initial[game_id]()
        return self._session(game_id).first_obs()

    def total_action_count(self, game_id: str) -> int:
        """Env steps taken on the game so far, across all its instances (0 before it is
        started). The loop polls this to surface the agent's move budget; a plain int
        read, safe across threads."""
        session = self._sessions.get(game_id)
        return session.total_action_count if session is not None else 0

    def _key(self, game_id: str) -> str:
        """The registered name ``game_id`` stands for: the only game when it is the alias."""
        if game_id == AGENT_GAME_ID and len(self._sessions) == 1:
            return next(iter(self._sessions))
        return game_id

    def _session(self, game_id: str) -> EnvSession:
        try:
            return self._sessions[game_id]
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown game {game_id!r}") from None

    def _require_live(self, game_id: str) -> WrappedEnv:
        session = self._session(game_id)
        if session.live is None:
            raise HTTPException(
                status_code=409, detail=f"game {game_id!r} not started; reset first"
            )
        return session.live

    def _build_app(self) -> FastAPI:
        # The agent can reach this server: no route listing for it to explore.
        app = FastAPI(title="regact env server", docs_url=None, redoc_url=None, openapi_url=None)

        @app.post("/env/{game_id}/reset")
        def reset(game_id: str, body: dict[str, Any]) -> dict[str, Any]:
            game_id = self._key(game_id)
            if game_id in self._environment:
                return self._environment[game_id]("reset", body)
            session = self._session(game_id)
            env = session.make()
            try:
                obs = env.reset(seed=body.get("seed"))
            except Exception as exc:  # environment fault (e.g. a WFC generation failure)
                raise _env_fault("reset", exc) from exc
            return {"obs": obs.to_json(), "action_count": env.action_count}

        @app.post("/env/{game_id}/step")
        def step(game_id: str, body: dict[str, Any]) -> dict[str, Any]:
            game_id = self._key(game_id)
            if game_id in self._environment:
                return self._environment[game_id]("step", body)
            env = self._require_live(game_id)
            try:
                obs = env.step(body.get("action"))
            except Exception as exc:  # preserve explicit invalid-action errors across HTTP
                raise _env_fault("step", exc) from exc
            return {"obs": obs.to_json(), "action_count": env.action_count}

        @app.get("/env/{game_id}/current")
        def current(game_id: str) -> dict[str, Any]:
            game_id = self._key(game_id)
            if game_id in self._environment:
                return self._environment[game_id]("current", {})
            env = self._require_live(game_id)
            if env.last_obs is None:
                raise HTTPException(status_code=409, detail="no observation yet")
            return {"obs": env.last_obs.to_json(), "action_count": env.action_count}

        @app.get("/env/{game_id}/last-step")
        def last_step(game_id: str) -> dict[str, int]:
            game_id = self._key(game_id)
            if game_id in self._environment:
                return self._environment[game_id]("last-step", {})
            return {"action_count": self._require_live(game_id).action_count}

        @app.post("/env/{game_id}/stop")
        def stop(game_id: str) -> dict[str, bool]:
            game_id = self._key(game_id)
            if game_id in self._environment:
                return self._environment[game_id]("stop", {})
            self._session(game_id).close()
            return {"ok": True}

        @app.post("/data/{game_id}")
        def protocol_data(game_id: str, body: dict[str, Any]) -> Any:
            game_id = self._key(game_id)
            handler = self._data.get(game_id)
            if handler is None:
                raise HTTPException(404, detail="no data API for this protocol")
            try:
                return handler(body)
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(422, detail=str(exc)) from exc

        @app.post("/control/{game_id}/tool")
        async def control_tool(game_id: str, body: dict[str, Any], request: Request) -> dict[str, Any]:
            game_id = self._key(game_id)
            binding = self._control.get(game_id)
            if binding is None:
                raise HTTPException(status_code=503, detail="control channel not bound")
            tools_by_name, cwd = binding
            name = str(body.get("name", ""))
            tool = tools_by_name.get(name)
            if tool is None:
                raise HTTPException(status_code=404, detail=f"unknown tool {name!r}")
            detail = {"channel": "control"}
            if token := request.headers.get("X-Regact-Request-ID"):
                detail["request_id"] = token
            output = await tool.call(body.get("input") or {}, ToolContext(cwd=cwd, detail=detail))
            result = {"output": str(output.data), "is_error": output.is_error}
            if output.messages:
                result["messages"] = output.messages
            return result

        return app

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    async def serve(self) -> None:
        """Run a real uvicorn server (for non-test use)."""
        import uvicorn

        config = uvicorn.Config(self.app, host=self._host, port=self._port, log_level="warning")
        await uvicorn.Server(config).serve()
