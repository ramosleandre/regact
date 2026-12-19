"""Integration: the env-server transport (in-process + real uvicorn)."""

import pytest

from regact.env.lifecycle import MultiInstancePolicy
from regact.env.renderer import RawRenderer
from regact.env.server import EnvServer
from regact.env.session import EnvSession
from regact.orchestration.env_transport import serve_env
from regact.testing.fakes import FakeNativeEnv

pytestmark = pytest.mark.integration


def _server() -> EnvServer:
    server = EnvServer()
    server.register(
        "g",
        EnvSession(
            make_native=lambda: FakeNativeEnv(goal=3),
            key="g",
            renderer=RawRenderer(),
            lifecycle=MultiInstancePolicy(),
        ),
    )
    return server


async def test_in_process_transport_drives_the_env() -> None:
    async with serve_env(_server(), "g", in_process=True) as conn:
        obs = conn.client.reset()
        assert obs.available_actions == [0, 1]
        conn.client.step(1)
        assert conn.client.action_count == 1


async def test_real_uvicorn_transport_binds_and_drives() -> None:
    async with serve_env(_server(), "g", in_process=False) as conn:
        assert conn.base_url.startswith("http://127.0.0.1:")
        assert not conn.base_url.endswith(":0")  # a real ephemeral port was bound
        conn.client.reset()
        for _ in range(3):
            conn.client.step(1)
        assert conn.client.is_done is True
        assert conn.client.last_reward == 1.0


async def test_a_resumed_server_keeps_its_port_when_free() -> None:
    async with serve_env(_server(), "g", in_process=False) as first:
        port = int(first.base_url.rsplit(":", 1)[1])
        # Taken: the server falls back to another port instead of failing.
        async with serve_env(_server(), "g", in_process=False, port=port) as busy:
            assert busy.base_url != first.base_url
    async with serve_env(_server(), "g", in_process=False, port=port) as again:
        assert again.base_url == first.base_url
        assert again.client.reset().available_actions == [0, 1]


def test_a_resumed_agent_is_told_when_the_server_address_changed() -> None:
    from regact.orchestration.task import _address_notice

    assert "from http://127.0.0.1:41000 to http://127.0.0.1:41007" in _address_notice(41000, 41007)
    assert _address_notice(41000, 41000) == _address_notice(None, 41007) == ""


def test_the_server_does_not_list_its_routes() -> None:
    from fastapi.testclient import TestClient

    http = TestClient(_server().app)
    for path in ("/openapi.json", "/docs", "/redoc"):
        assert http.get(path).status_code == 404, path
