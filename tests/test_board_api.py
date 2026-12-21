"""Run with pytest after installing fastapi, uvicorn and httpx."""
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from draftatlas import board_api as api

client = TestClient(api.app)


def test_local_mode():
    assert 'data-mode="api"' in client.get("/").text


def test_plan():
    body = dict(match="demo", first="red", actions=["X"], samples=16)
    with patch.object(api, "prepare") as prepare, patch.object(api, "Planner") as planner:
        model = prepare.return_value = (planner.model, None, {})
        model[0].win.history.names = {"X": "Example"}
        planner.return_value.recommend.return_value = {"action": "ban"}
        assert client.post("/api/plan", json=body).json() == {"action": "ban"}
        planner.return_value.recommend.assert_called_once_with(["X"], samples=16)
        for invalid in (dict(actions=["Y"]), dict(actions=["X"]*20), dict(samples=129)):
            assert client.post("/api/plan", json={**body, **invalid}).status_code == 422
