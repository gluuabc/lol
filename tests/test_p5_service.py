from unittest.mock import patch
import pytest
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from draftatlas import board_api
from draftatlas.p4_coach import cluster_interval


def test_coach_http_modes():
    client = TestClient(board_api.app)
    body = dict(match="demo",first="blue",actions=[])
    with patch.object(board_api,"tables"), patch.object(board_api.p5_service,"plan") as plan:
        plan.return_value = {"recommendations":[]}
        assert client.post("/api/coach",json=body).status_code == 200
        assert plan.call_args.args[0].mode == "candidate"
        for mode in ("prediction","strategy"):
            assert client.post("/api/coach",json=dict(body,mode=mode)).status_code == 200
            assert plan.call_args.args[0].mode == mode
        assert client.post("/api/coach",json=dict(body,mode="bad")).status_code == 422
    html = client.get("/").text
    assert 'id="coachMode"' in html
    assert 'data-mode="api"' in html


def test_cluster_interval_constant_gain():
    rows = [dict(id=(str(i),"g",0),kind="pick",before=6,ranks={"candidate":1}) for i in range(3)]
    result = cluster_interval(rows,"candidate",draws=100)
    assert result["ci95_pp"] == [100.,100.]
    assert result["excludes_zero"]
