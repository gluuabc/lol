"""Local-only HTTP integration smoke test, using legal recommended actions."""
import json
from time import perf_counter
import numpy as np
from fastapi.testclient import TestClient
from . import board_api, p5_service
from .full_draft import schedule


def main():
    client = TestClient(board_api.app)
    _, times = board_api.tables()
    sid = str(times.index[-1])
    p5_service.prepare.cache_clear()
    report = {}
    for mode in ("candidate", "prediction", "strategy"):
        prefix, durations = [], []
        for i, (actor, kind) in enumerate(schedule("blue")):
            start = perf_counter()
            response = client.post("/api/coach", json=dict(match=sid, first="blue",
                actions=prefix, mode=mode, samples=8))
            durations.append((perf_counter()-start)*1000)
            response.raise_for_status()
            result = response.json()
            assert result["action"] == kind and result["side"] == ("blue","red")[actor]
            rows = result["recommendations"]
            ids = [r["champion_id"] for r in rows]
            assert ids and len(ids)==len(set(ids)) and not set(ids)&set(prefix)
            for r in rows:
                c = r["score_components"]
                if c["behavior"] is not None:
                    assert np.isclose(c["ranking_score"],c["behavior"]+c["denial"]+c["win"])
            prefix.append(ids[0])
        report[mode] = dict(steps=len(prefix), first_ms=durations[0],
            subsequent_median_ms=float(np.median(durations[1:])),
            subsequent_p95_ms=float(np.quantile(durations[1:],.95)))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
