from types import SimpleNamespace
import numpy as np
import pandas as pd
from draftatlas.p2_audit import release, strategic


def test_release_strict_boundary():
    class History:
        def __init__(self):
            self.seen = []
        def add_roster(self, roster):
            self.seen.append(roster)
        def observe(self, *game):
            self.seen.append(game)
    h = History()
    end = pd.Timestamp("2025-01-01T00:00:00Z")
    pending = [(end, "roster", [("game",)])]
    assert release(h, pending, end + pd.Timedelta(hours=6)) == pending
    assert not h.seen
    assert release(h, pending, end + pd.Timedelta(hours=6, seconds=1)) == []
    assert h.seen == ["roster", ("game",)]


def test_strategic_ban_uses_legal_candidates_and_win():
    champs = [str(i).zfill(2) for i in range(30)]
    class Draft:
        steps = [(0, "ban"), (1, "ban")]
        locked = {"29"}
        patch = "1"
        teams = ["a","b"]
        players = [[],[]]
        index = {c:i for i,c in enumerate(champs)}
        def affinity(self, *args):
            return np.zeros((5,30))
        def rollout(self, picks, scores, mask, step, order, samples, seed):
            assert not mask[0] and not mask[29]
            assert all(mask[j] for j in order)
            return np.linspace(0,1,len(order))
    draft = Draft()
    draft.champs = champs
    class History:
        def features(self, patch, teams, players, first, prefix, bans, pool):
            assert prefix == ["00"]
            assert "00" not in pool and "29" not in pool
            return [[0] for _ in pool]
    class Ban:
        def predict_proba(self, x):
            return np.full((len(x),2), .5)
    rows = strategic(draft, ["00"], Ban(), History(), {}, "blue", 2, 42)
    assert len(rows) == 5
    assert rows[0]["projected_win"] == 1
    assert all(r["champion_id"] not in {"00","29"} for r in rows)
