from types import SimpleNamespace

import numpy as np
import pytest

from draftatlas.series_plan import Planner, previous, series_value, schedule


def test_first_to_three():
    assert series_value([.5]*5, 0, 0) == .5
    assert series_value([.5]*3, 2, 0) == .875
    assert series_value([.5]*3, 0, 2) == .125
    assert series_value([.6], 2, 2) == .6
    # A smaller immediate chance can preserve stronger future picks.
    p = np.array([[.7, .6], [.3, .7], [.3, .7]])
    assert series_value(p, 1, 1).argmax() == 1
    with pytest.raises(ValueError):
        series_value([], 3, 0)


def history(n):
    return [dict(teams=["a", "b"][::(-1)**i], first="blue",
                 actions=[str(20*i+j) for j in range(20)], winner="ab"[i%2]) for i in range(n)]


def test_locks_follow_identity():
    games = history(2)
    score, locks, bans = previous(["b","a"], games)
    assert score["a"] == score["b"] == 1
    assert len(locks) == 20 and "0" not in locks and "6" in locks
    assert bans["b","20"] == 1
    with pytest.raises(ValueError):
        previous(["a","b"], games+[games[0]])


class Fake:
    def __init__(self):
        self.h = self.win = self.history = self.choice = self
        self.total = {str(i):1 for i in range(105)}
        self.names = {}

    def features(self, *args):
        if len(args) == 1:
            game = args[0]
            champs = set(game["blue"].values()) | set(game["red"].values())
            assert len(champs) == 10
            return 0
        return [[0] for _ in args[-1]] if len(args) == 7 else [0]

    def decision_function(self, x):
        return np.zeros(len(x))

    def predict(self, x):
        return np.full(len(x), .6)


def test_all_steps_and_decider():
    model = Fake()
    for n in (0,4):
        plan = Planner(model, (model, model), history(n), blue_team="a", red_team="b", first="red",
                       patch="1", blue_players=list("abcde"), red_players=list("fghij"))
        for i in range(20):
            r = plan.recommend([str(80+j) for j in range(i)], samples=2)
            for item in r["recommendations"]:
                assert item["champion_id"] not in plan.d.locked
                assert 0 <= item["series_win"] <= 1
                if n == 4:
                    assert item["series_win"] == item["game_win"]


def test_uncertain_gain_keeps_the_incumbent(monkeypatch):
    model = Fake()
    planner = Planner(model, (model, model), [], blue_team="a", red_team="b", first="blue",
                      patch="1", blue_players=list("abcde"), red_players=list("fghij"))
    def simulated(prefix, options, samples, seed):
        paths = np.full((5, len(options), samples), .5)
        # Candidate two has a large but unreliable continuation gain.
        paths[1,1] = [.1, .99]
        if seed == 2:
            paths[1,2] = [.75, .75]
        return paths
    monkeypatch.setattr(planner, "simulate", simulated)
    weak = planner.recommend([], samples=2, seed=1)["recommendations"]
    assert weak[0]["single_rank"] == 1 and weak[1]["series_win"] > weak[0]["series_win"]
    strong = planner.recommend([], samples=2, seed=2)["recommendations"]
    assert strong[0]["promote"] and strong[0]["single_rank"] == 3
