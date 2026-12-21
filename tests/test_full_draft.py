
import numpy as np
import pytest

from draftatlas.full_draft import Draft, report


class Fake:
    def __init__(self):
        self.total = {str(i): 1 for i in range(25)}
        self.h = self.choice = self.win = self.history = self
        self.names = {}
        self.calls = 0

    def features(self, *args):
        if len(args) == 1:
            game = args[0]
            blue, red = game["blue"], game["red"]
            assert len(blue) == len(red) == 5
            assert len(set(blue.values()) | set(red.values())) == 10
            self.calls += 1
            return {}
        return [float(args[-1]) / 10]

    def decision_function(self, x):
        return np.asarray(x).ravel()

    def predict(self, rows):
        return np.full(len(rows), .65)


def example(first):
    return Draft(Fake(), patch="1", blue_team="a", red_team="b",
                 blue_players=list("abcde"), red_players=list("fghij"),
                 first=first, prior_picks=["24"])


@pytest.mark.parametrize("first", ["blue", "red"])
def test_full_sequence(first):
    draft = example(first)
    actions = []
    for i in range(20):
        r = draft.recommend(actions, samples=2)
        assert r["action"] == ("ban" if i < 6 or 12 <= i < 16 else "pick")
        assert (r["side"] == first) == ("01010101100110101001"[i] == "0")
        rows = r["recommendations"]
        assert len(rows) == 5
        assert all(x["projected_win"] == pytest.approx(.65 if r["side"] == "blue" else .35) for x in rows)
        assert not ({x["champion_id"] for x in rows} & set(actions + ["24"]))
        actions.append(rows[0]["champion_id"])
    assert draft.model.calls > 0
    with pytest.raises(ValueError):
        draft.recommend(actions)


def test_prefix_and_seed():
    draft = example("red")
    prefix = [str(i) for i in range(6)] + ["99"]
    assert draft.recommend(prefix) == draft.recommend(prefix)
    for invalid in [["2", "2"], ["24"]]:
        with pytest.raises(ValueError):
            draft.recommend(invalid)


def test_report_includes_misses():
    stats = report([(1, 11, False, 1), (7, 3, True, 1)])
    assert stats["overall"]["n"] == 2
    assert stats["ban"]["top5"] == 0
    assert stats["pick"]["top3"] == 1
