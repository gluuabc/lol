import pandas as pd
from draftatlas import dual_pick


def test_choice_examples_do_not_see_final_lineup(monkeypatch):
    start = pd.Timestamp("2026-01-01", tz="UTC")
    history = [(f"p{i}", "a" if i < 5 else "b", "1", str(i))
               for i in range(10)]
    more = [(f"p{i}", "a" if i < 5 else "b", "1", str(i+10))
            for i in range(10)]
    target = [("p0", "a", "1", "0"), ("p1", "a", "1", "1")]
    calls = []

    def features(self, player, team, patch, allies, enemies, c):
        calls.append((player, tuple(allies), tuple(enemies), c))
        return [0.]

    monkeypatch.setattr(dual_pick.Tendencies, "features", features)
    def examples(game):
        calls.clear()
        monkeypatch.setattr(dual_pick, "series_games", lambda _: iter([
            (start, start, [history, more]),
            (start + pd.Timedelta(days=1), start + pd.Timedelta(days=1), [game]),
        ]))
        dual_pick.choice_examples(None)
        return [r for r in calls if r[0] == "p0"]

    before = examples(target)
    after = examples([target[0], ("p1", "a", "1", "2")])
    assert len(before) == 13
    assert before == after
    assert all(not a and not e for _, a, e, _ in before)
    assert before[0][-1] == "0"
