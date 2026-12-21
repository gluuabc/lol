import pandas as pd
import pytest
from draftatlas import full_draft, series_plan
from test_full_draft import example
from test_series_plan import Fake, history

@pytest.mark.parametrize("step", [0, 6, 12, 19])
def test_draft_suffix_invariance(step):
    prefix = [str(i) for i in range(step)]
    suffix = [str(i) for i in range(step, 20)]
    a = example("blue")
    b = example("blue")
    # Two possible observed streams; only actions before the decision are exposed.
    stream_a = prefix + suffix
    stream_b = prefix + list(reversed(suffix))
    assert a.recommend(stream_a[:step], samples=2, seed=42) == b.recommend(
        stream_b[:step], samples=2, seed=42)

def test_replay_never_passes_future_actions(monkeypatch):
    seen = []
    class Spy:
        def __init__(self, model, **kwargs):
            self.index = {str(i): i for i in range(20)}
        def recommend(self, actions, **kwargs):
            seen.append(tuple(actions))
            actor, kind = full_draft.schedule("blue")[len(actions)]
            return dict(side=full_draft.SIDES[actor], action=kind, recommendations=[])
    monkeypatch.setattr(full_draft, "Draft", Spy)
    roster = pd.DataFrame([dict(game_key="g", side=s, team_id=t, patch="1", player_id=str(i))
        for s,t in [("blue","a"),("red","b")] for i in range(5)])
    actions = pd.DataFrame([dict(game_key="g", game_number=1, action_order=i,
        champion_id=str(i), team_id=["a","b"][actor], action_type=kind)
        for i,(actor,kind) in enumerate(full_draft.schedule("blue"))])
    full_draft.replay_actions(None, roster, actions, 1)
    assert seen == [tuple(str(j) for j in range(i)) for i in range(20)]

def test_bo5_recommendation_uses_only_completed_history():
    kwargs = dict(blue_team="a", red_team="b", first="blue", patch="1",
                  blue_players=list("abcde"), red_players=list("fghij"))
    games = history(2)
    a, b = Fake(), Fake()
    p = series_plan.Planner(a, (a,a), games[:1], **kwargs)
    q = series_plan.Planner(b, (b,b), [games[0], dict(games[1], winner="a")][:1], **kwargs)
    assert p.recommend([], samples=2, seed=42) == q.recommend([], samples=2, seed=42)
