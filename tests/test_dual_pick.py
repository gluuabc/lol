"""No external feeds needed."""
import numpy as np
import pandas as pd
import pytest

from draftatlas.dual_pick import DualPick, fit_choice, past, ranks, summary
from test_last_pick import CUTOFF, draft, training


class EqualChoice:
    def decision_function(self, x):
        return np.zeros(len(x))


@pytest.mark.parametrize("side", ["blue", "red"])
def test_two_heads_and_exclusions(side):
    teams, players = training(side)
    meta = teams.drop_duplicates("game_key")[["game_key", "started_at", "series_id", "patch"]]
    players = players.merge(meta, on="game_key")
    players["champion_name"] = players.champion_id
    model = DualPick(teams, players, as_of=CUTOFF, series_id="0", choice=EqualChoice())
    state = draft(side)
    result = model.recommend(**state)
    assert result["training_games"] == 118
    assert result["side"] == side
    a, b = result["recommendations"]
    assert a["champion_id"] == "10"
    assert a["choice_share"] == b["choice_share"] == .5
    assert a["dual_score"] > b["dual_score"]
    filtered = model.recommend(**state, prior_picks=["10"])
    assert [r["champion_id"] for r in filtered["recommendations"]] == ["11"]


def test_fit_and_series_cutoff():
    rows = [dict(game_key=str(i), series_id=str(i // 2), team_id=str(j // 5),
                 player_id=str(j), patch="1", champion_id=str(j + 10 * (i % 3)),
                 started_at=pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i))
            for i in range(20) for j in range(10)]
    players = past(pd.DataFrame(rows), pd.Timestamp("2025-01-20", tz="UTC"))
    assert players.series_id.nunique() == 9
    assert np.isfinite(fit_choice(players).coef_).all()


def test_ranks_keep_shortlist_misses():
    row = dict(champion_id="x", choice_share=1., dual_score=1., win_probability=.5,
               player_games=0, patch_games=1)
    result = summary([ranks([row], "x"), ranks([row], "y")])
    assert result["games"] == 2
    assert result["dual"]["top3"] == 1
    assert result["dual_short"]["top5"] == 0
