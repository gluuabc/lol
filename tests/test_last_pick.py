"""Synthetic outcomes make the direction and magnitude of the ranking testable."""
import json
import math
import sys

import pandas as pd
import pytest

from draftatlas.last_pick import LastPick, main

CUTOFF = "2026-01-01T00:00:00Z"


def draft(side):
    return dict(blue_team="b", red_team="r", patch="16.1",
                blue={f"b{i}": str(i) if i < 4 or side == "red" else None for i in range(5)},
                red={f"r{i}": str(i) if i < 9 or side == "blue" else None for i in range(5, 10)},
                bans=["12"], candidates=["0", "10", "10", "11", "12"])


def training(side):
    state = draft(side)
    teams, players = [], []
    for i in range(120):
        for color in ("blue", "red"):
            champ = "10" if i % 2 else "11"
            roster = {p: c or champ for p, c in state[color].items()}
            team = state[color + "_team"]
            teams.append(dict(game_key=str(i), series_id=str(i // 2), side=color, team_id=team,
                              won=(color == side) == bool(i % 2), champion_ids=sorted(roster.values()),
                              started_at=pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i),
                              patch=state["patch"]))
            players.extend(dict(game_key=str(i), team_id=team, player_id=p, champion_id=c)
                           for p, c in roster.items())
    return pd.DataFrame(teams), pd.DataFrame(players)


@pytest.mark.parametrize("side", ["blue", "red"])
def test_rank_and_explain(side):
    model = LastPick(*training(side), as_of=CUTOFF)
    state = draft(side)
    result = model.recommend(**state)
    assert result["side"] == side
    first, second = result["recommendations"]
    assert [first["champion_id"], second["champion_id"]] == ["10", "11"]
    assert first["player_games"] == 60
    assert first["win_probability"] > .5 > second["win_probability"]
    def logit(r):
        p = r["win_probability"]
        return math.log(p / (1 - p))
    assert logit(first) - logit(second) == pytest.approx(
        sum(first["log_odds_terms"].values()) - sum(second["log_odds_terms"].values()))
    assert model.recommend(**dict(state, candidates=["10"]))["recommendations"] == [first]
    assert model.recommend(**state, top_k=1)["recommendations"] == [first]
    assert model.recommend(**dict(state, candidates=["99"]))["recommendations"][0]["low_support"]
    for changes in [dict(candidates=["0", "12"]), dict(bans=["1"]), dict(top_k=0),
                    dict(red={**state["red"], "r5": None}), dict(blue_team="r")]:
        with pytest.raises(ValueError):
            model.recommend(**dict(state, **changes))


def test_series_exclusion_and_cutoff():
    teams, players = training("red")
    teams.loc[teams.game_key.eq("119"), "started_at"] = pd.Timestamp(CUTOFF)
    model = LastPick(teams, players, as_of=CUTOFF, series_id="0")
    assert model.games == 116
    assert model.counts["10"] == 58
    with pytest.raises(ValueError):
        LastPick(teams, players, as_of="2025-01-10T00:00:00Z")


def test_cli(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "processed"
    folder.mkdir()
    for name, df in zip(("team_game", "player_game"), training("red")):
        df.to_parquet(folder / f"{name}.parquet")
    request = tmp_path / "input.json"
    request.write_text(json.dumps(dict(draft("red"), as_of=CUTOFF)))
    monkeypatch.setattr(sys, "argv", ["last_pick", str(tmp_path), str(request)])
    main()
    assert json.loads(capsys.readouterr().out)["recommendations"][0]["champion_id"] == "10"
