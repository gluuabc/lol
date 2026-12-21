"""Synthetic checks for the automatic shortlist and time-split evaluation."""
import pandas as pd
import pytest

from draftatlas.coach import demo, evaluate, recommend


@pytest.fixture
def history(tables):
    teams, players = [], []
    for i in range(260):
        group = tables["team_game"].iloc[:2].copy()
        people = tables["player_game"].loc[
            tables["player_game"].game_key.eq(group.game_key.iloc[0])].copy()
        for df in (group, people):
            df["game_key"] = df["series_id"] = str(i)
            df["game_number"] = 1
            df["started_at"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i)
            df["won"] = df.side.eq("blue") == bool(i % 2)
        index = people.index[people.side.eq("red")][-1]
        old = people.at[index, "champion_id"]
        new = f"choice{i % 3}" if i < 259 else "future"
        people.loc[index, ["champion_id", "role", "role_verified"]] = [new, "TOP", True]
        group["champion_ids"] = group.champion_ids.map(lambda cs: [new if c == old else c for c in cs])
        players.append(people)
        teams.append(group)
    return pd.concat(teams, ignore_index=True), pd.concat(players, ignore_index=True)


def test_demo_and_role_filter(history):
    state = demo(*history)["request"]
    state["bans"] = ["choice1"]
    result = recommend(*history, **state, role="TOP")
    choices = {r["champion_id"] for r in result["recommendations"]}
    assert choices and choices <= {"choice0", "choice2"}
    with pytest.raises(ValueError, match="verified"):
        recommend(*history, **state, role="MID")
    with pytest.raises(ValueError, match="Unseen patch"):
        recommend(*history, **dict(state, patch="unknown"))


def test_evaluate(history):
    report = evaluate(*history)
    assert report["scored_games"] == 156
    assert len(report["folds"]) == 4
    for metrics in report["overall"].values():
        assert 0 <= metrics["brier"] <= 1 and metrics["log_loss"] > 0
