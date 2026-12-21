from types import SimpleNamespace

import pandas as pd

from draftatlas.replay import score, summary


def test_real_action_order_and_no_answer_injection():
    roster = pd.DataFrame([dict(team_id=str(i // 5), side="blue" if i < 5 else "red",
                                player_id=f"p{i}", champion_id=str(i), patch="p") for i in range(10)])
    actions = pd.DataFrame([dict(series_id="s", game_number=1, action_order=i,
                                action_type="ban" if i < 10 else "pick",
                                champion_id=str((i+10) % 20), team_id=str((i-10)//5))
                            for i in range(20)]).iloc[::-1]
    def predict(**state):
        assert state["red"]["p9"] is None
        assert len(state["bans"]) == 10
        assert set(state["candidates"]) == {"9", "21"}
        return dict(recommendations=[dict(champion_id="21", patch_games=1, player_games=2),
                                     dict(champion_id="9", patch_games=1, player_games=0)])
    from collections import Counter
    model = SimpleNamespace(history=SimpleNamespace(n=Counter(), names={str(i) for i in range(22)}),
                            recommend=predict)
    result = score(model, roster, actions, {"20"})
    report = summary([result])
    assert result["wide"] == 2
    assert result["shortlist"] is None
    assert report["games"] == 1 and report["shortlist"]["top5"] == 0
    assert report["patch"]["top3"] == 1
