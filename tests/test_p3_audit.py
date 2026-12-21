import numpy as np
import pytest
from draftatlas.full_draft import assign, schedule
from draftatlas.p3_audit import strategic


class Draft:
    champs = [str(i).zfill(2) for i in range(40)]
    index = {c:i for i,c in enumerate(champs)}
    locked = {"39"}
    steps = schedule("blue")
    def affinity(self, side, own, enemy):
        scores = np.zeros((5,40))
        if side == 1:
            scores[:, 10] = 8
        if side == 0 and "07" in enemy:
            scores[:, 11] = 8
        return scores
    def rollout(self, picks, scores, mask, step, order, samples, seed):
        assert all(mask[j] for j in order)
        return np.array([.9 if j == 12 else .5 for j in order])


def test_denial_pick_and_prediction():
    d = Draft()
    prefix = ["00","01","02","03","04","05"]
    args = (d, prefix, None, None, {}, "blue", 2, 42)
    pred = strategic(*args, mode="prediction")
    strat = strategic(*args, win_weight=0)
    assert strat[0]["champion_id"] == "10"
    assert pred[0]["champion_id"] != "10"
    assert pred[0]["projected_win"] is None
    assert all(r["champion_id"] not in prefix+["39"] for r in strat)


def test_counter_context():
    d = Draft()
    prefix = ["00","01","02","03","04","05","06","07","08","09"]
    rows = strategic(d,prefix,None,None,{},"blue",2,42,mode="prediction")
    assert rows[0]["champion_id"] == "11"


def test_flex_reassignment():
    scores = np.array([[9,10],[8,0],[0,0],[0,0],[0,0]])
    assert assign(scores,[0]) == {0:0}
    assert assign(scores,[0,1]) == {0:1,1:0}


def test_order_and_invalid_prefix():
    for first in ("blue","red"):
        steps = schedule(first)
        assert [k for _,k in steps] == ["ban"]*6+["pick"]*6+["ban"]*4+["pick"]*4
        assert steps[0][0] == int(first=="red")
        assert all(sum(s==t and k=="pick" for s,k in steps)==5 for t in (0,1))
    with pytest.raises(ValueError):
        strategic(Draft(),["00","00"],None,None,{},"blue",2,42)
