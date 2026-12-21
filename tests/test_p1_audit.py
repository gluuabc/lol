import pytest
from types import SimpleNamespace
import numpy as np
from draftatlas.p1_audit import legal_pool, hybrid, paired_summary


def test_legal_pool():
    assert legal_pool(["a","b","c","d"], ["a"], {"b"}) == ["c","d"]


def test_hybrid_bans_only_see_legal_prefix():
    draft = SimpleNamespace(steps=[(0,"ban"),(1,"ban")], champs=list("abcde"),
                            locked={"e"}, patch="1", teams=["x","y"], players=[[],[]])
    class History:
        def features(self, patch, teams, players, first, prefix, bans, pool):
            assert prefix == ["a"]
            assert pool == ["b","c","d"]
            return [[1],[2],[3]]
    class Model:
        def predict_proba(self, x):
            return np.array([[.9,.1],[.8,.2],[.7,.3]])
    a = list("abcd")
    b = list("adcb")
    args = (Model(), History(), {}, "blue", 1, 42)
    assert hybrid(draft, a[:1], *args) == hybrid(draft, b[:1], *args)
    assert [r["champion_id"] for r in hybrid(draft, a[:1], *args)] == list("dcb")


def test_paired_summary():
    rows = [dict(id=("s","g",0), kind="ban", before=6, after=1),
            dict(id=("s","g",1), kind="pick", before=1, after=6)]
    assert paired_summary(rows)["overall"]["top5"]["delta_pp"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        paired_summary(rows + rows)
