"""Experimental coach API; callers supply cutoff-safe fitted models."""
import numpy as np
from .p3_audit import strategic
from .full_draft import SIDES


def recommend(unified, phased, prefix, ban, history, series_bans, first,
              samples=8, seed=42, *, mode="strategy"):
    if mode not in ("prediction", "strategy", "candidate"):
        raise ValueError("Unknown mode")
    if not 0 <= len(prefix) < 20 or samples < 1:
        raise ValueError("Invalid draft or sample count")
    actor, kind = unified.steps[len(prefix)]
    if unified.steps != phased.steps or unified.champs != phased.champs:
        raise ValueError("Inconsistent draft models")
    draft = unified if mode == "candidate" and kind == "ban" else phased
    ranking = "prediction" if mode == "prediction" or (mode == "candidate" and kind == "pick") else "strategy"
    rows = strategic(draft, prefix, ban, history, series_bans, first, samples, seed, mode=ranking)
    for row in rows:
        reasons = ["Legal candidate at current BP step"]
        if ranking == "prediction":
            reasons.append("Historical behavior ranking")
        else:
            if row.get("denial_proxy", 0) > 0:
                reasons.append("Opponent demand proxy contributes to ranking")
            if row.get("projected_win") is not None:
                reasons.append("Simulated final lineup win estimate")
        row["reasons"] = reasons
        row["fallback"] = "denial_proxy" not in row
    return dict(mode=mode, ranking=ranking, step=len(prefix)+1,
                side=SIDES[actor], action=kind, recommendations=rows)


def cluster_interval(rows, variant, kind="overall", draws=5000, seed=42):
    """Paired series-cluster bootstrap, decision-weighted Top-5 difference."""
    groups = {}
    for row in rows:
        if kind != "overall" and row["kind"] != kind:
            continue
        counts = groups.setdefault(row["id"][0], [0,0])
        counts[0] += int(row["ranks"][variant] <= 5) - int(row["before"] <= 5)
        counts[1] += 1
    if len(groups) < 2 or draws < 1:
        raise ValueError("Need at least two series and positive draws")
    values = np.array(list(groups.values()))
    rng = np.random.default_rng(seed)
    totals = values[rng.integers(len(values), size=(draws,len(values)))].sum(axis=1)
    delta = 100*totals[:,0]/totals[:,1]
    lo, hi = np.quantile(delta,[.025,.975])
    return dict(series=len(groups), delta_pp=float(100*values[:,0].sum()/values[:,1].sum()),
                ci95_pp=[float(lo),float(hi)], excludes_zero=bool(lo>0 or hi<0),
                method="paired series bootstrap; unadjusted exploratory interval")
