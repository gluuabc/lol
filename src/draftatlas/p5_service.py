"""Local single-game coach; legacy BO5 planner remains separate."""
from functools import lru_cache
from time import perf_counter
import pandas as pd
from . import replay, ban_model
from .dual_pick import DualPick, past
from .full_draft import Draft, SIDES
from .p3_audit import fit_ordered
from .p4_coach import recommend
from .series_plan import previous


@lru_cache(maxsize=2)
def prepare(sid):
    p = replay.players
    times = p.groupby("series_id").started_at.min().sort_values(kind="stable")
    if sid not in times:
        raise ValueError("Unknown match")
    cutoff = times[sid]
    train = past(p, cutoff-pd.Timedelta(hours=6), sid)
    ids = train.groupby("series_id").started_at.min().sort_values().tail(80).index
    frames = {}
    for key in ids:
        f = ban_model.load_feed(key)
        if f is not None and set(f.game_key) == set(train.loc[train.series_id==key,"game_key"]):
            frames[key] = f
    if not frames:
        raise ValueError("No complete training feeds")
    choices = [fit_ordered(train, frames, phase=i) for i in (None,0,1)]
    ban, history, advance = ban_model.walk(train,pd.concat(list(frames.values())),list(frames),set())
    advance(cutoff)
    models = [DualPick(replay.teams,p,as_of=cutoff,series_id=sid,choice=c) for c in choices]
    g = p.loc[p.series_id.eq(sid)&p.game_number.eq(1)]
    state = dict(patch=g.patch.iloc[0])
    for side in SIDES:
        a = g.loc[g.side.eq(side)]
        state[side+"_team"] = a.team_id.iloc[0]
        state[side+"_players"] = a.player_id.tolist()
    return models,ban,history,state


def plan(req):
    start = perf_counter()
    models,ban,history,state = prepare(req.match)
    teams = [state[s+"_team"] for s in SIDES]
    games = [g.model_dump() for g in req.previous_games]
    score,locks,bans = previous(teams,games)
    if 3 in score.values():
        raise ValueError("Series complete")
    if req.first not in SIDES:
        raise ValueError("Invalid first side")
    if any(c not in models[0].h.total for c in req.actions+[c for g in games for c in g["actions"]]):
        raise ValueError("Unknown champion")
    kwargs = dict(state,first=req.first,prior_picks=locks)
    unified = Draft(models[0],**kwargs)
    phased = Draft(models[1+int(len(req.actions)>=16)],**kwargs)
    result = recommend(unified,phased,req.actions,ban,history,bans,req.first,
                       req.samples,42+len(req.actions),mode=req.mode)
    for row in result["recommendations"]:
        c = row["champion_id"]
        row["name"] = models[0].win.history.names.get(c,c)
        row["game_win"] = row.get("projected_win")
        row["series_win"] = None
        if "behavior_score" in row:
            row["reasons"].append(f"Behavior {row['behavior_score']:+.3f}; denial {row['denial_contribution']:+.3f}; win {row['win_contribution']:+.3f}")
        row["score_components"] = {"ranking_score":row["score"],
            "behavior":row.get("behavior_score"),
            "denial":row.get("denial_contribution"),
            "win":row.get("win_contribution"),
            "opponent_demand_proxy":row.get("denial_proxy"),
            "simulated_win":row.get("projected_win")}
    result["elapsed_ms"] = round((perf_counter()-start)*1000,2)
    result["training_protocol"] = "per-match historical refit; P4 audit uses frozen window coefficients"
    return result
