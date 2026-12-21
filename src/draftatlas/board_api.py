"""Local team API. From the repo root, install project dependencies plus
fastapi and uvicorn. Set STL_DATA_DIR and STL_OUTPUT_DIR as in README.
Run PYTHONPATH=src OMP_NUM_THREADS=1 python -m draftatlas.board_api
Open http://127.0.0.1:8790 or /docs. Only trusted local use.
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from . import p5_service
from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from threadpoolctl import threadpool_limits

from . import ban_model, replay
from .dual_pick import DualPick, past
from .series_plan import Planner

app = FastAPI(title="DraftAtlas BO5", version="6")
lock = Lock()


class Game(BaseModel):
    teams: list[str] = Field(min_length=2, max_length=2)
    winner: str
    first: str
    actions: list[str] = Field(min_length=20, max_length=20)


class Request(BaseModel):
    match: str
    first: str
    actions: list[str] = Field(max_length=19)
    previous_games: list[Game] = Field(default_factory=list, max_length=4)
    samples: int = Field(default=8, ge=2, le=128)


class CoachRequest(Request):
    mode: Literal["candidate", "prediction", "strategy"] = "candidate"


@app.post("/api/coach")
def coach(req: CoachRequest):
    try:
        with lock, threadpool_limits(limits=1):
            tables()
            return p5_service.plan(req)
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Missing local history") from exc


@app.get("/", response_class=HTMLResponse)
def board():
    return Path(__file__).with_name("board.html").read_text(encoding="utf8").replace(
        'data-mode="demo"', 'data-mode="api"', 1)


@lru_cache(maxsize=1)
def tables():
    replay.init()
    p = replay.players
    return p, p.groupby("series_id").started_at.min().sort_values(kind="stable")


@app.get("/api/matches")
def matches():
    p, times = tables()
    result = []
    for sid in reversed(times.index[100:]):
        g = p.loc[p.series_id.eq(sid) & p.game_number.eq(1)]
        if len(g) != 10:
            continue
        teams = []
        for side in ("blue", "red"):
            a = g.loc[g.side.eq(side)].sort_values("player_id")
            teams.append(dict(id=a.team_id.iloc[0], name=a.team_name.iloc[0],
                              players=a.player_name.fillna("—").tolist()))
        result.append(dict(id=sid, teams=teams, patch=g.patch.iloc[0], date=str(times[sid].date())))
    return result


@lru_cache(maxsize=2)
def prepare(sid):
    p, times = tables()
    if sid not in times:
        raise ValueError("Unknown match")
    cutoff = times[sid]
    training = past(p, cutoff-pd.Timedelta(hours=6), sid)
    ids = times[times.index.isin(training.series_id)].tail(80).index
    feeds = {k: ban_model.load_feed(k) for k in ids}
    good = [k for k in ids if feeds[k] is not None]
    if not good:
        raise ValueError("No complete historical draft feeds")
    clf, history, advance = ban_model.walk(p, pd.concat([feeds[k] for k in good]), good, set())
    advance(cutoff)
    model = DualPick(replay.teams, p, as_of=cutoff, series_id=sid)
    g = p.loc[p.series_id.eq(sid) & p.game_number.eq(1)]
    state = dict(patch=g.patch.iloc[0])
    for side in ("blue", "red"):
        a = g.loc[g.side.eq(side)]
        state[side+"_team"] = a.team_id.iloc[0]
        state[side+"_players"] = a.player_id.tolist()
    return model, (clf, history), state


@app.get("/api/pool/{sid}")
def pool(sid: str):
    p, times = tables()
    if sid not in times:
        raise HTTPException(404, "Unknown match")
    hist = past(p, times[sid]-pd.Timedelta(hours=6), sid)
    return (hist.dropna(subset=["champion_name"]).sort_values("started_at")
            .drop_duplicates("champion_id", keep="last").set_index("champion_id").champion_name.to_dict())


@app.post("/api/plan")
def plan(req: Request):
    try:
        with lock, threadpool_limits(limits=1):
            model, ban, state = prepare(req.match)
            previous = [g.model_dump() for g in req.previous_games]
            available = set(model.win.history.names)
            if any(c not in available for c in req.actions + [c for g in previous for c in g["actions"]]):
                raise ValueError("Unknown champion in draft")
            planner = Planner(model, ban, previous, first=req.first, **state)
            return planner.recommend(req.actions, samples=req.samples)
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Missing history. Check STL_DATA_DIR and the preceding 80 feeds.") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8790)
