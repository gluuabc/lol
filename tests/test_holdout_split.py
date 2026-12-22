import pandas as pd
import pytest

from draftatlas import holdout_eval as he
from draftatlas.config import Paths
from draftatlas.p3_audit import release

START = pd.Timestamp("2025-07-15", tz="UTC")
END = pd.Timestamp("2025-09-29", tz="UTC")
GAP = pd.Timedelta(hours=6)


def series(sid, first, hours=(0, 1, 2)):
    first = pd.Timestamp(first, tz="UTC")
    return [{"series_id": sid, "game_key": f"{sid}|{i + 1}", "started_at": first + pd.Timedelta(hours=h)}
            for i, h in enumerate(hours)]


@pytest.fixture
def players():
    rows = [
        *series("early", "2025-07-01"),
        *series("just_before", "2025-07-14 18:00"),            # last game 20:00, before the 21:00 cut
        *series("straddle", "2025-07-14 18:00", (0, 1, 4)),     # last game 22:00, after the cut
        *series("h1", "2025-07-15 03:00"),                      # held.min(); cut = 07-14 21:00
        *series("h2", "2025-07-15 11:00"),                      # h1 ends 05:00, exactly h2 start - 6h
        *series("h3", "2025-08-10"),
        *series("last_in", "2025-09-28 23:00"),
        *series("end_excluded", "2025-09-29"),
    ]
    for day in range(60):
        rows += series(f"dev{day}", pd.Timestamp("2026-08-01") + pd.Timedelta(days=day))
    return pd.DataFrame(rows)


def ends(frame):
    return frame.groupby("series_id").started_at.max()


def test_window_bounds(players):
    held = he.held_window(players, START, END)
    assert list(held.index) == ["h1", "h2", "h3", "last_in"]


# Assertion 1, frozen layer: behaviour models only see series finished before the first held start - 6h.
def test_frozen_training_ends_before_window(players):
    held = he.held_window(players, START, END)
    train = he.frozen_train(players, held)
    assert (ends(train) < held.min() - GAP).all()
    assert {"early", "just_before"} <= set(train.series_id)
    assert "straddle" not in set(train.series_id)


# Assertion 1, per-series layer: each held series only sees series finished before its own start - 6h.
def test_series_history_respects_own_cutoff(players):
    held = he.held_window(players, START, END)
    for sid in held.index:
        history = he.series_history(players, held, sid)
        assert (ends(history) < held[sid] - GAP).all(), sid
    assert "h1" not in set(he.series_history(players, held, "h2").series_id)  # ends exactly at the cut
    assert "h1" in set(he.series_history(players, held, "h3").series_id)      # rolling history is allowed


# Assertion 2: the holdout window never touches the latest-50 development series.
def test_window_disjoint_from_development(players):
    held = he.held_window(players, START, END)
    dev = he.development_window(players, 50)
    assert len(dev) == 50
    assert not set(held.index) & set(dev.index)
    he.check_split(players, held, 50)
    late = he.held_window(players, pd.Timestamp("2026-09-01", tz="UTC"), pd.Timestamp("2027-01-01", tz="UTC"))
    with pytest.raises(ValueError, match="overlaps"):
        he.check_split(players, late, 50)
    with pytest.raises(ValueError, match="Empty"):
        he.check_split(players, late.iloc[:0], 50)


# Assertion 3: no held series id reaches frozen training, and no held series ever sees itself.
def test_held_ids_absent_from_training(players):
    held = he.held_window(players, START, END)
    assert not set(he.frozen_train(players, held).series_id) & set(held.index)
    for sid in held.index:
        assert sid not in set(he.series_history(players, held, sid).series_id)


# Assertion 3 for the rolling history object: release() only publishes a held series after its end + 6h.
def test_release_publishes_after_gap(players):
    class History:
        def __init__(self):
            self.rosters, self.games = [], []

        def add_roster(self, roster):
            self.rosters.append(roster)

        def observe(self, *game):
            self.games.append(game)

    held = he.held_window(players, START, END)
    history, pending = History(), []
    for sid in held.index:
        pending = release(history, pending, held[sid])
        assert sid not in history.rosters
        assert all(ends(players).loc[r] < held[sid] - GAP for r in history.rosters)
        pending.append((ends(players).loc[sid], sid, [(sid,)]))
    assert history.rosters == ["h1", "h2", "h3"]


@pytest.mark.real_data
def test_real_window_is_clean():
    path = Paths.load().output / "processed/player_game.parquet"
    if not path.is_file():
        pytest.skip("Run the real cleaning pipeline first")
    players = pd.read_parquet(path, columns=["series_id", "game_key", "started_at"])
    held = he.held_window(players, START, END)
    he.check_split(players, held, 50)
    train = he.frozen_train(players, held)
    assert (ends(train) < held.min() - GAP).all()
    assert not set(train.series_id) & set(held.index)
