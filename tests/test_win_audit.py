"""Regression checks for time embargo and held-out probability diagnostics."""

import pandas as pd
import pytest

from draftatlas import baseline
from draftatlas.calibration import calibration_report
from draftatlas.context_pick import ContextPick
from test_context_pick import example
from test_last_pick import CUTOFF


def test_calibration_perfect_probabilities():
    report = calibration_report([0, 1], [0, 1])
    assert report["n"] == 2
    assert report["brier"] == 0
    assert report["ece"] == 0
    assert len(report["calibration_bins"]) == 2


def test_calibration_overconfident():
    report = calibration_report([0, 1], [0.9, 0.1], bins=2)
    assert report["brier"] == pytest.approx(0.81)
    assert report["ece"] == pytest.approx(0.9)


def test_calibration_rejects_bad_inputs():
    with pytest.raises(ValueError):
        calibration_report([0, 1], [0.2])
    with pytest.raises(ValueError):
        calibration_report([0, 1], [0.2, 1.1])


def test_context_asof_excludes_six_hour_window():
    teams, players = example("blue")
    # The final series has a game starting within six hours of the cutoff.
    near = teams.game_key.isin(["118", "119"])
    teams.loc[near, "started_at"] = pd.Timestamp(CUTOFF) - pd.Timedelta(hours=2)
    model = ContextPick(teams, players, as_of=CUTOFF)
    assert len(model.rows) == 118


def test_baseline_split_purges_recent_series():
    # One game per series, with a near-boundary series at the first fold.
    base = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for i in range(20):
        rows.append(dict(game_key=str(i), series_id=str(i),
                         started_at=base + pd.Timedelta(hours=i * 12)))
    games = pd.DataFrame(rows)
    # First evaluation boundary is series 8 (40%); add a series
    # beginning 2h before it, which must not enter the training fold.
    games.loc[games.series_id == "7", "started_at"] = (
        games.loc[games.series_id == "8", "started_at"].iloc[0]
        - pd.Timedelta(hours=2))
    _, train, test, purged = next(baseline.splits(games))
    assert "7" not in set(train.series_id)
    assert "7" not in set(test.series_id)
    assert purged >= 1
