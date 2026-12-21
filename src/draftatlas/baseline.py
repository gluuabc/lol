"""Expanding, series-grouped logistic baseline with an overlap purge."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from .config import RULES
from .io import put


def oriented(teams):
    cols = ["game_key", "team_id", "champion_ids", "won", "series_id", "started_at", "patch"]
    blue = teams.loc[teams.side.eq("blue"), cols]
    red = teams.loc[teams.side.eq("red"), cols[:3]]
    return blue.merge(red, on="game_key", suffixes=("_blue", "_red"), validate="one_to_one")


def features(row):
    values = {f"champion={champion}": 1 for champion in row.champion_ids_blue}
    values.update({f"champion={champion}": -1 for champion in row.champion_ids_red})
    values.update({f"team={row.team_id_blue}": 1, f"team={row.team_id_red}": -1,
                   f"patch={row.patch}": 1})
    return values


def splits(games):
    series = games.groupby("series_id").started_at.agg(first="min", last="max").reset_index()
    series = series.sort_values(["first", "series_id"]).reset_index(drop=True)
    boundaries = []
    for fraction in (.40, .55, .70, .85):
        index = int(len(series) * fraction)
        boundaries.append(series.at[index, "first"] if index < len(series) else pd.NaT)
    boundaries.append(pd.NaT)
    for fold, (start, end) in enumerate(zip(boundaries, boundaries[1:]), 1):
        evaluation = series.loc[series["first"].ge(start)]
        if pd.notna(end):
            evaluation = evaluation.loc[evaluation["first"].lt(end)]
        if evaluation.empty:
            continue
        test = games.loc[games.series_id.isin(evaluation.series_id)]
        candidates = series.loc[series["first"].lt(start)]
        train_series = candidates.loc[candidates["last"].lt(test.started_at.min() - pd.Timedelta(hours=6))]
        train = games.loc[games.series_id.isin(train_series.series_id)]
        yield fold, train, test, len(candidates) - len(train_series)


def liblinear_input(matrix):
    # This solver requires int32 CSR indices even with the latest SciPy.
    matrix = csr_matrix(matrix)
    matrix.indices = matrix.indices.astype(np.int32, copy=False)
    matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
    return matrix


def fit(teams):
    games = oriented(teams)
    rows = {r.game_key: features(r) for r in games.itertuples()}
    oof = games[["game_key", "series_id", "started_at", "won"]].rename(columns={"won": "blue_win"})
    oof = oof.set_index("game_key")
    oof["p_blue"] = np.nan
    oof["p_constant"] = np.nan
    oof["fold"] = pd.Series(pd.NA, index=oof.index, dtype="Int64")
    folds = []
    for fold, train, test, purged in splits(games):
        oof.loc[test.game_key, "fold"] = fold
        info = {"fold": fold, "train_games": len(train), "test_games": len(test),
                "train_series": train.series_id.nunique(), "test_series": test.series_id.nunique(),
                "purged_series": purged, "train_end": train.started_at.max(), "test_start": test.started_at.min(),
                "test_end": test.started_at.max(), "unseen_categories": 0, "status": "BLOCKED"}
        if len(train) >= 100 and train.won.nunique() == 2:
            vector = DictVectorizer(sparse=True)
            x_train = vector.fit_transform([rows[k] for k in train.game_key])
            test_rows = [rows[k] for k in test.game_key]
            info["unseen_categories"] = len(set().union(*test_rows) - set(vector.vocabulary_))
            model = LogisticRegression(l1_ratio=0, solver="liblinear", max_iter=2000,
                                       random_state=RULES["random_seed"])
            model.fit(liblinear_input(x_train), train.won)
            oof.loc[test.game_key, "p_blue"] = model.predict_proba(liblinear_input(vector.transform(test_rows)))[:, 1]
            oof.loc[test.game_key, "p_constant"] = train.won.mean()
            info["status"] = "PASS"
        folds.append(info)
    oof["p_red"] = 1 - oof.p_blue
    oof = oof.reset_index().sort_values("game_key")
    scored = oof.dropna(subset=["p_blue"])
    diagnostics = {"scored_games": len(scored), "total_games": len(oof),
                   "coverage": len(scored) / len(oof) if len(oof) else None,
                   "model": "LogisticRegression(C=1 [default],l1_ratio=0,solver=liblinear,max_iter=2000,random_state=42)"}
    if len(scored):
        for label, column in (("model", "p_blue"), ("constant", "p_constant")):
            diagnostics[f"{label}_brier"] = brier_score_loss(scored.blue_win, scored[column])
            diagnostics[f"{label}_log_loss"] = log_loss(scored.blue_win, scored[column], labels=[False, True])
    return oof, pd.DataFrame(folds).convert_dtypes(), diagnostics


def run(output, teams):
    oof, folds, diagnostics = fit(teams)
    put(output / "processed/baseline_oof.parquet", oof)
    put(output / "processed/baseline_folds.parquet", folds)
    put(output / "reports/baseline_diagnostics.json", diagnostics)
    return oof, diagnostics
