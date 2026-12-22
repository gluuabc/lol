"""Win-probability calibration on the holdout window. Reports stay local under STL_OUTPUT_DIR.

For each held series, ContextPick (the lineup win model behind DualPick.win, default
groups and C=0.05, unchanged) is built with as_of = series start, so it sees only
series whose last game started before start - 6h, never the series itself. Each game
of the series gives one row: p = blue win probability from the real final lineups,
y = blue won. The constant baseline is the blue win rate of that model's own
training games.

Brier, log loss and fixed-width ECE come from calibration.calibration_report
(unchanged). This module adds equal-count (quantile) reliability bins, the Brier
skill score against the constant baseline, AUC, and series-cluster bootstrap
intervals. Post-draft probabilities only; in-draft projected_win is not calibrated.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .calibration import calibration_report
from .config import Paths
from .context_pick import ContextPick, records
from .holdout_eval import check_split, held_window
from .io import parquet


def quantile_bins(p, bins):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    return edges, np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1)


def reliability(y, p, index, bins):
    rows, ece = [], 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            gap = y[mask].mean() - p[mask].mean()
            ece += mask.mean() * abs(gap)
            rows.append(dict(bin=b, n=int(mask.sum()), predicted=float(p[mask].mean()), observed=float(y[mask].mean())))
    return rows, float(ece)


def metrics(y, p, base, index, bins):
    brier, ref = brier_score_loss(y, p), brier_score_loss(y, base)
    rows, ece = reliability(y, p, index, bins)
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    return dict(brier=float(brier), brier_constant=float(ref), brier_skill=float(1 - brier / ref),
                auc=float(auc), ece_quantile=ece), rows


def bootstrap(frame, index, bins, draws, seed):
    """Resample whole series; quantile edges stay fixed at the full-sample values."""
    groups = [g.index.to_numpy() for _, g in frame.groupby("series_id")]
    y, p, base = frame.y.to_numpy(), frame.p.to_numpy(), frame.base.to_numpy()
    rng = np.random.default_rng(seed)
    stats, observed = {k: [] for k in ("brier", "brier_skill", "auc", "ece_quantile")}, [[] for _ in range(bins)]
    for _ in range(draws):
        take = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        m, rows = metrics(y[take], p[take], base[take], index[take], bins)
        for k in stats:
            stats[k].append(m[k])
        for r in rows:
            observed[r["bin"]].append(r["observed"])
    ci = lambda v: [float(x) for x in np.nanquantile(v, [.025, .975])]
    return {k: ci(v) for k, v in stats.items()}, [ci(v) if v else None for v in observed]


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    x = [r["predicted"] for r in rows]
    yv = [r["observed"] for r in rows]
    err = [[r["observed"] - r["ci95"][0] for r in rows], [r["ci95"][1] - r["observed"] for r in rows]]
    ax.errorbar(x, yv, yerr=err, fmt="o-", capsize=3, label="Equal-count bins, 95% series bootstrap")
    lo = min(x + [r["ci95"][0] for r in rows]) - .05
    hi = max(x + [r["ci95"][1] for r in rows]) + .05
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Mean predicted blue win probability",
           ylabel="Observed blue win rate", title="Holdout win-probability reliability")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-start", required=True, help="UTC, inclusive")
    p.add_argument("--test-end", required=True, help="UTC, exclusive")
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if min(a.bins, a.draws) < 2:
        p.error("Need at least two bins and two draws")
    paths = Paths.load()
    teams, players = parquet(paths.output, "team_game"), parquet(paths.output, "player_game")
    held = held_window(players, pd.Timestamp(a.test_start, tz="UTC"), pd.Timestamp(a.test_end, tz="UTC"))
    check_split(players, held)

    rows, skipped = [], {}
    for n, (sid, start) in enumerate(held.items(), 1):
        try:
            games = list(records(teams.loc[teams.series_id == sid], players))
        except ValueError as exc:
            skipped.setdefault(str(exc), []).append(str(sid))
            continue
        if not games:
            skipped.setdefault("no_clean_games", []).append(str(sid))
            continue
        model = ContextPick(teams, players, as_of=start, series_id=sid)
        base = float(np.mean([won for _, won in model.rows]))
        probs = model.predict([model.history.features(g) for g in games])
        rows += [dict(series_id=str(sid), time=str(g["time"]), p=float(q), y=int(g["won"]), base=base,
                      training_games=len(model.rows)) for g, q in zip(games, probs)]
        print(f"Series {n}/{len(held)} {sid}: {len(games)} games", flush=True)

    frame = pd.DataFrame(rows)
    y, prob, base = frame.y.to_numpy(), frame.p.to_numpy(), frame.base.to_numpy()
    edges, index = quantile_bins(prob, a.bins)
    point, bins = metrics(y, prob, base, index, a.bins)
    intervals, observed = bootstrap(frame, index, a.bins, a.draws, a.seed)
    for r in bins:
        r["ci95"] = observed[r["bin"]]
    fixed = calibration_report(y, prob)
    result = dict(
        settings=vars(a),
        window=dict(series_in_window=len(held), series_scored=int(frame.series_id.nunique()), games=len(frame),
                    blue_win_rate=float(y.mean()), mean_prediction=float(prob.mean()),
                    prediction_range=[float(prob.min()), float(prob.max())],
                    constant_baseline_range=[float(base.min()), float(base.max())]),
        skipped={k: dict(count=len(v), series=v) for k, v in skipped.items()},
        metrics=dict(point | dict(log_loss=fixed["log_loss"], ece_fixed10=fixed["ece"]),
                     ci95_series_bootstrap=intervals),
        quantile_edges=[float(e) for e in edges], reliability_quantile=bins,
        reliability_fixed10=fixed["calibration_bins"],
        notes=["One row per game, blue perspective; model as_of = series start (6h embargo, own series excluded).",
               "Constant baseline = blue win rate in each model's training games.",
               "The win model's C=0.05 may have been chosen on baseline.splits folds that cover this window.",
               "About 85 games per bin: only large miscalibration is detectable."])
    out = paths.output / "reports" / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=2))
    frame.to_json(out / "calibration_predictions.json", orient="records")
    plot(bins, out / "calibration_reliability.png")
    print(json.dumps({k: result[k] for k in ("window", "skipped", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
