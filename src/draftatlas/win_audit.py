"""Run out-of-time win model calibration locally with authorized data.

PYTHONPATH=src python -m draftatlas.win_audit
Writes ignored files under STL_OUTPUT_DIR/reports/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Paths
from .context_pick import evaluate
from .io import parquet


def main():
    paths = Paths.load()
    teams = parquet(paths.output, "team_game")
    players = parquet(paths.output, "player_game")
    metrics = evaluate(teams, players)
    folder = paths.output / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "win_calibration.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", label="Perfect calibration", color="gray")
    for name, result in metrics.items():
        b = result["calibration_bins"]
        ax.plot([x["predicted"] for x in b],
                [x["observed"] for x in b], marker="o", label=name)
    ax.set(xlabel="Predicted blue win probability",
           ylabel="Observed blue win frequency",
           xlim=(0, 1), ylim=(0, 1),
           title="Out-of-time win probability calibration")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(folder / "win_calibration.png", dpi=160)
    plt.close(fig)
    print(json.dumps({k: {m: v[m] for m in ("n", "brier", "log_loss", "ece")}
                      for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
