"""Out-of-time binary-probability diagnostics (no raw match data stored)."""

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def calibration_report(outcomes, probabilities, *, bins=10):
    """Return Brier, log loss, ECE and reliability-bin summaries.

    Only use on held-out predictions. Empty reliability bins are omitted.
    """
    y = np.asarray(outcomes, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Expected nonempty aligned one-dimensional arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected finite outcomes and probabilities")
    if not np.isin(y, [0.0, 1.0]).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary outcomes and probabilities in [0, 1]")
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
    reliability = []
    ece = 0.0
    for i in range(bins):
        mask = indices == i
        if not mask.any():
            continue
        count = int(mask.sum())
        predicted = float(p[mask].mean())
        observed = float(y[mask].mean())
        ece += count / len(y) * abs(observed - predicted)
        reliability.append(dict(lower=float(edges[i]), upper=float(edges[i + 1]),
                                n=count, predicted=predicted, observed=observed))
    return dict(n=len(y),
                brier=float(brier_score_loss(y, p)),
                log_loss=float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
                ece=float(ece), calibration_bins=reliability)
