"""Competition metric and diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .config import LABELS, org_of


def balanced_accuracy(y_true, y_pred) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def org_accuracy(y_true, y_pred) -> float:
    """Share of rows where the predicted model is from the right organisation."""
    return float(np.mean([org_of(LABELS[a]) == org_of(LABELS[b]) for a, b in zip(y_true, y_pred)]))


def per_class_recall(y_true, y_pred) -> pd.Series:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return pd.Series({LABELS[c]: float((y_pred[y_true == c] == c).mean()) for c in np.unique(y_true)})


def report(y_true, probs_or_pred, name: str = "") -> dict:
    p = np.asarray(probs_or_pred)
    pred = p.argmax(1) if p.ndim == 2 else p
    out = {"ba": balanced_accuracy(y_true, pred), "org_acc": org_accuracy(y_true, pred)}
    print(f"[{name}] BA={out['ba']:.4f}  org_acc={out['org_acc']:.4f}")
    return out
