"""Load competition data and build prompt-grouped folds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATA_CANDIDATES, LABEL2ID, LABELS, N_FOLDS, SEED


def find_data_dir(explicit: str | Path | None = None) -> Path:
    """Return the first folder that holds train.csv (explicit path wins)."""
    cands = [Path(explicit)] if explicit else []
    cands += list(DATA_CANDIDATES)
    # Kaggle sometimes mounts competitions under a different slug; search /kaggle/input.
    kin = Path("/kaggle/input")
    if kin.exists():
        cands += sorted(p.parent for p in kin.glob("**/train.csv") if "name-that-llm" in str(p).lower())
    for c in cands:
        if (c / "train.csv").exists():
            return c
    raise FileNotFoundError(f"train.csv not found in any of: {[str(c) for c in cands]}")


def load_train(data_dir: str | Path | None = None) -> pd.DataFrame:
    d = find_data_dir(data_dir)
    df = pd.read_csv(d / "train.csv")
    unknown = set(df["model"]) - set(LABELS)
    if unknown:
        raise ValueError(f"train.csv has labels not in config.LABELS: {unknown}")
    df["label"] = df["model"].map(LABEL2ID).astype(int)
    return df.reset_index(drop=True)


def load_test(data_dir: str | Path | None = None) -> pd.DataFrame:
    d = find_data_dir(data_dir)
    return pd.read_csv(d / "test.csv").reset_index(drop=True)


def make_folds(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold id per row. Every prompt lives in exactly one fold (test prompts are unseen)."""
    folds = np.full(len(df), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(sgkf.split(df, df["label"], df["prompt_id"])):
        folds[va] = f
    assert (folds >= 0).all()
    return folds


def load_train_with_folds(data_dir=None, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    df = load_train(data_dir)
    df["fold"] = make_folds(df, n_folds, seed)
    return df
