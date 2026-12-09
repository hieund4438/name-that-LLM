"""Inference of trained fold checkpoints on test texts.

Usage:
    python -m src.predict --exp-dir /kaggle/input/<train-output>/models/exp002 \
        --out /kaggle/working/preds --folds 0,2,4 [--base-model /kaggle/input/qwen-3/...]
    python -m src.predict --exp-dir ... --out ... --combine   # average folds -> test_probs.npy
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from .data import load_test


def available_folds(exp_dir: Path) -> list[int]:
    return sorted(int(p.name[4:]) for p in exp_dir.glob("fold*") if p.is_dir() and p.name[4:].isdigit())


def predict_folds(exp_dir: Path, out_dir: Path, texts, folds=None, base_model: str | None = None,
                  overrides: dict | None = None):
    import torch
    from .models.transformer_cls import TrainConfig, load_trained, predict_logits
    raw = yaml.safe_load((exp_dir / "config.yaml").read_text())
    raw.update(overrides or {})
    cfg = TrainConfig.from_dict(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in folds if folds is not None else available_folds(exp_dir):
        t0 = time.time()
        model, tok = load_trained(exp_dir / f"fold{f}", cfg, base_model_dir=base_model)
        lg = predict_logits(model, tok, list(texts), cfg)
        np.save(out_dir / f"test_logits_fold{f}.npy", lg)
        print(f"[{cfg.exp_id}] fold{f}: {len(texts)} rows in {time.time() - t0:.0f}s", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def combine(out_dir: Path) -> np.ndarray:
    """Mean of per-fold softmax probabilities."""
    from .models.transformer_cls import softmax_np
    files = sorted(out_dir.glob("test_logits_fold*.npy"))
    if not files:
        raise FileNotFoundError(f"no test_logits_fold*.npy in {out_dir}")
    probs = np.mean([softmax_np(np.load(f)) for f in files], axis=0).astype(np.float32)
    np.save(out_dir / "test_probs.npy", probs)
    print(f"combined {len(files)} folds -> {out_dir / 'test_probs.npy'} {probs.shape}")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="")
    ap.add_argument("--base-model", default=None, help="local base model dir for LoRA checkpoints")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--eval-batch-size", type=int, default=0)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.combine:
        combine(out)
        return
    folds = [int(x) for x in a.folds.split(",")] if a.folds else None
    ov = {"eval_batch_size": a.eval_batch_size} if a.eval_batch_size else {}
    predict_folds(Path(a.exp_dir), out, load_test(a.data_dir).text.values, folds, a.base_model, ov)


if __name__ == "__main__":
    main()
