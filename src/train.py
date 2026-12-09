"""Train a transformer classifier per fold (GroupKFold by prompt_id) and save OOF.

Usage:
    python -m src.train --config configs/exp002_deberta_v3_base.yaml --folds 0,1,2,3,4
    python -m src.train --config ... --folds 0,2,4   # on GPU 0, and 1,3 on GPU 1 in parallel
    python -m src.train --config ... --assemble      # merge per-fold OOF -> oof_probs.npy + CV

Layout of <out>/<exp_id>/:
    fold{k}/            checkpoint (full model or LoRA adapter) + tokenizer + train_config.json
    oof_fold{k}.npy     val logits of fold k, rows in val_idx_fold{k}.npy order
    oof_logits.npy      [n_train, 18] assembled (after --assemble)
    oof_probs.npy       softmax of the above
    folds.csv           id, prompt_id, label, fold (for reproducibility)
    cv.json             CV scores
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .config import ROOT
from .data import load_train_with_folds
from .metrics import report


def load_cfg(path: str, overrides: list[str] | None = None) -> dict:
    d = yaml.safe_load(Path(path).read_text())
    for o in overrides or []:  # --set key=value (value parsed as YAML)
        k, v = o.split("=", 1)
        d[k] = yaml.safe_load(v)
    return d


def assemble(exp_dir: Path, df) -> dict:
    from .models.transformer_cls import softmax_np
    oof = np.full((len(df), 18), np.nan, dtype=np.float32)
    done = []
    for f in sorted(df.fold.unique()):
        p, i = exp_dir / f"oof_fold{f}.npy", exp_dir / f"val_idx_fold{f}.npy"
        if p.exists() and i.exists():
            oof[np.load(i)] = np.load(p)
            done.append(int(f))
    mask = ~np.isnan(oof).any(1)
    print(f"folds found: {done}  rows covered: {mask.sum()}/{len(df)}")
    np.save(exp_dir / "oof_logits.npy", oof)
    probs = softmax_np(np.nan_to_num(oof))
    probs[~mask] = np.nan
    np.save(exp_dir / "oof_probs.npy", probs)
    res = {"folds": done, **report(df.label.values[mask], probs[mask], exp_dir.name)}
    from .postprocess import hungarian_assign, to_logp
    pid = df.prompt_id.astype("category").cat.codes.values
    hp = hungarian_assign(to_logp(probs[mask]), pid[mask])
    res["ba_hungarian_oracle"] = report(df.label.values[mask], hp, exp_dir.name + " +hungarian(oracle)")["ba"]
    (exp_dir / "cv.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. --set epochs=1 lr=1e-5")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train rows per fold")
    args = ap.parse_args()

    raw = load_cfg(args.config, args.set)
    df = load_train_with_folds(args.data_dir, n_folds=raw.get("n_folds", 5))
    exp_dir = Path(args.out) / raw["exp_id"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    df[["id", "prompt_id", "label", "fold"]].to_csv(exp_dir / "folds.csv", index=False)
    if args.assemble:
        assemble(exp_dir, df)
        return

    from .models.transformer_cls import TrainConfig, train_fold
    cfg = TrainConfig.from_dict(raw)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    for f in [int(x) for x in args.folds.split(",") if x != ""]:
        tr, va = df[df.fold != f], df[df.fold == f]
        if args.limit:
            tr, va = tr.head(args.limit), va.head(max(args.limit // 4, 18))
        logf = open(exp_dir / f"train_fold{f}.log", "a")

        def log(m, f=f):
            line = f"[{cfg.exp_id} fold{f}] {m}"
            print(line, flush=True)
            logf.write(line + "\n"); logf.flush()

        log(f"train={len(tr)} val={len(va)} model={cfg.model_name}")
        vl = train_fold(cfg, tr.text.values, tr.label.values, va.text.values, va.label.values,
                        exp_dir / f"fold{f}", log=log)
        np.save(exp_dir / f"oof_fold{f}.npy", vl)
        np.save(exp_dir / f"val_idx_fold{f}.npy", va.index.values)
        from sklearn.metrics import balanced_accuracy_score
        log(f"done. best val BA={balanced_accuracy_score(va.label.values, vl.argmax(1)):.4f}")
        logf.close()


if __name__ == "__main__":
    main()
