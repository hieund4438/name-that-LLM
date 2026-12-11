"""Blend OOF probabilities of several models, then choose post-processing on CV.

Every source is (name, oof_probs [n_train,18], test_probs [n_test,18]). Steps:
1. Blend weights: minimise OOF log-loss of a weighted mean of log-probs (geometric blend).
2. Class bias: tuned on OOF, scored cross-fitted (tune on 4 folds, apply to the 5th).
3. Hungarian per prompt group: scored on OOF with clustered groups (as on test).
The variant with best cross-fitted BA is used for the test prediction.

CLI (local, after copying OOF files):
    python -m src.ensemble --oof models/exp002/oof_probs.npy models/exp003/oof_probs.npy
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .metrics import balanced_accuracy
from .postprocess import cluster_by_prompt, hungarian_assign, to_logp, tune_class_bias


def blend_logp(logps: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    z = sum(wi * lp for wi, lp in zip(w, logps))
    return log_softmax(z, axis=1)


def fit_weights(logps: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    if len(logps) == 1:
        return np.ones(1)

    def nll(a):
        w = np.exp(a)
        return -blend_logp(logps, w)[np.arange(len(y)), y].mean()

    res = minimize(nll, np.zeros(len(logps)), method="Nelder-Mead", options={"maxiter": 400})
    return np.exp(res.x)


def oof_groups(train_df) -> np.ndarray:
    """Clustered prompt groups on train, computed per fold (mimics an unseen test set)."""
    g = np.zeros(len(train_df), dtype=int)
    for f in sorted(train_df.fold.unique()):
        m = (train_df.fold == f).values
        g[m] = cluster_by_prompt(train_df.text[m]) + 100000 * int(f)
    return g


def crossfit_bias(logp, y, folds):
    out = np.zeros_like(logp)
    for f in np.unique(folds):
        m = folds == f
        out[m] = logp[m] + tune_class_bias(logp[~m], y[~m], n_iter=2)
    return out


def choose_and_predict(sources, train_df, test_texts, use_bias=None, use_hungarian=None, verbose=True):
    """sources: list of (name, oof_probs, test_probs). Returns (test_pred_ids, info dict)."""
    y, folds = train_df.label.values, train_df.fold.values
    oof_lp = [to_logp(s[1]) for s in sources]
    w = fit_weights(oof_lp, y)
    lp = blend_logp(oof_lp, w)
    groups = oof_groups(train_df)
    lp_b = crossfit_bias(lp, y, folds)
    scores = {
        "argmax": balanced_accuracy(y, lp.argmax(1)),
        "bias": balanced_accuracy(y, lp_b.argmax(1)),
        "hungarian": balanced_accuracy(y, hungarian_assign(lp, groups)),
        "bias+hungarian": balanced_accuracy(y, hungarian_assign(lp_b, groups)),
    }
    for (name, oof_p, _), wi in zip(sources, w):
        if verbose:
            print(f"  weight {name}: {wi:.3f}   single BA={balanced_accuracy(y, oof_p.argmax(1)):.4f}")
    if verbose:
        print("  OOF BA by post-processing (bias cross-fitted, groups clustered):",
              {k: round(v, 4) for k, v in scores.items()})
    if use_bias is None or use_hungarian is None:
        best = max(scores, key=scores.get)
        use_bias, use_hungarian = "bias" in best, "hungarian" in best
    tlp = blend_logp([to_logp(s[2]) for s in sources], w)
    if use_bias:
        tlp = tlp + tune_class_bias(lp, y)
    pred = hungarian_assign(tlp, cluster_by_prompt(test_texts)) if use_hungarian else tlp.argmax(1)
    info = {"weights": dict(zip([s[0] for s in sources], map(float, w))), "oof_scores": scores,
            "use_bias": bool(use_bias), "use_hungarian": bool(use_hungarian)}
    if verbose:
        print("  chosen:", {k: info[k] for k in ("use_bias", "use_hungarian")})
    return pred, info


def main():
    from .data import load_train_with_folds
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    df = load_train_with_folds(a.data_dir)
    srcs = [(p, np.load(p), np.load(p)) for p in a.oof]  # test = oof just to run the code path
    _, info = choose_and_predict(srcs, df, df.text.values)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
