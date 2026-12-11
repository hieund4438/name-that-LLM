"""TF-IDF + stylometric LogisticRegression. CPU only, ~1 min; runs inside the submit notebook.

Gives OOF probabilities (same folds as the deep models) and test probabilities, so it can be
blended with the fine-tuned models in src.ensemble.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import N_CLASSES
from ..features import style_features


class TfidfStyleModel:
    def __init__(self, C: float = 10.0, style_weight: float = 0.5, use_style: bool = True):
        self.C, self.style_weight, self.use_style = C, style_weight, use_style

    def _x(self, texts, fit: bool):
        if fit:
            self.v_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2,
                                          sublinear_tf=True, lowercase=False)
            self.v_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            parts = [self.v_char.fit_transform(texts), self.v_word.fit_transform(texts)]
        else:
            parts = [self.v_char.transform(texts), self.v_word.transform(texts)]
        if self.use_style:
            s = style_features(texts).values
            if fit:
                self.scaler = StandardScaler().fit(s)
            s = np.clip(self.scaler.transform(s), -5, 5) * self.style_weight
            parts.append(csr_matrix(s))
        return hstack(parts).tocsr()

    def fit(self, texts, y):
        X = self._x(list(texts), fit=True)
        self.clf = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        p = self.clf.predict_proba(self._x(list(texts), fit=False))
        out = np.zeros((p.shape[0], N_CLASSES), dtype=np.float32)
        out[:, self.clf.classes_] = p
        return out


def run_oof_and_test(train_df, test_texts=None, **kw):
    """Return (oof_probs [n_train,18], test_probs [n_test,18] or None)."""
    oof = np.zeros((len(train_df), N_CLASSES), dtype=np.float32)
    for f in sorted(train_df["fold"].unique()):
        tr, va = train_df[train_df.fold != f], train_df[train_df.fold == f]
        m = TfidfStyleModel(**kw).fit(tr.text, tr.label.values)
        oof[va.index] = m.predict_proba(va.text)
    test = None
    if test_texts is not None:
        test = TfidfStyleModel(**kw).fit(train_df.text, train_df.label.values).predict_proba(test_texts)
    return oof, test
