"""Stylometric features (punctuation, lexical and rhythm statistics).

All texts are single-paragraph prose, so formatting cues are useless; what is left is
punctuation habits (em-dash, curly quotes, semicolons), word choice and sentence rhythm.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z']+")

# Characters / tokens whose rate (per 1k chars) is a feature.
CHAR_RATES = {
    "emdash": "—", "endash": "–", "hyphen": "-", "rsquo": "’", "ldquo": "“",
    "rdquo": "”", "squote": "'", "dquote": '"', "semicolon": ";", "colon": ":", "comma": ",",
    "paren": "(", "excl": "!", "question": "?", "ellipsis": "…", "digit": None,
}
FUNCTION_WORDS = [
    "the", "a", "an", "and", "but", "or", "yet", "so", "of", "in", "on", "at", "to", "for", "with",
    "as", "by", "from", "into", "through", "between", "is", "was", "are", "were", "be", "been", "it",
    "this", "that", "these", "those", "which", "who", "whose", "not", "no", "only", "even", "still",
    "just", "like", "than", "then", "when", "where", "while", "until", "because", "though",
    "itself", "each", "every", "something", "nothing", "perhaps", "almost", "quietly",
]


def _one(text: str) -> dict:
    n = max(len(text), 1)
    words = _WORD.findall(text)
    lw = [w.lower() for w in words]
    nw = max(len(words), 1)
    sents = [s for s in _SENT_SPLIT.split(text.strip()) if s]
    slen = np.array([len(_WORD.findall(s)) for s in sents]) if sents else np.array([0])
    f = {
        "n_chars": np.log1p(len(text)),
        "n_words": np.log1p(len(words)),
        "n_sents": np.log1p(len(sents)),
        "sent_len_mean": slen.mean(),
        "sent_len_std": slen.std(),
        "sent_len_max": slen.max(),
        "word_len_mean": np.mean([len(w) for w in words]) if words else 0.0,
        "ttr": len(set(lw)) / nw,
        "cap_ratio": sum(w[0].isupper() for w in words) / nw,
        "nonascii_rate": 1000 * sum(ord(c) > 127 for c in text) / n,
    }
    for k, ch in CHAR_RATES.items():
        cnt = sum(c.isdigit() for c in text) if ch is None else text.count(ch)
        f[f"rate_{k}"] = 1000 * cnt / n
    counts = pd.Series(lw).value_counts() if lw else pd.Series(dtype=int)
    for w in FUNCTION_WORDS:
        f[f"fw_{w}"] = 100 * counts.get(w, 0) / nw
    return f


def style_features(texts) -> pd.DataFrame:
    return pd.DataFrame([_one(t) for t in texts]).astype("float32")
