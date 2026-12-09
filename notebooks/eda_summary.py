# Usage: python notebooks/eda_summary.py data/raw
import sys, re, pandas as pd, numpy as np
d = sys.argv[1]
tr = pd.read_csv(f"{d}/train.csv"); te = pd.read_csv(f"{d}/test.csv"); ss = pd.read_parquet(f"{d}/sample_submission.parquet")
print(tr.shape, te.shape, ss.shape); print(tr.columns.tolist(), te.columns.tolist(), ss.columns.tolist())
print(tr.isna().sum().to_dict(), tr.id.is_unique)
print(te.head(3).to_string()[:600]); print(ss.head(3))
print("n_models", tr.model.nunique(), "n_prompts", tr.prompt_id.nunique())
print(tr.model.value_counts().to_string())
pp = tr.groupby("prompt_id").size(); print("per prompt", pp.describe().to_dict())
dup = tr.groupby(["prompt_id","model"]).size(); print("pairs>1", (dup>1).sum(), "max", dup.max())
mc = tr.groupby("prompt_id").model.nunique(); print("models/prompt", mc.value_counts().sort_index().to_dict())
tr["chars"]=tr.text.str.len(); tr["words"]=tr.text.str.split().str.len()
print("chars", tr.chars.describe().round(0).to_dict())
f = pd.DataFrame({
 "chars_med": tr.groupby("model").chars.median(),
 "words_med": tr.groupby("model").words.median(),
 "md_head%": tr.groupby("model").text.apply(lambda s: s.str.contains(r"(?m)^#{1,6} ").mean()*100),
 "bold%": tr.groupby("model").text.apply(lambda s: s.str.contains(r"\*\*").mean()*100),
 "bullet%": tr.groupby("model").text.apply(lambda s: s.str.contains(r"(?m)^\s*[-*] ").mean()*100),
 "emdash/1k": tr.groupby("model").apply(lambda g: g.text.str.count("—").sum()/g.chars.sum()*1000),
 "nonascii%": tr.groupby("model").text.apply(lambda s: s.apply(lambda t: any(ord(c)>127 for c in t)).mean()*100),
}).round(1).sort_values("chars_med"); print(f.to_string())
print("test chars", te.text.str.len().describe().round(0).to_dict() if "text" in te else None)
print(tr.sample(2, random_state=0)[["prompt_id","model","text"]].assign(text=lambda x: x.text.str[:300]).to_string())
