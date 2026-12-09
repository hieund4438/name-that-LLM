# Usage: python notebooks/eda_baseline.py data/raw  (TF-IDF + LogReg, StratifiedGroupKFold by prompt_id)
import sys, collections, pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from scipy.sparse import hstack
d=sys.argv[1]; tr=pd.read_csv(f"{d}/train.csv"); te=pd.read_csv(f"{d}/test.csv")
print(te.assign(text=te.text.str[:120]).to_string())
c=collections.Counter(ch for t in tr.text for ch in t if ord(ch)>127); print("nonascii top", c.most_common(15))
tr["para"]=tr.text.str.count("\n\n")+1; tr["nl"]=tr.text.str.count("\n")
print("paras", tr.groupby("model").para.mean().round(2).sort_values().to_dict())
print("newline>0 %", (tr.nl>0).mean())
tr["chars"]=tr.text.str.len()
# length explained by prompt vs model
print("len var: prompt R2", round(tr.groupby("prompt_id").chars.transform("mean").corr(tr.chars)**2,3), "model R2", round(tr.groupby("model").chars.transform("mean").corr(tr.chars)**2,3))
pl=tr.groupby("prompt_id").chars.median(); print("prompt median len range", pl.min(), pl.max())
# first words of prompts
for p in ["p001","p050","p120"]:
  print(p, tr[tr.prompt_id==p].text.iloc[0][:150].replace("\n"," "))
# baseline
y=tr.model.values; g=tr.prompt_id.values; oof=np.empty(len(tr),dtype=object)
for f,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,g)):
  v1=TfidfVectorizer(analyzer="char_wb",ngram_range=(1,4),min_df=2,sublinear_tf=True,lowercase=False)
  v2=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
  Xa=hstack([v1.fit_transform(tr.text.iloc[a]),v2.fit_transform(tr.text.iloc[a])]).tocsr()
  Xb=hstack([v1.transform(tr.text.iloc[b]),v2.transform(tr.text.iloc[b])]).tocsr()
  m=LogisticRegression(C=10,max_iter=2000).fit(Xa,y[a]); oof[b]=m.predict(Xb)
  print("fold",f,round(balanced_accuracy_score(y[b],oof[b]),4))
print("CV BA", round(balanced_accuracy_score(y,oof),4))
org=lambda s: s.split("-")[0].replace("qwen3.8","qwen").replace("kimi","kimi")
print("org-level acc", round(np.mean([org(a)==org(b) for a,b in zip(y,oof)]),4))
rec=pd.Series({m:(oof[y==m]==m).mean() for m in sorted(set(y))}).round(2).sort_values(); print(rec.to_dict())
cm=pd.crosstab(pd.Series(y,name="true"),pd.Series(oof,name="pred"))
pairs=[(t,p,cm.loc[t,p]) for t in cm.index for p in cm.columns if t!=p]; pairs.sort(key=lambda x:-x[2]); print(pairs[:10])
