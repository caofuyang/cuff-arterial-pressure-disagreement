import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
O = OUT + os.sep; CAT=["neither","art_only","cuff_only","both"]
def fit(d,label,extra=(),drop_los=False):
    cols=["base","n_pairs",*extra]+([] if drop_los else ["los"])
    d=d.dropna(subset=["g_S4","aki24"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(d.g_S4,categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=d[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=300); ci=m.conf_int()
    print("  %-34s n=%5d art_only %.2f (%.2f-%.2f)  both %.2f (%.2f-%.2f)"%(label,len(d),
        np.exp(m.params["g_art_only"]),np.exp(ci.loc["g_art_only",0]),np.exp(ci.loc["g_art_only",1]),
        np.exp(m.params["g_both"]),np.exp(ci.loc["g_both",0]),np.exp(ci.loc["g_both",1])))
for db in ["mimic","eicu"]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db).reset_index()
    a=pd.read_parquet(O+"r1_%s_aki.parquet"%(db)).set_index("patientunitstayid" if db=="eicu" else "stay_id")
    d=d.merge(a[["n_cr"]],left_on=("patientunitstayid" if db=="eicu" else "stay_id"),right_index=True,how="left")
    sev=["vaso","lactate","vent"] if db=="mimic" else ["vaso","lactate_max","apachescore"]
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    d["lactate"]=d.get("lactate",pd.Series(0,index=d.index)).fillna(0)
    print("== %s (n=%d) =="%(db,len(d)))
    fit(d,"primary model",sev)
    fit(d,"+ number of creatinine values",sev+["n_cr"])
    fit(d,"restricted to >=2 creatinine values",sev,)
    d2=d[d.n_cr>=2]; fit(d2,"  (same, subset n_cr>=2)",sev)
    d3=d[d.los>=5]; fit(d3,"restricted to LOS >= 5 days",sev)
    d4=d[d.los<5];  fit(d4,"restricted to LOS < 5 days",sev)
