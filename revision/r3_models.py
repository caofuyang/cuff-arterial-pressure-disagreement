import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, statsmodels.api as sm
D=DERIVED + os.sep
O=OUT + os.sep
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
EICU=os.path.join(EICU_ROOT, "patient.csv.gz")

def grp(a,n):
    g=pd.Series("neither",index=a.index)
    g[(n<65)&(a>=65)]="cuff_only"; g[(a<65)&(n>=65)]="art_only"; g[(a<65)&(n<65)]="both"
    g[a.isna()|n.isna()]=np.nan
    return g

def fit(df,gcol,label,extra=()):
    d=df.dropna(subset=[gcol,"aki24","base","los","n_pairs"]).copy()
    X=pd.get_dummies(d[gcol],prefix="g").astype(float)
    for c in ["base","los","n_pairs",*extra]:
        X[c]=d[c].astype(float)
    X=(X-X.mean())/X.std().replace(0,1)
    X=sm.add_constant(X,has_constant="add")
    y=d["aki24"].astype(float)
    try:
        m=sm.Logit(y,X).fit(disp=0,method="lbfgs",maxiter=2000)
    except Exception as e:
        return None
    out=[]
    for g in ["g_cuff_only","g_art_only","g_both"]:
        if g in X.columns:
            out.append("%s %.2f (%.2f-%.2f)"%(g.replace("g_",""),
                 np.exp(m.params[g]), np.exp(m.conf_int().loc[g,0]), np.exp(m.conf_int().loc[g,1])))
    print("  %-28s n=%6d  AKI %.1f%%  %s"%(label,len(d),100*y.mean()," | ".join(out)))
    return d

# MIMIC
c=pd.read_parquet(O+"r2_mimic_cohort.parquet")
icu=pd.read_csv(ICU,usecols=["stay_id","los"])
a=pd.read_parquet(O+"r1_mimic_aki.parquet").set_index("stay_id")
c=c.join(icu.set_index("stay_id")); c=c.join(a[["base24"]]).rename(columns={"base24":"base"})
print("MIMIC n=",len(c))
for s,(A,N) in {"S1 paired,whole stay":("min_art_S1","min_nib_S1"),
                "S2 all,whole stay":("min_art_all","min_nib_all"),
                "S3 all,7d":("min_art_7d","min_nib_7d"),
                "S4 all,7d,pre-AKI":("min_art_S4a","min_nib_S4a")}.items():
    c["g_"+s[:2]]=grp(c[A],c[N])
tab=pd.crosstab(c["g_S1"],c["g_S2"])
print("\nS1 vs S2 reclassification (MIMIC):\n",tab)
for s in ["S1","S2","S3","S4"]:
    fit(c,"g_"+s,"MIMIC "+s)
c.to_parquet(O+"r3_mimic.parquet")

# eICU
e=pd.read_parquet(O+"r2_eicu_cohort.parquet")
pt=pd.read_csv(EICU,usecols=["patientunitstayid","unitdischargeoffset"])
e=e.join(pt.set_index("patientunitstayid"))
e["los"]=e.unitdischargeoffset/1440.0
ea=pd.read_parquet(O+"r1_eicu_aki.parquet").set_index("patientunitstayid")
e=e.join(ea[["base24"]]).rename(columns={"base24":"base"})
print("\neICU n=",len(e))
for s,(A,N) in {"S1":("min_art_S1","min_nib_S1"),"S2":("min_art_all","min_nib_all"),
                "S3":("min_art_7d","min_nib_7d"),"S4":("min_art_S4a","min_nib_S4a")}.items():
    e["g_"+s]=grp(e[A],e[N])
print(pd.crosstab(e["g_S1"],e["g_S2"]))
for s in ["S1","S2","S3","S4"]:
    fit(e,"g_"+s,"eICU "+s)
e.to_parquet(O+"r3_eicu.parquet")
