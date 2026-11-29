import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
O = OUT + os.sep
e=pl.read_parquet(O+"r17_eicu_bp_all.parquet").filter((pl.col("nursingchartoffset")>=0)&(pl.col("nursingchartoffset")<=1440))
g=e.group_by("patientunitstayid").agg(
    pl.col("v").filter(pl.col("nursingchartcelltypevalname")=="Invasive BP Mean").min().alias("min_art"),
    pl.col("v").filter(pl.col("nursingchartcelltypevalname")=="Non-Invasive BP Mean").min().alias("min_nib"),
    pl.len().alias("n_read")).to_pandas().set_index("patientunitstayid")
aki=pd.read_parquet(O+"r1_eicu_aki.parquet").set_index("patientunitstayid")
d=g.join(aki[["aki24","onset24","base24"]])
pt=pd.read_csv(os.path.join(EICU_ROOT, "patient.csv.gz"),
               usecols=["patientunitstayid","unitdischargeoffset","gender","age"])
d=d.join(pt.set_index("patientunitstayid"))
sev=pd.read_parquet(O+"r4_eicu.parquet").reset_index().drop_duplicates("patientunitstayid").set_index("patientunitstayid")
d=d.join(sev[["vaso","lactate_max","apachescore"]])
d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
lm=d[(d.unitdischargeoffset>1440)].copy()
lm=lm[(lm.aki24!=True)|(lm.onset24>24)]
lm=lm.dropna(subset=["min_art","min_nib","base24"])
lm["aki_after24"]=((lm.aki24==True)&(lm.onset24>24)).astype(float)
def grp(a,n):
    g=pd.Series("neither",index=a.index); g[(n<65)&(a>=65)]="cuff_only"; g[(a<65)&(n>=65)]="art_only"; g[(a<65)&(n<65)]="both"; return g
lm["grp"]=grp(lm.min_art,lm.min_nib)
print("eICU landmark cohort",len(lm),"events",int(lm.aki_after24.sum()))
CAT=["neither","art_only","cuff_only","both"]
def fit(x,cols,lab):
    x=x.dropna(subset=["grp","aki_after24"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(x.grp,categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=x[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(x.aki_after24.astype(float),X).fit(disp=0,method="newton",maxiter=300); ci=m.conf_int()
    print("  %-20s n=%5d | cuff %.2f (%.2f-%.2f) art %.2f (%.2f-%.2f) both %.2f (%.2f-%.2f)"%(lab,len(x),
      *[v for k in ["g_cuff_only","g_art_only","g_both"] for v in (np.exp(m.params[k]),np.exp(ci.loc[k,0]),np.exp(ci.loc[k,1]))]))
fit(lm,["base24","n_read"],"base+reads")
fit(lm,["base24","n_read","vaso","lactate_max","apachescore"],"+ severity")
