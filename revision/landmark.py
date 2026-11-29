import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
O = OUT + os.sep
icu=pl.read_csv(os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz"),
                schema_overrides={"stay_id":pl.Int64,"subject_id":pl.Int64,"los":pl.Float64}).select(["stay_id","subject_id","intime","los"])
icu=icu.with_columns(pl.col("intime").str.strptime(pl.Datetime,"%Y-%m-%d %H:%M:%S",strict=False))
bp=pl.read_parquet(O+"r17_mimic_bp_all.parquet").with_columns(
    pl.col("charttime").str.strptime(pl.Datetime,"%Y-%m-%d %H:%M:%S",strict=False)).join(icu,on="stay_id",how="left")
bp=bp.with_columns(((pl.col("charttime")-pl.col("intime")).dt.total_minutes()/60.0).alias("h"))
h24=bp.filter((pl.col("h")>=0)&(pl.col("h")<=24))
g=h24.group_by("stay_id").agg(
    pl.col("valuenum").filter(pl.col("itemid")==220052).min().alias("min_art"),
    pl.col("valuenum").filter(pl.col("itemid")==220181).min().alias("min_nib"),
    ((pl.col("itemid")==220052)|(pl.col("itemid")==220181)).sum().alias("n_read"))
d=g.to_pandas().set_index("stay_id")
aki=pd.read_parquet(O+"r1_mimic_aki.parquet").set_index("stay_id")
d=d.join(aki[["aki24","onset24","base24"]])
d=d.join(icu.to_pandas().set_index("stay_id")[["los"]])
sev=pd.read_parquet(O+"r4_mimic.parquet").reset_index()
sev=sev.drop_duplicates("stay_id").set_index("stay_id")
d=d.join(sev[["vaso","vent","lactate"]])
pat=pd.read_csv(os.path.join(MIMIC_ROOT, "hosp", "patients.csv.gz"),usecols=["subject_id","gender","anchor_age"])
d=d.join(icu.to_pandas().set_index("stay_id")[["subject_id"]]).merge(pat,on="subject_id",how="left")
d["female"]=(d.gender=="F").astype(float)
# landmark: at risk at 24h -> ICU stay beyond 24h, and no AKI before or at 24h
lm=d[(d.los>1.0)].copy()
lm=lm[(lm.aki24!=True)|(lm.onset24>24)]
lm=lm.dropna(subset=["min_art","min_nib","base24"])
lm["aki_after24"]=((lm.aki24==True)&(lm.onset24>24)).astype(float)
def grp(a,n):
    g=pd.Series("neither",index=a.index); g[(n<65)&(a>=65)]="cuff_only"; g[(a<65)&(n>=65)]="art_only"; g[(a<65)&(n<65)]="both"; return g
lm["grp"]=grp(lm.min_art,lm.min_nib)
print("MIMIC landmark cohort",len(lm),"events",int(lm.aki_after24.sum()))
CAT=["neither","art_only","cuff_only","both"]
def fit(x,cols,lab):
    x=x.dropna(subset=["grp","aki_after24"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(x.grp,categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=x[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(x.aki_after24.astype(float),X).fit(disp=0,method="newton",maxiter=300); ci=m.conf_int()
    print("  %-22s n=%5d | cuff %.2f (%.2f-%.2f) art %.2f (%.2f-%.2f) both %.2f (%.2f-%.2f)"%(lab,len(x),
      *[v for k in ["g_cuff_only","g_art_only","g_both"] for v in (np.exp(m.params[k]),np.exp(ci.loc[k,0]),np.exp(ci.loc[k,1]))]))
fit(lm,["base24","n_read","female","anchor_age"],"base+age+sex+reads")
fit(lm,["base24","n_read","female","anchor_age","vaso","vent","lactate"],"+ severity")
