import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
icu=pl.read_csv(ICU, schema_overrides={"stay_id":pl.Int64}).select(["stay_id","intime"])
icu=icu.with_columns(pl.col("intime").str.strptime(pl.Datetime,"%Y-%m-%d %H:%M:%S",strict=False))
bp=pl.read_parquet(os.path.join(OUT,"r14_mimic_bp24.parquet"))
bp=bp.with_columns(pl.col("charttime").str.strptime(pl.Datetime,"%Y-%m-%d %H:%M:%S",strict=False))
bp=bp.join(icu,on="stay_id",how="left")
bp=bp.with_columns(((pl.col("charttime")-pl.col("intime")).dt.total_minutes()).alias("h"))
bp=bp.filter((pl.col("h")>=0)&(pl.col("h")<=1440))
art=bp.filter(pl.col("itemid")==220052).unique(subset=["stay_id","h"],keep="first").select(["stay_id","h","valuenum"]).rename({"valuenum":"map_art"})
nib=bp.filter(pl.col("itemid")==220181).unique(subset=["stay_id","h"],keep="first").select(["stay_id","h","valuenum"]).rename({"valuenum":"map_nibp"})
pair=art.join(nib,on=["stay_id","h"],how="inner")
print("24-h pairs",pair.height,"stays",pair.select(pl.col("stay_id").n_unique()).item())
g=pair.group_by("stay_id").agg(pl.col("map_art").min().alias("min_art"),pl.col("map_nibp").min().alias("min_nib"),pl.len().alias("n"))
c=g.to_pandas()
aki=pd.read_parquet(os.path.join(OUT,"r1_mimic_aki.parquet")).set_index("stay_id")
d=c.set_index("stay_id").join(aki[["aki24","base24","n_cr"]]).rename(columns={"base24":"base"}).dropna(subset=["aki24","base"])
icu2=pl.read_csv(ICU, schema_overrides={"stay_id":pl.Int64,"los":pl.Float64}).select(["stay_id","los"])
d=d.join(icu2.to_pandas().set_index("stay_id"))
d=d.reset_index()
def grp(a,n):
    g=pd.Series("neither",index=a.index); g[(n<65)&(a>=65)]="cuff_only"; g[(a<65)&(n>=65)]="art_only"; g[(a<65)&(n<65)]="both"; return g
d["g"]=grp(d.min_art,d.min_nib)
print(d.g.value_counts().to_dict(), "AKI %.1f%%"%(100*d.aki24.mean()))
CAT=["neither","art_only","cuff_only","both"]
for lab,cols in [("base+LOS+pairs",["base","los","n"]),("+ n_cr",["base","los","n","n_cr"])]:
    x=d.dropna(subset=["g","aki24"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(x.g,categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c2 in cols:
        v=x[c2].astype(float); sd=v.std(); X[c2]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(x.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=300); ci=m.conf_int()
    print("  %-16s n=%5d art_only %.2f (%.2f-%.2f) both %.2f (%.2f-%.2f)"%(lab,len(x),
        np.exp(m.params["g_art_only"]),np.exp(ci.loc["g_art_only",0]),np.exp(ci.loc["g_art_only",1]),
        np.exp(m.params["g_both"]),np.exp(ci.loc["g_both",0]),np.exp(ci.loc["g_both",1])))
d.to_parquet(os.path.join(OUT,"r14_mimic_win24.parquet"),index=False)
