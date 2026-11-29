import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
# -*- coding: utf-8 -*-
"""R2/R3: patient-level four-group assignment, four definitions of "minimum":
 S1 paired readings, whole stay            (current paper)
 S2 ALL readings,    whole stay            (fix for R2 comment 2)
 S3 ALL readings,    first 7 days
 S4 ALL readings,    first 7 days and BEFORE AKI onset (fix for exposure window)
"""
import numpy as np, pandas as pd, time
D=DERIVED + os.sep
O=OUT + os.sep
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
THR=65; t0=time.time()

def groups(df, art, nib, key, tag):
    g=df.groupby(key).agg(**{f"min_art_{tag}":(art,"min"), f"min_nib_{tag}":(nib,"min")})
    return g

# ---------------- MIMIC
print("MIMIC", flush=True)
bp=pd.read_parquet(D+"mimic_bp.parquet")
icu=pd.read_csv(ICU, usecols=["stay_id","intime"], parse_dates=["intime"])
bp=bp.merge(icu,on="stay_id",how="left")
bp["h"]=(pd.to_datetime(bp.charttime)-bp.intime).dt.total_seconds()/3600.0
art=bp[bp.itemid==220052]; nib=bp[bp.itemid==220181]
aki=pd.read_parquet(O+"r1_mimic_aki.parquet")
pr=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); pr=pr[pr.gap==0]
p=pr.groupby("stay_id").agg(n_pairs=("map_art","size"), min_art_S1=("map_art","min"), min_nib_S1=("map_nibp","min"),
                            mean_diff=("map_art","size"))
p["mean_diff"]=pr.groupby("stay_id").apply(lambda x:(x.map_nibp-x.map_art).mean())
allS=art.groupby("stay_id").valuenum.min().rename("min_art_all").to_frame().join(
      nib.groupby("stay_id").valuenum.min().rename("min_nib_all"),how="outer")
b7=bp[bp.h.between(0,168)]
a7=b7[b7.itemid==220052].groupby("stay_id").valuenum.min().rename("min_art_7d").to_frame().join(
   b7[b7.itemid==220181].groupby("stay_id").valuenum.min().rename("min_nib_7d"),how="outer")
c=pr[["stay_id"]].drop_duplicates().set_index("stay_id").join(p[["n_pairs","min_art_S1","min_nib_S1","mean_diff"]]).join(allS).join(a7).join(aki.set_index("stay_id")[["aki24","onset24"]])
# S4: readings before AKI onset
c["h_aki"]=c["onset24"]
pre=pr.merge(c[["h_aki"]],left_on="stay_id",right_index=True,how="left")
pre=pre.merge(bp[["stay_id","tmin"]].drop_duplicates(),on=["stay_id","tmin"],how="left")  # keep tmin
pre["h"]=(pd.to_datetime(pre.tmin,unit="m")-pre.stay_id.map(icu.set_index("stay_id").intime)).dt.total_seconds()/3600.0
pre["ok"]=pre["h"].between(0,168) & ((pre.h_aki.isna()) | (pre["h"]<=pre.h_aki))
s4=pre[pre.ok].groupby("stay_id").agg(min_art_S4=("map_art","min"), min_nib_S4=("map_nibp","min"))
# S4 from ALL readings before onset (not only paired)
bp2=bp.merge(c[["h_aki"]],left_on="stay_id",right_index=True,how="left")
bp2=bp2[bp2.h.between(0,168) & ((bp2.h_aki.isna())|(bp2["h"]<=bp2.h_aki))]
s4a=bp2[bp2.itemid==220052].groupby("stay_id").valuenum.min().rename("min_art_S4a").to_frame().join(
    bp2[bp2.itemid==220181].groupby("stay_id").valuenum.min().rename("min_nib_S4a"),how="outer")
c=c.join(s4a)
c.to_parquet(O+"r2_mimic_cohort.parquet")
print("MIMIC cohort",c.shape,flush=True)

# ---------------- eICU
print("eICU", flush=True)
w=pd.read_parquet(D+"eicu_bp_wide.parquet")
w["h"]=w.nursingchartoffset/60.0
ep=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ep=ep[ep.gap==0]
ea=pd.read_parquet(O+"r1_eicu_aki.parquet").set_index("patientunitstayid")
epg=ep.groupby("patientunitstayid").agg(n_pairs=("map_art","size"), min_art_S1=("map_art","min"), min_nib_S1=("map_nibp","min"), mean_diff=("map_art","size"))
epg["mean_diff"]=ep.groupby("patientunitstayid").apply(lambda x:(x.map_nibp-x.map_art).mean())
e_all=w.groupby("patientunitstayid").agg(min_art_all=("art_m","min"), min_nib_all=("nibp_m","min"))
w7=w[w.h.between(0,168)]
e_7=w7.groupby("patientunitstayid").agg(min_art_7d=("art_m","min"), min_nib_7d=("nibp_m","min"))
e=epg.join(e_all).join(e_7).join(ea[["aki24","onset24"]])
e["h_aki"]=e["onset24"]
w4=w.merge(e[["h_aki"]],left_on="patientunitstayid",right_index=True,how="left")
w4=w4[w4.h.between(0,168) & ((w4.h_aki.isna())|(w4["h"]<=w4.h_aki))]
e=e.join(w4.groupby("patientunitstayid").agg(min_art_S4a=("art_m","min"), min_nib_S4a=("nibp_m","min")))
e.to_parquet(O+"r2_eicu_cohort.parquet")
print("eICU cohort",e.shape,flush=True)
print("done %.0fs"%(time.time()-t0))
