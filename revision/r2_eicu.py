import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, pandas as pd, time, gc
D=DERIVED + os.sep
O=OUT + os.sep
t0=time.time()
w=pd.read_parquet(D+"eicu_bp_wide.parquet")
w["h"]=(w.nursingchartoffset/60.0).astype("float32")
for c in ["art_m","nibp_m"]: w[c]=w[c].astype("float32")
ep=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ep=ep[ep.gap==0]
ea=pd.read_parquet(O+"r1_eicu_aki.parquet").set_index("patientunitstayid")

ep["d"]=(ep.map_nibp-ep.map_art).astype("float32")
g=ep.groupby("patientunitstayid").agg(n_pairs=("map_art","size"), min_art_S1=("map_art","min"),
      min_nib_S1=("map_nibp","min"), sum_d=("d","sum"))
g["mean_diff"]=g.pop("sum_d")/g["n_pairs"]
g=g.join(w.groupby("patientunitstayid").agg(min_art_all=("art_m","min"), min_nib_all=("nibp_m","min")))
w7=w[w.h<=168]
g=g.join(w7.groupby("patientunitstayid").agg(min_art_7d=("art_m","min"), min_nib_7d=("nibp_m","min")))
del w7; gc.collect()
g=g.join(ea[["aki24","onset24"]])
g["h_aki"]=g["onset24"]
w["h_aki"]=w["patientunitstayid"].map(g["h_aki"])
w4=w[w.h<=168]
w4=w4[w4.h_aki.isna()|(w4.h<=w4.h_aki)]
g=g.join(w4.groupby("patientunitstayid").agg(min_art_S4a=("art_m","min"), min_nib_S4a=("nibp_m","min")))
g.to_parquet(O+"r2_eicu_cohort.parquet")
print(g.shape, "%.0fs"%(time.time()-t0))
print(g[["min_art_S1","min_nib_S1","min_art_all","min_nib_all","min_art_S4a","min_nib_S4a"]].describe().round(1).to_string())
