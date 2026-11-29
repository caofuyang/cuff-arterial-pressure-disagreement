import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
print("== patient-level agreement (same-minute pairs) ==")
for name,f,key in [("MOVER","mover_pairs_gap0.parquet","LOG_ID"),("MIMIC-IV","mimic_pairs_gap0.parquet","stay_id"),("eICU","eicu_pairs_gap0.parquet","patientunitstayid")]:
    d=pd.read_parquet(D+f); d=d[d.gap==0]
    d["diff"]=d.map_nibp-d.map_art
    g=d.groupby(key)["diff"].agg(["mean","std","size"])
    g=g[g["size"]>=5]
    print("%-9s patients=%5d  median bias %+5.2f (IQR %+5.2f..%+5.2f)  |bias|>5: %4.1f%%  |bias|>10: %4.1f%%  within-patient SD median %.1f"
      %(name,len(g),g["mean"].median(),g["mean"].quantile(.25),g["mean"].quantile(.75),100*(g["mean"].abs()>5).mean(),100*(g["mean"].abs()>10).mean(),g["std"].median()))
