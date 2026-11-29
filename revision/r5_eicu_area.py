import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
THR=65
w=pd.read_parquet(D+"eicu_bp_wide.parquet",columns=["patientunitstayid","nursingchartoffset","art_m"])
w["h"]=w.nursingchartoffset/60.0
e=pd.read_parquet(O+"r4_eicu.parquet").set_index("patientunitstayid")
w["h_aki"]=w.patientunitstayid.map(e["h_aki"])
b=w[w.h.between(0,168)&(w.h_aki.isna()|(w.h<=w.h_aki))&w.art_m.notna()].sort_values(["patientunitstayid","h"])
g=b.groupby("patientunitstayid")
t=g.h.apply(lambda x:x.values); v=g.art_m.apply(lambda x:x.values)
res={}
for pid in t.index:
    tt,vv=t[pid],v[pid]
    if len(tt)<2: continue
    hrs=(tt[-1]-tt[0])/60.0
    if hrs<=0: continue
    res[pid]=float((np.maximum(0,THR-vv[:-1])*np.diff(tt)).sum()/hrs)
e["area"]=pd.Series(res); e["area"]=e["area"].fillna(0)
e.to_parquet(O+"r5_eicu.parquet")
print(e.area.describe(percentiles=[.5,.75,.9,.99]).round(1).to_dict())
