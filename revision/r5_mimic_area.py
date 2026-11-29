import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
THR=65
bp=pd.read_parquet(D+"mimic_bp.parquet",columns=["stay_id","charttime","itemid","valuenum"])
icu=pd.read_csv(ICU,usecols=["stay_id","intime"],parse_dates=["intime"])
bp=bp.merge(icu,on="stay_id",how="left")
bp["h"]=(pd.to_datetime(bp.charttime)-bp.intime).dt.total_seconds()/3600.0
c=pd.read_parquet(O+"r4_mimic.parquet").set_index("stay_id")
bp["h_aki"]=bp.stay_id.map(c["h_aki"])
b=bp[(bp.itemid==220052)&bp.h.between(0,168)&(bp.h_aki.isna()|(bp.h<=bp.h_aki))].sort_values(["stay_id","h"])
g=b.groupby("stay_id")
t=g.h.apply(lambda x:x.values); v=g.valuenum.apply(lambda x:x.values)
res={}
for sid in t.index:
    tt, vv = t[sid], v[sid]
    if len(tt)<2: continue
    hrs=(tt[-1]-tt[0])/60.0
    if hrs<=0: continue
    res[sid]=float((np.maximum(0,THR-vv[:-1])*np.diff(tt)).sum()/hrs)
c["area"]=pd.Series(res)
c["area"]=c["area"].fillna(0)
c.to_parquet(O+"r5_mimic.parquet")
print(c.area.describe(percentiles=[.5,.75,.9,.99]).round(1).to_dict())
