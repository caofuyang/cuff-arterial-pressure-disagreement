import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, time
M=MIMIC_ROOT + os.sep
O=OUT + os.sep
t0=time.time()
VAS=[221906,221289,221662,222315,221749]
iu=["subject_id","hadm_id","stay_id","starttime","itemid"]
rows=[]
for ch in pd.read_csv(M+"icu/inputevents.csv.gz",compression="gzip",chunksize=3_000_000,usecols=iu):
    ch=ch[ch.itemid.isin(VAS)]
    if len(ch): rows.append(ch[["stay_id"]].drop_duplicates())
v=pd.concat(rows).drop_duplicates() if rows else pd.DataFrame(columns=["stay_id"])
v["vaso"]=1
v.to_parquet(O+"r4_vaso.parquet",index=False)
print("vaso stays",len(v),"%.0fs"%(time.time()-t0),flush=True)
rows=[]
for ch in pd.read_csv(M+"hosp/labevents.csv.gz",compression="gzip",chunksize=5_000_000,
        usecols=["subject_id","hadm_id","charttime","itemid","valuenum"],parse_dates=["charttime"]):
    ch=ch[(ch.itemid==50813)&ch.valuenum.between(0.1,30)]
    if len(ch): rows.append(ch[["subject_id","hadm_id","charttime","valuenum"]])
l=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=["subject_id","hadm_id","charttime","valuenum"])
l.to_parquet(O+"r4_lactate_raw.parquet",index=False)
print("lactate rows",len(l),"%.0fs"%(time.time()-t0),flush=True)
