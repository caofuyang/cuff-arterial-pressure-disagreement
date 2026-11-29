import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
# -*- coding: utf-8 -*-
"""Revision R1: harmonised KDIGO baseline + AKI onset time (MIMIC-IV).
baseline_h = lowest creatinine in [intime, intime+24h]   (harmonised, matches eICU)
baseline_7d = lowest in [intime-7d, intime) else 24h     (original / sensitivity)
"""
import os, time, numpy as np, pandas as pd
M = os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
D = DERIVED + os.sep
O = OUT + os.sep
t0=time.time()
icu = pd.read_csv(M, usecols=["subject_id","hadm_id","stay_id","intime"], parse_dates=["intime"])
cr  = pd.read_parquet(D+"mimic_creatinine.parquet")
cr["charttime"]=pd.to_datetime(cr["charttime"])
print("icu",len(icu),"cr",len(cr),flush=True)
cr = cr.merge(icu[["subject_id","stay_id","intime"]], on="subject_id", how="inner")
cr["h"] = (cr["charttime"]-cr["intime"]).dt.total_seconds()/3600.0
cr = cr[cr["h"].between(-24*10, 24*10)]
print("merged rows",len(cr),flush=True)

rows=[]
for sid,g in cr.groupby("stay_id",sort=False):
    g=g.sort_values("h"); h=g["h"].values; v=g["valuenum"].values
    m24=(h>=0)&(h<=24); m7p=(h>=-168)&(h<0); w=(h>=0)&(h<=168)
    if not w.any(): continue
    b24=float(v[m24].min()) if m24.any() else np.nan
    if m7p.any(): b7=float(v[m7p].min()); src="pre7d"
    elif m24.any(): b7=float(v[m24].min()); src="first24h"
    else: b7=np.nan; src="none"
    hw,vw=h[w],v[w]
    def onset(base):
        if not np.isfinite(base) or base<=0: return np.nan, False, False
        i7=np.where(vw>=base*1.5)[0]
        t7=hw[i7[0]] if len(i7) else np.nan
        a48=False; t48=np.nan; run_min=vw[0]; 
        # sliding min of preceding 48h (inclusive of current)
        for k in range(len(vw)):
            lo=np.searchsorted(hw, hw[k]-48.0, side="left")
            prev=vw[lo:k+1]
            if len(prev)>1 and (vw[k]-prev[:-1].min() if len(prev)>1 else 0)>=0.3:
                a48=True; t48=hw[k]; break
        cand=[t for t in (t7,t48) if np.isfinite(t)]
        return (min(cand) if cand else np.nan), bool(np.isfinite(t7)), a48
    o24,a7_24,a48_24 = onset(b24)
    o7,a7_7,a48_7   = onset(b7)
    rows.append(dict(stay_id=sid, base24=b24, base7=b7, base_src=src,
        aki24=bool(np.isfinite(o24)), onset24=o24,
        aki7d=bool(np.isfinite(o7)), onset7d=o7, aki_7d_flag=a7_7, aki_48=a48_7,
        n_cr=int(w.sum())))
r=pd.DataFrame(rows)
r.to_parquet(O+"r1_mimic_aki.parquet",index=False)
print(r.shape)
print("AKI (24h baseline): %.3f   AKI (pre7d baseline): %.3f"%(r.aki24.mean(), r.aki7d.mean()))
print(r.base_src.value_counts(dropna=False).to_dict())
print("done %.0fs"%(time.time()-t0))
