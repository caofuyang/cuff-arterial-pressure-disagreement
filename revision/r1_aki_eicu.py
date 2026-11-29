import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, pandas as pd, time
D=DERIVED + os.sep
O=OUT + os.sep
t0=time.time()
cr=pd.read_parquet(D+"eicu_creatinine.parquet")
cr=cr[(cr.offset>=-1440)&(cr.offset<=14400)]
rows=[]
for sid,g in cr.groupby("patientunitstayid",sort=False):
    g=g.sort_values("offset"); h=g.offset.values/60.0; v=g.cr.values
    m24=(h>=0)&(h<=24); w=(h>=0)&(h<=168)
    if not (m24.any() and w.any()): continue
    base=float(v[m24].min())
    if not (np.isfinite(base) and base>0): continue
    hw,vw=h[w],v[w]
    i7=np.where(vw>=base*1.5)[0]; t7=hw[i7[0]] if len(i7) else np.nan
    t48=np.nan
    for k in range(len(vw)):
        lo=np.searchsorted(hw,hw[k]-48.0,side="left"); prev=vw[lo:k+1]
        if len(prev)>1 and (vw[k]-prev[:-1].min())>=0.3: t48=hw[k]; break
    cand=[t for t in (t7,t48) if np.isfinite(t)]
    rows.append(dict(patientunitstayid=sid, base24=base, aki24=bool(cand), onset24=(min(cand) if cand else np.nan), n_cr=int(w.sum())))
r=pd.DataFrame(rows); r.to_parquet(O+"r1_eicu_aki.parquet",index=False)
print(r.shape,"AKI %.3f"%(r.aki24.mean()),"%.0fs"%(time.time()-t0))
