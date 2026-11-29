import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
mv=pd.read_parquet(O+"r6_mover_pairs.parquet")
mv=mv[mv.in_or & ~mv.spike]
mi=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); mi=mi[mi.gap==0]
ec=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ec=ec[ec.gap==0]
tot=0; totc=0
for name,d,key in [("MOVER (OR window)","X","LOG_ID"),("MIMIC-IV","X","stay_id"),("eICU-CRD","X","patientunitstayid")]:
    d=mv if name.startswith("MOVER") else (mi if name.startswith("MIMIC") else ec)
    x=d.map_nibp-d.map_art; tot+=len(d); totc+=d[key].nunique()
    line="%s: pairs %d cases %d | bias %+.2f (SD %.1f) LoA %+.1f/%+.1f"%(name,len(d),d[key].nunique(),x.mean(),x.std(),x.mean()-1.96*x.std(),x.mean()+1.96*x.std())
    for t in (65,60,55):
        al=d.map_art<t; cl=d.map_nibp<t
        line+=" | @%d missed %.1f unconf %.1f"%(t,100*(al&~cl).sum()/al.sum(),100*(cl&~al).sum()/cl.sum())
    print(line)
print("TOTAL pairs %d cases %d"%(tot,totc))
# patient-level "never a low cuff" using ALL cuff readings
print()
for db,key,artcol,nibcol,f in [("MIMIC","stay_id","min_art_all","min_nib_all","r5_mimic.parquet"),("eICU","patientunitstayid","min_art_all","min_nib_all","r5_eicu.parquet")]:
    c=pd.read_parquet(O+f)
    hyp=c[c[artcol]<65]
    print("%s: arterial-hypotension cases %d; cuff never below 65: %d (%.1f%%); 5th pct/min depth?"%(db,len(hyp),(hyp[nibcol]>=65).sum(),100*(hyp[nibcol]>=65).mean()))
