import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
M=os.path.join(MOVER_ROOT, "patient_information.csv")
p=pd.read_parquet(D+"mover_pairs_gap0.parquet"); p=p[p.gap==0].copy()
p["ts"]=pd.to_datetime(p.tmin,unit="m")
info=pd.read_csv(M,usecols=["LOG_ID","IN_OR_DTTM","OUT_OR_DTTM"]).drop_duplicates("LOG_ID")
for c in ["IN_OR_DTTM","OUT_OR_DTTM"]: info[c]=pd.to_datetime(info[c],format="%m/%d/%y %H:%M",errors="coerce")
p=p.merge(info,on="LOG_ID",how="left")
p["in_or"]=(p.ts>=p.IN_OR_DTTM)&(p.ts<=p.OUT_OR_DTTM)
# arterial spike filter: value >20 mmHg away from BOTH neighbours within 2 min
a=pd.read_parquet(D+"mover_bp.parquet")
a=a[a.cls=="art"].sort_values(["LOG_ID","tmin"])
g=a.groupby("LOG_ID")["map_value"]
a["prev"]=g.shift(1); a["next"]=g.shift(-1)
a["tprev"]=a.groupby("LOG_ID")["tmin"].shift(1); a["tnext"]=a.groupby("LOG_ID")["tmin"].shift(-1)
bad=((a.map_value-a["prev"]).abs()>20)&((a.map_value-a["next"]).abs()>20)&((a.tmin-a.tprev)<=2)&((a.tnext-a.tmin)<=2)
print("arterial readings %d, flagged spikes %d (%.2f%%)"%(len(a),bad.sum(),100*bad.mean()))
bad_ids=set(zip(a.loc[bad,"LOG_ID"],a.loc[bad,"tmin"]))
p["spike"]=[ (l,t) in bad_ids for l,t in zip(p.LOG_ID,p.art_t)]
print("pairs with flagged arterial value: %d (%.2f%%)"%(p.spike.sum(),100*p.spike.mean()))
def rep(d,lab):
    x=d.map_nibp-d.map_art; al=d.map_art<65; cl=d.map_nibp<65
    print("%-28s rows %7d ids %5d bias %+5.2f LoA %+5.1f/%+5.1f missed %4.1f%% unconf %4.1f%%"%(
      lab,len(d),d.LOG_ID.nunique(),x.mean(),x.mean()-1.96*x.std(),x.mean()+1.96*x.std(),100*(al&~cl).sum()/al.sum(),100*(cl&~al).sum()/cl.sum()))
rep(p,"all pairs (paper)")
rep(p[~p.spike],"spike-filtered")
rep(p[p.in_or],"in OR window")
rep(p[p.in_or&~p.spike],"in OR + spike-filtered")
p.to_parquet(O+"r6_mover_pairs.parquet",index=False)
