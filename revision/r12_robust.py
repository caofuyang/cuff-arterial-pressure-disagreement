import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
D=DERIVED + os.sep; O = OUT + os.sep
def rep(d,lab):
    x=d.map_nibp-d.map_art; al=d.map_art<65; cl=d.map_nibp<65
    print("%-34s rows %7d bias %+5.2f LoA %+5.1f/%+5.1f  art<65 not shown %4.1f%%"%(
        lab,len(d),x.mean(),x.mean()-1.96*x.std(),x.mean()+1.96*x.std(),100*(al&~cl).sum()/al.sum()))
print("== A. MIMIC: round-hour vs off-hour pairs ==")
mi=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); mi=mi[mi.gap==0]
rep(mi,"all same-minute pairs")
rep(mi[mi.tmin%60==0],"charted at minute 0 (%.1f%%)"%(100*(mi.tmin%60==0).mean()))
rep(mi[mi.tmin%60!=0],"charted off the hour (%.1f%%)"%(100*(mi.tmin%60!=0).mean()))

print("\n== B. MOVER artefact filter threshold sensitivity ==")
a=pd.read_parquet(D+"mover_bp.parquet"); a=a[a.cls=="art"].sort_values(["LOG_ID","tmin"])
g=a.groupby("LOG_ID")["map_value"]; a["prev"]=g.shift(1); a["next"]=g.shift(-1)
tp=a.groupby("LOG_ID")["tmin"].shift(1); tn=a.groupby("LOG_ID")["tmin"].shift(-1)
p=pd.read_parquet(O+"r6_mover_pairs.parquet"); p=p[p.in_or]
for thr in [10,20,30,999]:
    bad=((a.map_value-a["prev"]).abs()>thr)&((a.map_value-a["next"]).abs()>thr)&((a.tmin-tp)<=2)&((tn-a.tmin)<=2)
    ids=set(zip(a.loc[bad,"LOG_ID"],a.loc[bad,"tmin"]))
    keep=p[[ (l,t) not in ids for l,t in zip(p.LOG_ID,p.art_t)]]
    rep(keep,"filter >%s mmHg (%d pairs removed)"%(thr if thr<999 else "none",len(p)-len(keep)))
