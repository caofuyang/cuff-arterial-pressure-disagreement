import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
D=DERIVED + os.sep
O=OUT + os.sep
lines=[]
def P(x): lines.append(str(x)); print(x)
# S4: pairing window
P("Table S4. Same-minute pairing versus wider windows (proportion of arterial readings below 65 mmHg not shown by the concurrent cuff)")
for name,f in [("MOVER","mover_pairs_t5.parquet"),("MIMIC-IV","mimic_pairs_t5.parquet"),("eICU-CRD","eicu_pairs_t5.parquet")]:
    d=pd.read_parquet(D+f)
    row=[]
    for g in [0,2,5]:
        s=d[d.gap<=g]
        al=s.map_art<65; cl=s.map_nibp<65
        row.append("%.1f%% (%d pairs)"%(100*(al&~cl).sum()/al.sum(),len(s)))
    P("%-9s gap0: %s | <=2 min: %s | <=5 min: %s"%(name,row[0],row[1],row[2]))
# S1/S2: lowest arterial MAP (per SD) and AKI
def lowmap(d,key,pairs,cols):
    g=pairs.groupby(key).agg(min_art=("map_art","min"))
    m=d.set_index(key).join(g,how="inner").dropna(subset=cols+["min_art","aki24"]).reset_index()
    X=pd.DataFrame({"min_art":(m.min_art-m.min_art.mean())/m.min_art.std()})
    for c in cols:
        v=m[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X); fit=sm.Logit(m.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200); ci=fit.conf_int()
    return len(m), np.exp(fit.params["min_art"]), np.exp(ci.loc["min_art",0]), np.exp(ci.loc["min_art",1])
P("\nTable S1/S2. Lowest arterial MAP (per SD) and AKI")
for db in ["mimic","eicu"]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db).reset_index()
    sev=["vaso","lactate","vent"] if db=="mimic" else ["vaso","lactate_max","apachescore"]
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    key="stay_id" if db=="mimic" else "patientunitstayid"
    p=pd.read_parquet(D+("mimic_pairs_gap0.parquet" if db=="mimic" else "eicu_pairs_gap0.parquet"))
    n,o,l,h=lowmap(d,key,p,["base","los","n_pairs"]); P("%s base+LOS+pairs  n=%5d OR %.2f (%.2f-%.2f)"%(db,n,o,l,h))
    n,o,l,h=lowmap(d,key,p,["base","los","n_pairs"]+sev); P("%s + severity      n=%5d OR %.2f (%.2f-%.2f)"%(db,n,o,l,h))
# S8
P("\nTable S8. Group odds ratios by stratum of number of paired readings (corrected exposure, severity-adjusted)")
CAT=["neither","art_only","cuff_only","both"]
for db in ["mimic","eicu"]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db).reset_index()
    sev=["vaso","lactate","vent"] if db=="mimic" else ["vaso","lactate_max","apachescore"]
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    for lo,hi in [(5,8),(9,14),(15,24),(25,49),(50,10**6)]:
        s=d[(d.n_pairs>=lo)&(d.n_pairs<=hi)].dropna(subset=["g_S4","aki24","base","los"]+sev)
        if len(s)<100: continue
        s=s.reset_index(drop=True)
        X=pd.get_dummies(pd.Categorical(s.g_S4,categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
        for c in ["base","los"]+sev:
            v=s[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
        X=X.replace([np.inf,-np.inf],0).fillna(0.0)
        X=sm.add_constant(X,has_constant="add")
        m=sm.Logit(s.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200)
        P("%-6s %2d-%3d n=%5d art_only %.2f both %.2f"%(db,lo,min(hi,999),len(s),np.exp(m.params["g_art_only"]),np.exp(m.params["g_both"])))
open(O+"supp_tables.md","w").write("\n".join(lines))
