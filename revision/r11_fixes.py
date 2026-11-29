import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
D=DERIVED + os.sep; O = OUT + os.sep
mv=pd.read_parquet(O+"r6_mover_pairs.parquet"); mv=mv[mv.in_or&~mv.spike]
ec=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ec=ec[ec.gap==0]
edges=np.arange(30,131,1); wb=np.histogram(ec.map_art,bins=edges)[0]
num=den=0
for i in range(len(wb)):
    s=mv[(mv.map_art>=edges[i])&(mv.map_art<edges[i+1])]
    if len(s)>=5: num+=wb[i]*(s.map_nibp-s.map_art).mean(); den+=wb[i]
print("MOVER OR-window standardised to eICU distribution: crude %+.2f  standardised %+.2f"%((mv.map_nibp-mv.map_art).mean(),num/den))
# models without LOS, and with sex
CAT=["neither","art_only","cuff_only","both"]
def fit(d,gcol,cols,inter=False):
    d=d.dropna(subset=[gcol,"aki24","base","los","n_pairs"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(d[gcol],categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=d[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    if inter:
        for g in ["g_art_only","g_both"]:
            X[g+"_x_f"]=X[g]*((d["female"]-d["female"].mean())/d["female"].std())
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=300)
    return len(d),{k:(np.exp(m.params[k]),np.exp(m.conf_int().loc[k,0]),np.exp(m.conf_int().loc[k,1])) for k in X.columns if k.startswith("g_")}
MICU=os.path.join(MIMIC_ROOT, "hosp", "patients.csv.gz")
EICU=os.path.join(EICU_ROOT, "patient.csv.gz")
for db in ["mimic","eicu"]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db).reset_index()
    if db=="mimic":
        p=pd.read_csv(MICU,usecols=["subject_id","gender"]); p["female"]=(p.gender=="F").astype(float)
        icu=pd.read_csv(os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz"),usecols=["stay_id","subject_id"])
        ip=icu.merge(p,on="subject_id",how="left")
        d=d.drop(columns=[c for c in d.columns if c.startswith("subject_id")],errors="ignore")
        d=d.merge(ip,on="stay_id",how="left")
        sev=["vaso","lactate","vent"]
    else:
        p=pd.read_csv(EICU,usecols=["patientunitstayid","gender"]); p["female"]=(p.gender=="Female").astype(float)
        d=d.merge(p,on="patientunitstayid",how="left"); sev=["vaso","lactate_max","apachescore"]
        d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    n,r=fit(d,"g_S4",["base","n_pairs"]+sev); print(db,"no LOS       n=%d"%n, {k[2:]:tuple(round(x,2) for x in v) for k,v in r.items()})
    n,r=fit(d,"g_S4",["base","los","n_pairs","female"]+sev); print(db,"+ sex        n=%d"%n, {k[2:]:tuple(round(x,2) for x in v) for k,v in r.items()})
    n,r=fit(d,"g_S4",["base","los","n_pairs","female"]+sev,inter=True)
    print(db,"interaction  n=%d"%n, {k:tuple(round(x,2) for x in v) for k,v in r.items() if "x_f" in k})
