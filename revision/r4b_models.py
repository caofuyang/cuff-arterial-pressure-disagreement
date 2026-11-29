import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
O=OUT + os.sep
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
CAT=["neither","art_only","cuff_only","both"]
def fit(d,gcol,label,cols):
    d=d.dropna(subset=[gcol,"aki24","base"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(d[gcol],categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=d[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd and sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d["aki24"].astype(float),X).fit(disp=0,method="newton",maxiter=200)
    ci=m.conf_int(); out=[]
    for g in ["g_art_only","g_cuff_only","g_both"]:
        out.append("%-9s %.2f (%.2f-%.2f)"%(g[2:],np.exp(m.params[g]),np.exp(ci.loc[g,0]),np.exp(ci.loc[g,1])))
    print("  %-22s n=%5d | %s"%(label,len(d),"  ".join(out)))

# ---- MIMIC
d=pd.read_parquet(O+"r3_mimic.parquet")
icu=pd.read_csv(ICU,usecols=["stay_id","subject_id","hadm_id","intime"],parse_dates=["intime"])
d=d.reset_index().merge(icu,on="stay_id",how="left")
vas=pd.read_parquet(O+"r4_vaso.parquet"); ven=pd.read_parquet(O+"r4_vent.parquet")
d["vaso"]=d.stay_id.isin(set(vas.stay_id)).astype(float)
d["vent"]=d.stay_id.isin(set(ven.stay_id)).astype(float)
lac=pd.read_parquet(O+"r4_lactate.parquet"); lac["charttime"]=pd.to_datetime(lac.charttime)
l=d.merge(lac,on="hadm_id",how="left")
l["ok"]=(l.charttime>=l.intime)&(l.charttime<=l.intime+pd.Timedelta(hours=24))
lm=l[l.ok].groupby("stay_id").valuenum.max().rename("lactate")
d=d.join(lm,on="stay_id")
d["lactate"]=d["lactate"].fillna(0)
print("MIMIC vaso %.0f%% vent %.0f%% lactate>2 %.0f%%"%(100*d.vaso.mean(),100*d.vent.mean(),100*(d.lactate>2).mean()))
print("MIMIC models:")
fit(d,"g_S1","S1 paired,whole",["base","los","n_pairs"])
fit(d,"g_S4","S4 corrected",["base","los","n_pairs"])
fit(d,"g_S4","S4 + severity",["base","los","n_pairs","vaso","lactate","vent"])
d.to_parquet(O+"r4_mimic.parquet")

# ---- eICU
e=pd.read_parquet(O+"r3_eicu.parquet")
ev=pd.read_parquet(O+"r4_eicu_vaso.parquet"); el=pd.read_parquet(O+"r4_eicu_lactate.parquet"); ea=pd.read_parquet(O+"r4_eicu_apache.parquet")
e=e.reset_index().merge(ev.assign(vaso=1.0),on="patientunitstayid",how="left")
e=e.merge(el,on="patientunitstayid",how="left").merge(ea,on="patientunitstayid",how="left")
e[["vaso","lactate_max"]]=e[["vaso","lactate_max"]].fillna(0)
print("\neICU vaso %.0f%% lactate>2 %.0f%% apache median %.0f"%(100*e.vaso.mean(),100*(e.lactate_max>2).mean(),e.apachescore.median()))
print("eICU models:")
fit(e,"g_S1","S1 paired,whole",["base","los","n_pairs"])
fit(e,"g_S4","S4 corrected",["base","los","n_pairs"])
fit(e,"g_S4","S4 + severity",["base","los","n_pairs","vaso","lactate_max","apachescore"])
e.to_parquet(O+"r4_eicu.parquet")
