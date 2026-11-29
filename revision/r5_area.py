import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
D=DERIVED + os.sep
O=OUT + os.sep
ICU=os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
THR=65
def area(df,tcol,vcol,key):
    out={}
    for k,g in df.groupby(key,sort=False):
        t=np.sort(g[tcol].values); 
        if len(t)==0: continue
        gg=g.sort_values(tcol); v=gg[vcol].values; t=gg[tcol].values
        if len(t)<2: continue
        dt=np.diff(t); defi=np.maximum(0,THR-v[:-1])
        hrs=(t[-1]-t[0])/60.0
        if hrs<=0: continue
        out[k]=(defi*dt).sum()/hrs
    return pd.Series(out,name="area")

# MIMIC
bp=pd.read_parquet(D+"mimic_bp.parquet")
icu=pd.read_csv(ICU,usecols=["stay_id","intime"],parse_dates=["intime"])
bp=bp.merge(icu,on="stay_id",how="left")
bp["h"]=(pd.to_datetime(bp.charttime)-bp.intime).dt.total_seconds()/3600.0
c=pd.read_parquet(O+"r4_mimic.parquet").set_index("stay_id")
bp["h_aki"]=bp.stay_id.map(c["h_aki"])
b=bp[(bp.itemid==220052)&bp.h.between(0,168)&(bp.h_aki.isna()|(bp.h<=bp.h_aki))]
a=area(b,"h","valuenum","stay_id")
c=c.join(a).fillna({"area":0})
for lab,cols in [("min-MAP",["base","los","n_pairs"]),("area  ",[ "base","los","n_pairs"]),("area+sev",["base","los","n_pairs","vaso","lactate","vent"])]:
    dep="g_S4" if lab.startswith("min") else "area"
    d=c.dropna(subset=["aki24","base","los","n_pairs"]).reset_index(drop=True)
    X=pd.DataFrame(index=d.index)
    if dep=="g_S4":
        X["art_only"]=d.g_S4.eq("art_only").astype(float); X["cuff_only"]=d.g_S4.eq("cuff_only").astype(float); X["both"]=d.g_S4.eq("both").astype(float)
        names=["art_only","cuff_only","both"]
    else:
        X["area_per10"]=d["area"]/10.0; names=["area_per10"]
    for cc in cols:
        v=d[cc].astype(float); X[cc]=(v-v.mean())/v.std()
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200); ci=m.conf_int()
    print("MIMIC %-8s n=%5d | "%(lab,len(d))+"  ".join("%s %.2f (%.2f-%.2f)"%(n,np.exp(m.params[n]),np.exp(ci.loc[n,0]),np.exp(ci.loc[n,1])) for n in names))

# eICU
w=pd.read_parquet(D+"eicu_bp_wide.parquet",columns=["patientunitstayid","nursingchartoffset","art_m"])
w["h"]=w.nursingchartoffset/60.0
e=pd.read_parquet(O+"r4_eicu.parquet").set_index("patientunitstayid")
w["h_aki"]=w.patientunitstayid.map(e["h_aki"])
w4=w[w.h.between(0,168)&(w.h_aki.isna()|(w.h<=w.h_aki))&w.art_m.notna()]
ea=area(w4,"h","art_m","patientunitstayid")
e=e.join(ea).fillna({"area":0})
for lab,cols in [("min-MAP",["base","los","n_pairs"]),("area  ",["base","los","n_pairs"]),("area+sev",["base","los","n_pairs","vaso","lactate_max","apachescore"])]:
    dep="g_S4" if lab.startswith("min") else "area"
    d=e.dropna(subset=["aki24","base","los","n_pairs"]).reset_index(drop=True)
    X=pd.DataFrame(index=d.index)
    if dep=="g_S4":
        X["art_only"]=d.g_S4.eq("art_only").astype(float); X["cuff_only"]=d.g_S4.eq("cuff_only").astype(float); X["both"]=d.g_S4.eq("both").astype(float); names=["art_only","cuff_only","both"]
    else:
        X["area_per10"]=d["area"]/10.0; names=["area_per10"]
    for cc in cols:
        v=d[cc].astype(float); X[cc]=(v-v.mean())/v.std()
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200); ci=m.conf_int()
    print("eICU  %-8s n=%5d | "%(lab,len(d))+"  ".join("%s %.2f (%.2f-%.2f)"%(n,np.exp(m.params[n]),np.exp(ci.loc[n,0]),np.exp(ci.loc[n,1])) for n in names))
