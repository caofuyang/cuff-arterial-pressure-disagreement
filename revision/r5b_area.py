import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
O=OUT + os.sep
def run(d,lab,gcol,acol,cols):
    need=[c for c in ["aki24","base","los","n_pairs",acol]+cols if c in d.columns]
    if gcol: need.append(gcol)
    d=d.dropna(subset=need).reset_index(drop=True)
    X=pd.DataFrame(index=d.index); names=[]
    if gcol:
        X["art_only"]=d[gcol].eq("art_only").astype(float); X["cuff_only"]=d[gcol].eq("cuff_only").astype(float); X["both"]=d[gcol].eq("both").astype(float)
        names=["art_only","cuff_only","both"]
    else:
        v=d[acol].astype(float); X["area_per_SD"]=(v-v.mean())/v.std(); names=["area_per_SD"]
    for cc in cols:
        v=d[cc].astype(float); X[cc]=(v-v.mean())/v.std()
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200); ci=m.conf_int()
    print("%-14s %-8s n=%5d | "%(lab,"group" if gcol else "area",len(d))+"  ".join("%s %.2f (%.2f-%.2f)"%(n,np.exp(m.params[n]),np.exp(ci.loc[n,0]),np.exp(ci.loc[n,1])) for n in names))
for db,sev in [("mimic",["vaso","lactate","vent"]),("eicu",["vaso","lactate_max","apachescore"])]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db)
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    print("== %s  area distribution: median %.1f  p75 %.1f  p90 %.1f  max %.0f"%(db,d.area.median(),d.area.quantile(.75),d.area.quantile(.9),d.area.max()))
    run(d,db,None,"area",["base","los","n_pairs"])
    run(d,db,None,"area",["base","los","n_pairs"]+sev)
    run(d,db,"g_S4",None,["base","los","n_pairs"])
    run(d,db,"g_S4",None,["base","los","n_pairs"]+sev)
