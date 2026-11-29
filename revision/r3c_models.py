import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
O=OUT + os.sep
CAT=["neither","art_only","cuff_only","both"]
def fit(d,gcol,label,adj=True):
    d=d.dropna(subset=[gcol,"aki24","base","los","n_pairs"]).copy().reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(d[gcol],categories=CAT),prefix="g").astype(float)
    X=X.drop(columns=["g_neither"])
    if adj:
        cont=d[["base","los","n_pairs"]].astype(float)
        cont=(cont-cont.mean())/cont.std().replace(0,1)
        X=pd.concat([X,cont],axis=1)
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d["aki24"].astype(float),X).fit(disp=0,method="newton",maxiter=200)
    ci=m.conf_int(); cells=[]
    for g in ["g_art_only","g_cuff_only","g_both"]:
        cells.append("%-9s %.2f (%.2f-%.2f)"%(g[2:],np.exp(m.params[g]),np.exp(ci.loc[g,0]),np.exp(ci.loc[g,1])))
    print("  %-6s n=%5d AKI %4.1f%% | %s"%(label,len(d),100*d.aki24.mean(),"  ".join(cells)))
    return d
for db in ["mimic","eicu"]:
    d=pd.read_parquet(O+"r3_%s.parquet"%db)
    print("\n=== %s (n=%d)"%(db,len(d)))
    print("  group shares by definition:")
    for s in ["S1","S2","S3","S4"]:
        print("   ",s,pd.Series(d["g_"+s]).value_counts().to_dict())
    print("  unadjusted:"); [fit(d,"g_"+s,s,adj=False) for s in ["S1","S2","S3","S4"]]
    print("  adjusted (baseline, LOS, n_pairs):"); [fit(d,"g_"+s,s) for s in ["S1","S2","S3","S4"]]
