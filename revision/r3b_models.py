import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
O=OUT + os.sep
def fit(d,gcol,label):
    d=d.dropna(subset=[gcol,"aki24","base","los","n_pairs"])
    X=pd.get_dummies(d[gcol].astype(str),prefix="g",drop_first=True).astype(float)
    cont=d[["base","los","n_pairs"]].astype(float)
    cont=(cont-cont.mean())/cont.std().replace(0,1)
    X=pd.concat([X,cont],axis=1); X=sm.add_constant(X,has_constant="add")
    y=d["aki24"].astype(float)
    m=sm.Logit(y,X).fit(disp=0,method="newton",maxiter=200,gtol=1e-8)
    ci=m.conf_int()
    cells=[]
    for c in X.columns:
        if c.startswith("g_"):
            cells.append("%s %.2f (%.2f-%.2f)"%(c[2:],np.exp(m.params[c]),np.exp(ci.loc[c,0]),np.exp(ci.loc[c,1])))
    print("  %-10s n=%6d AKI %4.1f%% | %s"%(label,len(d),100*y.mean()," | ".join(cells)))
    return m

for db,key in [("mimic","g_S"),("eicu","g_S")]:
    d=pd.read_parquet(O+"r3_%s.parquet"%db)
    print("\n===",db,"n=",len(d))
    for c in [c for c in d.columns if c.startswith("g_S")]:
        print("  ",c,pd.crosstab(d[c],d.aki24).to_dict())
    for s in ["S1","S2","S3","S4"]:
        if key+s in d.columns: fit(d,key+s,s)
