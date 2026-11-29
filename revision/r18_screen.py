import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, numpy as np, json
O = OUT + os.sep
def pairs_mimic():
    bp=pl.read_parquet(O+"r17_mimic_bp_all.parquet")
    art=bp.filter(pl.col("itemid")==220052).select(["stay_id","charttime","valuenum"]).unique(subset=["stay_id","charttime"],keep="first").rename({"valuenum":"a"})
    nib=bp.filter(pl.col("itemid")==220181).select(["stay_id","charttime","valuenum"]).unique(subset=["stay_id","charttime"],keep="first").rename({"valuenum":"n"})
    j=art.join(nib,on=["stay_id","charttime"],how="inner").select(["n","a"])
    return j["n"].to_numpy().astype(np.float32), j["a"].to_numpy().astype(np.float32)
def pairs_eicu():
    e=pl.read_parquet(O+"r17_eicu_bp_all.parquet")
    a=e.filter(pl.col("nursingchartcelltypevalname")=="Invasive BP Mean").unique(subset=["patientunitstayid","nursingchartoffset"],keep="first").select(["patientunitstayid","nursingchartoffset","v"]).rename({"v":"a"})
    b=e.filter(pl.col("nursingchartcelltypevalname")=="Non-Invasive BP Mean").unique(subset=["patientunitstayid","nursingchartoffset"],keep="first").select(["patientunitstayid","nursingchartoffset","v"]).rename({"v":"n"})
    j=a.join(b,on=["patientunitstayid","nursingchartoffset"],how="inner").select(["n","a"])
    return j["n"].to_numpy().astype(np.float32), j["a"].to_numpy().astype(np.float32)
import pandas as pd
mv=pd.read_parquet(O+"r6_mover_pairs.parquet"); mv=mv[mv.in_or&~mv.spike]
DATA=[("MOVER",mv.map_nibp.values.astype(np.float32),mv.map_art.values.astype(np.float32)),
      ("MIMIC-IV",*pairs_mimic()),("eICU-CRD",*pairs_eicu())]
res={}
for name,s,a in DATA:
    y=(a<65)
    s1=np.sort(s[y]); s0=np.sort(s[~y])
    ths=np.arange(35,141,0.5,dtype=np.float32)
    sens=np.searchsorted(s1,ths,side="left")/len(s1)
    spec=1-np.searchsorted(s0,ths,side="left")/len(s0)
    auc=float(np.trapezoid(sens,1-spec))
    i=np.argmax(sens>=0.90) if (sens>=0.90).any() else None
    row=dict(n=int(len(s)),prev=float(y.mean()),auc=abs(auc),
             cut90=float(ths[i]) if i is not None else None,spec90=float(1-spec[i]) if i is not None else None)
    for t in [60,65,70]:
        k=int(np.argmin(abs(ths-t))); row["sens%d"%t]=float(sens[k]); row["spec%d"%t]=float(spec[k])
    res[name]=row
    np.save(O+"roc_"+name.replace("-","")+".npy",np.vstack([1-spec,sens,ths]).astype(np.float32))
    del s1,s0
    print("%-10s n=%7d prev %4.1f%% AUC %.2f | cuff<65 sens %3.0f%% spec %3.0f%% | 90%% sens -> cuff %.1f (spec %.0f%%)"%(
        name,row["n"],100*row["prev"],row["auc"],100*row["sens65"],100*row["spec65"],row["cut90"] or -1,100*(row["spec90"] or 0)))
json.dump(res,open(O+"screen.json","w"),indent=1)
