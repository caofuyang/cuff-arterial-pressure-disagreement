import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np, statsmodels.api as sm, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, warnings; warnings.filterwarnings("ignore")
CAT=["neither","art_only","cuff_only","both"]; O = OUT + os.sep
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.linewidth":0.8,
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight"})
def est(d,gcol,cols):
    x=d.dropna(subset=[gcol,"aki24"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(x[gcol],categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=x[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(x.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=300); ci=m.conf_int()
    return {g[2:]:(np.exp(m.params[g]),np.exp(ci.loc[g,0]),np.exp(ci.loc[g,1])) for g in ["g_art_only","g_cuff_only","g_both"]}
rows=[]
for db,sev in [("mimic",["vaso","lactate","vent"]),("eicu",["vaso","lactate_max","apachescore"])]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db).reset_index()
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    base=["base","los","n_pairs"]
    for i,g in enumerate(["g_S1","g_S2","g_S3"]):
        for k,v in est(d,g,base).items(): rows.append(dict(db=db,spec=i,group=k,or_=v[0],lo=v[1],hi=v[2]))
    for k,v in est(d,"g_S4",base+sev).items(): rows.append(dict(db=db,spec=3,group=k,or_=v[0],lo=v[1],hi=v[2]))
    if db=="mimic":
        m=pd.read_parquet(O+"r14_mimic_win24.parquet")
        r4=pd.read_parquet(O+"r4_mimic.parquet").reset_index()
        j=r4[["stay_id","vaso","vent","lactate"]].drop_duplicates("stay_id")
        m=m.drop(columns=[c for c in ["vaso","vent","lactate"] if c in m.columns],errors="ignore").merge(j,on="stay_id",how="left")
        for c in ["vaso","vent","lactate"]: m[c]=m[c].fillna(0)
        m=m.rename(columns={"g":"g_S4","n":"n_pairs"})
        for k,v in est(m,"g_S4",["base","los","n_pairs","vaso","vent","lactate"]).items(): rows.append(dict(db=db,spec=4,group=k,or_=v[0],lo=v[1],hi=v[2]))
    else:
        e=pd.read_parquet(O+"r15_eicu_win24.parquet").rename(columns={"g":"g_S4","n":"n_pairs"})
        for k,v in est(e,"g_S4",["base","los","n_pairs","vaso","lactate_max","apachescore"]).items(): rows.append(dict(db=db,spec=4,group=k,or_=v[0],lo=v[1],hi=v[2]))
R=pd.DataFrame(rows)
labs=["paired,\nwhole stay","all readings,\nwhole stay","all readings,\n7 days","truncated at\nAKI onset\n+ severity","fixed 24 h\n+ severity"]
fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
mk={"art_only":"o","cuff_only":"s","both":"^"}; cl={"art_only":"#C1272D","cuff_only":"#0072B2","both":"0.25"}
for ax,db in zip(axes,["mimic","eicu"]):
    r=R[R.db==db]
    for grp in ["art_only","cuff_only","both"]:
        s=r[r.group==grp].sort_values("spec")
        ax.errorbar(s.spec,s.or_,yerr=[s.or_-s.lo,s.hi-s.or_],fmt=mk[grp]+"-",color=cl[grp],capsize=2,lw=1,ms=3.5,label=grp.replace("_"," "))
    ax.axhline(1,color="0.5",lw=.7,ls="--"); ax.set_yscale("log")
    ax.set_xticks(range(5)); ax.set_xticklabels(labs,fontsize=6)
    ax.set_title("MIMIC-IV" if db=="mimic" else "eICU-CRD",fontsize=9); ax.set_ylim(0.6,4.5)
    ax.set_yticks([0.6,0.8,1.0,1.5,2.0,3.0,4.0]); ax.set_yticklabels(["0.6","0.8","1.0","1.5","2.0","3.0","4.0"])
axes[0].set_ylabel("Odds ratio for AKI (log scale)")
axes[0].legend(frameon=False,fontsize=6.5,title="group",title_fontsize=6.5)
fig.savefig(os.path.join(FIG,"Figure_3.png"),dpi=600); print("ok")
