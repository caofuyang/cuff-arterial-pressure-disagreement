import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D=DERIVED + os.sep
O=OUT + os.sep
F=FIG + os.sep
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.linewidth":0.8,
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight"})
COL={"MOVER":"#C1272D","MIMIC-IV":"#0072B2","eICU-CRD":"#009E73"}
mv=pd.read_parquet(O+"r6_mover_pairs.parquet"); mv=mv[mv.in_or & ~mv.spike]
mi=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); mi=mi[mi.gap==0]
ec=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ec=ec[ec.gap==0]
DATA={"MOVER":mv,"MIMIC-IV":mi,"eICU-CRD":ec}

# ---------- Figure 1: conditional distribution of difference across arterial MAP
fig,axes=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True)
bins=np.arange(40,116,5)
for ax,(k,d) in zip(axes,DATA.items()):
    d=d[(d.map_art>=40)&(d.map_art<115)]
    idx=np.digitize(d.map_art,bins)-1
    qs=[]
    for i in range(len(bins)-1):
        x=(d.map_nibp-d.map_art)[idx==i]
        qs.append(x.quantile([.1,.25,.5,.75,.9]).values if len(x)>=50 else [np.nan]*5)
    q=np.array(qs); c=(bins[:-1]+2.5)
    ax.fill_between(c,q[:,0],q[:,4],color=COL[k],alpha=.15,lw=0)
    ax.fill_between(c,q[:,1],q[:,3],color=COL[k],alpha=.30,lw=0)
    ax.plot(c,q[:,2],color=COL[k],lw=1.6)
    ax.axhline(0,color="0.35",lw=.7,ls="--")
    ax.set_xlim(40,115); ax.set_ylim(-45,35)
    ax.set_xlabel("Arterial MAP (mmHg)")
    ax.set_title(k,fontsize=9)
axes[0].set_ylabel("Cuff minus arterial MAP (mmHg)")

fig.savefig(F+"Figure_1.png",dpi=600); plt.close(fig)

# ---------- Figure 2: discordance by threshold
fig,axes=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True)
for ax,(k,d) in zip(axes,DATA.items()):
    ths=[55,60,65]; miss=[];unc=[]
    for t in ths:
        al=d.map_art<t; cl=d.map_nibp<t
        miss.append(100*(al&~cl).sum()/max(al.sum(),1)); unc.append(100*(cl&~al).sum()/max(cl.sum(),1))
    x=np.arange(len(ths))
    ax.plot(x,miss,"o-",color=COL[k],label="arterial low, cuff not")
    ax.plot(x,unc,"s--",color="0.35",label="cuff low, arterial not")
    ax.set_xticks(x); ax.set_xticklabels(ths); ax.set_xlabel("MAP threshold (mmHg)")
    ax.set_ylim(0,100); ax.set_title(k,fontsize=9)
axes[0].set_ylabel("% of readings at that threshold")
axes[0].legend(frameon=False,fontsize=6.5,loc="lower right")
fig.savefig(F+"Figure_2.png",dpi=600); plt.close(fig)

# ---------- Figure 3: attenuation of AKI association across specifications
specs=[("paired,\nwhole stay",None),("all readings,\n7 days",None),("before AKI onset",None),("+ severity",None)]
rows=[]
import statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
CAT=["neither","art_only","cuff_only","both"]
def est(d,gcol,cols):
    d=d.dropna(subset=[gcol,"aki24","base","los","n_pairs"]+cols).reset_index(drop=True)
    X=pd.get_dummies(pd.Categorical(d[gcol],categories=CAT),prefix="g").astype(float).drop(columns=["g_neither"])
    for c in cols:
        v=d[c].astype(float); sd=v.std(); X[c]=((v-v.mean())/sd) if sd>0 else 0.0
    X=sm.add_constant(X,has_constant="add")
    m=sm.Logit(d.aki24.astype(float),X).fit(disp=0,method="newton",maxiter=200); ci=m.conf_int()
    return {g[2:]:(np.exp(m.params[g]),np.exp(ci.loc[g,0]),np.exp(ci.loc[g,1])) for g in ["g_art_only","g_cuff_only","g_both"]}
for db,sev in [("mimic",["vaso","lactate","vent"]),("eicu",["vaso","lactate_max","apachescore"])]:
    d=pd.read_parquet(O+"r5_%s.parquet"%db)
    if db=="eicu": d["apachescore"]=d["apachescore"].fillna(d["apachescore"].median())
    for i,(lab,_) in enumerate(specs):
        g="g_S1" if i==0 else ("g_S2" if i==1 else "g_S3" if i==2 else "g_S4")
        cols=["base","los","n_pairs"]+(sev if i==3 else [])
        r=est(d,g,cols)
        for grp,(o,lo,hi) in r.items(): rows.append(dict(db=db,spec=i,group=grp,or_=o,lo=lo,hi=hi))
R=pd.DataFrame(rows)
fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
mk={"art_only":"o","cuff_only":"s","both":"^"}; cl={"art_only":"#C1272D","cuff_only":"#0072B2","both":"0.25"}
for ax,db in zip(axes,["mimic","eicu"]):
    r=R[R.db==db]
    for grp in ["art_only","cuff_only","both"]:
        s=r[r.group==grp].sort_values("spec")
        ax.errorbar(s.spec,s.or_,yerr=[s.or_-s.lo,s.hi-s.or_],fmt=mk[grp]+"-",color=cl[grp],
                    capsize=2,lw=1,ms=3.5,label=grp.replace("_"," "))
    ax.axhline(1,color="0.5",lw=.7,ls="--"); ax.set_yscale("log")
    ax.set_xticks(range(len(specs))); ax.set_xticklabels([s[0] for s in specs],fontsize=6.5)
    ax.set_title("MIMIC-IV" if db=="mimic" else "eICU-CRD",fontsize=8)
    ax.set_ylim(0.6,4.5)
axes[0].set_ylabel("Odds ratio for AKI (log scale)")
axes[0].legend(frameon=False,fontsize=6.5,title="group",title_fontsize=6.5)
fig.savefig(F+"Figure_3.png",dpi=600); plt.close(fig)
print("figures written")
