import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = OUT + os.sep; plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.linewidth":0.8,
 "axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight"})
COL={"MOVER":"#C1272D","MIMIC-IV":"#0072B2","eICU-CRD":"#009E73"}
res=json.load(open(O+"screen.json"))
fig,axes=plt.subplots(1,2,figsize=(7.2,3.0))
fig.subplots_adjust(wspace=0.42)
ax=axes[0]
for k in ["MOVER","MIMIC-IV","eICU-CRD"]:
    d=np.load(O+"roc_"+k.replace("-","")+".npy")
    ax.plot(d[0],d[1],color=COL[k],lw=1.5,label="%s (AUC %.2f)"%(k,res[k]["auc"]))
ax.plot([0,1],[0,1],color="0.6",lw=.7,ls="--")
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_title("Cuff as a test for arterial MAP < 65",fontsize=8.5)
ax.legend(frameon=False,fontsize=6.5,loc="lower right"); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax=axes[1]
for k in ["MOVER","MIMIC-IV","eICU-CRD"]:
    d=np.load(O+"roc_"+k.replace("-","")+".npy")
    sp,se,th=d[0],d[1],d[2]; m=(th>=50)&(th<=85)
    ax.plot(th[m],100*se[m],color=COL[k],lw=1.4,label=k+" sensitivity")
    ax.plot(th[m],100*(1-sp[m]),color=COL[k],lw=1.1,ls="--")
ax.axhline(90,color="0.5",lw=.7,ls=":")
ax.axvline(65,color="0.75",lw=.7)
ax.set_xlabel("Cuff threshold (mmHg)"); ax.set_ylabel("Sensitivity (solid), specificity (dashed), %")
ax.set_title("Conventional cutoff of 65 mmHg marked",fontsize=8.5)
ax.set_ylim(0,100); ax.set_xlim(50,85)
for k in ["MOVER","MIMIC-IV","eICU-CRD"]:
    d=np.load(O+"roc_"+k.replace("-","")+".npy"); sp,se,th=d[0],d[1],d[2]
    j=np.argmin(abs(th-68)); ax.annotate(k,(69,100*se[j]-6),fontsize=6.5,color=COL[k],ha="left")
fig.savefig(os.path.join(FIG,"Figure_4.png"),dpi=600); print("ok")
