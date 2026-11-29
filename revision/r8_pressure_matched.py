import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
mv=pd.read_parquet(O+"r6_mover_pairs.parquet"); mv=mv[mv.in_or & ~mv.spike]
mi=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); mi=mi[mi.gap==0]
ec=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ec=ec[ec.gap==0]
DATA={"MOVER":mv,"MIMIC-IV":mi,"eICU-CRD":ec}
bins=[(40,50),(50,55),(55,60),(60,65),(65,70),(70,75),(75,80),(80,90),(90,100),(100,120)]
print("mean cuff-minus-arterial difference within arterial MAP bands")
print("%-10s"%"band"+"".join("%12s"%k for k in DATA))
for lo,hi in bins:
    row="%-10s"%("%d-%d"%(lo,hi))
    for k,d in DATA.items():
        s=d[(d.map_art>=lo)&(d.map_art<hi)]
        row+="%12s"%("%+.2f (%d)"%((s.map_nibp-s.map_art).mean(),len(s)) if len(s)>30 else "-")
    print(row)
print()
# distribution of arterial MAP by database (why the mean bias differs)
print("arterial MAP distribution (median, IQR, share <65):")
for k,d in DATA.items():
    print("  %-9s median %.1f  IQR %.1f-%.1f  <65: %.1f%%"%(k,d.map_art.median(),d.map_art.quantile(.25),d.map_art.quantile(.75),100*(d.map_art<65).mean()))
# direct standardisation: MOVER vs eICU/MIMIC using eICU pressure distribution
ref=ec.map_art
print("\ndirect standardisation of mean difference to the eICU arterial-MAP distribution:")
wb=np.histogram(ref,bins=np.arange(30,131,1))[0]; edges=np.arange(30,131,1)
for k,d in DATA.items():
    num=0; den=0
    for i in range(len(wb)):
        s=d[(d.map_art>=edges[i])&(d.map_art<edges[i+1])]
        if len(s)>=5: num+=wb[i]*(s.map_nibp-s.map_art).mean(); den+=wb[i]
    print("  %-9s crude %+.2f  standardised %+.2f"%(k,(d.map_nibp-d.map_art).mean(),num/den))
