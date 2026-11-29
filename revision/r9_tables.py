import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import pandas as pd, numpy as np
D=DERIVED + os.sep
O=OUT + os.sep
out=[]
def P(s): out.append(s); print(s)
mv=pd.read_parquet(O+"r6_mover_pairs.parquet"); mv=mv[mv.in_or & ~mv.spike]
mi=pd.read_parquet(D+"mimic_pairs_gap0.parquet"); mi=mi[mi.gap==0]
ec=pd.read_parquet(D+"eicu_pairs_gap0.parquet"); ec=ec[ec.gap==0]
P("=== TABLE 1 ===")
for k,d,key in [("MOVER",mv,"LOG_ID"),("MIMIC",mi,"stay_id"),("eICU",ec,"patientunitstayid")]:
    x=d.map_nibp-d.map_art
    P("%-6s cases %6d pairs %7d bias %+.2f (SD %.2f) LoA %+.1f/%+.1f cuff>art %.1f%%"%(
      k,d[key].nunique(),len(d),x.mean(),x.std(),x.mean()-1.96*x.std(),x.mean()+1.96*x.std(),100*(x>0).mean()))
    for t in (65,60,55):
        al=d.map_art<t; cl=d.map_nibp<t
        P("      @%d arterial-low %6d missed %4.1f%% | cuff-low %6d unconfirmed %4.1f%%"%(t,al.sum(),100*(al&~cl).sum()/al.sum(),cl.sum(),100*(cl&~al).sum()/cl.sum()))

P("\n=== TABLE 2 (patient level, >=5 paired readings, all readings used) ===")
# MIMIC / eICU cohorts already hold all-reading minima
for k,f,key in [("MIMIC","r5_mimic.parquet","stay_id"),("eICU","r5_eicu.parquet","patientunitstayid")]:
    c=pd.read_parquet(O+f)
    c=c[c.n_pairs>=5]
    P("%s cases>=5 pairs %d"%(k,len(c)))
    for t in (65,55):
        h=c[c.min_art_all<t]; P("   @%d arterial-low %d ; cuff never <%d: %d (%.1f%%)"%(t,len(h),t,(h.min_nib_all>=t).sum(),100*(h.min_nib_all>=t).mean()))
        hh=c[c.min_nib_all<t]; P("        cuff-low %d ; arterial never <%d: %d (%.1f%%)"%(len(hh),t,(hh.min_art_all>=t).sum(),100*(hh.min_art_all>=t).mean()))

P("\n=== MOVER patient level (OR window, all readings) ===")
a=pd.read_parquet(D+"mover_bp.parquet")
info=pd.read_csv(os.path.join(MOVER_ROOT, "patient_information.csv"),usecols=["LOG_ID","IN_OR_DTTM","OUT_OR_DTTM"]).drop_duplicates("LOG_ID")
for cc in ["IN_OR_DTTM","OUT_OR_DTTM"]: info[cc]=pd.to_datetime(info[cc],format="%m/%d/%y %H:%M",errors="coerce")
a["ts"]=pd.to_datetime(a.tmin,unit="m"); a=a.merge(info,on="LOG_ID",how="left")
a=a[(a.ts>=a.IN_OR_DTTM)&(a.ts<=a.OUT_OR_DTTM)]
g=a.groupby("LOG_ID").cls.agg(lambda s:set(s))
pairs5=mv.groupby("LOG_ID").size(); ids=set(pairs5[pairs5>=5].index)
m=a[a.LOG_ID.isin(ids)].groupby(["LOG_ID","cls"]).map_value.min().unstack()
m=m.dropna()
P("MOVER cases >=5 pairs in OR: %d"%len(m))
for t in (65,55):
    h=m[m.art<t]; P("   @%d arterial-low %d ; cuff never <%d: %d (%.1f%%)"%(t,len(h),t,(h.nibp>=t).sum(),100*(h.nibp>=t).mean()))
    hh=m[m.nibp<t]; P("        cuff-low %d ; arterial never <%d: %d (%.1f%%)"%(len(hh),t,(hh.art>=t).sum(),100*(hh.art>=t).mean()))

P("\n=== TABLE 3 (AKI, corrected exposure) ===")
for db,sev in [("mimic",["vaso","lactate","vent"]),("eicu",["vaso","lactate_max","apachescore"])]:
    c=pd.read_parquet(O+"r5_%s.parquet"%db)
    c=c.dropna(subset=["aki24","base","los","n_pairs","g_S4"])
    P("%s n=%d AKI %.1f%%"%(db,len(c),100*c.aki24.mean()))
    t=c.groupby("g_S4").aki24.agg(["size","mean"]).reindex(["neither","cuff_only","art_only","both"])
    for g,r in t.iterrows(): P("   %-10s n=%5d AKI %4.1f%%"%(g,r["size"],100*r["mean"]))
open(O+"tables_v2.md","w").write("\n".join(out))
