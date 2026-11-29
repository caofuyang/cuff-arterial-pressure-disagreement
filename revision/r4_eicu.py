import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, time
E=EICU_ROOT + os.sep
O=OUT + os.sep
t0=time.time()
# APACHE score
(pl.scan_csv(E+"apachePatientResult.csv.gz")
   .select(["patientunitstayid","apachescore","predictedicumortality","acutephysiologyscore"])
   .unique(subset=["patientunitstayid"],keep="first")
   .sink_parquet(O+"r4_eicu_apache.parquet"))
print("apache %.0fs"%(time.time()-t0),flush=True)
# vasopressors
vp=["norepinephrine","epinephrine","dopamine","vasopressin","phenylephrine"]
(pl.scan_csv(E+"infusionDrug.csv.gz")
   .with_columns(pl.col("drugname").cast(pl.Utf8).str.to_lowercase().alias("dn"))
   .filter(pl.any_horizontal([pl.col("dn").str.contains(v) for v in vp]))
   .select(["patientunitstayid"]).unique().sink_parquet(O+"r4_eicu_vaso.parquet"))
print("vaso %.0fs"%(time.time()-t0),flush=True)
# lactate in first 24h
(pl.scan_csv(E+"lab.csv.gz", schema_overrides={"patientunitstayid":pl.Int64,"labresultoffset":pl.Int64,"labresult":pl.Float64})
   .with_columns(pl.col("labname").cast(pl.Utf8).str.to_lowercase().alias("ln"))
   .filter((pl.col("ln")=="lactate") & pl.col("labresultoffset").is_between(0,1440) & pl.col("labresult").is_between(0.1,30))
   .group_by("patientunitstayid").agg(pl.col("labresult").max().alias("lactate_max"))
   .sink_parquet(O+"r4_eicu_lactate.parquet"))
print("lactate %.0fs"%(time.time()-t0),flush=True)
