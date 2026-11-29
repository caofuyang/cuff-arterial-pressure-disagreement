import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, time
NC=os.path.join(EICU_ROOT, "nurseCharting.csv.gz")
t0=time.time()
(pl.scan_csv(NC, schema_overrides={"patientunitstayid":pl.Int64,"nursingchartoffset":pl.Int64,"nursingchartvalue":pl.Utf8})
   .filter(pl.col("nursingchartcelltypevalname").is_in(["Invasive BP Mean","Non-Invasive BP Mean"]))
   .with_columns(pl.col("nursingchartvalue").cast(pl.Float64, strict=False).alias("v"))
   .filter(pl.col("v").is_between(20,200))
   .select(["patientunitstayid","nursingchartoffset","nursingchartcelltypevalname","v"])
   .sink_parquet(os.path.join(OUT,"r17_eicu_bp_all.parquet")))
print("eicu %.0fs"%(time.time()-t0))
