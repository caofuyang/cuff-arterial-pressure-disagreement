import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, time
NC=os.path.join(EICU_ROOT, "nurseCharting.csv.gz")
t0=time.time()
(pl.scan_csv(NC, schema_overrides={"patientunitstayid":pl.Int64,"nursingchartoffset":pl.Int64,"nursingchartvalue":pl.Utf8})
   .filter(pl.col("nursingchartcelltypevalname").is_in(["Invasive BP Mean","Non-Invasive BP Mean"])
           & pl.col("nursingchartoffset").is_between(0,1440))
   .with_columns(pl.col("nursingchartvalue").cast(pl.Float64, strict=False).alias("v"))
   .filter(pl.col("v").is_between(20,200))
   .select(["patientunitstayid","nursingchartoffset","nursingchartcelltypevalname","v"])
   .sink_parquet(os.path.join(OUT,"r15_eicu_nc24.parquet")))
print("done %.0fs"%(time.time()-t0))
