import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, time
M=os.path.join(MIMIC_ROOT, "hosp", "labevents.csv.gz")
O=os.path.join(OUT, "r4_lactate.parquet")
t0=time.time()
(
 pl.scan_csv(M, schema_overrides={"subject_id":pl.Int64,"hadm_id":pl.Int64,"itemid":pl.Int32,"valuenum":pl.Float64})
   .filter((pl.col("itemid")==50813) & pl.col("valuenum").is_between(0.1,30))
   .select(["subject_id","hadm_id","charttime","valuenum"])
   .sink_parquet(O)
)
print("done %.0fs"%(time.time()-t0))
print(pl.read_parquet(O).shape)
