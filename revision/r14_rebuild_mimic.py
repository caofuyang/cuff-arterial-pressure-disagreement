import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DERIVED, OUT, FIG, MIMIC_ROOT, EICU_ROOT, MOVER_ROOT
import polars as pl, time
C=os.path.join(MIMIC_ROOT, "icu", "chartevents.csv.gz")
O=os.path.join(OUT,"r14_mimic_bp24.parquet")
t0=time.time()
(pl.scan_csv(C, schema_overrides={"stay_id":pl.Int64,"itemid":pl.Int32,"valuenum":pl.Float64})
   .filter(pl.col("itemid").is_in([220052,220181]) & pl.col("valuenum").is_between(20,200))
   .select(["stay_id","charttime","itemid","valuenum"])
   .sink_parquet(O))
print("done %.0fs"%(time.time()-t0), pl.read_parquet(O).shape)
