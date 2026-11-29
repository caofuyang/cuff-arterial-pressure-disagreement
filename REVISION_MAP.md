# Which script produces which number

Every estimate in the manuscript is produced by a script listed here. Scripts under `revision/` are the analyses added or changed for the revision; scripts under `01_data_extraction/` and `02_analysis/` are the original pipeline, with the pairing-file changes noted below.

| Output | Script | Input |
|---|---|---|
| Pairing, same-minute (`*_pairs_gap0.parquet`) and ±5 min (`*_pairs_t5.parquet`) | `01_data_extraction/{mimic,eicu,mover}_extract_pressure.py` | source databases |
| AKI, harmonised 24 h baseline + onset time | `revision/r1_aki.py`, `revision/r1_aki_eicu.py` | icustays, creatinine |
| Patient-level groups, all readings | `revision/r2_groups.py`, `revision/r2_eicu.py` | same-minute pairs |
| Severity proxies | `revision/r4_severity_mimic.py`, `r4_lactate.py`, `r4_vent.py`, `r4_eicu.py` | inputevents, labevents, chartevents, infusionDrug, lab, apachePatientResult |
| Table 4 and model sequence for Figure 3 | `revision/r3_models.py`, `r3b_models.py`, `r3c_models.py`, `r4b_models.py` | cohorts + severity |
| Table 3, patient-level agreement | `revision/r5_lab.py` | same-minute pairs |
| Cumulative area below 65 mmHg (Results text) | `revision/r5_mimic_area.py`, `r5_eicu_area.py`, `r5b_area.py` | same-minute pairs |
| Table 1, Supplementary Tables S5 and S7 | `revision/r6_mover.py` | EPIC case table, flowsheets |
| Figure 1, Figure 2 | `revision/r7_figures.py` | all of the above |
| Figure 3 | `revision/r16_fig3.py` | model outputs |
| Pressure-standardised mean difference (Table 1) | `revision/r8_pressure_matched.py` | same-minute pairs |
| Tables 1 and 2 | `revision/r9_tables.py` | cohorts |
| Supplementary Tables S1, S2, S4, S8 | `revision/r10_supp.py` | cohorts |
| Supplementary Table S9, fixed 24 h window | `revision/r14_window24.py`, `r15_eicu24.py` | cohorts |
| Supplementary Table S10, timestamp rounding | `revision/r17_extract.py`, `r17_extract_eicu.py` | chartevents, nurseCharting |
| Table 5 and Supplementary Table S11 | `revision/r18_screen.py` | r17 extracts |
| Figure 4 | `revision/r19_fig4.py` | r18 output (`out/screen.json`) |
| Supplementary Table S12, landmark analysis | `revision/landmark.py`, `landmark_eicu.py` | cohorts |
| Robustness checks | `revision/r11_fixes.py`, `r12_robust.py`, `r13_aki_robust.py` | cohorts |
| Supplementary Tables S3, S6 | `01_data_extraction/mimic_aki.py`, `02_analysis/eicu_admission_source.py` | creatinine, eICU patient table |

## Pairing file naming

`*_pairs_gap0.parquet` — same-minute pairs, used for every primary estimate.
`*_pairs_t5.parquet` — all pairings within ±5 minutes, used only for the matching-window sensitivity analysis.

The file previously named `mimic_pairs_primary.parquet` was in fact the ±2-minute smoothed variant. It is now written as `mimic_pairs_gap2_smoothed.parquet` by `02_analysis/pairing_method_comparison.py` and is not used by any analysis in the manuscript.
