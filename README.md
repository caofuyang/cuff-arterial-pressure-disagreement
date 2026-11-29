# Disagreement between non-invasive and invasive mean arterial pressure

Analysis code supporting the manuscript:

> **Non-invasive and invasive mean arterial pressure disagree in opposite directions in the operating room and the intensive care unit: 1.21 million paired measurements from three databases**

---

## What this code does

The study pairs non-invasive (cuff) and invasive (arterial line) mean arterial pressure readings recorded in the same minute in three public databases. It asks:

1. how large is the disagreement, and how does it vary with the pressure being measured?
2. how often is an arterial reading below 65 mmHg accompanied by a cuff reading at or above it, and what are the operating characteristics of the cuff as a test for arterial hypotension?
3. was hypotension that the cuff did not show associated with acute kidney injury, once the exposure window and severity are handled correctly?

The revised manuscript reports that the association with acute kidney injury does not survive correction of the exposure window and adjustment for severity, and that the cuff–arterial difference is pressure-dependent in all three databases.

---

## Data sources

The source data are not included. They are governed by data use agreements and must be obtained from the original providers.

| Database | Provider | Access |
|---|---|---|
| MOVER | UC Irvine | https://mover.ics.uci.edu/ — free, data usage agreement |
| MIMIC-IV v3.1 | PhysioNet | https://physionet.org/content/mimiciv/ — credentialed |
| eICU-CRD v2.0 | PhysioNet | https://physionet.org/content/eicu-crd/ — credentialed |

---

## Requirements

```
python >= 3.10
pip install -r requirements.txt
```

---

## Paths

All scripts import their paths from **`paths.py`**. Edit the four source locations and `WORKDIR` there; nothing else needs to change. The values shipped in `paths.py` are those used in the original analysis.

Derived files are written to `WORKDIR/derived`, revision outputs to `WORKDIR/revision_2026-11/out`, and figures to `WORKDIR/revision_2026-11/figures`.

---

## Repository structure

```
paths.py                          central path configuration

01_data_extraction/
  mimic_extract_pressure.py       arterial (item 220052) and cuff (220181) MAP
                                  from chartevents; same-minute pairing
  eicu_extract_pressure.py        "Invasive BP Mean" / "Non-Invasive BP Mean"
                                  from nurseCharting
  mover_extract_pressure.py       labelled arterial and cuff MAP from EPIC
                                  flowsheets; documents the exclusion of the
                                  unlabelled generic "MAP (mmHg)" field
  mimic_aki.py                    KDIGO AKI from labevents (24 h baseline)
  eicu_aki.py                     KDIGO AKI from the eICU lab table
  mover_aki.py                    postoperative AKI (positive-control use only)

02_analysis/
  value_granularity_check.py      why INSPIRE was excluded (low value resolution)
  pairing_method_comparison.py    same-minute vs nearest ±5 min vs smoothed
  same_minute_vs_wider_windows.py sensitivity of agreement to matching window
  patient_level_misclassification.py  patients whose arterial hypotension was
                                  never shown by the cuff
  lowest_map_robustness.py        lowest arterial MAP as a continuous exposure
  pressure_threshold_analysis.py  reading-level discordance at 65/60/55 mmHg
  hypotension_group_analysis.py   four-group AKI comparison
  group_analysis_stratified.py    the four-group analysis by paired-reading count
  cumulative_burden_sensitivity.py area below threshold, across specifications
  mover_outcome_sensitivity.py    MOVER outcome analysis and positive control
  eicu_admission_source.py        discordance by ICU admission source

03_figures/
  make_figures.py                 Figures 1 and 2

revision/
  r1_aki.py, r1_aki_eicu.py       harmonised 24 h baseline + AKI onset time
  r2_groups.py, r2_eicu.py        patient-level groups, all readings
  r3_models.py, r3b_models.py, r3c_models.py, r4b_models.py
                                  model sequence for Table 4 / Figure 3
  r4_severity_mimic.py, r4_lactate.py, r4_vent.py, r4_eicu.py
                                  severity proxies
  r5_lab.py                       patient-level agreement (Table 3)
  r5_mimic_area.py, r5_eicu_area.py, r5b_area.py
                                  cumulative area below 65 mmHg
  r6_mover.py                     MOVER anaesthesia window + arterial artefact
                                  filter (Table 1, S5, S7)
  r7_figures.py                   Figures 1–3
  r8_pressure_matched.py          pressure-standardised mean difference
  r9_tables.py                    Tables 1 and 2
  r10_supp.py                     Supplementary Tables S1, S2, S4, S8
  r11_fixes.py, r12_robust.py, r13_aki_robust.py
                                  robustness checks
  r14_window24.py, r15_eicu24.py  fixed 24 h exposure window (S9)
  r16_fig3.py                     Figure 3
  r17_extract.py, r17_extract_eicu.py
                                  blood-pressure extracts for S10 and Figure 4
  r18_screen.py                   cuff operating characteristics (Table 5, S11)
  r19_fig4.py                     Figure 4
  landmark.py, landmark_eicu.py   landmark analysis (S12)
```

---

## Pairing files

`*_pairs_gap0.parquet` contains readings recorded in the **same minute**. Every primary estimate in the manuscript uses these files. `*_pairs_t5.parquet` contains all pairings within ±5 minutes and is used only for the matching-window sensitivity analysis. The file previously named `mimic_pairs_primary.parquet` was in fact the ±2-minute smoothed variant; it is now written as `mimic_pairs_gap2_smoothed.parquet` by `02_analysis/pairing_method_comparison.py` and is not used by any analysis in the manuscript.

---

## Suggested run order

1. `01_data_extraction/`: run the three `*_extract_pressure.py` scripts, then `mimic_aki.py` and `eicu_aki.py` (`mover_aki.py` only for the positive-control sensitivity analysis).
2. `revision/`: `r6_mover.py`, `r1_aki.py`, `r1_aki_eicu.py`, `r2_groups.py`, `r2_eicu.py`, then the model scripts (`r3*`, `r4*`), then `r5*`, `r7_figures.py`, `r8_pressure_matched.py`, `r9_tables.py`, `r10_supp.py`, `r14_window24.py`, `r15_eicu24.py`, `r16_fig3.py`, `r17_extract*.py`, `r18_screen.py`, `r19_fig4.py`, `landmark*.py`.
3. `03_figures/make_figures.py` for Figures 1 and 2.

`REVISION_MAP.md` lists which script produces each table, figure and supplementary table.

---

## A note on INSPIRE

An earlier version also used the INSPIRE perioperative database. It was excluded because `value_granularity_check.py` showed that its intraoperative blood pressure values are recorded at very low resolution — 20 distinct values for invasive mean pressure and 21 for non-invasive, against 181–493 in the databases used here — consistent with percentile categorisation for de-identification. Absolute thresholds such as 65 mmHg cannot be applied to such data.

---

## Statistical notes

1. **`statsmodels` does not add an intercept automatically.** A logistic model without one returns group-specific odds rather than odds ratios.
2. **L-BFGS can stall without converging when continuous covariates differ widely in scale.** Continuous covariates are standardised before fitting, and convergence is checked explicitly.

---

## Licence

MIT Licence (see `LICENSE`). The source data remain subject to their own licences and are not covered.

## Citation

If you use this code, please cite the manuscript above.
