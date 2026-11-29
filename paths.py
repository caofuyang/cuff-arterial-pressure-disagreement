# -*- coding: utf-8 -*-
"""Central path configuration.

Edit the three source paths and WORKDIR to match your installation.  All
analysis scripts import from this file, so this is the only place that needs
to change.
"""
import os

# ---------------------------------------------------------------- sources
MIMIC_ROOT = r"E:\MIMIC-IV\data\mimic-iv-3.1"
EICU_ROOT = r"E:\eICU-CRD\data\eicu-collaborative-research-database-2.0"
MOVER_ROOT = r"E:\MOVER\data\EPIC_EMR\EMR"
MOVER_DERIVED = r"E:\MOVER\derived"
MOVER_FLOWS = r"E:\MOVER\data\flowsheets_cleaned"

# ------------------------------------------------------- working directory
WORKDIR = r"E:\occult_htn"

DERIVED = os.path.join(WORKDIR, "derived")
OUT = os.path.join(WORKDIR, "revision_2026-11", "out")
FIG = os.path.join(WORKDIR, "revision_2026-11", "figures")
