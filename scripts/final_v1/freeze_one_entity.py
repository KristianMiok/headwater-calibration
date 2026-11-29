#!/usr/bin/env python3
"""Freeze the Protocol B predictor sets (VIF-reduced, for GLM and GAM) for one entity on one table,
with the unchanged code of trustworthy-sdm (r2/scripts/freeze_predictor_sets.py: same thresholds,
same seed). Only the entity list and the output path differ.

Usage: TS_MASTER_CSV=TABLE.csv freeze_one_entity.py FREEZE_SCRIPT.py "ENTITY" OUT.json
"""
import importlib.util, sys
from pathlib import Path
if len(sys.argv) != 4: sys.exit(__doc__)
script, entity, out = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("freeze_predictor_sets", script)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.ENTITIES = [entity]; mod.OUT_PATH = Path(out).resolve()
mod.main()
