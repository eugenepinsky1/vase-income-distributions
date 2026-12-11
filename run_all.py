"""Run every replication script in order. Usage: python run_all.py"""
import runpy
import sys
import time
from pathlib import Path

SCRIPTS = ["s01_digitize_profiles", "s02_amphora_statistics", "s03_spiral_fits", "s04_estimators",
           "s05_irs", "s06_lifetables", "s07_oews", "s08_reference_descriptors"]

here = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(here))
for s in SCRIPTS:
    t = time.time()
    print(f"\n===== {s} =====")
    runpy.run_path(str(here / f"{s}.py"), run_name="__main__")
    print(f"({time.time() - t:.0f} s)")
