"""Run every replication script in order.

Usage: python run_all.py          (s01-s09, s12-s14; about 5 minutes)
       python run_all.py --mc     (also the Monte Carlo study s10-s11; about 15 more minutes)
"""
import runpy
import sys
import time
from pathlib import Path

SCRIPTS = ["s01_digitize_profiles", "s02_amphora_statistics", "s03_spiral_fits", "s04_estimators",
           "s05_irs", "s06_lifetables", "s07_oews", "s08_reference_descriptors",
           "s09_revision_analyses", "s12_amphora_uncertainty", "s13_toy_examples", "s14_transport"]
if "--mc" in sys.argv:
    SCRIPTS += ["s10_montecarlo", "s11_montecarlo_bracketwise"]

here = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(here))
for s in SCRIPTS:
    t = time.time()
    print(f"\n===== {s} =====")
    runpy.run_path(str(here / f"{s}.py"), run_name="__main__")
    print(f"({time.time() - t:.0f} s)")
