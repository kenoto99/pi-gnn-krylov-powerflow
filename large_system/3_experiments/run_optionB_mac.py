"""Large-system timing runs behind Sections V and VI of the paper.

Solvers: sparse LU, ILU-GMRES (rebuilt or reused), GCRO-DR and GCRO-DR with
forced recycling; the Jacobian is assembled from a precomputed pattern.

Runs, in order:
  1. 1_solver/validate_phase1.py        sparse solver vs pandapower
  2. 1_solver/loading_sweep_phase1.py   loading sweep, 3 repeats
  3. 2_pilot/nose_scan_phase2.py        nose scan, 10 repeats per point
  4. 2_pilot/oracle_phase2.py           oracle deflation bound

Run from the 3_experiments folder:
  caffeinate -i python3 run_optionB_mac.py
Results go to ../results/ and overwrite the CSV files there; copy them first if you
want to keep the published ones. Earlier runs are in ../results/superseded/.
Expected run time on an M1 Pro: about 10-20 minutes.
"""
import os, sys, time, runpy, platform

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "1_solver"))
sys.path.insert(0, os.path.join(ROOT, "2_pilot"))

print("python", platform.python_version(), "|", platform.platform())

import pf_solver
print("Solvers:", ", ".join(pf_solver.SOLVERS))
print("Jacobian:", "fast pattern-based" if hasattr(pf_solver, "_jac_pattern") else "reference")
t0 = time.time()

for path in ["1_solver/validate_phase1.py", "1_solver/loading_sweep_phase1.py"]:
    print("\n=== running", path, flush=True)
    runpy.run_path(os.path.join(ROOT, path), run_name="__main__")

import nose_scan_phase2 as NS
NS.REPEATS = 10
print("\n=== running 2_pilot/nose_scan_phase2.py (10 repeats)", flush=True)
NS.main()

import oracle_phase2 as OR
print("\n=== running 2_pilot/oracle_phase2.py", flush=True)
OR.main()

print("\nall done in %.1f min" % ((time.time() - t0) / 60))
