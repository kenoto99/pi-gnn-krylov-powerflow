# Feeder-data verification

- `cmp_matpower.py RADIAL_DIR` compares the 33-bus table in `base.py` and the 69-bus table in `feeder69.py` with the MATPOWER files `case33bw.m` and `case69.m` (MATPOWER repository, `data/`, BSD license). Output: `feeder_check_output.txt`.
- `repro_daily.py RADIAL_DIR` runs Newton-Raphson for scenarios S1 to S6 on both feeders and prints the minimum voltage, maximum voltage (pu) and daily loss (kWh). Output: `daily_table_reproduction.txt`, identical to Table V of the manuscript.

Both scripts need only numpy. Run on 4 December 2026.
