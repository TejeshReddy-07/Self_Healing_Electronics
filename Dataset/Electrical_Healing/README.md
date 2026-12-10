# Electrical self-healing measurements

**Status: no measured data yet.** The original dataset has no electrical measurements on damaged
or healed specimens. This folder is where they go once the experiments in `PROTOCOL.md` are done.

## How to add data

1. Copy `TEMPLATE_electrical_healing.csv` to `electrical_healing_measurements.csv` in this folder.
2. Add one row per measurement (format below).
3. Run `python main.py`. The step "Electrical self-healing" validates the file and writes
   `Results/Tables/ehl_*.csv`, `Results/Figures/ehl_*.png` and updates the report.

If the file is absent, the step records "not run" in `Results/Tables/electrical_healing_status.csv`
and produces nothing else. **Never put simulated or estimated numbers in this file.**

## Columns

| Column | Allowed values | Meaning |
|---|---|---|
| specimen_id | text | Film or actuator identifier, e.g. `MA5-F03` |
| material | MA5, MI5, MA25, MI25 | Network |
| test_type | breakdown, resistance | Which measurement |
| state | pristine, damaged, healed | `breakdown` rows use pristine/healed only (the breakdown itself is the damage) |
| cycle | 0, 1, 2, ... | 0 = first (pristine) measurement; k = k-th healed measurement at the same site |
| healing_time_h | number | Healing time before this measurement (blank for pristine) |
| healing_temp_C | number | Healing temperature (blank for pristine) |
| site_id | text | Electrode site; healed values are paired with the pristine value of the **same** specimen and site |
| value | positive number | Breakdown field or resistance |
| unit | kV/mm (breakdown), ohm (resistance) | Checked by the code |
| date, operator, notes | text | Optional |

## Example rows (format illustration only - not data)

```
specimen_id,material,test_type,state,cycle,healing_time_h,healing_temp_C,site_id,value,unit
MA5-F01,MA5,breakdown,pristine,0,,,S1,<first breakdown field>,kV/mm
MA5-F01,MA5,breakdown,healed,1,24,25,S1,<breakdown field after 24 h healing>,kV/mm
MA5-F02,MA5,resistance,pristine,0,,,S1,<resistance before damage>,ohm
MA5-F02,MA5,resistance,damaged,0,0,25,S1,<resistance right after damage>,ohm
MA5-F02,MA5,resistance,healed,1,6,25,S1,<resistance after 6 h>,ohm
```

## What the code calculates

* Breakdown healing efficiency per site: E(healed, cycle k) / E(pristine) × 100 %
* Mean efficiency with bootstrap 95 % CI per material, healing condition and cycle
* Weibull fits (maximum likelihood) of first vs healed breakdown strength
* Wilcoxon signed-rank test (pristine vs healed, paired) and MA vs MI Mann-Whitney test with Hedges' g, Holm-corrected
* Insulation recovery in log space: (log R_healed − log R_damaged) / (log R_pristine − log R_damaged)
