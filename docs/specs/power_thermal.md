# Power & Thermal Specification

## 1. Budget
- Target load: ~160-200 W (desktop, 500 W PSU)

## 2. Breakdown (estimate)
- Compute (arrays): 45-75 W
- HBM4 (4 stacks): ~60 W
- SRAM (64 MB): ~5-10 W (area/power significant; verify against budget)
- HBF read: 20-30 W
- CPU/NoC/IO: ~30-40 W

## 3. Modeling
- Analytical: activity factors per block, per-op energy
- SystemC power annotations (phase 2)

## 4. Thermal
- Air-cooled desktop heatsink; junction temp < 100 C
- Throttling policy if exceeded
