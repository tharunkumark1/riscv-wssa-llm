# Power & Thermal Specification

## 1. Budget
- Target load: ~115-135 W (desktop, 300 W PSU)

## 2. Breakdown (estimate)
- Compute (arrays): 15-25 W
- HBM4 (4 stacks): ~60 W
- HBF read: 20-30 W
- CPU/NoC/IO: ~20 W

## 3. Modeling
- Analytical: activity factors per block, per-op energy
- SystemC power annotations (phase 2)

## 4. Thermal
- Air-cooled desktop heatsink; junction temp < 100 C
- Throttling policy if exceeded
EOF