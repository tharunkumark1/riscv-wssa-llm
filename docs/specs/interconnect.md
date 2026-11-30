# Interconnect Specification

## 1. Topology
- Masters: CPU, Prefetch DMA. Slaves: SRAM, HBF ctrl, HBM4 ctrl.
- AXI4 (64-bit/512-bit data) + NoC for tile-to-tile
- Star/mesh hybrid: CPU-HBM-HBF on AXI; arrays on NoC

## 2. Clock domains
- Core/NoC: 1.0 GHz
- HBF UCIe: per Sandisk spec
- HBM4: per HBM4 spec

## 3. QoS
- Weight stream (HBF) high priority during decode
- KV traffic (HBM4) high priority during attention
- CPU control low priority

## 4. Coherence
- Non-coherent between CPU and arrays (explicit DMA)
- Cache coherence only within CPU cluster (if multi-core later)
EOF