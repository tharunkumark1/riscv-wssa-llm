# Interconnect Specification

## 1. Topology
- Masters: 2-core CPU cluster (directly on NoC), Prefetch DMA (master (data) port on NoC). Slaves: Prefetch DMA (slave (config) port), SRAM, HBF ctrl, HBM4 ctrl.
- DMA slave (config) port: bidirectional path on the NoC (CPU programs descriptors / reads status over the NoC).
- DMA master (data) port: bidirectional path on the NoC for bulk HBF->SRAM transfers, isolated from CPU control/activation traffic.
- AXI4 (64-bit/512-bit data) + NoC for tile-to-tile
- WSSA transport: the WSSA reuses the CPU memory port over the NoC (no dedicated AXI master); tile descriptors are issued by the core.
- Star/mesh hybrid: CPU-HBM-HBF on AXI; arrays on NoC

## 2. Clock domains
- Core: 2.5 GHz (stretch 3.0) default unified; WSSA/NoC: 3.0 GHz (CDC if core < 3.0)
- HBF UCIe: per HBF spec
- HBM4: per HBM4 spec

## 3. QoS
- Port isolation: CPU control/activations on CPU port; bulk weight prefetch on DMA port; no head-of-line blocking between them.
- Weight stream (HBF) high priority during decode
- KV traffic (HBM4) high priority during attention
- CPU control low priority

## 4. Coherence
- 2-core SMP within CPU cluster (shared L2, coherent); explicit flush/invalidate around DMA to WSSA/arrays.
- Non-coherent between CPU and arrays (explicit DMA)
- Cache coherence only within CPU cluster (if multi-core later)
