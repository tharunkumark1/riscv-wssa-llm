# Prefetch DMA Engine Specification

## 1. Purpose
Offload weight-tile movement from HBF to SRAM so the CPU is not on the
critical path and HBF bandwidth stays saturated (double-buffered prefetch).

## 2. Placement
- DMA is a separate device on the NoC with two ports: slave (config) and master (data). It is not autonomous.
- Slave (config) interface: bidirectional NoC slave port (CPU programs descriptors, reads status over the NoC).
- Master (data) interface: bidirectional NoC master port for bulk HBF->SRAM transfers (isolated from CPU traffic).
- DMA is not autonomous: it requires CPU configuration over the fabric before running.
Separate NoC master (not inside HBF controller). Compiler configures it via
descriptors; CPU only kicks channels.

## 3. Descriptors
- Source address (HBF), destination (SRAM), size, stride, count
- Channel ID, priority, completion interrupt
- Double-buffer select (ping/pong)

## 4. Operation
1. CPU writes descriptor to DMA register file
2. DMA streams HBF -> SRAM over NoC (read HBF, write SRAM)
3. Completion interrupt to CPU; next descriptor prefetch (if queued)
4. WSSA consumes prefetched tile from SRAM

## 5. Channels
- At least 2 channels: weights (HBF->SRAM) and KV spill (HBM4<->SRAM)
- Round-robin with priority for weight stream during decode

## 6. QoS
- Weight prefetch highest priority during decode
- Backpressure from SRAM full stalls DMA

## 7. Rationale
- CPU offload: no per-tile memcpy on critical path
- Sustains 1.6 TB/s HBF bandwidth
- Hides HBF first-byte latency after warmup
- Compiler-controlled: tiling pass emits descriptors
