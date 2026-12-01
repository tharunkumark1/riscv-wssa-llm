# Systolic Array Specification (WSSA)

## 1. Topology
- 4 attention arrays: 32x32 each (4096 MACs total)
- 1 FFN array: 128x128 (16384 MACs)
- Weight-stationary per tile; weights stream from HBF

## 2. Processing element
- FP8 MAC with FP32 accumulator
- INT4 weight dequant to FP8 on load (per-group scale)
- Skew registers for input alignment; deskew on output

## 3. Dataflow (per tile)
1. Load weight tile (32x32 or 128x128) into PE array (stationary)
2. Stream activation tile
3. Accumulate partial sums (FP32) in SRAM
4. Drain output tile

## 4. Tiling
- Tile sizes divide 8192, 28672, 128, 32768
- Compiler generates tile schedule; double-buffered weights

## 5. Prefetch
- SRAM ring buffer for next weight tile from HBF
- Hide HBF latency after warmup

## 6. Interfaces
- Clock domain: 3.0 GHz (WSSA); async CDC to 2.5 GHz core if unified clock not used.
- AXI4 slave for control; streaming data ports to NoC
- Completion interrupt to CPU
