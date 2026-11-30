# DRAM / KV-Cache Specification (2.5D HBM4)

## 1. Device
- 4x HBM4 stacks, ~192 GB total, ~11 TB/s aggregate
- 2.5D packaging on interposer

## 2. Usage
- KV cache (FP8): ~21.5 GB for 32K ctx / batch 4 / 70B
- Activations spillover if SRAM insufficient
- Optional weight cache for hot layers

## 3. KV layout
- Paged KV (vLLM-style) for variable context
- Per-layer K,V tensors; head-major
- FP8 quantization for capacity (2x vs FP16)

## 4. Bandwidth
- Decode: per-token KV read ~ (2*80*8*128*ctx) bytes; at 32K ctx ~ 5.3 GB/token/batch-item
- HBM4 aggregate must sustain KV + activation traffic
EOF