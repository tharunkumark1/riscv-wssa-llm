# Runtime Specification

## 1. Components
- Model loader: HBF weight map + scale tables
- Memory allocator: SRAM/HBM4/HBF arenas
- Scheduler: prefill vs decode, batching up to 4
- KV-cache manager: paged, FP8, eviction
- Tokenizer + sampler (on RISC-V)

## 2. No PyTorch on device
Lightweight C/C++ runtime; links compiled model object

## 3. Host interface
- Linux userspace; CLI + optional HTTP server
- No PCIe host I/F (standalone SoC board)

## 4. Scheduling
- Prefill: compute-bound, max throughput
- Decode: memory-bound, prefetch-driven
- Continuous batching
EOF