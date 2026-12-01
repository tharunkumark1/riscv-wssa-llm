# Top-Level Specification: Local LLM Inference SoC

**Version:** 0.1  **Status:** Draft  **Target:** Desktop workstation, local LLM inference

## 1. Mission
Build an open, spec-driven SoC for fast local LLM inference by adding a native
`matmul` instruction to an open RISC-V core (CVA6) and a dedicated
weight-streaming systolic array (WSSA), fed by Sandisk HBF (weights) and
HBM4 (KV cache). Compiler lowers PyTorch models via LLVM 18.

## 2. Top-level block diagram
```
+-----------------------------------------------+   +----------------+   +-------------------------------+
|        MASTER CLUSTER (CPU + accel + DMA)     |   |                |   |        SLAVE DEVICES          |
|  +-----------------------------------------+  |   |                |   |  +-------------------------+  |
|  | RISC-V + WSSA (matmul ext)              |  |   |                |   |  | SRAM 8 MB               |  |
|  | 4x 32x32 attn + 1x 128x128 FFN (Linux)  |--+-->|   NoC / AXI4   |<->|  | (prefetch/acts)         |  |
|  +-----------------------------------------+  |   | (bidir master/ |   |  +-------------------------+  |
|  | Local Fabric                            |  |   |  slave boundary)|   |  +-------------------------+  |
|  +----+------------------------------------+  |   |                |   |  | HBF ctrl (UCIe)         |  |
|       |  (config path)                      |   |                |   |  | 1x Sandisk HBF Gen1     |  |
|  +----v------------------------------------+  |   |                |   |  | 512 GB, 1.6 TB/s        |  |
|  | Prefetch DMA Engine (descriptor-driven)  |--+-->|                |<->|  +-------------------------+  |
|  +-----------------------------------------+  |   |                |   |  +-------------------------+  |
|                                                |   |                |   |  | HBM4 ctrl               |  |
|                                                |   |                |   |  | 4 stacks ~192 GB        |  |
+-----------------------------------------------+   +----------------+   +-------------------------------+
   arrows are bidirectional (read + write)
   CPU path: CPU+WSSA -> Local Fabric -> NoC (config+control)
   DMA paths: Local Fabric -> DMA (config/status) ; DMA -> NoC (bulk data, isolated from CPU path)
```

## 3. Key specs
| Item | Value |
|---|---|
| Base CPU | CVA6 (RV64GC) + RVV + `matmul` ext |
| Attention arrays | 4 x 32x32 (4096 MACs total) |
| FFN array | 1 x 128x128 (16384 MACs) |
| Prefetch DMA | 1 engine, descriptor-driven, dedicated NoC port |
| Total peak | 20480 MACs = ~123 TFLOPS FP8 @3GHz |
| Frequency | 3.0 GHz |
| Precision (compute) | FP8 (FP32 accumulators) |
| Weight precision | INT4 (+ per-group scales in HBF) |
| KV cache precision | FP8 |
| HBF | 1x Sandisk Gen1: 512 GB, 1.6 TB/s read, UCIe |
| HBM | 4x HBM4 stacks (~192 GB), ~11 TB/s aggregate |
| On-chip SRAM | 8 MB |
| Max context | 32 K |
| Max batch | 4 (roofline target) |
| OS | Linux |
| Model primary | Llama 3.1 70B; also 8B |

## 4. Memory budget (32K ctx, batch 4, FP8 KV)
- KV cache ~ 21.5 GB (fits in 4x HBM4)
- Weights INT4 ~ 35 GB (fits in 1x HBF Gen1)

## 5. Decode characteristics
- Decode is memory-bound on HBF bandwidth; throughput/latency depend on context and batch.
- Prefetch (via DMA) hides HBF first-byte latency after warmup.
- See `tools/roofline/roofline.py` for analysis.

## 6. Dataflow
- Weights streamed from HBF into WSSA tiles (weight-stationary per tile)
- Activations/KV in HBM4; partial sums in SRAM
- FlashAttention mandatory for O(seq^2) memory control
- Prefetch DMA is configured by the CPU over the Local Fabric (bidir) and moves weight tiles HBF->SRAM over the NoC (bidir); CPU only issues descriptors
- MoE: dense-first; routing hooks reserved

## 7. Subsystem specs
See `docs/specs/` for detailed specs: cpu_core, systolic_array, hbf_subsystem,
dram_kv, interconnect, compiler, runtime, systemc_model, rtl_microarch,
verification, power_thermal.

## 8. Compiler
LLVM 18 + PyTorch 2.4 (compile-time). torch.compile lowering to custom RISC-V+matmul backend.
Passes: tiling, scheduling, FlashAttention, quantization (INT4/FP8), HBF prefetch insertion.

## 9. Verification
SystemC cycle-approx TLM + roofline (phase 1); RTL verification on TSMC 5 nm (functional + timing);
UVM/SVA coverage.

## 10. Risks
- HBF read latency (mitigate via prefetch + SRAM weight cache)
- CVA6 weakness on aux ops (mitigate via RVV; enhance CPU later)
- INT4 quality (group quantization; validate perplexity)
