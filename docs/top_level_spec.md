# Top-Level Specification: Local LLM Inference SoC

**Version:** 0.1  **Status:** Draft  **Target:** Desktop workstation, local LLM inference

## 1. Mission
Build an open, spec-driven SoC for fast local LLM inference by adding a native
`matmul` instruction to an open RISC-V core (CVA6) and a dedicated
weight-streaming systolic array (WSSA), fed by HBF (weights) and
HBM4 (KV cache). Compiler lowers PyTorch models via LLVM 18.

## 2. Top-level block diagram
```
+--------------------------------------------------------------+      +------------------+      +-------------------------+
|                   MASTER CLUSTER                             |      |                  |      |      SLAVE DEVICES      |
|  +--------------------------------------------------------+  |      |                  |      |  +-------------------+  |
|  | RISC-V + WSSA (matmul ext)                            |  |      |                  |      |  | SRAM 64 MB        |  |
|  | 4x 32x32 attn + 1x 128x128 FFN (Linux runtime)        |--+----->|   NoC / AXI4     |<---->|  | (prefetch/acts)   |  |
|  +--------------------------------------------------------+  |      | (bidir master/   |      |  +-------------------+  |
+--------------------------------------------------------------+      |  slave boundary) |      |  +-------------------+  |
                                                                       |                  |<---->|  | HBF Ctrl (UCIe)   |  |
+--------------------------------------------------------------+      |                  |      |  | 512 GB, 1.6 TB/s  |  |
|  Prefetch DMA Engine (master+slave, descriptor-driven)        |<---->|                  |      |  +-------------------+  |
|                                                              |  ^   |                  |      |  +-------------------+  |
|                                                              |  |   |                  |<---->|  | HBM4 Ctrl         |  |
+--------------------------------------------------------------+  +---+                  |      |  | 4 stacks ~192 GB  |  |
                                                                       +------------------+      |  +-------------------+  |
                                                                                                   +-------------------------+

arrows are bidirectional (read + write)
```

## 3. Key specs
| Item | Value |
|---|---|
| Base CPU | 2-core CVA6 (RV64GC) + RVV + `matmul` ext (prototyping; upgrade path to XiangShan/Rocket) |
| Attention arrays | 4 x 32x32 (4096 MACs total) |
| FFN array | 1 x 128x128 (16384 MACs) |
| Prefetch DMA | 1 engine, descriptor-driven, dedicated NoC port |
| Total peak | 20480 MACs = ~123 TFLOPS FP8 @3GHz |
| Core frequency | 2.5 GHz (stretch 3.0) |
| WSSA/NoC frequency | 3.0 GHz |
| Precision (compute) | FP8 (FP32 accumulators) |
| Weight precision | INT4 (+ per-group scales in HBF) |
| KV cache precision | FP8 |
| HBF | 512 GB, 1.6 TB/s read, UCIe |
| HBM | 4x HBM4 stacks (~192 GB), ~11 TB/s aggregate |
| On-chip SRAM | 64 MB (latency hiding, see tools/sram_sizing/) |
| Max context | 32 K |
| Max batch | 4 (roofline target) |
| OS | Linux |
| Model primary | Llama 3.1 70B; also 8B |

## 4. Memory budget (32K ctx, batch 4, FP8 KV)
- KV cache ~ 21.5 GB (fits in 4x HBM4)
- Weights INT4 ~ 35 GB (fits in 1x HBF)

## 5. Decode characteristics
- Decode is memory-bound on HBF bandwidth; throughput/latency depend on context and batch.
- Prefetch (via DMA) hides HBF first-byte latency after warmup.
- See `tools/roofline/roofline.py` for analysis.

## 6. Dataflow
- Weights streamed from HBF into WSSA tiles (weight-stationary per tile)
- Activations/KV in HBM4; partial sums in SRAM
- FlashAttention mandatory for O(seq^2) memory control
- Prefetch DMA is configured by the CPU over the NoC slave (config) port (bidir) and moves weight tiles HBF->SRAM over the NoC master (data) port (bidir); CPU only issues descriptors
- WSSA transport: the WSSA reuses the CPU memory port over the NoC (no dedicated AXI master); tile descriptors are issued by the core.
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

| Status | Risk | Mitigation / Notes |
|---|---|---|
| Mitigated | HBF read latency | Prefetch DMA + 64 MB SRAM weight cache |
| Mitigated | CVA6 3 GHz over-promise | 2.5 GHz target + unified/CDC + XiangShan fallback gate |
| Mitigated | Single-core dispatch bottleneck | 2-core SMP |
| Partial | CVA6 weakness on aux ops | RVV (Ara, VLEN 1024); stronger core later |
| Open | INT4 quality | Group quantization; validate perplexity |
| Open | MoE routing/cache | Dense-first; hooks reserved |
| Open | SystemC model and RTL verification pending | Build TLM + UVM coverage |
| Open | HBF first-byte latency unknown (1-30 us) | SRAM sizing sensitivity (32/64 MB) |
