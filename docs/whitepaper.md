# Local LLM Inference SoC: RISC-V + Weight-Streaming Systolic Array + HBF + HBM4

**Architecture Exploration** · Desktop workstation, local LLM inference

## Abstract

We present an open SoC for fast local LLM inference. A 2-core RISC-V core (CVA6) gains a native `matmul` instruction and drives a weight-streaming systolic array (WSSA), fed by High-Bandwidth Flash (HBF) for weights and HBM4 for the KV cache. The compiler lowers PyTorch models via LLVM 18 with FlashAttention and INT4/FP8 quantization. Target: Llama-70B at 32K context, batch 4, on a desktop workstation (~180 W).

## Motivation: The Memory Wall for Local LLMs

Modern LLM inference is dominated by moving weights, not computing. A 70B-parameter model needs ~35 GB at INT4 and ~70 GB at FP8. Conventional desktop GPUs either lack capacity or spend most energy on HBM traffic. HBF offers 8–16× HBM capacity at comparable read bandwidth, and is read-optimized, matching the frozen-weight nature of inference. HBM4 remains necessary for the latency-sensitive KV cache. On-chip SRAM (64 MB) hides HBF first-byte latency via prefetch DMA.

## Why Matmul in RISC-V

The central design decision is to make matrix multiplication a first-class instruction in the RISC-V ISA rather than an external accelerator with its own runtime. Benefits:

- **No host/device boundary.** Weights, activations and KV cache share one virtual address space; no PCIe DMA copies, no pinned buffers, no async memcpy.
- **No separate runtime/driver.** A single lightweight C/C++ runtime on Linux manages memory and scheduling; no CUDA-style driver stack, reducing bring-up and maintenance cost.
- **Compiler-native lowering.** PyTorch is lowered at compile time (LLVM 18) directly to the custom ISA; tiling, scheduling and prefetch are compiler passes, not runtime heuristics.
- **Deterministic scheduling.** The CPU issues tiles explicitly; the accelerator is a coprocessor, not an autonomous device, simplifying debugging and verification.
- **Open ecosystem.** RISC-V + LLVM + PyTorch are all open, enabling community contribution and auditability.
- **Prefetch DMA.** A descriptor-driven DMA engine is configured by the CPU over the NoC slave (config) port (bidirectional) and moves weight tiles HBF→SRAM over the NoC master (data) port, offloading the CPU, sustaining 1.6 TB/s and hiding HBF first-byte latency via double-buffering; the compiler emits descriptors. The DMA is not autonomous.
- **DMA data path.** The DMA sends bulk data over its own NoC path, separate from the CPU path, so weight prefetch cannot stall CPU control or activation traffic; configuration/status travels over the NoC slave (config) port.
- **No duplication.** The matmul extension is a dispatch/control instruction; the WSSA is a separate block programmed by it. The core holds control logic only and never executes MACs.

Trade-off: CVA6 is in-order and weak on auxiliary ops (softmax, layernorm, RoPE); we mitigate with RVV (Ara, VLEN=1024) and plan a stronger core later. Heavy GEMMs run on the WSSA.

## Top-Level Architecture

![SoC block diagram](figures/soc_block.png)

**CPU.** 2-core CVA6 (RV64GC, Sv39) for initial prototyping, with an upgrade path to XiangShan KMH or BOOM. Core clock 2.5 GHz (stretch 3.0); WSSA/NoC at 3.0 GHz. RVV via Ara (VLEN=1024). Matmul is a dispatch/control instruction to the WSSA.

**WSSA transport.** The WSSA reuses the CPU memory port over the NoC (no dedicated AXI master); tile descriptors are issued by the core. `matmul.dispatch` returns immediately with a busy flag; `matmul.wait` blocks until completion or error.

## WSSA Microarchitecture

![Weight-streaming systolic dataflow](figures/soc_block.png)

PEs are FP8 MACs with FP32 accumulators; INT4 weights are dequantized on load using per-group scales. Four 32×32 arrays handle attention (Q/K/V/O, QKᵀ, softmax×V); one 128×128 array handles FFN (gate/up/down). Tiling divides 8192 and 28672 evenly. FlashAttention is mandatory to bound $O(\text{seq}^2)$ memory.

Weight-streaming dataflow per tile: (1) load weight tile (stationary in PEs), (2) stream activation tile, (3) accumulate partial sums (FP32), (4) drain output tile. Prefetch: double-buffered next weight tile from HBF via the DMA.

## Memory Subsystem

![Memory hierarchy](figures/soc_block.png)

- **HBF:** weights (INT4) + scales, 512 GB, 1.6 TB/s, UCIe — read-only weights
- **SRAM:** prefetch buffer + activations, 64 MB
- **HBM4:** KV cache (FP8) + acts, 4 stacks ~192 GB, ~11 TB/s — latency-sensitive KV

KV cache for 32K context / batch 4 / 70B ≈ 21.5 GB (FP8), fitting in 4 HBM4 stacks. Weights ≈ 35 GB (INT4) fit in one HBF stack. SRAM staging must cover HBF first-byte latency (≥16 MB at 10 μs, ≥48 MB at 30 μs); recommended 64 MB (see `tools/sram_sizing/sram_size.py`).

### Prefetch DMA

A DMA engine streams weight tiles HBF→SRAM using compiler-emitted descriptors (source, destination, size, stride, double-buffer select). It is configured by the CPU over the NoC slave (config) port (bidirectional) and is not autonomous. Bulk data moves over the NoC master (data) port so prefetch traffic cannot choke the CPU interface. The HBF controller is a simple read endpoint with no redundant auto-prefetch. Descriptor format and programming sequence are specified in `docs/specs/dma_engine.md`.

## CPU Core

**Core.** 2-core CVA6 (CV64A6, RV64GC, Sv39) for initial prototyping, with an upgrade path to XiangShan KMH or BOOM (frequency-first), gated by a go/no-go check (core Fmax < 2.4 GHz at first 5 nm synthesis). Core clock 2.5 GHz (stretch 3.0); WSSA/NoC at 3.0 GHz. Unified 2.5 GHz is the default; CDC is the option if a prefill SLA demands 3 GHz WSSA.

**RVV.** PULP Ara attached via CV-X-IF, VLEN=1024 (ELEN=64), LMUL up to 8. VLEN=2048 only if profiling shows layernorm/RoPE on the critical path (Ara VLEN is build-time).

**Matmul extension.** Native dispatch/control instruction (not compute): the core issues tile descriptors to the WSSA; no in-core MAC array, no duplication. CSR-backed (recommended over register-encoded): `MATMUL_TILE_M/N/K`, `MATMUL_SRC_A/B`, `MATMUL_DST_C`, `MATMUL_PREC`, `MATMUL_STRIDE`, `MATMUL_STATUS`. Opcodes (CUSTOM-0): dispatch (returns immediately with busy), wait (blocks until done/error), status (reads busy/done/error). The WSSA reuses the CPU memory port over the NoC (no dedicated AXI master).

**Multi-core.** 2-core SMP (Core 0: dispatch + DMA descriptors + scheduling; Core 1: aux ops + OS). 4-core hooks reserved. CVA6S+ (dual-issue, ~43% IPC gain) is an IPC-upgrade option.

**Area/power.** Core pipeline ~0.01–0.02 mm² @5 nm per core; L1 caches ~0.5–1.0 mm² total; Ara ~10–25 mm² (VLEN=1024). CPU cluster ~5–10 W under load. Do not let CPU area compete with the 64 MB SRAM or WSSA.

## Compiler

LLVM 18 + PyTorch 2.4 (compile-time only). torch.compile lowers to the custom RISC-V+`matmul` backend. Backend: custom subtarget feature `+xmatmul`, intrinsics (`llvm.riscv.matmul.*`), inline-asm fallback, CSR register definitions, and a `RISCVMatmulBarrier` pass for fences/cache flushes.

PyTorch lowering passes: (1) shape normalization / dynamic dims, (2) INT4/FP8 quantization rewrite, (3) operator fusion, (4) FlashAttention tiling, (5) matmul tiling (32×32 / 128×128), (6) memory planning, (7) HBF prefetch insertion, (8) DMA descriptor emission, (9) paged KV lowering, (10) dynamic tile-count codegen, (11) LLVM IR emission. No PyTorch runtime ships on the device.

Dynamic shapes: seq_len is dynamic; model dims (8192, 28672, 128) are compile-time constants. Tail tiles use variable M (WSSA must support arbitrary M up to tile max).

## SRAM Sizing

On-chip SRAM hides HBF first-byte latency. Weight-buffer capacity is pinned by the bandwidth-delay product $B \cdot L$ (~16 MB at 10 μs, ~48 MB at 30 μs) independent of tile size; larger tiles grow partial-sum SRAM. Recommended: 64 MB (covers 30 μs worst case with margin). Sensitivity and a parameterized sizer are in `tools/sram_sizing/sram_size.py` (re-run when tiling changes).

## Supported Workloads and Specifications

| Item | Value |
|---|---|
| Models | Llama 3.1 70B (primary), 8B supported |
| Base CPU | 2-core CVA6 (RV64GC), prototyping; upgrade path to XiangShan/Rocket |
| Max context | 32K |
| Max batch | 4 (roofline target) |
| Compute precision | FP8 (FP32 accumulators) |
| Weight precision | INT4 (+ per-group scales) |
| KV precision | FP8 |
| Core frequency | 2.5 GHz (stretch 3.0) |
| WSSA/NoC frequency | 3.0 GHz |
| HBF | 512 GB, 1.6 TB/s, UCIe |
| HBM | 4× HBM4 (~192 GB, ~11 TB/s) |
| SRAM | 64 MB |
| Prefetch DMA | 1 engine, descriptor-driven, NoC master (data) + slave (config) |
| OS | Linux |
| Power (load) | ~160–200 W (500 W PSU recommended) |

## Roofline Analysis

**Compute:** Total peak: $(4 \times 32 \times 32 + 128 \times 128) \times 3 \times 10^9 \times 2 = 122.9$ TFLOPS (FP8). Per-token FLOPs (Llama-70B) ≈ 155.7 GFLOP; FFN dominates (~72%).

**Decode (memory-bound):** Decode is memory-bound on HBF bandwidth; throughput and latency depend on context and batch. HBF prefetch hides first-byte latency after warmup. See `tools/roofline/roofline.py` for analysis.

**Prefill (compute-bound):** Prefill is compute-bound; duration depends on context and batch. See `tools/roofline/roofline.py` for analysis.

**KV bandwidth:** KV read volume per new token scales with context and batch. See `tools/roofline/roofline.py` for analysis.

## Simulation & Validation

Tiered validation: (0) software reference shim `libmatmul_ref` (host GEMM with WSSA tile latency model for early perf sanity); (1) Spike extended with a `matmul` custom extension (functional, ~100–200 MIPS, runs compiled ELFs via inline-asm fallback); (2) Verilator CVA6 for 1-layer smoke tests and tandem verification (cycle-accurate, ~0.05–0.5 MIPS). SystemC TLM (cycle-approx) per `systemc_model.md` validates tok/s/utilization against the roofline. Open-source simulators surveyed: Spike, QEMU, Verilator, Renode, gem5, Sail, Imperas, GVSoC; Spike is recommended for compiler validation. Toolchain gap: LLVM 18 not installed (clang 13 available for early bring-up); no qemu-riscv64 binary.

## Risks and Future Work

| Status | Risk / Future Work | Mitigation / Notes |
|---|---|---|
| Mitigated | HBF read latency | Prefetch DMA + 64 MB SRAM weight cache |
| Partial | CVA6 weakness on auxiliary ops | RVV via Ara (VLEN 1024); stronger core later |
| Open | INT4 quality | Group quantization; validate perplexity |
| Open | MoE: dense-first | Routing/cache hooks reserved |
| Open | SystemC model and RTL verification pending | Build TLM + UVM coverage |
| Open | HBF first-byte latency unknown | SRAM sizing sensitivity (32/64 MB) |
| Open | CVA6 3 GHz over-promise | 2.5 GHz target + unified/CDC + XiangShan fallback gate |
| Open | Dispatch bottleneck | 2-core SMP |
| Open | Cache coherence vs. DMA | Verify with directed tests |
| Open | VLEN too small/large | Default 1024; profile phase 1 |
| Open | CVA6S+ less silicon-proven (if adopted) | Evaluate during phase 1 |
| Open | RVV support depends on Ara + OpenSBI/Linux V | Integration work |
| Open | Matmul ext encoding (CSR vs register) not finalized | CSR-backed recommended |
| Open | Single-cluster SMP only; no multi-socket | Future work |

## Conclusion

By placing `matmul` in the RISC-V ISA and pairing it with a weight-streaming systolic array fed by HBF, we eliminate host/device data movement and runtime overhead, targeting efficient Llama-70B inference on a desktop workstation.

---

*Source: `docs/whitepaper.tex` (LaTeX). Rendered PDF available via GitHub Actions artifacts / Pages.*