# Local LLM Inference SoC: RISC-V + Weight-Streaming Systolic Array + HBF + HBM4

**Architecture Exploration** · Desktop workstation, local LLM inference

## Abstract

We present an open SoC for fast local LLM inference. A RISC-V core (CVA6) gains a native `matmul` instruction and drives a weight-streaming systolic array (WSSA), fed by Sandisk High-Bandwidth Flash (HBF) for weights and HBM4 for the KV cache. The compiler lowers PyTorch models via LLVM 18 with FlashAttention and INT4/FP8 quantization. Target: Llama-70B at 32K context, batch 4, ~45 tok/s at ~180 W on a desktop workstation.

## Motivation: The Memory Wall for Local LLMs

Modern LLM inference is dominated by moving weights, not computing. A 70B-parameter model needs ~35 GB at INT4 and ~70 GB at FP8. Conventional desktop GPUs either lack capacity or spend most energy on HBM traffic. HBF offers 8–16× HBM capacity at comparable read bandwidth, and is read-optimized, matching the frozen-weight nature of inference. HBM4 remains necessary for the latency-sensitive KV cache.

## Why Matmul in RISC-V

The central design decision is to make matrix multiplication a first-class instruction in the RISC-V ISA rather than an external accelerator with its own runtime. Benefits:

- **No host/device boundary.** Weights, activations and KV cache share one virtual address space; no PCIe DMA copies, no pinned buffers, no async memcpy.
- **No separate runtime/driver.** A single lightweight C/C++ runtime on Linux manages memory and scheduling; no CUDA-style driver stack, reducing bring-up and maintenance cost.
- **Compiler-native lowering.** PyTorch is lowered at compile time (LLVM 18) directly to the custom ISA; tiling, scheduling and prefetch are compiler passes, not runtime heuristics.
- **Deterministic scheduling.** The CPU issues tiles explicitly; the accelerator is a coprocessor, not an autonomous device, simplifying debugging and verification.
- **Open ecosystem.** RISC-V + LLVM + PyTorch are all open, enabling community contribution and auditability.
- **Prefetch DMA.** A separate descriptor-driven DMA engine moves weight tiles HBF→SRAM, offloading the CPU, sustaining 1.6 TB/s and hiding HBF first-byte latency via double-buffering; the compiler emits descriptors.
- **DMA data path.** The DMA sends bulk data over its own NoC path, separate from the CPU path, so weight prefetch cannot stall CPU control or activation traffic; configuration/status travels over the Local Fabric.

Trade-off: CVA6 is in-order and weak on auxiliary ops (softmax, layernorm, RoPE); we mitigate with RVV and plan a stronger core later. Heavy GEMMs run on the WSSA.

## Top-Level Architecture

![SoC block diagram](figures/soc_block.png)

The master cluster (CPU + WSSA) connects to the NoC; slaves are SRAM, HBF controller, and HBM4 controller. The Prefetch DMA is configured by the CPU over the Local Fabric (bidirectional) and moves bulk data over a separate NoC path.

## WSSA Microarchitecture

Processing elements are FP8 MACs with FP32 accumulators; INT4 weights are dequantized on load using per-group scales. Four 32×32 arrays handle attention (Q/K/V/O, QKᵀ, softmax×V); one 128×128 array handles FFN (gate/up/down). Tiling divides 8192 and 28672 evenly.

Weight-streaming dataflow per tile:

1. Load weight tile (stationary in PEs)
2. Stream activation tile
3. Accumulate partial sums (FP32)
4. Drain output tile

Prefetch: double-buffered next weight tile from HBF via the DMA.

## Memory Subsystem

![Memory hierarchy](figures/soc_block.png)

- **HBF:** weights (INT4) + scales, 512 GB, 1.6 TB/s, UCIe — read-only weights
- **SRAM:** prefetch buffer + activations, 8 MB
- **HBM4:** KV cache (FP8) + activations, 4 stacks ~192 GB, ~11 TB/s — latency-sensitive KV

KV cache for 32K context / batch 4 / 70B ≈ 21.5 GB (FP8), fitting in 4 HBM4 stacks. Weights ≈ 35 GB (INT4) fit in one HBF stack.

## Supported Workloads and Specifications

| Item | Value |
|---|---|
| Models | Llama 3.1 70B (primary), 8B supported |
| Max context | 32K |
| Max batch | 4 (roofline target) |
| Compute precision | FP8 (FP32 accumulators) |
| Weight precision | INT4 (+ per-group scales) |
| KV precision | FP8 |
| Frequency | 3.0 GHz |
| HBF | 1× Sandisk Gen1 (512 GB, 1.6 TB/s) |
| HBM | 4× HBM4 (~192 GB, ~11 TB/s) |
| SRAM | 8 MB |
| Prefetch DMA | 1 engine, descriptor-driven, config via fabric / data via NoC |
| OS | Linux |
| Power (load) | ~160–200 W (500 W PSU recommended) |

## Roofline Analysis

**Compute:** Total peak: $(4 \times 32 \times 32 + 128 \times 128) \times 3 \times 10^9 \times 2 = 122.9$ TFLOPS (FP8). Per-token FLOPs (Llama-70B) ≈ 155.7 GFLOP; FFN dominates (~72%).

**Decode (memory-bound):** $\text{tok/s} = 1.6~\text{TB/s} / 35~\text{GB} \approx 45.7$. Single-stream decode ≈ 45.7 tok/s, 21.9 ms/token. HBF prefetch hides first-byte latency after warmup.

**Prefill (compute-bound):** $T = (155.7 \times 10^9 \times 32768 \times 4) / (123 \times 10^{12}) \approx 166~\text{s}$ for 32K context, batch 4.

**KV bandwidth:** Per new token reads ≈ 5.37 GB of KV (FP8) from HBM4, taking ≈ 0.49 ms at 11 TB/s.

## Compiler

LLVM 18 + PyTorch 2.4 (compile-time only). torch.compile lowers to the custom RISC-V+`matmul` backend. Passes: (1) FlashAttention tiling to bound $O(\text{seq}^2)$ memory, (2) matmul tiling to 32×32 / 128×128, (3) HBF prefetch insertion, (4) DMA descriptor emission, (5) INT4/FP8 quantization, (6) paged KV allocation. No PyTorch runtime ships on the device; a lightweight C/C++ runtime handles loading, scheduling and sampling.

## Prefetch DMA

A DMA engine streams weight tiles HBF→SRAM using compiler-emitted descriptors (source, destination, size, stride, double-buffer select). It is configured by the CPU over the Local Fabric (bidirectional) and is not autonomous. Bulk data moves over a separate NoC path so prefetch traffic cannot choke the CPU interface. The HBF controller is a simple read endpoint with no redundant auto-prefetch.

## Comparison vs. GPU / NVL72

| Metric | This SoC | 1× H100 80GB | NVL72 (rack) |
|---|---|---|---|
| Throughput (70B, tok/s) | ~45 | ~20 | ~1440 (aggregate) |
| Power (W) | ~180 | ~700 (+host) | ~120,000 |
| tok/s per W | ~0.25 | ~0.03 | ~0.012 |
| Capacity fit (70B INT4) | yes (HBF) | tight (80 GB) | yes |
| Best use | desktop local | server single | trillion-param |

Efficiency comparison. NVL72 is over-provisioned for 70B; equivalent single-model throughput needs 1–2 GPUs at ~1–2 kW, vs ~180 W here.

## Risks and Future Work

- HBF read latency (mitigate via prefetch + SRAM weight cache).
- CVA6 weakness on auxiliary ops (mitigate via RVV; enhance core later).
- INT4 quality (group quantization; validate perplexity).
- MoE: dense-first now; routing/cache hooks reserved.
- SystemC model and SKY130 RTL verification pending.

## Conclusion

By placing `matmul` in the RISC-V ISA and pairing it with a weight-streaming systolic array fed by HBF, we eliminate host/device data movement and runtime overhead, delivering ~45 tok/s Llama-70B inference at ~180 W on a desktop workstation—an order of magnitude better tok/s/W than discrete GPUs for this workload.

---

*Source: `docs/whitepaper.tex` (LaTeX). Rendered PDF available via GitHub Actions artifacts / Pages.*