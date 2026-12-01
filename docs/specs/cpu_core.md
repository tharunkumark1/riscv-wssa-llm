# CPU Core Specification (CVA6 + matmul ext + RVV)

## 1. Core choice and rationale
- **Primary core (prototyping):** CVA6 (CV64A6 configuration), RV64GC + Sv39 MMU, 6-stage in-order, single-issue, with CV-X-IF coprocessor interface. Deployed as a **2-core SMP cluster**.
- **Rationale:** Linux-capable (Sv39, M/S/U), mature industrial verification (OpenHW, TRL5), and a proven coprocessor path (CV-X-IF + Ara) for the custom matmul/vector extensions. The CPU is not the compute bottleneck (WSSA owns GEMMs); it issues tiles and runs aux ops, so an in-order core is acceptable and far cheaper to verify than an OoO core.
- **Upgrade path:** CVA6 is the prototyping choice. For a frequency-first production part, evaluate **XiangShan Kunminghu** (proven 3.0 GHz @ 7 nm, Linux, built-in RVV 1.0) or **BOOM** (OoO, 2.5-3.5 GHz @ 5 nm), at the cost of losing CV-X-IF and absorbing a much larger verification/integration burden. Define a go/no-go gate (e.g., core Fmax < 2.4 GHz at first 5 nm synthesis) to trigger the switch.
- **IPC upgrade option:** CVA6S+ (dual-issue) at the same frequency for ~43% IPC gain on control/aux code; less silicon-proven. Evaluate during phase 1.
- **RV32 / no-MMU cores (Ibex, CV32E40P, SweRV) are explicitly out of scope** for the host: no RV64, no MMU, no Linux. Revisit only for a future microcontroller helper.

## 2. Frequency target
- **Core clock target: 2.5 GHz (stretch 3.0 GHz, high risk).** CVA6's 6-stage in-order microarchitecture with scoreboard/controller critical path realistically closes at 2.0-2.5 GHz on TSMC 5 nm; 3.0 GHz requires deep pipelining not present in current RTL.
- **WSSA and NoC remain at 3.0 GHz.** Default: **unified 2.5 GHz** (simplest, no CDC) since decode is HBF-bandwidth-bound; WSSA throughput loss ~17% affects prefill only. CDC (core 2.5 / WSSA 3.0) is the option if a prefill SLA demands 3 GHz WSSA.
- **Voltage/PPA:** worst-case signoff corner; LVT cell usage comparable to prior CVA6 studies (~59-62%).
- **Timing-closure plan:** register controller outputs, split scoreboard into issue/commit (SB+ROB), HPDCache for L1 D$; re-evaluate after first 5 nm synthesis.

## 3. Pipeline and microarchitecture
- 6-stage in-order: PC gen / IF / ID / IS / EX / commit (existing CVA6).
- Branch prediction: BTB + BHT + RAS (existing).
- Separate I$/D$ L1 (configurable; 32 KiB 8-way D$, 16 KiB 4-way I$ recommended); HPDCache preferred for non-blocking + bandwidth.
- Sv39 MMU with hardware PTW; PMP optional.
- FPU (single + double) enabled for aux ops and dequant; FP32 accumulators for matmul control.
- **No in-core MAC array.** Heavy GEMMs run on the WSSA; the core only dispatches tiles.

## 4. RVV parameters (aux ops: softmax, layernorm, RoPE, sampling)
- **Vector unit:** PULP Ara attached via CV-X-IF (not an in-pipeline VPU).
- **VLEN = 1024 bits** (ELEN = 64), LMUL up to 8, SEW 8/16/32/64.
- **Rationale:** VLEN=512 is too narrow for efficient 8192-wide layernorm/RoPE; VLEN=2048 doubles area/power with marginal gain since aux ops are memory-bound. VLEN=1024 gives 32 FP32 elements/cycle (128 at LMUL=4) - sufficient for per-head (128) and hidden (8192) ops within the tile schedule.
- **Ara VLEN options to revisit:** 2048 only if profiling shows layernorm/RoPE on the critical path; decided before RTL freeze (build-time parameter).
- Software contract: Linux CONFIG_RISCV_ISA_V, OpenSBI VRF save/restore, DTS advertises V in ISA string, directed vector tests in verification.

## 5. Native matmul extension (dispatch/control, not compute)
- **Purpose:** make matrix multiplication a first-class instruction that issues a tile to the WSSA. The core never executes MACs; the WSSA is a separate block programmed by this instruction. There is no duplication: the core holds control logic only.
- **Opcode:** custom R-type in reserved major opcode space (non-standard), funct7 selects op:
  - `matmul.dispatch` - issue a tile (M,N,K, srcA, srcB, dstC, precision) to WSSA
  - `matmul.wait` - block until completion / poll busy flag
  - `matmul.status` - read completion/error flags
- **Encoding:** CSR-backed (recommended) over register-encoded. Rationale: register-encoded is single-instruction/low-latency but encoding space is limited and large addresses/dims do not fit; CSR-backed is flexible, extensible, and compiler-friendly, at a few cycles of CSR latency per dispatch (dispatch rate is not the bottleneck).
- **Tile descriptor (CSR-backed):** MATMUL_TILE_M/N/K, MATMUL_SRC_A/B, MATMUL_DST_C, MATMUL_PREC (FP8/INT4-in/FP32-accum), MATMUL_STRIDE.
- **Semantics:** C += A x B (FP32 accumulators; INT4 weights dequantized on load in the WSSA using per-group scales from HBF). Core handles scalar/control only.
- **Dispatch semantics:** `matmul.dispatch` returns immediately with a busy flag; `matmul.wait` blocks until completion or error; `matmul.status` reports busy/done/error. Watchdog on timeout.
- **Completion:** interrupt on done + busy flag in MATMUL_STATUS; watchdog (see Integration) for hung matmul.
- **Tile-size contract:** tile dims divide 8192 (hidden), 28672 (intermediate), 128 (head), 32768 (context) per systolic_array.md; compiler generates the tile schedule and prefetch descriptors.

## 6. Multi-core plan
- **Configuration: 2-core SMP cluster** (shared L2, cache coherence within cluster; non-coherent to WSSA/arrays via explicit DMA).
- Core 0: WSSA tile dispatch, DMA descriptor issue, runtime scheduling.
- Core 1: aux ops (layernorm, RoPE, softmax, sampling) + OS/services.
- **Rationale:** aux ops are ~1-3% of FLOPs and memory-bound; a single in-order core's real bottleneck is single-issue tile dispatch across 80 layers, not vector width. Two cores remove that bottleneck at negligible area cost at 5 nm.
- **Reserve 4-core SMP hooks** in the interconnect but ship 2; revisit if phase-1 profiling shows dispatch starvation.
- **OS:** Linux (SMP enabled), pinned scheduling: inference thread on Core 0, aux/OS on Core 1; avoid migration during decode.

## 7. Integration
- CVA6 as submodule in `rtl/cpu/`; wrapper `rtl/cpu/cva6_wrapper`.
- Connect to NoC via AXI4 master (control + activations); CPU (+ WSSA) cluster connects directly to the NoC (no intermediate fabric).
- WSSA transport: the WSSA reuses the CPU memory port over the NoC (no dedicated AXI master); tile descriptors are issued by the core and executed by the WSSA.
- CV-X-IF connects to Ara (vector). **CV-X-IF and the Ara accelerator are mutually exclusive with other coprocessors** - never enable both CvxifEn and the Ara attach simultaneously. (Matmul is a WSSA dispatch, not a coproc, so this is satisfied.)
- Watchdog for hung matmul (timeout -> interrupt + reset of WSSA tile state).
- Debug: JTAG, RISC-V debug spec 0.13.
- Coherence: cache coherence only within the CPU cluster; explicit flush/invalidate around DMA to WSSA/arrays.

## 8. Area / power budget (CPU cluster)
- Core pipeline (CVA6, excl. caches): ~0.05-0.08 mm2 @22 nm -> ~0.01-0.02 mm2 @5 nm per core; 2 cores negligible.
- L1 caches (2x 32 KiB D$ + 2x 16 KiB I$) dominate on-chip CPU area; budget ~0.5-1.0 mm2 @5 nm total.
- Ara vector unit: dominates CPU-cluster area; budget separately in power_thermal.md (estimate 10-25 mm2 @5 nm for VLEN=1024).
- CPU/NoC/IO power budget: ~30-40 W total; CPU cluster alone ~5-10 W under load.
- **Do not let CPU-cluster area compete with the 64 MB SRAM or WSSA budget.**

## 9. Limitations (phase 1)
- In-order core; aux-op IPC limited. Mitigate via RVV (Ara) and CVA6S+ option.
- 2.5 GHz core clock below the 3.0 GHz WSSA/NoC clock (if unified) or CDC required.
- RVV support depends on Ara integration and OpenSBI/Linux V support.
- Single-cluster SMP only; no multi-socket.

## 10. Risks

| Status | Risk | Mitigation / Notes |
|---|---|---|
| Mitigated | CVA6 3 GHz over-promise | 2.5 GHz target + unified/CDC + XiangShan fallback gate |
| Mitigated | Dispatch bottleneck (single core) | 2-core SMP |
| Mitigated | Ara/CV-X-IF mutual exclusivity | Matmul is WSSA dispatch, not a coproc |
| Partial | In-order aux-op IPC | RVV (Ara, VLEN 1024) + CVA6S+ option |
| Partial | VLEN too small/large | Default 1024; profile phase 1 before RTL freeze |
| Open | CVA6S+ less silicon-proven (if adopted) | Evaluate during phase 1 |
| Open | Cache coherence vs. DMA | Explicit flush required; verify with directed tests |
| Open | RVV support depends on Ara + OpenSBI/Linux V | Integration work |
| Open | Single-cluster SMP only; no multi-socket | Future work |
| Open | Matmul ext encoding (CSR vs register) not finalized | CSR-backed recommended |

## 11. Open questions
1. Is 3.0 GHz a hard requirement for the core clock? (If yes, switch to XiangShan/Rocket.)
2. CVA6 vs CVA6S+ for phase 1?
3. Ara VLEN final (1024 vs 2048) before RTL freeze?
4. Unified 2.5 GHz vs CDC?
5. Matmul ext encoding: CSR-backed (recommended) vs register-encoded?
6. Linux SMP + pinned scheduling validation.
7. Combined CV-X-IF + Ara verification coverage gap.
8. Go/no-go gate for switching to XiangShan.