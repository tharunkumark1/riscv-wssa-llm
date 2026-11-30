# CPU Core Specification (CVA6 + matmul ext + RVV)

## 1. Base core
- CVA6 (RV64GC), 6-stage in-order, 1.0 GHz
- RVV 1.0 (VLEN=512 recommended) for aux ops (softmax, layernorm, RoPE)
- Linux-capable (MMU, Sv39)

## 2. Native matmul extension
- Custom opcode space (R-type, funct7 reserved)
- `matmul.fp8 rd, rs1, rs2, rs3`? Define: C += A x B with A/B/C in vector regs or memory-backed tiles
- Accumulators FP32; inputs FP8/INT4 (dequant on load)
- Tile size contract: core issues tile (M,N,K) to WSSA; core handles scalar/control

## 3. Register / CSR
- New CSRs: MATMUL_TILE_M/N/K, MATMUL_STATUS, MATMUL_PREFETCH
- Interrupt on completion; busy flag

## 4. Integration
- CVA6 as submodule in `rtl/cpu/`
- Connect to NoC via AXI4 master
- Watchdog for hung matmul

## 5. Limitations (phase 1)
- In-order weak on aux ops; enhance core later
- Single core initially; SMP hooks reserved
EOF