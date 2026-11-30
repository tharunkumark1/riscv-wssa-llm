# Verification Specification

## 1. Methodology
- UVM testbench for RTL blocks
- SVA for protocol/interface properties
- Cosimulation: RTL vs SystemC reference

## 2. Coverage
- Functional coverage for matmul ext, tiling, prefetch
- Code coverage (line/branch/FSM)

## 3. Test levels
- Unit: PE, array, controller
- Integration: CPU+array+memory
- System: end-to-end Llama-8B layer (smoke)

## 4. Tools
- Verilator (simulation), Yosys (synth sanity on SKY130)
EOF