# Compiler Specification

## 1. Toolchain
- LLVM 18 + Clang; custom backend for RISC-V + `matmul` ext
- PyTorch 2.4 (compile-time) with torch.compile custom backend
- Target triple: riscv64-unknown-linux-gnu + matmul ext

## 2. Lowering pipeline
PyTorch model -> FX graph -> (quantize INT4/FP8) -> tiling -> scheduling -> LLVM IR -> object -> link

## 3. Mandatory passes
- FlashAttention tiling (avoid O(seq^2) memory)
- Matmul tiling to 32x32 (attn) / 128x128 (FFN)
- HBF prefetch insertion (weight stream schedule)
- DMA descriptor emission (HBF->SRAM tiles, double-buffered)
- KV-cache paged allocation
- Quantization: INT4 weights, FP8 KV, FP8 compute

## 4. Dynamic shapes
- Context length variable; tiling passes shape-polymorphic
- Runtime tile count based on actual seq

## 5. Codegen
- `matmul` intrinsic lowering to custom instruction
- Inline asm fallback for debugging
EOF