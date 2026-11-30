# Local LLM Inference SoC: RISC-V + WSSA + HBF + HBM4

Open, spec-driven SoC for fast local LLM inference (Llama-70B primary, 8B supported).
Adds a native `matmul` instruction to CVA6 (RISC-V) + dedicated weight-streaming
systolic array (WSSA), fed by Sandisk HBF (weights) and HBM4 (KV cache).
Compiler lowers PyTorch models via LLVM 18.

- Top-level spec: `docs/top_level_spec.md`
- Subsystem specs: `docs/specs/`
- Whitepaper (Markdown): `docs/whitepaper.md`
- Whitepaper (LaTeX): `docs/whitepaper.tex`
- Whitepaper (PDF, Pages): https://tharunkumark1.github.io/riscv-wssa-llm/
- Roofline tools: `tools/roofline/`

Target: desktop workstation, TSMC 5 nm (SKY130 for dev), ~160-200 W load.
