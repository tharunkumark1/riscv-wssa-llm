# HBF Subsystem Specification

## 1. Device
- HBF: 512 GB capacity, 1.6 TB/s read, UCIe interface
- Read-only weight path (inference); writes for model load only

## 2. Controller
- UCIe link management, AXI4 bridge to NoC
- Read scheduling: sequential weight-stream for known access pattern
- Prefetch engine: lookahead based on compiler-inserted hints

## 3. Weight layout
- INT4 weights + per-group scales/zeros packed
- Layer-major ordering for streaming; index table for random access (MoE hooks)

## 4. Latency hiding
- First access pays full latency; Prefetch DMA saturates bandwidth thereafter
- HBF controller is a simple read endpoint; DMA drives HBF->SRAM (double-buffered)
- SRAM staging must cover the HBF first-byte latency: >= 16 MB for 10 us, >= 48 MB for 30 us (worst case). Recommended on-chip SRAM: 64 MB (see tools/sram_sizing/sram_size.py).
- Prefetch depth = ceil(L / t_load) + 1 (double-buffered in-flight set); t_load = tile_bytes / 1.6 TB/s.
- Tile size affects depth and partial-sum SRAM, not the weight-buffer capacity (pinned by B*L).

## 5. Bandwidth allocation
- Weights: 1.6 TB/s (primary)
- Metadata (scales): piggybacked on weight reads
