# HBF Subsystem Specification

## 1. Device
- Sandisk HBF Gen1: 512 GB capacity, 1.6 TB/s read, UCIe interface
- Read-only weight path (inference); writes for model load only

## 2. Controller
- UCIe link management, AXI4 bridge to NoC
- Read scheduling: sequential weight-stream for known access pattern
- Prefetch engine: lookahead based on compiler-inserted hints

## 3. Weight layout
- INT4 weights + per-group scales/zeros packed
- Layer-major ordering for streaming; index table for random access (MoE hooks)

## 4. Latency hiding
- First access pays full latency; prefetch saturates bandwidth thereafter
- 8 MB SRAM prefetch buffer (~5 ms of weights at 1.6 TB/s = 8 GB? no—8 MB = 5 us) — tune buffer size
- Actually target prefetch depth = 1-2 tiles

## 5. Bandwidth allocation
- Weights: 1.6 TB/s (primary)
- Metadata (scales): piggybacked on weight reads
EOF