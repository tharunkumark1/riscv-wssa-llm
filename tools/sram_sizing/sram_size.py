#!/usr/bin/env python3
"""SRAM sizing for hiding HBF read latency via prefetch DMA.

Computes a recommended on-chip SRAM capacity from tile geometry, weight
precision, HBF bandwidth/latency, and overhead terms. Re-run whenever
matmul tiling changes.
"""
import argparse
import math


def parse_tile(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


def tile_bytes(rows, cols, weight_bits, group_size, scale_bytes_per_group, page_bytes):
    w = rows * cols * weight_bits // 8
    groups = rows * ((cols + group_size - 1) // group_size)
    s = groups * scale_bytes_per_group
    raw = w + s
    if page_bytes and page_bytes > 0:
        raw = math.ceil(raw / page_bytes) * page_bytes
    return raw, w, s


def next_pow2_mb(x_bytes):
    mb = x_bytes / (1024 * 1024)
    if mb <= 1:
        return 1
    p = 1
    while p < mb:
        p *= 2
    return p


def main():
    ap = argparse.ArgumentParser(description="HBF-latency-hiding SRAM sizer")
    ap.add_argument("--attn-tile", default="32x32")
    ap.add_argument("--ffn-tile", default="128x128")
    ap.add_argument("--attn-arrays", type=int, default=4)
    ap.add_argument("--weight-bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--scale-bytes-per-group", type=int, default=4,
                    help="scale+zero bytes per quantization group")
    ap.add_argument("--hbf-bw", type=float, default=1.6e12)
    ap.add_argument("--hbf-latency-us", type=float, default=10.0)
    ap.add_argument("--page-bytes", type=int, default=4096)
    ap.add_argument("--moe-experts", type=int, default=1)
    ap.add_argument("--kv-l1-kb", type=float, default=512.0)
    ap.add_argument("--activation-kb", type=float, default=64.0)
    ap.add_argument("--partial-sum-factor", type=int, default=2,
                    help="double-buffer multiplier for accumulators")
    ap.add_argument("--overhead-frac", type=float, default=0.10)
    args = ap.parse_args()

    L = args.hbf_latency_us * 1e-6
    B = args.hbf_bw

    print("=== SRAM Sizing (HBF latency hiding) ===")
    print(f"HBF BW        : {B/1e12:.2f} TB/s")
    print(f"HBF latency   : {args.hbf_latency_us:.1f} us  (bandwidth-delay product = "
          f"{B*L/1e6:.2f} MB)")
    print(f"Weight bits   : {args.weight_bits}  group_size={args.group_size}  "
          f"scale_bytes/group={args.scale_bytes_per_group}")
    print(f"Page gran.    : {args.page_bytes} B   MoE experts (E) = {args.moe_experts}")
    print()

    max_wbuf = 0
    partial_sum_bytes = 0
    for name, tile, arrays in [("attn", args.attn_tile, args.attn_arrays),
                               ("ffn", args.ffn_tile, 1)]:
        r, c = parse_tile(tile)
        tb, w, sc = tile_bytes(r, c, args.weight_bits, args.group_size,
                               args.scale_bytes_per_group, args.page_bytes)
        t_load = tb / B
        depth = math.ceil(L / t_load) + 1
        wbuf = depth * tb * args.moe_experts
        max_wbuf = max(max_wbuf, wbuf)
        psum = arrays * (r * c * 4) * args.partial_sum_factor
        partial_sum_bytes += psum
        print(f"[{name}] tile={r}x{c}  arrays={arrays}")
        print(f"  tile_bytes={tb} (weights {w} B + scales {sc} B)")
        print(f"  load_time={t_load*1e9:.3f} ns  prefetch_depth={depth}")
        print(f"  weight_buf (this stream) = {wbuf/1e6:.2f} MB")
        print(f"  partial_sum (2x) contrib = {psum/1e6:.4f} MB")
        print()

    kv_l1 = args.kv_l1_kb * 1024
    act = args.activation_kb * 1024
    base = max_wbuf + partial_sum_bytes + kv_l1 + act
    overhead = base * args.overhead_frac
    total = base + overhead

    print("=== Breakdown ===")
    print(f"Weight prefetch buffer (max stream) : {max_wbuf/1e6:8.2f} MB")
    print(f"Partial sums (FP32, dbl-buf)        : {partial_sum_bytes/1e6:8.4f} MB")
    print(f"Activation buffer                   : {act/1e6:8.4f} MB")
    print(f"KV L1 cache                         : {kv_l1/1e6:8.4f} MB")
    print(f"Overhead ({args.overhead_frac*100:.0f}%)                       : "
          f"{overhead/1e6:8.4f} MB")
    print(f"TOTAL (minimum)                     : {total/1e6:8.2f} MB")
    rec = next_pow2_mb(total)
    print(f"Recommended SRAM (next pow2 MB)     : {rec} MB")
    print()
    print("Note: weight buffer ~ B*L independent of tile size; larger tiles grow")
    print("partial sums and reduce prefetch depth. Increase --hbf-latency-us to")
    print("size for worst-case NAND t_R; multiply --moe-experts for MoE.")


if __name__ == "__main__":
    main()
