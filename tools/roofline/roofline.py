"""Analytical roofline for Local LLM Inference SoC (Llama-70B)."""
import argparse

# Llama 3.1 70B dims
HIDDEN = 8192
INTER = 28672
NLAYERS = 80
NHEADS = 64
KVHEADS = 8
HEADDIM = 128
FFN_TILES_MACS = 128 * 128  # 16384
ATTN_TILES_MACS = 4 * (32 * 32)  # 4096
FREQ = 3e9

def flops_per_token():
    # attention: Q,K,V,O projections + QK^T + AV (approx)
    attn = 4 * HIDDEN * HIDDEN * 2  # QKV+O (rough)
    attn += 2 * NLAYERS * 0  # placeholder for seq^2 term handled separately
    ffn = 3 * HIDDEN * INTER * 2  # gate,up,down
    return (attn + ffn) * NLAYERS

def decode_tok_s(weight_bytes, hbf_bw):
    return hbf_bw / weight_bytes  # tokens/s if memory-bound

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--weight-bytes", type=float, default=35e9)  # INT4 ~35GB
    ap.add_argument("--hbf-bw", type=float, default=1.6e12)
    ap.add_argument("--hbm-bw", type=float, default=11e12)
    args = ap.parse_args()

    fp_tok = flops_per_token()
    print(f"FLOPs/token (approx): {fp_tok/1e9:.1f} GFLOP")
    peak_mac = (FFN_TILES_MACS + ATTN_TILES_MACS) * FREQ
    peak_tflops = peak_mac * 2 / 1e12  # 2 FLOP per MAC
    print(f"Peak compute: {peak_tflops:.1f} TFLOPS FP8")

    # decode
    ms_per_token = args.weight_bytes / args.hbf_bw * 1000
    print(f"Decode (memory-bound): {1000/ms_per_token:.1f} tok/s single stream, {ms_per_token:.2f} ms/token")

    # KV per token (bytes) FP8
    kv_per_token = 2 * NLAYERS * KVHEADS * HEADDIM * 1  # FP8 =1 byte, per seq position
    kv_read_per_token = kv_per_token * args.ctx  # read all ctx for one new token
    print(f"KV read per new token: {kv_read_per_token/1e9:.3f} GB")
    kv_ms = kv_read_per_token / args.hbm_bw * 1000
    print(f"KV read time per token: {kv_ms:.3f} ms (HBM4)")

    # prefill FLOPs for full context (batch)
    prefill_flops = fp_tok * args.ctx * args.batch
    prefill_s = prefill_flops / (peak_mac * 2)
    print(f"Prefill {args.ctx} ctx x batch {args.batch}: {prefill_s:.2f} s")

if __name__ == "__main__":
    main()
