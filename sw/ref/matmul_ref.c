/* matmul_ref.c - Software reference shim for the matmul dispatch instruction.
 *
 * Implements CSR-backed matmul semantics on a host CPU:
 *   - CSR read/write of tile descriptor
 *   - matmul.dispatch returns immediately with busy flag
 *   - matmul.wait busy-waits until completion (modeled latency)
 *   - matmul.status returns busy/done/error
 *   - Functional GEMM: C += A x B with FP32 accumulators and INT4 dequant
 *   - WSSA tile latency model for early performance sanity
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "matmul_ref.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

matmul_ref_state_t matmul_ref = {0};

/* Latency model parameters (overridable). */
static uint64_t g_array_macs = 1024;   /* 32x32 WSSA array (attn) */
static uint64_t g_freq_hz = 3000000000ULL;
static uint64_t g_skew_cycles = 16;     /* skew + drain overhead */
static uint64_t g_min_cycles = 8;

static uint64_t cycles_for_tile(uint32_t m, uint32_t n, uint32_t k) {
    /* MACs = m*n*k; cycles = MACs / macs_per_cycle + skew + drain. */
    uint64_t macs = (uint64_t)m * n * k;
    uint64_t c = macs / g_array_macs;
    if (c < g_min_cycles) c = g_min_cycles;
    c += g_skew_cycles;
    return c;
}

void matmul_ref_reset(void) {
    memset(&matmul_ref, 0, sizeof(matmul_ref));
}

uint64_t matmul_ref_csr_read(uint32_t csr) {
    switch (csr) {
        case MATMUL_CSR_TILE_M: return matmul_ref.tile_m;
        case MATMUL_CSR_TILE_N: return matmul_ref.tile_n;
        case MATMUL_CSR_TILE_K: return matmul_ref.tile_k;
        case MATMUL_CSR_SRC_A:  return matmul_ref.src_a;
        case MATMUL_CSR_SRC_B:  return matmul_ref.src_b;
        case MATMUL_CSR_DST_C:  return matmul_ref.dst_c;
        case MATMUL_CSR_PREC:   return matmul_ref.prec;
        case MATMUL_CSR_STRIDE: return matmul_ref.stride;
        case MATMUL_CSR_STATUS: return matmul_ref.status;
        default: return 0;
    }
}

void matmul_ref_csr_write(uint32_t csr, uint64_t val) {
    switch (csr) {
        case MATMUL_CSR_TILE_M: matmul_ref.tile_m = val; break;
        case MATMUL_CSR_TILE_N: matmul_ref.tile_n = val; break;
        case MATMUL_CSR_TILE_K: matmul_ref.tile_k = val; break;
        case MATMUL_CSR_SRC_A:  matmul_ref.src_a = val; break;
        case MATMUL_CSR_SRC_B:  matmul_ref.src_b = val; break;
        case MATMUL_CSR_DST_C:  matmul_ref.dst_c = val; break;
        case MATMUL_CSR_PREC:   matmul_ref.prec = (uint32_t)val; break;
        case MATMUL_CSR_STRIDE: matmul_ref.stride = val; break;
        default: break;
    }
}

static void dequant_int4(const uint8_t *packed, float *out, uint32_t m, uint32_t n,
                        uint32_t group_size, const float *scales) {
    /* INT4 packed (2 per byte, low nibble first), per-group scales. */
    uint32_t groups_per_row = (n + group_size - 1) / group_size;
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            uint8_t byte = packed[(i * n + j) / 2];
            int8_t nibble = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
            if (nibble >= 8) nibble -= 16;
            uint32_t g = j / group_size;
            float scale = scales[i * groups_per_row + g];
            out[i * n + j] = (float)nibble * scale;
        }
    }
}

static void do_gemm(void) {
    uint32_t m = (uint32_t)matmul_ref.tile_m;
    uint32_t n = (uint32_t)matmul_ref.tile_n;
    uint32_t k = (uint32_t)matmul_ref.tile_k;
    if (m == 0 || n == 0 || k == 0) return;

    const float *A = (const float *)matmul_ref.src_a;
    const void *Braw = (const void *)matmul_ref.src_b;
    float *C = (float *)matmul_ref.dst_c;

    /* Dequant weights if INT4. */
    float *B = NULL;
    int freeB = 0;
    if (matmul_ref.prec == MATMUL_PREC_INT4) {
        B = (float *)malloc((size_t)k * n * sizeof(float));
        if (!B) { matmul_ref.status = MATMUL_STATUS_ERROR; return; }
        /* Assume group_size 128 and scales stored after weights in B buffer layout?
           For the shim, scales are passed via stride field's high bits? Keep simple:
           scales at the end of the B buffer (k*n INT4 bytes + scales). */
        size_t wbytes = (size_t)k * n / 2;
        const float *scales = (const float *)((const uint8_t *)Braw + wbytes);
        dequant_int4((const uint8_t *)Braw, B, k, n, 128, scales);
        freeB = 1;
    } else {
        B = (float *)Braw;
    }

    /* A may be FP8 stored as float for simplicity in shim; treat as float. */
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            float acc = C[i * n + j];
            for (uint32_t t = 0; t < k; t++) {
                acc += A[i * k + t] * B[t * n + j];
            }
            C[i * n + j] = acc;
        }
    }
    if (freeB) free(B);
}

void matmul_ref_dispatch(void) {
    matmul_ref.status = MATMUL_STATUS_BUSY;
    matmul_ref.total_dispatches++;
    uint64_t cyc = cycles_for_tile((uint32_t)matmul_ref.tile_m,
                                   (uint32_t)matmul_ref.tile_n,
                                   (uint32_t)matmul_ref.tile_k);
    matmul_ref.busy_until_cycle = matmul_ref.cycle + cyc;
}

void matmul_ref_wait(void) {
    if (matmul_ref.status != MATMUL_STATUS_BUSY) return;
    if (matmul_ref.cycle < matmul_ref.busy_until_cycle) {
        uint64_t wait = matmul_ref.busy_until_cycle - matmul_ref.cycle;
        matmul_ref.total_wait_cycles += wait;
        matmul_ref.cycle = matmul_ref.busy_until_cycle;
    }
    /* Execute the GEMM at completion. */
    do_gemm();
    matmul_ref.status = MATMUL_STATUS_DONE;
}

uint64_t matmul_ref_status(void) {
    /* Update busy->done if time has passed. */
    if (matmul_ref.status == MATMUL_STATUS_BUSY &&
        matmul_ref.cycle >= matmul_ref.busy_until_cycle) {
        do_gemm();
        matmul_ref.status = MATMUL_STATUS_DONE;
    }
    return matmul_ref.status;
}

void matmul_ref_tile(const matmul_tile_desc_t *d) {
    matmul_ref_csr_write(MATMUL_CSR_TILE_M, d->m);
    matmul_ref_csr_write(MATMUL_CSR_TILE_N, d->n);
    matmul_ref_csr_write(MATMUL_CSR_TILE_K, d->k);
    matmul_ref_csr_write(MATMUL_CSR_SRC_A, (uint64_t)(uintptr_t)d->a);
    matmul_ref_csr_write(MATMUL_CSR_SRC_B, (uint64_t)(uintptr_t)d->b);
    matmul_ref_csr_write(MATMUL_CSR_DST_C, (uint64_t)(uintptr_t)d->c);
    matmul_ref_csr_write(MATMUL_CSR_PREC, d->prec);
    matmul_ref_csr_write(MATMUL_CSR_STRIDE, d->stride);
    matmul_ref_dispatch();
}

void matmul_ref_set_array_macs(uint64_t macs_per_cycle) {
    if (macs_per_cycle > 0) g_array_macs = macs_per_cycle;
}

void matmul_ref_set_freq_hz(uint64_t hz) {
    if (hz > 0) g_freq_hz = hz;
}

void matmul_ref_advance_cycles(uint64_t n) {
    matmul_ref.cycle += n;
}

uint64_t matmul_ref_total_cycles(void) {
    return matmul_ref.cycle;
}

uint64_t matmul_ref_total_dispatches(void) {
    return matmul_ref.total_dispatches;
}