/* test_riscv.c - Tier 1 RISC-V validation using inline asm.
 * Runs on Spike (with matmul extension) or Verilator CVA6 (with matmul RTL).
 * Uses the inline-asm fallback from cpu_core.md section 5.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define CSR_TILE_M  0x800
#define CSR_TILE_N  0x801
#define CSR_TILE_K  0x802
#define CSR_SRC_A   0x803
#define CSR_SRC_B   0x804
#define CSR_DST_C   0x805
#define CSR_PREC    0x806
#define CSR_STRIDE  0x807
#define CSR_STATUS  0x808

static inline void csrw(uint32_t csr, unsigned long val) {
    __asm__ volatile ("csrw %0, %1" :: "i"(csr), "r"(val) : "memory");
}

static inline unsigned long csrr(uint32_t csr) {
    unsigned long v;
    __asm__ volatile ("csrr %0, %1" : "=r"(v) : "i"(csr) : "memory");
    return v;
}

static inline void matmul_dispatch(void) {
    __asm__ volatile (".word 0x0000000B" ::: "memory");
}
static inline void matmul_wait(void) {
    __asm__ volatile (".word 0x0000001B" ::: "memory");
}
static inline unsigned long matmul_status(void) {
    unsigned long v;
    __asm__ volatile (".word 0x0000002B" : "=r"(v) :: "memory");
    return v;
}

static void dispatch_tile(uint32_t m, uint32_t n, uint32_t k,
                         void *a, void *b, void *c, uint32_t prec, uint32_t stride) {
    csrw(CSR_TILE_M, m);
    csrw(CSR_TILE_N, n);
    csrw(CSR_TILE_K, k);
    csrw(CSR_SRC_A, (unsigned long)a);
    csrw(CSR_SRC_B, (unsigned long)b);
    csrw(CSR_DST_C, (unsigned long)c);
    csrw(CSR_PREC, prec);
    csrw(CSR_STRIDE, stride);
    matmul_dispatch();   /* returns immediately (busy) */
}

int main(void) {
    const uint32_t M = 4, N = 4, K = 4;
    float A[16], B[16], C[16];
    for (uint32_t i = 0; i < M * K; i++) A[i] = 0.1f * (i + 1);
    for (uint32_t i = 0; i < K * N; i++) B[i] = 0.05f * (i + 1);
    for (uint32_t i = 0; i < M * N; i++) C[i] = 0.0f;

    dispatch_tile(M, N, K, A, B, C, 0 /* FP32 */, N);
    /* busy-wait via status (or matmul.wait) */
    while (!(matmul_status() & 0x2)) { /* spin */ }
    matmul_wait();

    /* naive reference */
    float ref[16];
    for (uint32_t _i = 0; _i < M * N; _i++) ref[_i] = 0.0f;
    for (uint32_t i = 0; i < M; i++)
        for (uint32_t j = 0; j < N; j++)
            for (uint32_t t = 0; t < K; t++)
                ref[i * N + j] += A[i * K + t] * B[t * N + j];

    int fail = 0;
    for (uint32_t i = 0; i < M * N; i++) {
        float diff = C[i] - ref[i];
        if (diff < 0) diff = -diff;
        if (diff > 1e-5f) { fail = 1; break; }
    }
    return fail;
}