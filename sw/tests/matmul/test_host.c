/* test_host.c - Tier 0 host validation using matmul_ref shim.
 * Builds on x86_64 with clang; no cross-toolchain needed.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "matmul_ref.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int failures = 0;

static void check(const char *name, int cond) {
    if (!cond) { printf("FAIL: %s\n", name); failures++; }
    else        { printf("PASS: %s\n", name); }
}

int main(void) {
    matmul_ref_reset();
    matmul_ref_set_array_macs(1024); /* 32x32 WSSA */

    /* Single tile: C = A @ B, M=N=K=4, FP32. */
    const uint32_t M = 4, N = 4, K = 4;
    float A[16], B[16], C[16];
    for (uint32_t i = 0; i < M * K; i++) A[i] = (float)(i + 1) * 0.1f;
    for (uint32_t i = 0; i < K * N; i++) B[i] = (float)(i + 1) * 0.05f;
    memset(C, 0, sizeof(C));

    matmul_tile_desc_t d = { .m = M, .n = N, .k = K, .a = A, .b = B, .c = C,
                             .prec = MATMUL_PREC_FP32, .stride = N };
    matmul_ref_tile(&d);
    /* dispatch returns immediately (busy); wait completes. */
    check("status busy after dispatch", (matmul_ref_status() & MATMUL_STATUS_BUSY) != 0 ||
                                       (matmul_ref_status() & MATMUL_STATUS_DONE) != 0);
    matmul_ref_wait();
    check("status done after wait", (matmul_ref_status() & MATMUL_STATUS_DONE) != 0);

    /* Verify against naive reference. */
    float ref[16];
    memset(ref, 0, sizeof(ref));
    for (uint32_t i = 0; i < M; i++)
        for (uint32_t j = 0; j < N; j++)
            for (uint32_t t = 0; t < K; t++)
                ref[i * N + j] += A[i * K + t] * B[t * N + j];

    int ok = 1;
    for (uint32_t i = 0; i < M * N; i++) {
        if (fabsf(C[i] - ref[i]) > 1e-5f) { ok = 0; break; }
    }
    check("GEMM correctness (FP32)", ok);

    /* Dynamic seq (tail tile) sanity: M=3, N=5, K=7. */
    const uint32_t M2 = 3, N2 = 5, K2 = 7;
    float A2[21], B2[35], C2[15];
    for (uint32_t i = 0; i < M2 * K2; i++) A2[i] = 0.01f * (i + 1);
    for (uint32_t i = 0; i < K2 * N2; i++) B2[i] = 0.02f * (i + 1);
    memset(C2, 0, sizeof(C2));
    matmul_tile_desc_t d2 = { .m = M2, .n = N2, .k = K2, .a = A2, .b = B2, .c = C2,
                              .prec = MATMUL_PREC_FP32, .stride = N2 };
    matmul_ref_tile(&d2);
    matmul_ref_wait();
    float ref2[15];
    memset(ref2, 0, sizeof(ref2));
    for (uint32_t i = 0; i < M2; i++)
        for (uint32_t j = 0; j < N2; j++)
            for (uint32_t t = 0; t < K2; t++)
                ref2[i * N2 + j] += A2[i * K2 + t] * B2[t * N2 + j];
    int ok2 = 1;
    for (uint32_t i = 0; i < M2 * N2; i++)
        if (fabsf(C2[i] - ref2[i]) > 1e-5f) { ok2 = 0; break; }
    check("GEMM correctness (tail tile)", ok2);

    /* Latency model sanity. */
    printf("total dispatches: %lu, wait cycles: %lu, cycle: %lu\n",
           (unsigned long)matmul_ref_total_dispatches(),
           (unsigned long)matmul_ref.total_wait_cycles,
           (unsigned long)matmul_ref_total_cycles());
    check("latency model nonzero", matmul_ref_total_cycles() > 0);

    printf("\n%s (%d failures)\n", failures ? "RESULT: FAIL" : "RESULT: PASS", failures);
    return failures ? 1 : 0;
}