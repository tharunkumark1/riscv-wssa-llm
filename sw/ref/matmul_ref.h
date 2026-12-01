/* matmul_ref.h - Software reference shim for the matmul dispatch instruction.
 *
 * Implements the CSR-backed matmul extension semantics on a host CPU so that
 * compiler-generated tile schedules can be validated without hardware.
 * Also models WSSA tile latency for early performance sanity.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef MATMUL_REF_H
#define MATMUL_REF_H

#include <stdint.h>
#include <stddef.h>

/* CSR addresses (must match cpu_core.md / Spike extension). */
#define MATMUL_CSR_TILE_M   0x800
#define MATMUL_CSR_TILE_N   0x801
#define MATMUL_CSR_TILE_K   0x802
#define MATMUL_CSR_SRC_A    0x803
#define MATMUL_CSR_SRC_B    0x804
#define MATMUL_CSR_DST_C    0x805
#define MATMUL_CSR_PREC     0x806
#define MATMUL_CSR_STRIDE   0x807
#define MATMUL_CSR_STATUS   0x808

#define MATMUL_STATUS_BUSY  (1u << 0)
#define MATMUL_STATUS_DONE  (1u << 1)
#define MATMUL_STATUS_ERROR (1u << 2)

#define MATMUL_PREC_FP32   0
#define MATMUL_PREC_FP8    1
#define MATMUL_PREC_INT4   2   /* INT4 weights, FP8/FP32 accum */

/* Precision for a tile. */
typedef struct {
    uint32_t m, n, k;
    const void *a;
    const void *b;
    void *c;
    uint32_t prec;
    uint64_t stride;
} matmul_tile_desc_t;

/* Host-side CSR state (one per "hart"; single instance for shim). */
typedef struct {
    uint64_t tile_m, tile_n, tile_k;
    uint64_t src_a, src_b, dst_c;
    uint32_t prec;
    uint64_t stride;
    uint32_t status;
    /* latency model state */
    uint64_t busy_until_cycle;
    uint64_t cycle;
    uint64_t total_dispatches;
    uint64_t total_wait_cycles;
} matmul_ref_state_t;

extern matmul_ref_state_t matmul_ref;

/* CSR read/write (host shim). */
uint64_t matmul_ref_csr_read(uint32_t csr);
void     matmul_ref_csr_write(uint32_t csr, uint64_t val);

/* Instruction shims. */
void matmul_ref_dispatch(void);
void matmul_ref_wait(void);
uint64_t matmul_ref_status(void);

/* Convenience: full tile from descriptor. */
void matmul_ref_tile(const matmul_tile_desc_t *d);

/* Latency model configuration. */
void matmul_ref_set_array_macs(uint64_t macs_per_cycle);
void matmul_ref_set_freq_hz(uint64_t hz);
void matmul_ref_advance_cycles(uint64_t n);
uint64_t matmul_ref_total_cycles(void);
uint64_t matmul_ref_total_dispatches(void);

/* Reset state. */
void matmul_ref_reset(void);

#endif /* MATMUL_REF_H */