/*
 * probit_q16_tu.c -- Isolated Zero-FP Translation Unit for ZND-27 (ISO C17)
 * Compiled WITHOUT <math.h>; audited statically via isa_gate.py (ZND-06).
 *
 * All O(K) loops and all binary primitives execute with:
 *   0 FP, 0 FMA, 0 DIV, 0 CHK, 0 ABI XMM, 0 EVEX.
 * Only the O(1) final reciprocal normalization in probit_multiclass_* uses
 * a single unsigned integer division.
 *
 * License: MIT
 */
#include "probit_q16.h"
#include "probit_q16_lut.h"

int32_t probit_argmax_raw_q16(const int32_t *z, size_t k) {
    int32_t best_val;
    size_t best_idx;
    size_t i;

    if (z == NULL || k == 0u || k > (size_t)INT32_MAX) {
        return -1;
    }
    best_idx = 0u;
    best_val = z[0];
    for (i = 1u; i < k; ++i) {
        if (z[i] > best_val) {
            best_val = z[i];
            best_idx = i;
        }
    }
    return (int32_t)best_idx;
}

int32_t probit_argmax_scaled_i64(const int32_t *z, size_t k, int32_t s_q16) {
    int64_t scale;
    int64_t best_val;
    size_t best_idx;
    size_t i;

    if (z == NULL || k == 0u || k > (size_t)INT32_MAX || s_q16 <= 0) {
        return -1;
    }
    scale = (int64_t)s_q16;
    best_idx = 0u;
    best_val = (int64_t)z[0] * scale;
    for (i = 1u; i < k; ++i) {
        int64_t v = (int64_t)z[i] * scale;
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return (int32_t)best_idx;
}

uint32_t probit_kappa_q16(uint32_t var_q16) {
    if (var_q16 >= 72u * PROBIT_Q16_ONE) {
        return (uint32_t)PROBIT_KAPPA_COARSE_M1[256] + 1u;
    }
    if (var_q16 < 8u * PROBIT_Q16_ONE) {
        uint32_t idx = var_q16 >> 11;
        uint32_t frac = var_q16 & 0x7FFu;
        uint32_t y0 = (uint32_t)PROBIT_KAPPA_FINE_M1[idx];
        uint32_t y1 = (uint32_t)PROBIT_KAPPA_FINE_M1[idx + 1u];
        uint32_t diff = y0 - y1;
        return (y0 - ((diff * frac + 1024u) >> 11)) + 1u;
    }
    {
        uint32_t rel = var_q16 - 8u * PROBIT_Q16_ONE;
        uint32_t idx = rel >> 14;
        uint32_t frac = rel & 0x3FFFu;
        uint32_t y0 = (uint32_t)PROBIT_KAPPA_COARSE_M1[idx];
        uint32_t y1 = (uint32_t)PROBIT_KAPPA_COARSE_M1[idx + 1u];
        uint32_t diff = y0 - y1;
        return (y0 - ((diff * frac + 8192u) >> 14)) + 1u;
    }
}

uint32_t probit_sigmoid_q16(int32_t x_q16) {
    uint32_t ax;
    uint32_t val;
    int neg = (x_q16 < 0);

    if (neg) {
        ax = (uint32_t)(-(int64_t)x_q16);
    } else {
        ax = (uint32_t)x_q16;
    }

    if (ax >= 8u * PROBIT_Q16_ONE) {
        val = (uint32_t)PROBIT_SIG_LUT[256];
    } else {
        uint32_t idx = ax >> 11;
        uint32_t frac = ax & 0x7FFu;
        uint32_t y0 = (uint32_t)PROBIT_SIG_LUT[idx];
        uint32_t y1 = (uint32_t)PROBIT_SIG_LUT[idx + 1u];
        uint32_t diff = y1 - y0;
        val = y0 + ((diff * frac + 1024u) >> 11);
    }
    return neg ? (PROBIT_Q16_ONE - val) : val;
}

uint32_t probit_exp_neg_q16(uint32_t u_q16) {
    if (u_q16 >= 16u * PROBIT_Q16_ONE) {
        return 0u;
    }
    if (u_q16 < 4u * PROBIT_Q16_ONE) {
        uint32_t idx = u_q16 >> 10;
        uint32_t frac = u_q16 & 0x3FFu;
        uint32_t y0 = (uint32_t)PROBIT_EXP_FINE_M1[idx];
        uint32_t y1 = (uint32_t)PROBIT_EXP_FINE_M1[idx + 1u];
        uint32_t diff = y0 - y1;
        return (y0 - ((diff * frac + 512u) >> 10)) + 1u;
    }
    {
        /* Coarse segment: u in [4, 16), step = 3072 = 3 * 1024.
         * Exact division-free quotient proved via Z3 (Proof 5):
         *   (n * 0x55555556ULL) >> 42 == n / 3072 for all n in [0, 2^28]. */
        uint32_t rel = u_q16 - 4u * PROBIT_Q16_ONE;
        uint32_t idx = (uint32_t)(((uint64_t)rel * 0x55555556ULL) >> 42);
        uint32_t frac = rel - idx * 3072u;
        uint32_t y0 = (uint32_t)PROBIT_EXP_COARSE[idx];
        uint32_t y1 = (uint32_t)PROBIT_EXP_COARSE[idx + 1u];
        uint32_t diff = y0 - y1;
        uint32_t num = diff * frac + 1536u;
        uint32_t interp = (uint32_t)(((uint64_t)num * 0x55555556ULL) >> 42);
        return y0 - interp;
    }
}

uint32_t probit_binary_prob_q16(int32_t logit_q16, uint32_t var_q16) {
    uint32_t kappa = probit_kappa_q16(var_q16);
    int64_t prod = (int64_t)logit_q16 * (int64_t)kappa;
    /* Round-to-nearest signed shift >> 16, saturated to int32 range */
    int64_t scaled = (prod >= 0) ? ((prod + 32768LL) >> 16)
                                 : -(((-prod) + 32768LL) >> 16);
    int32_t clamped;
    if (scaled > (int64_t)(8u * PROBIT_Q16_ONE)) {
        clamped = (int32_t)(8u * PROBIT_Q16_ONE);
    } else if (scaled < -(int64_t)(8u * PROBIT_Q16_ONE)) {
        clamped = -(int32_t)(8u * PROBIT_Q16_ONE);
    } else {
        clamped = (int32_t)scaled;
    }
    return probit_sigmoid_q16(clamped);
}

int probit_multiclass_top1_q16(const int32_t *z, size_t k, uint32_t var_q16,
                               int32_t *out_argmax, uint32_t *out_conf_q16) {
    int32_t best_idx;
    int32_t zmax;
    uint32_t kappa;
    uint64_t sum_w;
    size_t i;

    if (z == NULL || k == 0u || k > PROBIT_MAX_CLASSES ||
        out_argmax == NULL || out_conf_q16 == NULL) {
        return -1;
    }

    best_idx = probit_argmax_raw_q16(z, k);
    zmax = z[best_idx];
    kappa = probit_kappa_q16(var_q16);
    sum_w = 0u;

    for (i = 0u; i < k; ++i) {
        uint64_t delta = (uint64_t)((int64_t)zmax - (int64_t)z[i]);
        uint64_t u64 = (delta * (uint64_t)kappa + 32768ULL) >> 16;
        uint32_t u_q16 = (u64 >= 16ULL * PROBIT_Q16_ONE)
                             ? (16u * PROBIT_Q16_ONE)
                             : (uint32_t)u64;
        sum_w += (uint64_t)probit_exp_neg_q16(u_q16);
    }

    *out_argmax = best_idx;
    /* O(1) single integer division; Z3 Proof 6 guarantees sum_w >= 65536. */
    *out_conf_q16 = (uint32_t)(((uint64_t)PROBIT_Q16_ONE << 16) / sum_w);
    return 0;
}

int probit_multiclass_probs_q16(const int32_t *z, size_t k, uint32_t var_q16,
                                int32_t *out_argmax, uint32_t *out_probs_q16) {
    int32_t best_idx;
    int32_t zmax;
    uint32_t kappa;
    uint64_t sum_w;
    uint64_t inv_s;
    size_t i;

    if (z == NULL || k == 0u || k > PROBIT_MAX_CLASSES ||
        out_argmax == NULL || out_probs_q16 == NULL) {
        return -1;
    }

    best_idx = probit_argmax_raw_q16(z, k);
    zmax = z[best_idx];
    kappa = probit_kappa_q16(var_q16);
    sum_w = 0u;

    for (i = 0u; i < k; ++i) {
        uint64_t delta = (uint64_t)((int64_t)zmax - (int64_t)z[i]);
        uint64_t u64 = (delta * (uint64_t)kappa + 32768ULL) >> 16;
        uint32_t u_q16 = (u64 >= 16ULL * PROBIT_Q16_ONE)
                             ? (16u * PROBIT_Q16_ONE)
                             : (uint32_t)u64;
        uint32_t w = probit_exp_neg_q16(u_q16);
        out_probs_q16[i] = w;
        sum_w += (uint64_t)w;
    }

    /* O(1) single reciprocal division; Z3 Proof 6 guarantees |prob - exact| <= 1 LSB.
     * Disable MSVC auto-vectorization on this 64-bit multiply loop to prevent
     * silent AVX-512DQ/VL (vpmullq, EVEX) emission in the portable TU (ZND-06). */
    inv_s = (1ULL << 48) / sum_w;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (i = 0u; i < k; ++i) {
        out_probs_q16[i] = (uint32_t)(((uint64_t)out_probs_q16[i] * inv_s) >> 32);
    }

    *out_argmax = best_idx;
    return 0;
}
