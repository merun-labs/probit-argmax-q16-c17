/*
 * probit_q16.h -- Zero-FP Q16.16 Argmax-Invariant MacKay Probit Calibration (ISO C17)
 * Companion artifact to ZND-27 (probit-argmax-q16-c17).
 *
 * Guarantees (proved via Z3 5.5.0 + exhaustive Decimal-50 LUT audit):
 *  1. Top-1 argmax (lowest-index tie-break) is strictly invariant under EVERY
 *     positive scalar calibration factor s > 0 (decoupled raw scan and exact
 *     int64 widened scaling).
 *  2. Zero floating-point instructions (0 FP, 0 FMA, 0 EVEX, 0 ABI XMM, 0 CHK)
 *     across 100% of probit_q16_tu.c.
 *  3. Zero hardware divisions (0 DIV) across raw argmax, int64 scaled argmax,
 *     kappa(v), sigmoid(x), exp(-u), binary probit calibration, and all O(K)
 *     multi-class softmax loops (only a single O(1) reciprocal division for
 *     multi-class normalization).
 *
 * License: MIT
 */
#ifndef PROBIT_Q16_H
#define PROBIT_Q16_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PROBIT_Q16_ONE      65536u
#define PROBIT_MAX_CLASSES  1024u

/* Decoupled top-1 argmax (lowest-index tie-break). Returns -1 if z==NULL or k==0. */
int32_t  probit_argmax_raw_q16(const int32_t *z, size_t k);

/* Exact-order scaled top-1 argmax via int64 widening (no pre-comparison truncation).
 * Returns -1 if z==NULL, k==0, or s_q16 <= 0. */
int32_t  probit_argmax_scaled_i64(const int32_t *z, size_t k, int32_t s_q16);

/* MacKay probit scalar kappa(v) = (1 + (pi/8)*v)^(-1/2) in Q16.16.
 * v_q16 >= 72*65536 saturates cleanly to kappa(72) = 12113 (> 0). */
uint32_t probit_kappa_q16(uint32_t var_q16);

/* Logistic sigmoid sigma(x) = 1 / (1 + exp(-x)) in Q16.16 (symmetric, monotone). */
uint32_t probit_sigmoid_q16(int32_t x_q16);

/* Decaying exponential exp(-u) in Q16.16 for u_q16 >= 0 (0 DIV, 0 FP). */
uint32_t probit_exp_neg_q16(uint32_t u_q16);

/* Binary MacKay probit calibrated probability sigma(kappa(var) * logit) in Q16.16. */
uint32_t probit_binary_prob_q16(int32_t logit_q16, uint32_t var_q16);

/* Multi-class argmax + calibrated top-1 confidence in Q16.16.
 * Returns 0 on success, -1 on invalid args (k==0 or k>PROBIT_MAX_CLASSES). */
int      probit_multiclass_top1_q16(const int32_t *z, size_t k, uint32_t var_q16,
                                    int32_t *out_argmax, uint32_t *out_conf_q16);

/* Multi-class argmax + full calibrated probability vector in Q16.16.
 * Uses O(1) single reciprocal division + O(K) division-free scaling loop.
 * Returns 0 on success, -1 on invalid args. */
int      probit_multiclass_probs_q16(const int32_t *z, size_t k, uint32_t var_q16,
                                     int32_t *out_argmax, uint32_t *out_probs_q16);

#ifdef __cplusplus
}
#endif

#endif /* PROBIT_Q16_H */
