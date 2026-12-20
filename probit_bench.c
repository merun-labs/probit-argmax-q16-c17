/*
 * probit_bench.c -- Multi-Layer Empirical Audit & ABBA Benchmark for ZND-27
 * (probit-argmax-q16-c17): Argmax Invariance under Scalar Uncertainty Calibration
 * (MacKay Probit Scaling) in Zero-FP Q16.16 ISO C17.
 *
 * License: MIT
 */
#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#if defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "probit_q16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sched.h>
#include <time.h>
#include <unistd.h>
#endif

static const double PI_OVER_8_D = 0.39269908169872415480783042290994;
static const double Q16_INV_D   = 1.0 / 65536.0;

/* Deterministic xorshift64* PRNG (0 libm, OS-independent) */
static uint64_t xs64_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* Pure-integer Irwin-Hall approximate N(0,1) in Q16.16: sum of 12 uniform [0,1) - 6 */
static int32_t irwin_hall_q16(uint64_t *st) {
    int64_t acc = 0;
    int m;
    for (m = 0; m < 12; ++m) {
        acc += (int64_t)(xs64_next(st) >> 48); /* 16-bit uniform in [0, 65535] */
    }
    /* E[acc] = 12 * 32767.5 = 393210; subtract 393216 = 6 * 65536 */
    return (int32_t)(acc - 393216LL);
}

static uint64_t fnv64_u64(uint64_t h, uint64_t v) {
    int b;
    for (b = 0; b < 8; ++b) {
        h ^= (v >> (b * 8)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}

static int pin_core2(void) {
#if defined(_WIN32)
    DWORD_PTR mask = (DWORD_PTR)1u << 2;
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0 ? 1 : 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(2, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0 ? 1 : 0;
#else
    return 0;
#endif
}

static double now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double quantile_sorted(const double *a, size_t n, double q) {
    double pos = q * (double)(n - 1u);
    size_t lo = (size_t)pos;
    size_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    double frac = pos - (double)lo;
    return a[lo] + frac * (a[hi] - a[lo]);
}

/* --- Reference FP64 & Naive Defective Baselines --- */

static int32_t naive_trunc_q16_argmax(const int32_t *z, size_t k, uint32_t kappa_q16) {
    int32_t best_val = (int32_t)(((int64_t)z[0] * (int64_t)kappa_q16) >> 16);
    size_t best_idx = 0u;
    size_t i;
    for (i = 1u; i < k; ++i) {
        int32_t y = (int32_t)(((int64_t)z[i] * (int64_t)kappa_q16) >> 16);
        if (y > best_val) {
            best_val = y;
            best_idx = i;
        }
    }
    return (int32_t)best_idx;
}

static int32_t naive_i32_wrap_argmax(const int32_t *z, size_t k, uint32_t kappa_q16) {
    /* Intentional unsigned wrap converted to signed int32 to model naive 32-bit multiply without UB */
    int32_t best_val = (int32_t)((uint32_t)z[0] * kappa_q16);
    size_t best_idx = 0u;
    size_t i;
    for (i = 1u; i < k; ++i) {
        int32_t y = (int32_t)((uint32_t)z[i] * kappa_q16);
        if (y > best_val) {
            best_val = y;
            best_idx = i;
        }
    }
    return (int32_t)best_idx;
}

static int32_t naive_unshifted_fp32_softmax_argmax(const int32_t *z, size_t k, double var) {
    float kf = (float)(1.0 / sqrt(1.0 + PI_OVER_8_D * var));
    float w[64];
    float sum = 0.0f;
    size_t i;
    size_t best_idx = 0u;
    float best_p = -1.0f;

    for (i = 0u; i < k; ++i) {
        float zf = (float)((double)z[i] * Q16_INV_D);
        w[i] = expf(kf * zf);
        sum += w[i];
    }
    for (i = 0u; i < k; ++i) {
        float p = w[i] / sum;
        if (i == 0u || p > best_p) {
            best_p = p;
            best_idx = i;
        }
    }
    return (int32_t)best_idx;
}

static void fp64_mackay_top1_conf(const double *z, size_t k, double var,
                                  int32_t *out_argmax, double *out_conf) {
    double kappa = 1.0 / sqrt(1.0 + PI_OVER_8_D * var);
    double zmax = z[0];
    size_t best_idx = 0u;
    double sum_w = 0.0;
    size_t i;

    for (i = 1u; i < k; ++i) {
        if (z[i] > zmax) {
            zmax = z[i];
            best_idx = i;
        }
    }
    for (i = 0u; i < k; ++i) {
        sum_w += exp(kappa * (z[i] - zmax));
    }
    *out_argmax = (int32_t)best_idx;
    *out_conf = 1.0 / sum_w;
}

static void fp64_mackay_full_softmax(const double *z, size_t k, double var,
                                     int32_t *out_argmax, double *out_probs) {
    double kappa = 1.0 / sqrt(1.0 + PI_OVER_8_D * var);
    double zmax = z[0];
    size_t best_idx = 0u;
    double sum_w = 0.0;
    double inv_s;
    size_t i;

    for (i = 1u; i < k; ++i) {
        if (z[i] > zmax) {
            zmax = z[i];
            best_idx = i;
        }
    }
    for (i = 0u; i < k; ++i) {
        double w = exp(kappa * (z[i] - zmax));
        out_probs[i] = w;
        sum_w += w;
    }
    inv_s = 1.0 / sum_w;
    for (i = 0u; i < k; ++i) {
        out_probs[i] *= inv_s;
    }
    *out_argmax = (int32_t)best_idx;
}

static double fp64_mackay_binary(double logit, double var) {
    double kappa = 1.0 / sqrt(1.0 + PI_OVER_8_D * var);
    double x = kappa * logit;
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    {
        double ex = exp(x);
        return ex / (1.0 + ex);
    }
}

/* --- Layer 0: Pure-Integer Cross-OS Bit-Identity Fingerprint --- */
static int run_layer0_parity(void) {
    uint64_t rng = 0x27D4EB2F165667C5ULL;
    uint64_t h = 14695981039346656037ULL;
    int32_t z[16];
    uint32_t probs[16];
    int t, j;
    int mismatches = 0;

    for (t = 0; t < 10000; ++t) {
        uint32_t var_q16 = (uint32_t)(xs64_next(&rng) % (80u * PROBIT_Q16_ONE));
        uint32_t kap = probit_kappa_q16(var_q16);
        int32_t a_raw, a_i64, a_top1, a_full;
        uint32_t conf_q16 = 0u;

        for (j = 0; j < 16; ++j) {
            z[j] = (int32_t)((int64_t)(xs64_next(&rng) % 1048576u) - 524288LL);
        }
        /* Inject intentional ties every 10th vector */
        if ((t % 10) == 0) {
            z[7] = z[3];
            z[12] = z[3];
        }
        a_raw = probit_argmax_raw_q16(z, 16u);
        a_i64 = probit_argmax_scaled_i64(z, 16u, (int32_t)kap);
        if (probit_multiclass_top1_q16(z, 16u, var_q16, &a_top1, &conf_q16) != 0) {
            return 1;
        }
        if (probit_multiclass_probs_q16(z, 16u, var_q16, &a_full, probs) != 0) {
            return 1;
        }
        if (a_raw != a_i64 || a_raw != a_top1 || a_raw != a_full) {
            mismatches++;
        }
        h = fnv64_u64(h, (uint64_t)(uint32_t)a_raw);
        h = fnv64_u64(h, (uint64_t)conf_q16);
        h = fnv64_u64(h, (uint64_t)probs[(size_t)a_raw]);
        h = fnv64_u64(h, (uint64_t)probit_binary_prob_q16(z[0], var_q16));
    }

    /* Boundary stress: INT32_MIN, INT32_MAX, UINT32_MAX variance */
    {
        int32_t edge[4] = { INT32_MIN, 0, INT32_MAX, INT32_MAX };
        uint32_t kap_max = probit_kappa_q16(0u);
        uint32_t kap_sat = probit_kappa_q16(UINT32_MAX);
        int32_t a1 = probit_argmax_raw_q16(edge, 4u);
        int32_t a2 = probit_argmax_scaled_i64(edge, 4u, (int32_t)kap_max);
        int32_t a3 = probit_argmax_scaled_i64(edge, 4u, (int32_t)kap_sat);
        int32_t a4 = -1;
        uint32_t c4 = 0u;
        probit_multiclass_top1_q16(edge, 4u, UINT32_MAX, &a4, &c4);
        if (a1 != 2 || a2 != 2 || a3 != 2 || a4 != 2) {
            mismatches++;
        }
        h = fnv64_u64(h, (uint64_t)kap_max);
        h = fnv64_u64(h, (uint64_t)kap_sat);
        h = fnv64_u64(h, (uint64_t)c4);
    }

    printf("LAYER0_PARITY | vectors=10001 | mismatches=%d | PURE_PROBIT_FNV64=0x%016llx\n",
           mismatches, (unsigned long long)h);
    return mismatches != 0;
}

/* --- Layer 1: Argmax Invariance Stress Test (100,000 vectors, K=16) --- */
static int run_layer1_stress(void) {
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    const int N_NEAR = 50000;
    const int N_LARGE = 25000;
    const int N_I32 = 25000;
    int flips_trunc_near = 0, flips_i32_near = 0, flips_fp32_near = 0, flips_q16_near = 0;
    int flips_trunc_large = 0, flips_i32_large = 0, flips_fp32_large = 0, flips_q16_large = 0;
    int flips_trunc_i32 = 0, flips_i32_i32 = 0, flips_fp32_i32 = 0, flips_q16_i32 = 0;
    double max_conf_err = 0.0;
    double sum_conf_err = 0.0;
    int t, j;

    /* Regime A: 50,000 near-tie vectors (top-2 gap = 1..4 LSBs, var in [1, 48]) */
    for (t = 0; t < N_NEAR; ++t) {
        int32_t z[16];
        double zd[16];
        uint32_t var_q16 = (1u + (uint32_t)(xs64_next(&rng) % 48u)) * PROBIT_Q16_ONE +
                           (uint32_t)(xs64_next(&rng) & 0xFFFFu);
        uint32_t kap = probit_kappa_q16(var_q16);
        int32_t base = (int32_t)((int64_t)(xs64_next(&rng) % (8u * PROBIT_Q16_ONE)) - (int64_t)(4u * PROBIT_Q16_ONE));
        size_t idx_low = (size_t)(xs64_next(&rng) % 8u);
        size_t idx_hi = 8u + (size_t)(xs64_next(&rng) % 8u);
        int32_t gap = 1 + (int32_t)(xs64_next(&rng) % 4u);
        int32_t a_ref, a_q16 = -1, a_fp64 = -1;
        uint32_t c_q16 = 0u;
        double c_fp64 = 0.0;

        for (j = 0; j < 16; ++j) {
            z[j] = base - (int32_t)(PROBIT_Q16_ONE + (xs64_next(&rng) % (3u * PROBIT_Q16_ONE)));
        }
        z[idx_low] = base;
        z[idx_hi] = base + gap; /* strictly greater, higher index! */
        for (j = 0; j < 16; ++j) {
            zd[j] = (double)z[j] * Q16_INV_D;
        }

        a_ref = probit_argmax_scaled_i64(z, 16u, (int32_t)kap);
        probit_multiclass_top1_q16(z, 16u, var_q16, &a_q16, &c_q16);
        fp64_mackay_top1_conf(zd, 16u, (double)var_q16 * Q16_INV_D, &a_fp64, &c_fp64);

        if (naive_trunc_q16_argmax(z, 16u, kap) != a_ref) flips_trunc_near++;
        if (naive_i32_wrap_argmax(z, 16u, kap) != a_ref) flips_i32_near++;
        if (naive_unshifted_fp32_softmax_argmax(z, 16u, (double)var_q16 * Q16_INV_D) != a_ref) flips_fp32_near++;
        if (a_q16 != a_ref || a_fp64 != a_ref) flips_q16_near++;

        {
            double err = fabs((double)c_q16 * Q16_INV_D - c_fp64);
            if (err > max_conf_err) max_conf_err = err;
            sum_conf_err += err;
        }
    }

    /* Regime B: 25,000 large-magnitude logits (|z| in [110, 180], overflows unshifted expf) */
    for (t = 0; t < N_LARGE; ++t) {
        int32_t z[16];
        double zd[16];
        uint32_t var_q16 = (uint32_t)(xs64_next(&rng) % (2u * PROBIT_Q16_ONE)); /* small var -> kappa ~ 0.75..1.0 */
        uint32_t kap = probit_kappa_q16(var_q16);
        int32_t a_ref, a_q16 = -1, a_fp64 = -1;
        uint32_t c_q16 = 0u;
        double c_fp64 = 0.0;

        for (j = 0; j < 16; ++j) {
            int32_t mag = (int32_t)((120u + (xs64_next(&rng) % 60u)) * PROBIT_Q16_ONE + (xs64_next(&rng) & 0xFFFFu));
            z[j] = mag;
            zd[j] = (double)z[j] * Q16_INV_D;
        }
        a_ref = probit_argmax_scaled_i64(z, 16u, (int32_t)kap);
        probit_multiclass_top1_q16(z, 16u, var_q16, &a_q16, &c_q16);
        fp64_mackay_top1_conf(zd, 16u, (double)var_q16 * Q16_INV_D, &a_fp64, &c_fp64);

        if (naive_trunc_q16_argmax(z, 16u, kap) != a_ref) flips_trunc_large++;
        if (naive_i32_wrap_argmax(z, 16u, kap) != a_ref) flips_i32_large++;
        if (naive_unshifted_fp32_softmax_argmax(z, 16u, (double)var_q16 * Q16_INV_D) != a_ref) flips_fp32_large++;
        if (a_q16 != a_ref || a_fp64 != a_ref) flips_q16_large++;
    }

    /* Regime C: 25,000 wide-range logits (|z| in [1, 1000] in Q16.16) */
    for (t = 0; t < N_I32; ++t) {
        int32_t z[16];
        double zd[16];
        uint32_t var_q16 = (uint32_t)(xs64_next(&rng) % (64u * PROBIT_Q16_ONE));
        uint32_t kap = probit_kappa_q16(var_q16);
        int32_t a_ref, a_q16 = -1, a_fp64 = -1;
        uint32_t c_q16 = 0u;
        double c_fp64 = 0.0;

        for (j = 0; j < 16; ++j) {
            z[j] = (int32_t)((int64_t)(xs64_next(&rng) % (2000u * PROBIT_Q16_ONE)) - (int64_t)(1000u * PROBIT_Q16_ONE));
            zd[j] = (double)z[j] * Q16_INV_D;
        }
        a_ref = probit_argmax_scaled_i64(z, 16u, (int32_t)kap);
        probit_multiclass_top1_q16(z, 16u, var_q16, &a_q16, &c_q16);
        fp64_mackay_top1_conf(zd, 16u, (double)var_q16 * Q16_INV_D, &a_fp64, &c_fp64);

        if (naive_trunc_q16_argmax(z, 16u, kap) != a_ref) flips_trunc_i32++;
        if (naive_i32_wrap_argmax(z, 16u, kap) != a_ref) flips_i32_i32++;
        if (naive_unshifted_fp32_softmax_argmax(z, 16u, (double)var_q16 * Q16_INV_D) != a_ref) flips_fp32_i32++;
        if (a_q16 != a_ref || a_fp64 != a_ref) flips_q16_i32++;
    }

    printf("LAYER1_STRESS_NEAR  | n=%d | trunc_flips=%d | i32wrap_flips=%d | fp32_unshifted_flips=%d | probit_q16_flips=%d\n",
           N_NEAR, flips_trunc_near, flips_i32_near, flips_fp32_near, flips_q16_near);
    printf("LAYER1_STRESS_LARGE | n=%d | trunc_flips=%d | i32wrap_flips=%d | fp32_unshifted_flips=%d | probit_q16_flips=%d\n",
           N_LARGE, flips_trunc_large, flips_i32_large, flips_fp32_large, flips_q16_large);
    printf("LAYER1_STRESS_WIDE  | n=%d | trunc_flips=%d | i32wrap_flips=%d | fp32_unshifted_flips=%d | probit_q16_flips=%d\n",
           N_I32, flips_trunc_i32, flips_i32_i32, flips_fp32_i32, flips_q16_i32);
    printf("LAYER1_CONF_ERROR   | n=%d | max_abs_err=%.6e | mean_abs_err=%.6e\n",
           N_NEAR, max_conf_err, sum_conf_err / (double)N_NEAR);

    return (flips_q16_near + flips_q16_large + flips_q16_i32) != 0;
}

/* --- Layer 2: Calibration Quality (50,000 samples, K=10, 15-bin ECE, Brier, NLL) --- */
typedef struct {
    int correct;
    double brier_sum;
    double nll_sum;
    int bin_n[15];
    double bin_conf[15];
    double bin_acc[15];
} CalMetrics;

static void cal_update(CalMetrics *m, int pred, int truth, const double *probs, size_t k) {
    int is_corr = (pred == truth) ? 1 : 0;
    double conf = probs[pred];
    double p_true = probs[truth];
    int b = (int)(conf * 15.0);
    size_t j;

    if (b < 0) b = 0;
    if (b >= 15) b = 14;

    m->correct += is_corr;
    for (j = 0u; j < k; ++j) {
        double target = ((int)j == truth) ? 1.0 : 0.0;
        double d = probs[j] - target;
        m->brier_sum += d * d;
    }
    if (p_true < 1e-12) p_true = 1e-12;
    m->nll_sum -= log(p_true);

    m->bin_n[b] += 1;
    m->bin_conf[b] += conf;
    m->bin_acc[b] += (double)is_corr;
}

static double cal_ece(const CalMetrics *m, int n) {
    double ece = 0.0;
    int b;
    for (b = 0; b < 15; ++b) {
        if (m->bin_n[b] > 0) {
            double avg_c = m->bin_conf[b] / (double)m->bin_n[b];
            double avg_a = m->bin_acc[b] / (double)m->bin_n[b];
            ece += ((double)m->bin_n[b] / (double)n) * fabs(avg_a - avg_c);
        }
    }
    return ece;
}

static int run_layer2_calibration(void) {
    const int N = 50000;
    const size_t K = 10u;
    uint64_t rng = 0xC6BC279692B5C323ULL;
    uint64_t hash_q16 = 14695981039346656037ULL;
    CalMetrics m_uncal, m_fp64, m_q16;
    int flips_fp64 = 0, flips_q16 = 0;
    int i;
    size_t j;

    memset(&m_uncal, 0, sizeof(m_uncal));
    memset(&m_fp64, 0, sizeof(m_fp64));
    memset(&m_q16, 0, sizeof(m_q16));

    for (i = 0; i < N; ++i) {
        int truth = (int)(xs64_next(&rng) % K);
        /* Heteroscedastic epistemic std sigma in [0.5, 3.125] Q16 (8 discrete levels, var <= 61.04 < 72) */
        uint32_t sigma_q16 = (32768u) + (uint32_t)((xs64_next(&rng) % 8u) * 24576u); /* 0.5 .. 3.125 */
        /* Overconfident logit gain gamma = 2.5 (163840 Q16); true signal mu = 2.8 (183501 Q16) */
        const int64_t gamma_q16 = 163840LL;
        const int64_t mu_q16 = 183501LL;
        /* Predictive logit variance var = (gamma * sigma)^2 in Q16.16 */
        uint64_t g_sig_q16 = ((uint64_t)gamma_q16 * (uint64_t)sigma_q16) >> 16;
        uint32_t var_q16 = (uint32_t)((g_sig_q16 * g_sig_q16) >> 16);
        int32_t z[10];
        double zd[10];
        double p_uncal[10], p_fp64[10], p_q16_d[10];
        uint32_t p_q16[10];
        int32_t a_uncal = -1, a_fp64 = -1, a_q16 = -1;

        for (j = 0u; j < K; ++j) {
            int64_t eps_q16 = ((int64_t)irwin_hall_q16(&rng) * (int64_t)sigma_q16) >> 16;
            int64_t lat_q16 = (((int)j == truth) ? mu_q16 : 0LL) + eps_q16;
            z[j] = (int32_t)((lat_q16 * gamma_q16) >> 16);
            zd[j] = (double)z[j] * Q16_INV_D;
        }

        fp64_mackay_full_softmax(zd, K, 0.0, &a_uncal, p_uncal);
        fp64_mackay_full_softmax(zd, K, (double)var_q16 * Q16_INV_D, &a_fp64, p_fp64);
        probit_multiclass_probs_q16(z, K, var_q16, &a_q16, p_q16);

        if (a_fp64 != a_uncal) flips_fp64++;
        if (a_q16 != a_uncal) flips_q16++;

        for (j = 0u; j < K; ++j) {
            p_q16_d[j] = (double)p_q16[j] * Q16_INV_D;
        }
        hash_q16 = fnv64_u64(hash_q16, (uint64_t)(uint32_t)a_q16);
        hash_q16 = fnv64_u64(hash_q16, (uint64_t)p_q16[(size_t)a_q16]);

        cal_update(&m_uncal, a_uncal, truth, p_uncal, K);
        cal_update(&m_fp64, a_fp64, truth, p_fp64, K);
        cal_update(&m_q16, a_q16, truth, p_q16_d, K);
    }

    printf("LAYER2_CAL_UNCAL | n=%d | acc=%.4f%% | ece15=%.6f | brier=%.6f | nll=%.6f | flips=0\n",
           N, 100.0 * (double)m_uncal.correct / (double)N,
           cal_ece(&m_uncal, N), m_uncal.brier_sum / (double)N, m_uncal.nll_sum / (double)N);
    printf("LAYER2_CAL_FP64  | n=%d | acc=%.4f%% | ece15=%.6f | brier=%.6f | nll=%.6f | flips=%d\n",
           N, 100.0 * (double)m_fp64.correct / (double)N,
           cal_ece(&m_fp64, N), m_fp64.brier_sum / (double)N, m_fp64.nll_sum / (double)N, flips_fp64);
    printf("LAYER2_CAL_Q16   | n=%d | acc=%.4f%% | ece15=%.6f | brier=%.6f | nll=%.6f | flips=%d | LAYER2_Q16_FNV64=0x%016llx\n",
           N, 100.0 * (double)m_q16.correct / (double)N,
           cal_ece(&m_q16, N), m_q16.brier_sum / (double)N, m_q16.nll_sum / (double)N,
           flips_q16, (unsigned long long)hash_q16);

    return (flips_fp64 != 0 || flips_q16 != 0);
}

/* --- Layer 3: ABBA Paired Throughput Benchmarks (r=15 pairs, Core 2) --- */
static volatile uint64_t g_sink = 0u;

static void report_abba(const char *tag, const double *ta, const double *tb,
                        size_t r, double items_per_run) {
    double ratios[32];
    double sorted_a[32], sorted_b[32], sorted_r[32];
    size_t i;
    double med_a, med_b, med_r, q25, q75, riqr;

    for (i = 0u; i < r; ++i) {
        ratios[i] = ta[i] / tb[i]; /* >1 means B (Q16) is faster than A (FP64) */
        sorted_a[i] = ta[i];
        sorted_b[i] = tb[i];
        sorted_r[i] = ratios[i];
    }
    qsort(sorted_a, r, sizeof(double), cmp_double);
    qsort(sorted_b, r, sizeof(double), cmp_double);
    qsort(sorted_r, r, sizeof(double), cmp_double);

    med_a = quantile_sorted(sorted_a, r, 0.5);
    med_b = quantile_sorted(sorted_b, r, 0.5);
    med_r = quantile_sorted(sorted_r, r, 0.5);
    q25 = quantile_sorted(sorted_r, r, 0.25);
    q75 = quantile_sorted(sorted_r, r, 0.75);
    riqr = (med_r > 0.0) ? ((q75 - q25) / med_r * 100.0) : 999.0;

    printf("ABBA_%s | pairs=%zu | fp64_ms=%.3f (%.2f M/s) | q16_ms=%.3f (%.2f M/s) | speedup=%.4fx | rIQR=%.2f%% | gate=%s\n",
           tag, r,
           med_a * 1e-6, items_per_run / (med_a * 1e-3),
           med_b * 1e-6, items_per_run / (med_b * 1e-3),
           med_r, riqr, (riqr <= 5.0) ? "PASS" : "WARN");
    printf("PAIR_RATIOS_%s =", tag);
    for (i = 0u; i < r; ++i) {
        printf(" %.5f", ratios[i]);
    }
    printf("\n");
}

static void run_layer3_abba(void) {
    const size_t N_MC = 131072u;
    const size_t K = 16u;
    const size_t N_BIN = 524288u;
    const size_t R = 15u;
    int32_t *z_q16 = (int32_t *)malloc(N_MC * K * sizeof(int32_t));
    double  *z_f64 = (double *)malloc(N_MC * K * sizeof(double));
    uint32_t *v_q16 = (uint32_t *)malloc(N_BIN * sizeof(uint32_t));
    double   *v_f64 = (double *)malloc(N_BIN * sizeof(double));
    int32_t  *b_q16 = (int32_t *)malloc(N_BIN * sizeof(int32_t));
    double   *b_f64 = (double *)malloc(N_BIN * sizeof(double));
    uint64_t rng = 0x517CC1B727220A95ULL;
    size_t i, p;
    double ta[15], tb[15];

    if (!z_q16 || !z_f64 || !v_q16 || !v_f64 || !b_q16 || !b_f64) {
        fprintf(stderr, "OOM\n");
        exit(2);
    }

    for (i = 0u; i < N_MC * K; ++i) {
        z_q16[i] = (int32_t)((int64_t)(xs64_next(&rng) % (16u * PROBIT_Q16_ONE)) - (int64_t)(8u * PROBIT_Q16_ONE));
        z_f64[i] = (double)z_q16[i] * Q16_INV_D;
    }
    for (i = 0u; i < N_BIN; ++i) {
        v_q16[i] = (uint32_t)(xs64_next(&rng) % (64u * PROBIT_Q16_ONE));
        v_f64[i] = (double)v_q16[i] * Q16_INV_D;
        b_q16[i] = (int32_t)((int64_t)(xs64_next(&rng) % (16u * PROBIT_Q16_ONE)) - (int64_t)(8u * PROBIT_Q16_ONE));
        b_f64[i] = (double)b_q16[i] * Q16_INV_D;
    }

    /* Warmup */
    for (p = 0u; p < 3u; ++p) {
        uint64_t s = 0u;
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            uint32_t c = 0u;
            probit_multiclass_top1_q16(&z_q16[i * K], K, v_q16[i], &a, &c);
            s += (uint64_t)(uint32_t)a + c;
        }
        g_sink ^= s;
    }

    /* Bench A: Decision-only Theorem 1 bypass (probit_argmax_raw_q16) vs FP64 MacKay top1+conf */
    for (p = 0u; p < R; ++p) {
        double t0, t1, t2, t3, t4, da1, da2, db1, db2;
        uint64_t acc = 0u;

        t0 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            double c = 0.0;
            fp64_mackay_top1_conf(&z_f64[i * K], K, v_f64[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + (uint64_t)(c * 65536.0);
        }
        t1 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            acc += (uint64_t)(uint32_t)probit_argmax_raw_q16(&z_q16[i * K], K);
        }
        t2 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            acc += (uint64_t)(uint32_t)probit_argmax_raw_q16(&z_q16[i * K], K);
        }
        t3 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            double c = 0.0;
            fp64_mackay_top1_conf(&z_f64[i * K], K, v_f64[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + (uint64_t)(c * 65536.0);
        }
        t4 = now_ns();
        g_sink ^= acc;

        da1 = t1 - t0; db1 = t2 - t1; db2 = t3 - t2; da2 = t4 - t3;
        ta[p] = 0.5 * (da1 + da2);
        tb[p] = 0.5 * (db1 + db2);
    }
    report_abba("DECISION_BYPASS", ta, tb, R, (double)N_MC);

    /* Bench B: Full multi-class calibrated top-1 + confidence (Q16 LUT vs FP64 libm) */
    for (p = 0u; p < R; ++p) {
        double t0, t1, t2, t3, t4, da1, da2, db1, db2;
        uint64_t acc = 0u;

        t0 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            double c = 0.0;
            fp64_mackay_top1_conf(&z_f64[i * K], K, v_f64[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + (uint64_t)(c * 65536.0);
        }
        t1 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            uint32_t c = 0u;
            probit_multiclass_top1_q16(&z_q16[i * K], K, v_q16[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + c;
        }
        t2 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            uint32_t c = 0u;
            probit_multiclass_top1_q16(&z_q16[i * K], K, v_q16[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + c;
        }
        t3 = now_ns();
        for (i = 0u; i < N_MC; ++i) {
            int32_t a = 0;
            double c = 0.0;
            fp64_mackay_top1_conf(&z_f64[i * K], K, v_f64[i], &a, &c);
            acc += (uint64_t)(uint32_t)a + (uint64_t)(c * 65536.0);
        }
        t4 = now_ns();
        g_sink ^= acc;

        da1 = t1 - t0; db1 = t2 - t1; db2 = t3 - t2; da2 = t4 - t3;
        ta[p] = 0.5 * (da1 + da2);
        tb[p] = 0.5 * (db1 + db2);
    }
    report_abba("MULTICLASS_CONF", ta, tb, R, (double)N_MC);

    /* Bench C: Binary MacKay probit calibration (Zero-FP Zero-DIV Q16 vs FP64 libm) */
    for (p = 0u; p < R; ++p) {
        double t0, t1, t2, t3, t4, da1, da2, db1, db2;
        uint64_t acc = 0u;

        t0 = now_ns();
        for (i = 0u; i < N_BIN; ++i) {
            acc += (uint64_t)(fp64_mackay_binary(b_f64[i], v_f64[i]) * 65536.0);
        }
        t1 = now_ns();
        for (i = 0u; i < N_BIN; ++i) {
            acc += (uint64_t)probit_binary_prob_q16(b_q16[i], v_q16[i]);
        }
        t2 = now_ns();
        for (i = 0u; i < N_BIN; ++i) {
            acc += (uint64_t)probit_binary_prob_q16(b_q16[i], v_q16[i]);
        }
        t3 = now_ns();
        for (i = 0u; i < N_BIN; ++i) {
            acc += (uint64_t)(fp64_mackay_binary(b_f64[i], v_f64[i]) * 65536.0);
        }
        t4 = now_ns();
        g_sink ^= acc;

        da1 = t1 - t0; db1 = t2 - t1; db2 = t3 - t2; da2 = t4 - t3;
        ta[p] = 0.5 * (da1 + da2);
        tb[p] = 0.5 * (db1 + db2);
    }
    report_abba("BINARY_PROBIT", ta, tb, R, (double)N_BIN);

    free(z_q16); free(z_f64); free(v_q16); free(v_f64); free(b_q16); free(b_f64);
}

int main(void) {
    int pinned = pin_core2();
    int fail = 0;

    printf("=== ZND-27 probit-argmax-q16-c17 (v1.0.0) ===\n");
    printf("AFFINITY | core2_pinned=%d\n", pinned);

    fail |= run_layer0_parity();
    fail |= run_layer1_stress();
    fail |= run_layer2_calibration();
    run_layer3_abba();

    printf("SINK | 0x%016llx\n", (unsigned long long)g_sink);
    printf("OVERALL_STATUS | %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}
