#!/usr/bin/env python3
"""
verify_probit_z3.py -- Deterministic LUT Generator (Decimal 50-digit),
Exhaustive Q16.16 Error Auditor, and Z3 5.5.0 Formal Proof Suite for ZND-27
(probit-argmax-q16-c17).

Zero external dependencies beyond Python stdlib + z3-solver.
"""
from __future__ import annotations

import decimal
import math
import pathlib
import sys
import time
from decimal import Decimal, ROUND_HALF_EVEN

import z3

decimal.getcontext().prec = 60

Q16_ONE = 65536
PI_DEC = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
PI_OVER_8 = PI_DEC / Decimal(8)

# LUT parameters:
# 1) kappa(v) = (1 + (pi/8)*v)^(-1/2)
#    Fine segment:   v in [0, 8],   256 intervals, dv = 8/256  = 1/32 (2048 Q16)
#    Coarse segment: v in [8, 72],  256 intervals, dv = 64/256 = 1/4  (16384 Q16)
#    Stored as uint16_t (val - 1) so 65536 -> 65535 and lookup adds +1.
# 2) sigmoid(x) = 1 / (1 + exp(-x)) for x in [0, 8], 256 intervals, dx = 1/32 (2048 Q16)
#    Stored as uint16_t directly (range [32768, 65514]).
# 3) exp(-u) for u in [0, 16]:
#    Fine segment:   u in [0, 4],   256 intervals, du = 4/256  = 1/64 (1024 Q16), stored as uint16_t (val - 1)
#    Coarse segment: u in [4, 16],  256 intervals, du = 12/256 = 3/64 (3072 Q16), stored as uint16_t directly


def dec_round_int(x: Decimal) -> int:
    return int(x.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def exact_kappa(v: Decimal) -> Decimal:
    return Decimal(1) / (Decimal(1) + PI_OVER_8 * v).sqrt()


def exact_sigmoid(x: Decimal) -> Decimal:
    return Decimal(1) / (Decimal(1) + (-x).exp())


def exact_exp_neg(u: Decimal) -> Decimal:
    return (-u).exp()


def build_luts():
    kappa_fine_m1 = []
    for i in range(257):
        v = Decimal(i) / Decimal(32)
        q = dec_round_int(exact_kappa(v) * Q16_ONE)
        assert 1 <= q <= 65536
        kappa_fine_m1.append(q - 1)

    kappa_coarse_m1 = []
    for i in range(257):
        v = Decimal(8) + Decimal(i) / Decimal(4)
        q = dec_round_int(exact_kappa(v) * Q16_ONE)
        assert 1 <= q <= 65536
        kappa_coarse_m1.append(q - 1)

    sig_lut = []
    for i in range(257):
        x = Decimal(i) / Decimal(32)
        q = dec_round_int(exact_sigmoid(x) * Q16_ONE)
        assert 32768 <= q <= 65535
        sig_lut.append(q)

    exp_fine_m1 = []
    for i in range(257):
        u = Decimal(i) / Decimal(64)
        q = dec_round_int(exact_exp_neg(u) * Q16_ONE)
        assert 1 <= q <= 65536
        exp_fine_m1.append(q - 1)

    exp_coarse = []
    for i in range(257):
        u = Decimal(4) + Decimal(i * 3) / Decimal(64)
        q = dec_round_int(exact_exp_neg(u) * Q16_ONE)
        assert 0 <= q <= 65535
        exp_coarse.append(q)

    # Check exact boundary continuity
    assert kappa_fine_m1[256] == kappa_coarse_m1[0]
    assert exp_fine_m1[256] + 1 == exp_coarse[0]

    # Check monotonicity of all tables
    assert all(kappa_fine_m1[i] >= kappa_fine_m1[i + 1] for i in range(256))
    assert all(kappa_coarse_m1[i] >= kappa_coarse_m1[i + 1] for i in range(256))
    assert all(sig_lut[i] <= sig_lut[i + 1] for i in range(256))
    assert all(exp_fine_m1[i] >= exp_fine_m1[i + 1] for i in range(256))
    assert all(exp_coarse[i] >= exp_coarse[i + 1] for i in range(256))

    return kappa_fine_m1, kappa_coarse_m1, sig_lut, exp_fine_m1, exp_coarse


def sim_kappa_q16(v_q16: int, kf, kc) -> int:
    if v_q16 >= 72 * Q16_ONE:
        return kc[256] + 1
    if v_q16 < 8 * Q16_ONE:
        idx = v_q16 >> 11
        frac = v_q16 & 0x7FF
        y0 = kf[idx]
        y1 = kf[idx + 1]
        diff = y0 - y1
        return (y0 - ((diff * frac + 1024) >> 11)) + 1
    rel = v_q16 - 8 * Q16_ONE
    idx = rel >> 14
    frac = rel & 0x3FFF
    y0 = kc[idx]
    y1 = kc[idx + 1]
    diff = y0 - y1
    return (y0 - ((diff * frac + 8192) >> 14)) + 1


def sim_sigmoid_q16(x_q16: int, sig) -> int:
    neg = x_q16 < 0
    ax = -x_q16 if neg else x_q16
    if ax >= 8 * Q16_ONE:
        val = sig[256]
    else:
        idx = ax >> 11
        frac = ax & 0x7FF
        y0 = sig[idx]
        y1 = sig[idx + 1]
        diff = y1 - y0
        val = y0 + ((diff * frac + 1024) >> 11)
    return (Q16_ONE - val) if neg else val


def sim_exp_neg_q16(u_q16: int, ef, ec) -> int:
    if u_q16 >= 16 * Q16_ONE:
        return 0
    if u_q16 < 4 * Q16_ONE:
        idx = u_q16 >> 10
        frac = u_q16 & 0x3FF
        y0 = ef[idx]
        y1 = ef[idx + 1]
        diff = y0 - y1
        return (y0 - ((diff * frac + 512) >> 10)) + 1
    # Coarse: u in [4, 16), step = 3072 = 3 * 1024
    # Avoid division: idx = ((u - 4*Q16) * 0x55555556ULL) >> 42 (exact for [0, 786431])
    rel = u_q16 - 4 * Q16_ONE
    # Verify rel in [0, 12*65536 - 1 = 786431]
    idx = (rel * 0x55555556) >> 42  # exact floor(rel / 3072)
    frac = rel - idx * 3072
    y0 = ec[idx]
    y1 = ec[idx + 1]
    diff = y0 - y1
    # Exact round(diff * frac / 3072) without DIV:
    # (diff * frac + 1536) * 0x55555556 >> 42
    interp = ((diff * frac + 1536) * 0x55555556) >> 42
    return y0 - interp


def emit_header(path: pathlib.Path, kf, kc, sig, ef, ec):
    def fmt_arr(name: str, arr):
        lines = [f"static const uint16_t {name}[{len(arr)}] = {{"]
        for i in range(0, len(arr), 12):
            chunk = ", ".join(f"{v:5d}u" for v in arr[i:i + 12])
            lines.append(f"    {chunk},")
        lines.append("};")
        return "\n".join(lines)

    content = f"""/*
 * probit_q16_lut.h -- Auto-generated deterministic Q16.16 LUTs (Decimal 50-digit)
 * Generated by verify_probit_z3.py for ZND-27 (probit-argmax-q16-c17).
 * Total LUT footprint: {(len(kf)+len(kc)+len(sig)+len(ef)+len(ec))*2} bytes (L1D-resident).
 * License: MIT
 */
#ifndef PROBIT_Q16_LUT_H
#define PROBIT_Q16_LUT_H

#include <stdint.h>

#define PROBIT_KAPPA_MIN_Q16 {kc[256] + 1}u
#define PROBIT_KAPPA_MAX_Q16 {kf[0] + 1}u
#define PROBIT_LUT_TOTAL_BYTES {(len(kf)+len(kc)+len(sig)+len(ef)+len(ec))*2}u

{fmt_arr("PROBIT_KAPPA_FINE_M1", kf)}

{fmt_arr("PROBIT_KAPPA_COARSE_M1", kc)}

{fmt_arr("PROBIT_SIG_LUT", sig)}

{fmt_arr("PROBIT_EXP_FINE_M1", ef)}

{fmt_arr("PROBIT_EXP_COARSE", ec)}

#endif /* PROBIT_Q16_LUT_H */
"""
    path.write_text(content, encoding="utf-8")


def audit_exhaustive(kf, kc, sig, ef, ec):
    t0 = time.perf_counter()
    # 1) Audit kappa(v) across all 4,718,593 discrete Q16.16 points in [0, 72]
    # Use float64 fast check + Decimal(50) verification of top worst-case points
    pi8 = math.pi / 8.0
    max_err_k_lsb = 0.0
    worst_k_v = 0
    prev_k = 65537
    mono_k_viol = 0
    min_k = 65537
    for v in range(0, 72 * Q16_ONE + 1):
        kv = sim_kappa_q16(v, kf, kc)
        if kv > prev_k:
            mono_k_viol += 1
        prev_k = kv
        if kv < min_k:
            min_k = kv
        ref = 65536.0 / math.sqrt(1.0 + pi8 * (v / 65536.0))
        err = abs(kv - ref)
        if err > max_err_k_lsb:
            max_err_k_lsb = err
            worst_k_v = v
    # Recompute worst point in Decimal(50)
    k_ref_dec = exact_kappa(Decimal(worst_k_v) / Q16_ONE) * Q16_ONE
    k_err_dec = abs(Decimal(sim_kappa_q16(worst_k_v, kf, kc)) - k_ref_dec)

    # 2) Audit sigmoid(x) across all 1,048,577 points in [-8, +8]
    max_err_s_lsb = 0.0
    worst_s_x = 0
    prev_s = -1
    mono_s_viol = 0
    sym_s_viol = 0
    for x in range(-8 * Q16_ONE, 8 * Q16_ONE + 1):
        sv = sim_sigmoid_q16(x, sig)
        if sv < prev_s:
            mono_s_viol += 1
        prev_s = sv
        if x >= 0:
            sv_neg = sim_sigmoid_q16(-x, sig)
            if sv + sv_neg != Q16_ONE:
                sym_s_viol += 1
        ref = 65536.0 / (1.0 + math.exp(-(x / 65536.0)))
        err = abs(sv - ref)
        if err > max_err_s_lsb:
            max_err_s_lsb = err
            worst_s_x = x
    s_ref_dec = exact_sigmoid(Decimal(worst_s_x) / Q16_ONE) * Q16_ONE
    s_err_dec = abs(Decimal(sim_sigmoid_q16(worst_s_x, sig)) - s_ref_dec)

    # 3) Audit exp(-u) across all 1,048,577 points in [0, 16]
    max_err_e_lsb = 0.0
    worst_e_u = 0
    prev_e = 65537
    mono_e_viol = 0
    for u in range(0, 16 * Q16_ONE + 1):
        ev = sim_exp_neg_q16(u, ef, ec)
        if ev > prev_e:
            mono_e_viol += 1
        prev_e = ev
        ref = 65536.0 * math.exp(-(u / 65536.0))
        err = abs(ev - ref)
        if err > max_err_e_lsb:
            max_err_e_lsb = err
            worst_e_u = u
    e_ref_dec = exact_exp_neg(Decimal(worst_e_u) / Q16_ONE) * Q16_ONE
    e_err_dec = abs(Decimal(sim_exp_neg_q16(worst_e_u, ef, ec)) - e_ref_dec)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"EXHAUSTIVE_KAPPA  | points={72*Q16_ONE+1} | mono_viol={mono_k_viol} | min_q16={min_k} | max_err_lsb={float(k_err_dec):.4f} | max_err_abs={float(k_err_dec/Q16_ONE):.6e} | worst_v_q16={worst_k_v}")
    print(f"EXHAUSTIVE_SIG    | points={16*Q16_ONE+1} | mono_viol={mono_s_viol} | sym_viol={sym_s_viol} | max_err_lsb={float(s_err_dec):.4f} | max_err_abs={float(s_err_dec/Q16_ONE):.6e} | worst_x_q16={worst_s_x}")
    print(f"EXHAUSTIVE_EXPNEG | points={16*Q16_ONE+1} | mono_viol={mono_e_viol} | max_err_lsb={float(e_err_dec):.4f} | max_err_abs={float(e_err_dec/Q16_ONE):.6e} | worst_u_q16={worst_e_u}")
    print(f"EXHAUSTIVE_TIME   | total_points={(72+16+16)*Q16_ONE+3} | elapsed_ms={elapsed_ms:.1f}")

    assert mono_k_viol == 0 and mono_s_viol == 0 and sym_s_viol == 0 and mono_e_viol == 0
    assert min_k == kc[256] + 1 and min_k > 0
    assert float(k_err_dec) < 3.0
    assert float(s_err_dec) < 2.0
    assert float(e_err_dec) < 3.0


def run_z3_proofs(kf, kc, sig, ef, ec):
    t0 = time.perf_counter()
    print(f"Z3_VERSION | {z3.get_version_string()}")

    # Proof 1 (SAT): Naive truncated Q16 scaling breaks strict order & flips lowest-index argmax
    s1 = z3.Solver()
    za = z3.BitVec("za", 32)
    zb = z3.BitVec("zb", 32)
    sq = z3.BitVec("s_q16", 32)
    s1.add(sq >= 12111, sq < 65536)  # valid MacKay kappa in (0.184, 1.0)
    s1.add(za > zb)                  # index a > index b, so raw argmax chooses a
    ya = z3.Extract(31, 0, (z3.SignExt(32, za) * z3.SignExt(32, sq)) >> 16)
    yb = z3.Extract(31, 0, (z3.SignExt(32, zb) * z3.SignExt(32, sq)) >> 16)
    s1.add(ya <= yb)                 # truncated scaling collapses or reverses -> argmax flips to b!
    r1 = s1.check()
    assert r1 == z3.sat, f"Proof 1 expected SAT, got {r1}"
    m1 = s1.model()
    print(f"PROOF_1_NAIVE_TRUNC_COLLAPSE | {r1} | witness: za={m1[za].as_signed_long()} zb={m1[zb].as_signed_long()} s_q16={m1[sq].as_signed_long()} -> ya={m1.eval(ya).as_signed_long()} yb={m1.eval(yb).as_signed_long()}")

    # Proof 2 (SAT): Naive 32-bit int32 multiplication overflows and inverts argmax
    s2 = z3.Solver()
    za2 = z3.BitVec("za2", 32)
    zb2 = z3.BitVec("zb2", 32)
    sq2 = z3.BitVec("s2_q16", 32)
    s2.add(sq2 >= 12111, sq2 <= 65536)
    s2.add(za2 > zb2)
    s2.add(za2 >= -65536 * 1000, za2 <= 65536 * 1000)
    s2.add(zb2 >= -65536 * 1000, zb2 <= 65536 * 1000)
    # Naive int32 wraparound: (int32_t)(za * sq) < (int32_t)(zb * sq)
    s2.add((za2 * sq2) < (zb2 * sq2))
    r2 = s2.check()
    assert r2 == z3.sat, f"Proof 2 expected SAT, got {r2}"
    m2 = s2.model()
    print(f"PROOF_2_NAIVE_I32_OVERFLOW   | {r2} | witness: za={m2[za2].as_signed_long()} zb={m2[zb2].as_signed_long()} s_q16={m2[sq2].as_signed_long()} -> wrap_a={(m2.eval(za2*sq2)).as_signed_long()} < wrap_b={(m2.eval(zb2*sq2)).as_signed_long()}")

    # Proof 3 (UNSAT): Exact 64-bit widening product preserves strict order AND equality across FULL int32 x int32+
    # Modeled in exact Z3 Int with explicit signed 64-bit bounds [-2^63, 2^63-1] (isomorphic to C17 int64_t).
    s3 = z3.Solver()
    za3 = z3.Int("za3")
    zb3 = z3.Int("zb3")
    sq3 = z3.Int("s3")
    I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
    I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
    s3.add(za3 >= I32_MIN, za3 <= I32_MAX)
    s3.add(zb3 >= I32_MIN, zb3 <= I32_MAX)
    s3.add(sq3 >= 1, sq3 <= I32_MAX)
    pa = za3 * sq3
    pb = zb3 * sq3
    bad3 = z3.Or(
        pa < I64_MIN, pa > I64_MAX,
        pb < I64_MIN, pb > I64_MAX,
        (pa > pb) != (za3 > zb3),
        (pa == pb) != (za3 == zb3),
    )
    s3.add(bad3)
    r3 = s3.check()
    assert r3 == z3.unsat, f"Proof 3 expected UNSAT, got {r3}"
    print(f"PROOF_3_I64_STRICT_ORDER     | {r3} | full int32 x [1, 2^31-1] exact order & int64 no-overflow", flush=True)

    # Proof 4 (UNSAT): Inductive Argmax Transition Invariance (lowest-index tie-break)
    s4 = z3.Solver()
    best_z = z3.Int("best_z")
    cand_z = z3.Int("cand_z")
    sq4 = z3.Int("s4")
    s4.add(best_z >= I32_MIN, best_z <= I32_MAX)
    s4.add(cand_z >= I32_MIN, cand_z <= I32_MAX)
    s4.add(sq4 >= 1, sq4 <= I32_MAX)
    upd_raw = cand_z > best_z
    upd_scaled = (cand_z * sq4) > (best_z * sq4)
    s4.add(upd_raw != upd_scaled)
    r4 = s4.check()
    assert r4 == z3.unsat, f"Proof 4 expected UNSAT, got {r4}"
    print(f"PROOF_4_ARGMAX_INVARIANCE    | {r4} | inductive step raw == scaled64 for all s in [1, 2^31-1]", flush=True)

    # Proof 5 (UNSAT): Division-free coarse exp(-u) magic multiplier exactness over [0, 2^28]
    # Exact mathematical equivalence: floor((n * 0x55555556) / 2^42) == floor(n / 3072)
    # and n * 0x55555556 < 2^64 (zero uint64 overflow).
    s5 = z3.Solver()
    n = z3.Int("n")
    q_m = z3.Int("q_m")
    q_e = z3.Int("q_e")
    magic = 0x55555556
    s5.add(n >= 0, n <= (1 << 28))
    s5.add(q_m * (1 << 42) <= n * magic, n * magic < (q_m + 1) * (1 << 42))
    s5.add(q_e * 3072 <= n, n < (q_e + 1) * 3072)
    s5.add(z3.Or(q_m != q_e, n * magic >= (1 << 64)))
    r5 = s5.check()
    assert r5 == z3.unsat, f"Proof 5 expected UNSAT, got {r5}"
    print(f"PROOF_5_NODIV_3072_MAGIC     | {r5} | exact UDiv(n, 3072) & uint64 no-overflow for all n in [0, 2^28]", flush=True)

    # Proof 6 (UNSAT): Multi-class shifted gap, denominator bounds, and O(1) reciprocal normalization safety
    # Part 6a (BitVec64): shifted gap delta & scaled decay u_j never overflow uint64
    s6a = z3.Solver()
    zmax = z3.BitVec("zmax", 32)
    zj = z3.BitVec("zj", 32)
    kap = z3.BitVec("kap", 32)
    s6a.add(zmax >= zj)
    s6a.add(z3.UGE(kap, kc[256] + 1), z3.ULE(kap, 65536))
    delta = z3.SignExt(32, zmax) - z3.SignExt(32, zj)
    # Check delta in [0, 2^32-1] and delta * kap + 32768 fits in uint64 without wraparound
    prod_u128 = z3.ZeroExt(64, delta) * z3.ZeroExt(96, kap) + 32768
    s6a.add(z3.Or(delta < 0, z3.UGT(delta, 0xFFFFFFFF), z3.UGE(prod_u128, z3.BitVecVal(1 << 64, 128))))
    r6a = s6a.check()
    assert r6a == z3.unsat, f"Proof 6a expected UNSAT, got {r6a}"

    # Part 6b (Exact Z3 Int / NIA): O(1) reciprocal inv_s = floor(2^48 / sum_w)
    # guarantees wj * inv_s < 2^64, prob_j <= 65536, and prob_j in [p_exact - 1, p_exact]!
    s6b = z3.Solver()
    K = z3.Int("K")
    sum_w = z3.Int("sum_w")
    wj = z3.Int("wj")
    inv_s = z3.Int("inv_s")
    prob_j = z3.Int("prob_j")
    p_exact = z3.Int("p_exact")
    s6b.add(K >= 1, K <= 1024)
    s6b.add(sum_w >= 65536, sum_w <= 65536 * K)
    s6b.add(wj >= 0, wj <= 65536, wj <= sum_w)
    s6b.add(inv_s * sum_w <= (1 << 48), (1 << 48) < (inv_s + 1) * sum_w)
    s6b.add(prob_j * (1 << 32) <= wj * inv_s, wj * inv_s < (prob_j + 1) * (1 << 32))
    s6b.add(p_exact * sum_w <= wj * 65536, wj * 65536 < (p_exact + 1) * sum_w)
    s6b.add(z3.Or(
        wj * inv_s >= (1 << 64),
        prob_j < 0,
        prob_j > 65536,
        prob_j > p_exact,
        p_exact - prob_j > 1,
    ))
    r6b = s6b.check()
    assert r6b == z3.unsat, f"Proof 6b expected UNSAT, got {r6b}"
    print(f"PROOF_6_MULTICLASS_SOFTMAX   | {r6a}/{r6b} | K<=1024 gap/inv_s safe, prob_j in [p_exact-1, p_exact] <= 65536", flush=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Z3_SUMMARY | 2 SAT + 4 UNSAT | ALL_PASS | elapsed_ms={elapsed_ms:.1f}")


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parent
    kf, kc, sig, ef, ec = build_luts()
    emit_header(repo / "probit_q16_lut.h", kf, kc, sig, ef, ec)
    print(f"LUT_GENERATED | probit_q16_lut.h | bytes={(len(kf)+len(kc)+len(sig)+len(ef)+len(ec))*2} | kappa_min={kc[256]+1} | kappa_max={kf[0]+1}")
    audit_exhaustive(kf, kc, sig, ef, ec)
    run_z3_proofs(kf, kc, sig, ef, ec)
    print("VERIFY_PROBIT_Z3: ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
