# probit-argmax-q16-c17 (`ZND-27`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: ISO C17](https://img.shields.io/badge/Standard-ISO%20C17-informational.svg)]()
[![Z3: 5.5.0](https://img.shields.io/badge/Z3-2%20SAT%20%2B%204%20UNSAT-brightgreen.svg)]()
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--8291--4263-A6CE39.svg)](https://orcid.org/0009-0009-8291-4263)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25451752.svg)](https://doi.org/10.5281/zenodo.25451752)

Zero-dependency ISO C17 library and Z3 5.5.0 formal verification artifact accompanying **ZND-27**:

- **English Preprint (`CC BY 4.0`):** [`paper/ZND-27_Argmax_Invariance_Probit_Q16_Z3_EN.pdf`](paper/ZND-27_Argmax_Invariance_Probit_Q16_Z3_EN.pdf)
- **Versão em Português (`CC BY 4.0`):** [`paper/ZND-27_Invariancia_Argmax_Probit_Q16_Z3_PT-BR.pdf`](paper/ZND-27_Invariancia_Argmax_Probit_Q16_Z3_PT-BR.pdf)

## Scientific Contribution

1. **Exact Top-1 Argmax Invariance (`Z3 5.5.0`):** Proves formally (`2 SAT + 4 UNSAT` in `1,272.6 ms`) that:
   - Naive truncated `Q16.16` scaling collapses near-ties and flips lowest-index $\arg\max$ (`13,817 / 50,000` flips = `27.63%`, 95% Clopper–Pearson CI `[27.24%, 28.03%]`).
   - Naive 32-bit scaled multiplication overflows modulo $2^{32}$ (`46,387 / 50,000` flips = `92.77%`, CI `[92.54%, 93.00%]`).
   - Naive unshifted `FP32` softmax overflows `expf` on large logits (`23,449 / 25,000` flips = `93.80%`, CI `[93.49%, 94.09%]`).
   - Decoupled raw integer argmax (`probit_argmax_raw_q16`) and widened `int64` scaling (`probit_argmax_scaled_i64`) preserve exact top-1 argmax and tie-breaking for **every** positive scalar $s \in [1, 2^{31}-1]$ (`0 / 100,000` stress flips, 95% upper bound `< 3.69e-5`; `0 / 50,000` calibration flips).
2. **Exhaustively Audited L1D-Resident Zero-FP LUTs (`2,570 B`):**
   - `6,815,747` discrete `Q16.16` input points audited exhaustively against 50-digit `Decimal` in `4,247.6 ms`:
     - MacKay $\kappa(\sigma^2) = (1 + \frac{\pi}{8}\sigma^2)^{-1/2}$ on $[0, 72]$: `0` monotonicity violations, max error `2.2861 LSB` (`3.49e-5`).
     - Logistic $\sigma(x)$ on $[-8, +8]$: `0` monotonicity/symmetry violations, max error `1.5668 LSB` (`2.39e-5`).
     - Decay $\exp(-u)$ on $[0, 16]$ (division-free magic multiplier `0x55555556 >> 42` proved exact by Z3): `0` monotonicity violations, max error `2.6358 LSB` (`4.02e-5`).
3. **Static ISA Gate (`ZND-06`) & Real Compiler Catch:**
   - Isolated Zero-FP translation unit (`probit_q16_tu.c`, compiled without `<math.h>`): **`0 FP / 0 FMA / 0 CHK / 0 ABI XMM / 0 EVEX`** across 100% of functions on both **MSVC 19.50** (`1,564 B`) and **GCC 15.2.0** (`1,409 B`).
   - **Real Defect Caught:** `isa_gate.py` caught MSVC 19.50 silently emitting `4` AVX-512DQ/VL `vpmullq` (`EVEX`) instructions in `probit_multiclass_probs_q16` under default `/O2`; guarded cleanly with `#pragma loop(no_vector)` (`4 -> 0 EVEX`).
   - `0 DIV` across all 6 binary/argmax/LUT primitives and every $O(K)$ loop; strictly `1 DIV` in the $O(1)$ multi-class normalization finalizer.
4. **Dual-Silicon Bare-Metal Verification (Windows AMD Zen 2 + Linux Intel Arrow Lake):**
   - **100% Cross-OS Bit-Identity:** `PURE_PROBIT_FNV64=0xf80ddd62f09712b9`, `LAYER2_Q16_FNV64=0x74db55aa38c9bda0`, `SINK=0x0000000c73e92f7f`.
   - **Calibration Quality (`50,000` samples, $K=10$):** Top-1 accuracy unchanged (`59.9740%`, `0` flips); 15-bin ECE drops **`-89.84%`** (`0.258468 -> 0.026261`, vs. `0.026237` `FP64`), Brier **`-20.06%`** (`0.656877 -> 0.525098`), NLL **`-52.97%`** (`2.624241 -> 1.234234`).
   - **ABBA Paired Throughput ($r=15$, Core 2):**
     - Decision-only bypass (Theorem 1): **`8.580×`** Zen 2 (`79.58 M vec/s`, `rIQR=2.55%`) / **`7.529×`** Arrow Lake (`119.78 M vec/s`, `rIQR=5.45%` cold-start ramp on pair 1).
     - Multi-class top-1 + confidence: **`1.410×`** Zen 2 (`13.26 M vec/s`, `rIQR=3.93%`) / **`1.368×`** Arrow Lake (`21.62 M vec/s`, `rIQR=1.13%`).
     - Binary MacKay probit (`0 FP, 0 DIV`): **`1.852×`** Zen 2 (`95.06 M calls/s`, `rIQR=0.41%`) / **`1.539×`** Arrow Lake (`143.29 M calls/s`, `rIQR=0.59%`).

## Reproduction

```bash
# 1. Regenerate LUTs, run 6.82M-point exhaustive Decimal audit & 6 Z3 proofs
python3 verify_probit_z3.py

# 2. Build and run on Linux/GCC (0 warnings under -Wall -Wextra -Werror)
make run

# 3. Build and run on Windows/MSVC (x64 Native Tools Command Prompt)
build_msvc.bat
```

## Archived Results

- [`results/verify_probit_z3_out.txt`](results/verify_probit_z3_out.txt)
- [`results/win_zen2_v10.txt`](results/win_zen2_v10.txt)
- [`results/linux_arrow_lake_v10.txt`](results/linux_arrow_lake_v10.txt)
- [`results/isa_gate_msvc.txt`](results/isa_gate_msvc.txt)
- [`results/isa_gate_gcc.txt`](results/isa_gate_gcc.txt)
- [`results/env_linux.txt`](results/env_linux.txt)

---

*Note: AI-assisted tooling was used for editorial drafting and boilerplate verification scripts; all theorems, Z3 proofs, C17 kernels, and bare-metal benchmarks were independently executed and verified by the author.*
