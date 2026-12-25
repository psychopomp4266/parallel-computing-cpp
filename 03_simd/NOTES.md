# Module 3: SIMD / vectorisation (lab record)

Toolchain: MSVC 19.52, `/std:c++17 /O2 /arch:AVX2`, with `/fp:precise` (default) or `/fp:fast`. AVX2 = 256-bit
registers = 8 floats per instruction. Reason codes: Microsoft Learn, "Vectorizer and parallelizer messages".

---

## Experiment 3.1: What the auto-vectoriser can and can't do (2026-12-25)

`vec_cases.cpp` + `build.bat` + `report.py` (joins `/Qvec-report:2` output with the timings). 16 loops, each compiled
twice from one macro: `_v` (vectorisation allowed) and `_s` (`#pragma loop(no_vector)`). n = 2048 floats (L1).
Called through `volatile` function pointers (see problems). Two runs per mode; raw:
`results/vec_cases_{precise,fast}_r{1,2}.csv`.

**Predictions:** simple arithmetic 4–8×; sqrt vectorised (big gain); call / recurrence / early exit / scatter not
vectorised; float sum 1105 under /fp:precise but vectorised under /fp:fast; int sum vectorised.

| case | loop | /fp:precise verdict | speedup | /fp:fast verdict | speedup |
|---|---|---|---|---|---|
| scale | `b=2a+1` (may alias) | vectorised | 6.5–6.7 | vectorised | 6.4 |
| scale_restrict | same, `__restrict` | vectorised | 3.0–3.3 | vectorised | 3.0 |
| sqrt | `b=sqrt(a)` | vectorised | **40–44** | vectorised | 3.8–3.9 |
| sin | `b=sin(a)` | 1200 | 1.0 | vectorised (SVML) | **7.0** |
| call_noinline | `b=f(a)` | 1200 | 1.0 | 1200 | 1.0 |
| recurrence | `b[i]=b[i-1]*.5+a[i]` | 1200 | 1.0 | 1200 | 1.0 |
| relu_select | `a>0 ? a : 0` | vectorised | 3.4–3.7 | vectorised | 3.4–3.6 |
| cond_store | `if(a>0) b=2a` | 1100 | 1.0 | 1100 | 1.0 |
| cond_blend | `b = a>0 ? 2a : b` | 1100 | 1.0 | 1100 | 1.0 |
| stride2 | `b[i]=2a[2i]` | 1203 | 1.0 | 1203 | 1.0 |
| sum_float | `s+=a[i]` | **1105** | 1.0 | vectorised | **19** |
| sum_int | `s+=ia[i]` | vectorised | 4.8–8.2 | vectorised | 3.8–6.4 |
| search_break | early `return` | 506 | 1.0 | 506 | 1.0 |
| scatter | `b[idx[i]]+=a[i]` | 1200 | 1.0 | 1200 | 1.0 |
| convert_int | `b=float(ia)*.5` | vectorised | 3.1 | vectorised | 3.1 |
| gather | `b[i]=a[idx[i]]` | 1300 | 1.0 | 1300 | 1.0 |

Absolute ns/element (vectorised / scalar) for the interesting ones: scale 0.033 / 0.215; scale_restrict 0.033 / 0.100;
sqrt precise 0.16 / **6.8–7.1**, fast 0.16 / 0.64; sum_float fast 0.043 / 0.83; recurrence precise 1.9, fast 1.1.

**Observations**
1. **Plain element-wise arithmetic vectorises** and gets close to the 8 lanes (scale 6.5×, ~0.03 ns/element ≈ 1 vector
   per ~1 cycle).
2. **"Speedup" depends on the baseline.** scale and scale_restrict vectorise to the *same* 0.033 ns. MSVC adds a
   run-time overlap check when pointers may alias. But the possibly-aliased *scalar* loop is 2× slower (0.215 vs
   0.100), because it can't be unrolled/reordered safely. So `__restrict` helped the scalar code, not the vector code.
3. **sqrt at /fp:precise: 40× is an artifact.** Half the inputs are negative; scalar `sqrt` under /fp:precise goes
   through the library path that sets `errno` for invalid inputs (~7 ns each). With /fp:fast the scalar is 0.64 ns
   and the honest vector gain is ~4×, limited by the square-root unit's throughput, not by lanes.
4. **sin needs /fp:fast** to be vectorised (Intel's SVML vector math library, 7×). **The results differ in the last
   bits** from scalar `sin`: a different algorithm. Faster, but not bit-reproducible.
5. **Not vectorised, as predicted:** opaque call and recurrence (1200), early exit (506), scatter (1200, possible
   repeated indices), stride-2 (1203).
6. **Surprises:** gather `b[i]=a[idx[i]]` is rejected as "1300: little or no computation" (MSVC doesn't use AVX2
   `vgatherdps` here). The conditional store is rejected (1100), and so is the always-store rewrite `cond_blend`,
   while `relu_select` with the same `?:` works. MSVC appears to recognise `a>0?a:0` as a **max pattern** rather than
   if-converting general conditionals. (Check against GCC/Clang in Module 16.)
7. **Float sum: 1105 under /fp:precise → 19× under /fp:fast.** More than 8× because the scalar sum is
   **latency-bound** (one dependent add chain, 0.83 ns ≈ 3.5 cycles per add, as in 1.3/1.4). The vectorised version
   uses several vector accumulators, so it gains lanes × independent chains.
8. **/fp:fast also changed the scalar recurrence:** 1.9 → 1.1 ns. It allows contracting `x*0.5+a` into one FMA
   (~4-cycle latency instead of mul+add ≈ 8), so a latency-bound chain gets ~2× faster. Same source, different maths
   allowed.

**Problems**
- Warnings (empty macro argument C4003, unused parameters C4100; `[[maybe_unused]]` needs `/std:c++17` because MSVC
  defaults to C++14). Fixed: an explicit `VEC` marker, `[[maybe_unused]]`, `/std:c++17`.
- `sum_int_v` measured **0.000 ns** ("inf" speedup) after a rebuild: the compiler hoisted the call out of the timing
  loop (same inputs every time). This is the dead-code lesson from 1.4 again. Fixed by calling through `volatile`
  function pointers.

**Predictions:** arithmetic ✓; sqrt ✓ (but the 40× is an errno artifact); non-vectorisable list ✓; float sum ✓;
int sum ✓. Extra findings: gather rejected, conditional blend rejected, /fp:fast changes scalar code too.

---

## Experiment 3.2: Reductions by hand, speed and accuracy (2026-12-25)

`reductions.cpp` (`/fp:precise /openmp`). Random floats in [0,1); reference = double + Kahan. Every call goes through a
`volatile` function pointer. Raw: `results/reductions.csv`.

**Predictions:** naive ~4 GB/s everywhere; scalar ×4 ≈ 4×; AVX2 ×8 ~250 (L1) / ~130 (L2) / ~25 (DRAM, 1 thread),
~45 (4 threads); AVX-512 ≈ AVX2; naive badly wrong at 64 M, Kahan ~exact.

| GB/s | L1 16 KB | L2 256 KB | L3 8 MB | DRAM 256 MB |
|---|---|---|---|---|
| naive | 4.2 | 4.3 | 4.2 | 4.5 |
| scalar ×4 | 17.7 | 17.1 | 17.4 | 16.1 |
| scalar ×8 | 37.0 | 37.0 | 30.7 | 21.9 |
| avx2 ×1 | 39.8 | 36.9 | 32.8 | 22.7 |
| avx2 ×4 | 150.9 | 147.0 | 54.3 | 23.6 |
| avx2 ×8 | 208.5 | 146.3 | 53.5 | 24.0 |
| avx512 ×8 | **248.8** | **199.3** | 55.5 | 22.5 |
| kahan (scalar) | 1.2 | 1.2 | 1.2 | 1.1 |
| kahan_avx2 | 34.8 | 36.4 | 31.2 | 19.6 |
| double (scalar) | 4.7 | 4.7 | 4.6 | 4.5 |
| avx2 ×8, 4 threads | 23.8 | 220.4 | 202.5 | **45.2** |

| relative error | L1 | L2 | L3 | DRAM (64 M) |
|---|---|---|---|---|
| naive | 7.9e-7 | 3.7e-7 | 9.3e-7 | **5.0e-1** |
| scalar ×4 / ×8 | ~2e-7 | ~1e-7 | ~8e-7 | 1.1e-5 |
| avx2 ×1 / ×4 / ×8 | ~4e-8 | ~1e-7 | ~7e-7 | 1.1e-5 / 4.7e-6 / 2.6e-6 |
| avx512 ×8 | 4.2e-8 | 8.6e-9 | 2.4e-8 | 1.2e-6 |
| kahan, kahan_avx2, double | 4.2e-8 | 8.6e-9 | 2.4e-8 | **2.9e-8** |
| avx2 ×8, 4 threads | 4.2e-8 | 8.6e-9 | 1.4e-7 | 3.3e-7 |

**Observations**
1. **Naive = latency-bound:** 4.2 GB/s ≈ 1 element per ~4 cycles at every size. Memory is irrelevant when the core
   waits on its own dependency chain.
2. **ILP and SIMD are interchangeable here:** 8 scalar accumulators (37 GB/s) = 1 AVX2 accumulator (40 GB/s). Both
   give 8 independent chains. Combining them (8 vectors = 64 chains) gives 208 GB/s, 50× naive.
3. **AVX-512 beats AVX2 in L1/L2 (249 vs 208, 199 vs 146)**, unlike peak FLOP/s (1.3). This kernel is limited by
   load instructions per cycle, and a 512-bit load moves 64 B vs 32 B. AVX2 ×8 reaches ~208 / (4.2 GHz × 64 B per
   cycle) ≈ 77 % of the two-loads-per-cycle limit.
4. Beyond L2, all vector versions hit the memory wall (~54 GB/s L3, ~23 GB/s DRAM per core). Threads help there:
   202 (L3) and 45 GB/s (DRAM) with 4. At 16 KB, 4 threads are 9× *slower* (region overhead, 2.2).
5. **Naive float sum of 64 M values is 50 % wrong.** Once s ≥ 2²⁴ ≈ 16.7 M, adding a value < 1 rounds away
   completely, so the sum stops at ~16.7 M of the true ~33.5 M.
6. **Splitting the chain also improves accuracy:** more partial sums means each stays smaller and loses fewer bits
   (×4: 1e-5 → ×128 lanes: 1.2e-6 → 4 threads × 64: 3.3e-7).
7. **Kahan and double reach the float rounding floor (2.9e-8).** Scalar Kahan is slow (1.2 GB/s: its dependency
   chain is 4 ops long), but **kahan_avx2 = 35 GB/s with the same accuracy**: vectorisation pays for the extra work.
   Kahan only works under `/fp:precise`; `/fp:fast` may simplify `(t-s)-y` to 0 and delete it.

**Predictions:** naive ✓; ×4 ✓ (4.2×); L1 ~250 ✓ (208 AVX2 / 249 AVX-512); L2 ✓; DRAM ✓ (24 / 45); AVX-512 ≈ AVX2 ✗
(faster in L1/L2); accuracy ✓ (naive 50 %, Kahan at the floor).

---

## Experiment 3.3: Branches vs masks (2026-12-25)

`branches.cpp` (`/fp:precise`, asm in `build/branches.asm`). n = 65 536 floats (L2), values k + 0.5 in [0, 256),
threshold 128. Two runs agree within ~3 %. Raw: `results/branches.csv`.

**Predictions:** branchy random ~3–4 ns/element, sorted/periodic ~1 ns; branchless ~1 ns everywhere; AVX2 mask
~0.05 ns everywhere.

| filtered sum, ns/element | sorted | random | periodic | mostly (99 %) |
|---|---|---|---|---|
| branchy | 0.56 | **2.8** | **0.42** | 0.83 |
| branchless (scalar mask) | 0.85 | 0.85 | 0.85 | 0.86 |
| AVX2 mask | **0.036** | 0.037 | 0.037 | 0.038 |

| conditional store, ns/element | sorted | random | periodic | mostly |
|---|---|---|---|---|
| branchy | 0.27 | **2.7** | 0.27 | 0.28 |
| AVX2 blendv | 0.096 | 0.095 | 0.096 | 0.096 |
| AVX2 maskstore | 0.083 | 0.083 | 0.082 | 0.084 |

Accuracy (filtered sum on `mostly`, sum ≈ 13 M ≈ 0.8 × 2²⁴): scalar float 8.9e-4; AVX2 7.7e-8.

**Observations**
1. **Misprediction cost:** random − predictable ≈ 2.3–2.4 ns per element at 50 % misses → **~4.8 ns ≈ 20 cycles per
   miss.**
2. The predictor learns patterns, not just biases: perfectly alternating T,F,T,F is as cheap as sorted (0.42 ns).
3. **Branchless isn't automatically faster:** it always does the add (a 4-cycle chain, ~0.85 ns), so it loses to a
   well-predicted branch (0.42–0.56) and wins against an unpredictable one (2.8). Choose by data predictability.
4. **SIMD masks win everywhere** (0.036 ns: 77× branchy-random, 23× branchless). The 3.1 loop MSVC refused (1100)
   runs at 0.083 ns with `_mm256_maskstore_ps`, 3–30× faster than the scalar branch.
5. **Problem caught by the correctness check:** v1 compared against the float branchy sum and stopped with a
   "mismatch" on `mostly`. The float **reference** was the inaccurate one (sum near 2²⁴, float spacing 1.0). Fixed:
   double reference, 2e-3 tolerance. Same lesson as 3.2: never use a float sum as ground truth.

**Predictions:** ✓ all four (random 2.8, sorted 0.56, periodic 0.42, branchless 0.85, mask 0.036).

---

## Experiment 3.4: Data layout, AoS vs SoA vs AoSoA (2026-12-25)

`layout.cpp` (v2). Particle = 8 floats (32 B). All layouts produce bit-identical results. Vectoriser verdicts:
`build/layout_vec_report.txt`. Two runs; raw: `results/layout.csv`.

**Predictions:** move in L2: SoA 4–8× faster than AoS; scale_x at DRAM: SoA ~8× faster (bytes); AoSoA ≈ SoA.

ns per particle (useful GB/s), run 1 (run 2 within ~10 %):

| L2, 8 K particles | AoS | SoA | AoSoA (auto) | AoSoA + intrinsics |
|---|---|---|---|---|
| move (6 of 8 fields) | 1.70 (21) | **0.24 (150)** | 1.37 (26) | **0.21 (169)** |
| energy (4 fields + out) | 0.78 (26) | 0.17 (120) | 0.56 (36) | 0.17 (116) |
| scale_x (1 field) | 0.39 (21) | **0.026 (304)** | 0.33 (25) | 0.14 (57) |

| DRAM, 8 M particles | AoS | SoA | AoSoA (auto) | AoSoA + intrinsics |
|---|---|---|---|---|
| move | 2.6–3.5 (10–14) | **1.07–1.14 (32–34)** | 2.4–2.5 (15) | 1.8–1.9 (19–20) |
| energy | 1.78 (11) | **0.72 (28)** | 1.79 (11) | 1.79 (11) |
| scale_x | 2.1–2.3 (3.4–3.7) | **0.24–0.26 (31–33)** | 1.9–2.0 (4.0–4.3) | 1.20 (6.7) |

**Observations**
1. **"Loop vectorized" ≠ fast.** MSVC reported the AoS loops as vectorised, but the asm (`build/layout.asm`)
   assembles each vector one float at a time: `move_aos` = 78 `vmovss` + 72 `vinsertps` for 11 `vmulps`. SoA is
   6 loads + 6 mul + 6 add. Result: SoA is 7× faster (move), 15× (scale_x), in L2.
2. **AoSoA was hurt by the compiler, not the layout.** MSVC used the same element-by-element pattern even though each
   field's 8 values are contiguous. With intrinsics (one `_mm256_load_ps` per field), AoSoA = SoA for move/energy.
   (v1 of the program only had the auto version and suggested AoSoA ≈ AoS: a compiler artefact.)
3. **At DRAM sizes, bytes moved decide.** scale_x needs 8 useful bytes per particle: SoA moves 8, AoS moves the whole
   32 B line share → **8.6× slower** (predicted ~8×).
4. AoSoA + intrinsics in DRAM: scale_x 1.20 ns, between AoS (2.1) and SoA (0.25). Each 256 B block is 4 cache lines,
   and touching only `x` (line 0) also pulls line 1 via the adjacent-line prefetcher (2.4's 128 B effect), so ~half
   the block. For energy (vx, vy, vz, m → lines 1, 2, 3) the pairs pull all 4 lines, so it's equal to AoS.
5. In L2, scale_x AoSoA + intrinsics (0.14) is still 5× slower than SoA (0.026): it uses 32 B of every 256 B block,
   so most of each fetched line is wasted even in cache.

**Predictions:** SoA ≫ AoS ✓ (7× in L2, 8.6× for scale_x in DRAM); AoSoA ≈ SoA ✓ only with intrinsics, and only for
ops using most fields.

---

## Module 3 summary and checkpoint

Covered: SIMD registers and lanes, auto-vectorisation and reason codes, aliasing / `__restrict`, `/fp:precise` vs
`/fp:fast` (reassociation, FMA contraction, SVML), multiple accumulators, AVX2/AVX-512 intrinsics, horizontal sums,
Kahan summation and float accuracy, branch prediction, branchless code, masks / blend / maskstore, AoS / SoA / AoSoA,
reading asm to verify "vectorised".

**Not done (optional, later):** gather/scatter intrinsics (`_mm256_i32gather_ps`), AVX-512 masked ops (`__mmask16`),
`#pragma omp simd` (needs `/openmp:llvm` or GCC), comparison with GCC/Clang vectorisers (Module 16).

**Checkpoint questions (answer in your own words):**
1. Why did `scale` and `scale_restrict` vectorise to the same speed but show different "speedups"?
2. Why is the float sum not vectorised under `/fp:precise`, and why did `/fp:fast` give 19× instead of 8×?
3. Why do 8 scalar accumulators run as fast as one AVX2 accumulator?
4. Why is a naive float sum of 64 M numbers 50 % wrong, and how do multiple accumulators and Kahan fix it?
5. When is branchless scalar code slower than a branch?
6. Why can a loop be "vectorized" by the compiler and still be slow? (Use the AoS asm.)
7. An operation reads 1 of 8 fields per element from DRAM. Estimate the AoS vs SoA ratio and explain.
