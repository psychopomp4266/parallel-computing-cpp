# Learning Log

Each entry: **Concept → Why it matters / where it's used → What we built (paths) → Results →
What to understand → Problems hit → Resolution & next step.**
Detailed lab records live in each module's `NOTES.md`; raw data in `results/`.

---

## 1.1 Compiler optimisation flags (Module 1, 2026-12-17)

**Concept.** The compiler turns C++ into machine instructions. `/Od` translates literally (every variable in memory,
one element at a time). `/O2` keeps values in registers, removes redundant work and **auto-vectorises** loops (SIMD).
`/arch:AVX2` / `/arch:AVX512` allow wider SIMD instructions.

**Why it matters.** Every performance number depends on the flags. Timing unoptimised code measures the compiler, not
the hardware. Used in every benchmark, every production build, and in GPU work too (`nvcc -O3 -arch=sm_86`).

**What we built.** `common/msvc.bat` (loads the MSVC environment for scripts); rebuilt `axpy_test/axpy_serial.cpp`
4 ways into `axpy_test/build/`; vectorisation report with `/Qvec-report:2`.

**Results.** Median per pass, N = 10 M: `/Od` 54 ms · original exe 5.7–6.6 ms · `/O2` 5.0 ms · AVX2 4.3 ms ·
AVX-512 5.9 ms. The timed loop (line 404) is reported as vectorised.

**What to understand.** The same source is *instruction-bound* at `/Od` and *memory-bound* at `/O2`, so flags change
which limit you hit. Wider SIMD barely helps memory-bound code. Run-to-run spread is about 15%, so smaller differences
are noise.

**Problems.** The original build flags were never recorded. My first guess (that it was unoptimised) was wrong.

**Resolution / next.** Every build now goes through a `build.bat` that records its flags. → 1.2

---

## 1.2 Memory hierarchy & bandwidth (Module 1, 2026-12-17)

**Concept.** Memory is a pyramid: registers → L1 (48 KB/core) → L2 (1.25 MB/core) → L3 (12 MB shared) → DRAM
(16 GB, 51.2 GB/s theoretical). Smaller levels are faster. **Bandwidth** = bytes moved per second. Caches move whole
64-byte lines. A store to an uncached line first *reads* it (**read-for-ownership**). Streaming stores skip that read.

**Why it matters.** Most real kernels (element-wise ops, activations, norms, LLM decode) are limited by bandwidth,
not arithmetic. This is the left side of the roofline [ECE226 p214]. On GPUs, the same idea drives shared-memory tiling.

**What we built.** `01_measurement/axpy_size_sweep.cpp` (+ `build.bat`, harness `common/bench.h`): AXPY, AXPY with
streaming stores, copy, and copy with streaming stores, for N = 1 K…64 M. → `results/axpy_size_sweep.csv`.

**Results.** AXPY: L1 ~300 GB/s, L2 ~175, L3 100→50, DRAM **~32 GB/s** (one core). Streaming stores: ~40 GB/s
even in L1, and no gain at DRAM sizes.

**What to understand.** You can see each cache level as a step. "AXPY speed" depends on the data size (a 10× range).
One core gets only ~63% of DRAM peak, because it can only have a limited number of misses in flight (Little's law).
In L2, axpy and copy process the same number of elements per second: the hidden read on copy makes them equal.

**Problems.** The prediction that copy with streaming stores would be 1.5× faster at DRAM sizes **failed**.

**Resolution / next.** Two hypotheses (a per-core bandwidth limit, or the CPU skipping the read for full-line
writes). Test in Module 2 with 4 threads.

---

## 1.3 Peak compute: ILP, SIMD, cores, SMT, clocks (Module 1, 2026-12-17)

**Concept.** Peak FLOP/s = cores × FMA units × SIMD lanes × 2 × clock. An FMA (`a*b+c`) has **latency** (cycles until
its result is ready) and **throughput** (how many can start per cycle). To keep the units busy you need
*independent* work: **instruction-level parallelism (ILP)**. **SMT** (2 hardware threads per core) shares one core's
units between two threads. Laptop clocks change with load (turbo, power limits).

**Why it matters.** The right side of the roofline. It is the ceiling for compute-bound kernels (GEMM, convolution)
[ECE226 p209–211]. The same latency-hiding idea is how GPUs work: many warps instead of many chains [p195].

**What we built.** `01_measurement/peak_flops.cpp`: templated FMA-chain kernel (scalar/SSE/AVX2/AVX-512), thread
pinning via Windows topology, paired clock probe, and a `burn` mode for outside tools. Checked the assembly in
`01_measurement/build/peak_flops.asm`. → `results/peak_flops.csv`.

**Results (reproduced within 2%).**
| Test | Result |
|---|---|
| AVX2 chains 1/2/4/8/10/12/16/24 | 14 / 28 / 56 / 109 / 128 / **136** / 106 / 108 GFLOP/s |
| SIMD width (1 core) | scalar 15.5 · SSE 62 · AVX2 136 · AVX-512 136 GFLOP/s |
| Cores 1/2/3/4 | 128 / 254 / 375 / **472** GFLOP/s (3.7×) |
| SMT, 2 chains: 1 vs 2 threads on one core | 28 → 68 GFLOP/s (**2×**) |
| SMT, 10 chains: 1 vs 2 threads on one core | 125 → 137 (≈ none) |
| Windows counter, 12-chain load | 4.26 GHz → **31.5 FLOP/cycle** (theory 32) |

**What to understand.**
- One dependent chain uses about 1/10 of the core's peak. Independent work (ILP) is what fills it.
- Too many chains spill registers to the stack (seen in the asm) and lose about 20%.
- AVX-512 = AVX2 at peak on this chip: one 512-bit unit vs two 256-bit units.
- More cores means a lower clock (power limit), so 4 cores give 3.7×, not 4×.
- SMT only helps when one thread leaves the units idle.
- **CPU roofline: peak ≈ 470–530 GFLOP/s (all cores), DRAM ≈ 32 GB/s (1 core). The ridge point is about 15 FLOP/byte
  (1 core: 136/32 ≈ 4).** AXPY's intensity is 2/12 ≈ 0.17, so it is deep in the memory-bound region.

**Problems.**
1. v1 gave an impossible 36.5 FLOP/cycle. The clock was measured once while turbo was still ramping, and Part A ran
   in one order only.
2. v2 still had noisy clock estimates: about 30% background CPU load (Chrome, VS Code) and the Balanced power plan
   move the clock within milliseconds.
3. v3 values were still above 32 FLOP/cycle: the "4-cycle FMA latency" assumption was wrong.

**Resolution / next.**
1. Added a 2 s warm-up, forward + backward sweeps, and pinned threads.
2. **Paired measurement:** alternating 3 ms probe/kernel slices, taking the median of the per-pair ratios.
3. Checked against an independent instrument (Windows frequency counter): dependent FMA ≈ **5 cycles** at 4.63 GHz,
   and peak is reached at 31.5/32 FLOP/cycle.

**Lesson:** when a result exceeds a physical limit, question the measurement's assumptions, and confirm with a
second, independent instrument.

**Next:** → 1.4, then `results/machine_profile.md`.

---

## 1.4 Dead-code elimination & float precision (Module 1, 2026-12-18)

**Concept.** The optimiser may delete any computation whose result is never used (**dead-code elimination**), as long
as the program's visible output is unchanged. Separately, a 32-bit float has a 24-bit significand: above 2²⁴ it can no
longer represent every integer.

**Why it matters.** A benchmark that doesn't use its result can time an empty loop and report impossible speeds. Every
benchmark library (Google Benchmark's `DoNotOptimize`, `triton.testing.do_bench`) has a guard for this. Float precision
limits matter for long reductions (sums, norms, softmax denominators), and later for FP16/BF16 on the GPU.

**What we built.** `01_measurement/dce_demo.cpp`, built at `/O2` and `/Od` by `01_measurement/build.bat`.

**Results.** `/O2`: unused result **0.000000 s**; `keep(result)` 0.145 s; printed 0.116 s. `/Od`: all 0.25–0.33 s.
Printed sum = **16777216** instead of 100000000.

**What to understand.**
- Always consume the result (`benchmark::keep`), and sanity-check every speed against a physical limit (here
  bandwidth > 300 GB/s or 0 s is impossible).
- The kept sum runs at only ~3 GB/s: a single dependent chain of float adds that the compiler may not reorder or
  vectorise. That's the latency limit from 1.3 appearing in a real kernel.
- Float rounding silently ruins long sums. Pairwise/blocked summation or Kahan summation fixes it (Module 3).

**Problems.** Building several programs from one script failed with "The input line is too long": each `msvc.bat`
call re-ran VsDevCmd and appended to PATH again.

**Resolution / next.** `build.bat` loads the environment once, then calls `cl` directly.
**Module 1 is complete** except a battery-vs-AC rerun (needs you to unplug).

**Next section: Module 2 (threads with OpenMP).** Start with the 1/2/4/8-thread versions of the size sweep, including
copy vs streaming-store copy (the open question from 1.2), then races, reductions and false sharing.
