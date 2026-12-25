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

---

## 2.1 Memory bandwidth vs thread count (Module 2, 2026-12-25)

**Concept.** A **thread** is an independent instruction stream sharing the process's memory. OpenMP's
`#pragma omp parallel` uses **fork-join**: a team of threads starts, each works on its part, and they all join at the
end. With **static partitioning** each thread gets one contiguous chunk. **Pinning** fixes which core a thread runs
on. Some resources are per core (L1, L2, FMA units); others are shared by all cores (L3, the DRAM bus).

**Why it matters.** Whether adding threads helps depends on which resource is the bottleneck. Private resources
scale with cores; shared ones saturate. Every multi-core CPU, and every GPU, has this split. On the GPU it becomes
"per-SM vs global memory" (Module 6). Memory-bound DL ops (element-wise, norms) behave like the DRAM rows here.

**What we built.** `common/topology.h` (core map + pinning, extracted from `01_measurement/peak_flops.cpp`);
`02_cpu_threads/bandwidth_threads.cpp` + `build.bat`: read/axpy/copy/copy_nt × 8 sizes × {1,2,3,4,6,8} threads.
→ `results/bandwidth_threads.csv`.

**Results.** axpy at 128 KB: 176 → **1229 GB/s** on 4 threads (7×). DRAM saturates by ~2 threads at 35–40 GB/s
(read+write) / 44–50 GB/s (read). T=6 is slower than T=4 in cache. copy == copy_nt at every thread count.

**What to understand.**
- **Superlinear speedup** is real. Splitting data across cores can move it into a faster cache. More than N× from
  N cores is a sign the working set changed level, not that threads are magic.
- Memory-bound code stops scaling once the shared resource (DRAM bus) saturates: here after just 2 of 4 cores.
  For AXPY at large N, more than 2 threads only add power draw.
- **Load imbalance:** a parallel loop takes as long as its slowest thread. Unequal hardware (2 threads sharing a
  core) plus equal chunks makes T=6 slower than T=4.
- The real DRAM ceiling (35–50 GB/s depending on read/write mix) is what the roofline should use, not 51.2.
- Physical-limit reasoning settled the 1.2 question: copy at 40 GB/s cannot also pay a hidden read (that would
  need 60 GB/s), so the CPU skips read-for-ownership on full-line writes.

**Problems.**
1. Moving the topology code into a header caused two compile errors. A local `cpu_for` wrapper was ambiguous with
   `topo::cpu_for` (argument-dependent lookup finds both), and `<windows.h>` defines `min`/`max` macros that break
   `std::min`.
2. Three predictions failed: DRAM ceiling, linear in-cache scaling, copy_nt advantage.

**Resolution / next.**
1. Removed the wrapper; added `NOMINMAX` before `<windows.h>` in `common/topology.h`.
2. Each failed prediction is explained above.

**Next: 2.2.** Compute-bound vs memory-bound scaling side by side, the cost of starting a parallel region
(fork-join overhead), and measuring Amdahl's serial fraction.

---

## 2.2 When threads pay off: scaling, fork-join overhead, Amdahl (Module 2, 2026-12-25)

**Concept.**
- **Strong scaling:** a fixed problem, more threads; speedup S(T) = t₁ / t_T.
- **Fork-join overhead:** the cost of waking threads up and joining them at the end of a parallel region.
- **Amdahl's law:** with serial fraction s, S(T) ≤ 1 / (s + (1−s)/T), so S can never exceed 1/s.
- **Static scheduling** (`#pragma omp for schedule(static)`): each thread gets an equal, fixed share of the iterations.

**Why it matters.** It decides whether parallelising is worth it at all: small problems lose to the overhead,
memory-bound problems hit the shared bus, and any serial part caps the gain. The same reasoning applies on GPUs:
kernel launch overhead (Module 10), and the serial host code around kernels.

**What we built.** `02_cpu_threads/scaling.cpp` (+ `build.bat`): AXPY vs degree-256 polynomial on 1–8 threads,
empty-region timing, serial-vs-parallel AXPY by size, and a poly run with a serial fraction s. → `results/scaling.csv`.

**Results.** poly **4.03×** on 4 threads (459 GFLOP/s); axpy **1.25×** max. 5–7 threads ≈ 3×. First region 507 µs,
later regions ~0.4 µs. Parallel AXPY wins only above ~30–60 K elements. Amdahl fits the 4-thread data within ~10%.

**What to understand.**
- Scale only what's limited by **per-core** resources. Compute-bound work scales; DRAM-bound work stops after
  ~2 threads.
- With a static schedule, a loop runs at the speed of its **slowest** thread. Uneven hardware (shared cores) or
  uneven work gives stragglers. A simple model (shared-core threads at ~0.6 speed) predicted the 3.0× exactly.
- Parallel regions are cheap once the thread pool exists (~0.4 µs), but tiny loops still lose. Know your break-even
  size.
- Amdahl: shrinking the serial part matters more than adding threads once s ≳ 10%.
- Pinning 8 threads on a machine with background load creates collisions. "Use all hardware threads" is not
  automatically best.

**Problems.** The T=2 point in Part A (1.76×) disagrees with the same configuration in Part C (2.04×), and the T=8
results are erratic. Both come from background load sharing logical CPUs with pinned threads.

**Resolution / next.** Noted the outliers instead of hiding them; the rule stays "repeat and compare". Placement
imbalance gets fixed in 2.5 with `schedule(dynamic)`.
**Next: 2.3.** Correctness when threads share data: data races, `critical`, `atomic`, `reduction`, then false
sharing (2.4) and scheduling (2.5).

---

## 2.2b Measurement robustness: OS noise when every hardware thread is busy (Module 2, 2026-12-25)

**Concept.** In fork-join code the team waits at the join barrier for its slowest thread. If the program occupies
**every** logical CPU, any other runnable thread (OS service, editor) makes the scheduler pause one of ours, and that
delay hits the whole team. This is **OS noise / jitter**. Separately, a benchmark's **calibration** step decides how
long each measurement lasts. If calibration is fooled, the whole measurement can be.

**Why it matters.** HPC systems reserve cores for the OS for exactly this reason. The same "one straggler stalls
everyone" effect appears in GPU kernels (one slow block), in distributed training (one slow worker per all-reduce,
Module 17) and in any barrier-synchronised code. A harness that can't detect a disturbed measurement will report
nonsense with full confidence.

**What we built.** `02_cpu_threads/diag_small_regions.cpp` (per-region timing in 5 pinning modes); `topo::pin_cached`
in `common/topology.h`; `bench.h` v2 (`calibrate_inner` = fastest of 7 calls, plus `is_noisy()`); `*` markers in
`bandwidth_threads` output.

**Results.** Before: 8-thread small-size results of 0.0–0.5 GB/s (1000× too slow), reproducible. Per-region
worst cases with 8 threads: 0.5–34 ms in every pinning mode; re-pinning added ~1.6 µs per region. After both fixes:
1–3 flagged points per full run, all at T=8; everything else consistent across runs.

**What to understand.**
- Use all hardware threads only on a quiet, dedicated machine. Otherwise T = cores (4) or T = logical − 1 is often
  faster *and* more predictable.
- System calls inside hot parallel regions (affinity, allocation, I/O) cost microseconds and can trigger
  rescheduling. Do setup once.
- Robust benchmarking: calibrate on the best of several runs, make every measurement span much longer than typical
  interference bursts, and flag results whose median is far from the minimum. Also look at raw columns
  (`inner`, min vs median): they explained this bug.
- Removing the first suspected cause only moved the symptom. Keep testing until one explanation accounts for all
  the evidence.

**Problems.** The first fix (`pin_cached`) didn't remove the collapse; it moved it to other sizes. The remaining
T=8 outliers (e.g. Amdahl s = 0.25, T = 8 = 0.57×) can't be eliminated on a non-dedicated laptop.

**Resolution / next.** Two-part fix, documented; noisy points are flagged rather than hidden.
**Next: 2.3.** Data races and correct shared updates: `critical`, `atomic`, `reduction`.

---

## 2.3 Data races, critical, atomic, reduction (Module 2, 2026-12-25)

**Concept.** `x += v` on shared memory is load → add → store. Interleaved by two threads, an update is lost: a
**data race**. In C++ a race is **undefined behaviour**: the compiler assumes it doesn't happen.
- `critical`: a lock, so only one thread at a time runs the block.
- `atomic`: a single indivisible hardware instruction (`lock xadd`).
- `reduction(+:x)`: each thread accumulates privately, and OpenMP combines the partials once at the end.

**Why it matters.** Every shared counter, histogram, sum or gradient accumulation faces this. GPUs have the same
menu: `atomicAdd`, warp/block reductions (Module 7). Distributed training's all-reduce is a reduction across
machines (Module 17). And float reductions are why parallel results differ in the last bits.

**What we built.** `02_cpu_threads/races.cpp`: 6 versions of an exactly known integer sum (5 runs each,
T = 1/4/8), plus a float reduction at T = 1/2/4/8 against a double reference. → `results/races.csv`.

**Results.** race_opt = exactly 1/T of the right answer; race_mem keeps 21–27 % of updates (distinct every run);
critical 154 ns/elem (4 threads), atomic 12 ns, reduction 0.04 ns (4.8× faster than serial, correct). Float error:
serial −4.13, parallel +0.87 / −0.88 / +0.62 for T = 2 / 4 / 8.

**What to understand.**
- A race's damage is unbounded. The compiler's legal assumptions turned it into "lose everything but one thread".
  Testing can't prove a racy program correct. Reason about sharing instead.
- Correctness tools have very different costs: lock ≫ atomic ≫ private + combine. **Contention** (many threads,
  one cache line) makes atomics slower with more threads.
- Rule: accumulate privately, combine rarely. That's what `reduction` does, and what GPU reductions do per warp and
  per block.
- Float addition isn't associative, so parallel order changes results. Fixed schedule = reproducible for a given T.
  Tree-shaped (parallel) sums are often more accurate than one long serial sum.

**Problems.** My prediction that the optimised race "might look right" was wrong in an instructive way: the result
was systematically ¼ or ⅛.

**Resolution / next.** Explained by the register-hoisting the compiler is allowed to do under UB.
**Next: 2.4.** False sharing: threads that *don't* share variables, but do share a cache line.

---

## 2.4 False sharing (Module 2, 2026-12-25)

**Concept.** Caches keep copies coherent per **64-byte line** (MESI protocol: a core must own a line exclusively to
write it). Two threads writing *different* variables in the *same* line force the line to bounce between their
cores: **false sharing**. There's no race and the results are correct, but it's slow. The fix is padding/alignment
(`alignas(64)`, or 128 on Intel because of adjacent-line prefetching).

**Why it matters.** Per-thread counters, statistics, histogram bins, queue heads, or OpenMP partial sums in an array
`partial[thread_id]` are classic victims. GPUs have an analogue in shared-memory bank conflicts and atomic
contention (Modules 6–7).

**What we built.** `02_cpu_threads/false_sharing.cpp` v2: plain vs atomic per-thread increments, strides
8–256 B, 1/2/4/8 threads, Spread vs Pack placement. → `results/false_sharing.csv`.

**Results.** Atomic, same line: 4.4 ns (1 thread) → 17.7 (2 cores) → **46.8 (4 cores)** → 97 (8 threads); padded
4.6–5.4. Plain (v2): 0.26 ns alone; 4 threads 2.01 ns same line vs 0.30 ns at 128 B. v1 plain showed almost no
effect.

**What to understand.**
- False sharing costs scale with how many cores fight over the line (4× → 10× → 22×).
- Whether it *shows* depends on the access pattern: store buffers and forwarding can hide it for plain stores,
  atomics (and real-world read-modify-write patterns) expose it. "My test shows no false sharing" proves little.
- Pad hot per-thread data to 64 B, or better 128 B on Intel.
- SMT siblings share an L1, so no ping-pong. They do share execution resources (atomic throughput halves).

**Problems.** v1's prediction failed (no effect across cores). v1→v2 changed the plain loop's speed 6× for reasons
not yet verified (v1 asm not kept).

**Resolution / next.** Hypothesis (store buffer hiding the transfers) → test (atomics can't be hidden) → confirmed.
Lesson for the method: always keep the asm listing of a version whose results you record.
**Next: 2.5.** Loop scheduling: static vs dynamic vs guided on uneven work (Mandelbrot), including the T=5–7
placement imbalance from 2.2.

---

## 2.5 Loop scheduling: static, dynamic, guided (Module 2, 2026-12-25)

**Concept.** A schedule decides which thread runs which iterations. `static`: equal contiguous blocks fixed in
advance (zero runtime cost). `static,c`: round-robin chunks. `dynamic,c`: threads grab chunks from a shared counter at
run time (balances automatically; one atomic per grab). `guided`: dynamic with shrinking chunks.
**Load imbalance** = max thread busy time / mean.

**Why it matters.** Real work is rarely uniform (sparse matrices, ray tracing, variable-length sequences in NLP
batches, adaptive meshes). The GPU equivalent is how blocks are distributed over SMs and the "tail effect" of the
last wave (Module 5+). In LLM serving, continuous batching solves the same straggler problem [ECE226 p805–806].

**What we built.** `02_cpu_threads/scheduling.cpp`: Mandelbrot rows (418× cost range) with 5 schedules × T = 4/6/8,
per-thread busy times; uniform cheap work to measure scheduling overhead. → `results/scheduling.csv`.

**Results.** Mandelbrot speedup at T=4: static 2.29× (imbalance 1.66) → dynamic,1 **3.73× (1.00)**; T=8 dynamic
**6.69× on 4 cores**. Uniform work: static 0.016 ns/item, dynamic,1 **10.6 ns/item** (660× slower), dynamic,16 1.2.

**What to understand.**
- Uneven work + static = stragglers. Dynamic scheduling fixes uneven work *and* uneven hardware (shared cores,
  background load).
- Dynamic isn't free: each grab is a contended atomic (~10 ns here). Choose a chunk so the work per chunk ≫ 10 ns.
  Round-robin `static,1` over rows is a cheap middle ground, but over *elements* it kills SIMD and causes false
  sharing.
- SMT helps latency-bound code (dependent scalar chains: Mandelbrot 6.7× on 4 cores) and not throughput-bound code
  (8-chain poly ~0). Same rule as 1.3, now in a real kernel.

**Problems.** guided underperformed my prediction (big early chunks caught the heavy rows).

**Resolution / next.** Explained above. **Module 2 is complete.** The checkpoint questions are in
`02_cpu_threads/NOTES.md`.
**Next section: Module 3, SIMD/vectorisation:** auto-vectorisation reports, why loops fail to vectorise (aliasing,
dependencies), intrinsics, AoS vs SoA, and fixing the ~3 GB/s dependent float sum from 1.4 with multiple accumulators
and Kahan summation.

---

## 3.1 Auto-vectorisation: what the compiler can and can't do (Module 3, 2026-12-25)

**Concept.** **SIMD** = one instruction on several data elements (AVX2: 8 floats in a 256-bit register).
**Auto-vectorisation**: the compiler turns a scalar loop into SIMD code, but only when it can prove the result is
unchanged. Common blockers: dependencies between iterations, possible pointer **aliasing**, calls, control flow,
non-contiguous access. Float reductions are blocked under strict IEEE semantics, because reordering additions changes
rounding. `/fp:fast` permits reassociation and FMA contraction.

**Why it matters.** It's the cheapest parallelism there is (no threads, no sync), and within one core it's worth up to
8× (FP32 AVX2) or more for latency-bound reductions. The same constraints decide whether GPU code is efficient: a warp
is 32 lanes in lockstep [ECE226 p194, p199], and data dependencies, divergence and non-contiguous access hurt it the
same way (Modules 6–7).

**What we built.** `03_simd/vec_cases.cpp` (16 loop patterns × vectorised/forced-scalar), `03_simd/build.bat`
(`/fp:precise` and `/fp:fast` builds with `/Qvec-report:2`), `03_simd/report.py` (joins compiler verdicts with
timings). → `results/vec_cases_*.csv`.

**Results.** Vectorised: scale 6.5×, relu 3.5×, int→float 3.1×, int sum 5–8×, sqrt 4× (honest), sin 7× (fast only),
float sum **19×** (fast only). Not vectorised: call/recurrence/scatter (1200), early exit (506), stride 2 (1203),
gather (1300), conditional store and blend (1100).

**What to understand.**
- Write loops the vectoriser can prove safe: unit stride, no cross-iteration dependency, no opaque calls, simple
  selects. Check with `/Qvec-report:2`. Don't assume.
- A float reduction is serial unless you allow reordering (`/fp:fast`, or do it yourself with multiple accumulators;
  see 3.2). Reordering trades bit-reproducibility for speed.
- Speedups are relative. A bad scalar baseline (aliasing, errno handling) inflates them. Report absolute ns/element too.
- `/fp:fast` changes more than vectorisation: FMA contraction, vector math libraries with different last bits.
- MSVC is conservative (no gathers, no general if-conversion here). Module 16 compares GCC/Clang.

**Problems.** Warnings fixed (`/std:c++17`, explicit macro marker). A 0.000 ns result: the compiler hoisted a pure
call out of the timing loop. Fixed with `volatile` function pointers.

**Resolution / next.** **Next: 3.2.** Reductions by hand: multiple accumulators, AVX2/AVX-512 intrinsics, and accuracy
(float vs double vs Kahan vs pairwise). This fixes the ~3 GB/s dependent float sum from 1.4.

---

## 3.2 Reductions by hand: multiple accumulators, intrinsics, Kahan (Module 3, 2026-12-25)

**Concept.** A reduction (sum, max, dot product, norm) is a dependency chain. Speed comes from breaking it into
independent partial results: extra accumulators (ILP), SIMD lanes, threads, then combining at the end. Each split
changes the order of float additions. A float has 24 significant bits: once the running sum is 2²⁴× bigger than the
addends, they vanish. **Kahan summation** carries the lost low-order bits in a compensation variable. **Intrinsics**
(`_mm256_add_ps`, …) write SIMD code directly when the compiler won't.

**Why it matters.** Reductions are everywhere in DL: softmax denominators, layer-norm statistics, loss sums, dot
products in every GEMM, gradient all-reduce. GPU reductions (Module 7) use exactly this structure (per-thread → warp →
block → grid), and numerical stability in FP16/BF16 (Module 12) is this accuracy problem at lower precision.

**What we built.** `03_simd/reductions.cpp`: 11 summation methods × 4 sizes (L1 → DRAM), bandwidth plus relative
error against a double-Kahan reference. → `results/reductions.csv`.

**Results.** naive 4.2 GB/s everywhere; scalar ×8 = AVX2 ×1 ≈ 37–40; AVX2 ×8 **208** (L1); AVX-512 ×8 **249** (L1);
DRAM 24 (1 thread) / 45 (4 threads). At 64 M elements: naive error **50 %**, multi-accumulator 1e-5…1e-6, Kahan and
double **2.9e-8**; kahan_avx2 at 35 GB/s.

**What to understand.**
- A latency-bound loop ignores the memory hierarchy (4.2 GB/s from L1 or DRAM alike). Fix the dependency chain first.
- Independent chains are what matter, whether they come from accumulators, lanes or threads. Here they multiplied
  to 50×.
- AVX-512's advantage appears when the limit is *instructions* (loads per cycle), not FLOPs.
- Blocked/partial sums are faster **and** more accurate than one long sum. A naive float sum of tens of millions of
  values can be wildly wrong (50 %).
- Compensated summation (Kahan) gives float results at the rounding floor. Vectorised, it costs little.
- Compiler flags can delete numerical tricks (`/fp:fast` vs Kahan). Know what reassociation permits.

**Problems.** None new; the AVX-512 prediction was wrong (explained above).

**Resolution / next.** **Next: 3.3.** Branches vs masks: branch prediction (sorted vs random data), branchless code,
and AVX2 masked/blend intrinsics for the conditional loops MSVC refused to vectorise in 3.1.

---

## 3.3 Branches vs masks (Module 3, 2026-12-25)

**Concept.** CPUs **predict** branches and execute ahead speculatively. A misprediction flushes the pipeline (~20
cycles here). **Branchless** code computes both outcomes and selects with a bitmask: no prediction needed, but always
pays for both paths. SIMD can only work branchless (compare → mask → `and`/`blendv`/`maskstore`). GPUs run divergent
warps the same way: both paths, masked (Module 7).

**Why it matters.** Filters, thresholds, ReLU, clipping, sparse/conditional updates, top-k. Data-dependent branches
on random data are a hidden 5–10× slowdown. On GPUs, divergence within a warp similarly serialises both paths.

**What we built.** `03_simd/branches.cpp`: filtered sum and conditional store; branchy / branchless / AVX2 mask
(`_mm256_cmp_ps`, `_mm256_and_ps`, `_mm256_blendv_ps`, `_mm256_maskstore_ps`) on sorted / random / periodic / 99 %
data. → `results/branches.csv`.

**Results.** Filtered sum: branchy 0.56 (sorted) / **2.8 (random)** / 0.42 (periodic) ns; branchless 0.85
everywhere; AVX2 mask **0.036** everywhere. Conditional store: branchy 0.27 / 2.7 ns; maskstore 0.083 ns.
Misprediction ≈ 20 cycles.

**What to understand.**
- Branch cost depends on the **data**, not the code: the same loop is 5–10× slower on random input.
- Branchless scalar is a trade-off (always pays both paths); SIMD masks are the real win, and they're what MSVC
  couldn't generate for us in 3.1.
- Benchmarks of branchy code must state the data distribution, or they mean nothing.
- Ground truth must come from a more precise computation (double), not from the "simple" version.

**Problems.** A false correctness failure (float reference near 2²⁴). Fixed with a double reference.

**Resolution / next.** **Next: 3.4.** Data layout: array-of-structs vs struct-of-arrays, and how layout decides
whether code can be vectorised and how many bytes it drags through memory.

---

## 3.4 Data layout: AoS vs SoA vs AoSoA (Module 3, 2026-12-25)

**Concept.** **AoS** (array of structs) stores each object's fields together; **SoA** (struct of arrays) stores each
field contiguously; **AoSoA** stores blocks of N objects in SoA form. SIMD wants the same field of consecutive
elements in consecutive memory. Caches and DRAM move whole lines, so unused fields in a line still cost bandwidth.

**Why it matters.** Layout often decides performance more than the algorithm: particle/physics codes, database column
stores, and in DL the tensor layout (NCHW vs NHWC, interleaved vs planar complex), weight packing for GEMM kernels,
and on GPUs **memory coalescing** (Module 6), which is SoA-vs-AoS for 32 threads at a time.

**What we built.** `03_simd/layout.cpp` v2: move / energy / scale_x over AoS, SoA, AoSoA (auto-vectorised) and AoSoA
(intrinsics), in L2 and DRAM; asm inspected (`build/layout.asm`). → `results/layout.csv`.

**Results.** L2 move: AoS 1.70, SoA **0.24**, AoSoA-auto 1.37, AoSoA-intrinsics **0.21** ns/particle. DRAM scale_x:
AoS 2.1, SoA **0.25** (8.6×), AoSoA-intrinsics 1.20.

**What to understand.**
- Prefer SoA (or AoSoA) for data processed in bulk. AoS forces shuffles and wastes cache-line bytes.
- "Vectorized" in a compiler report says nothing about quality. Read the asm (78 `vmovss` + 72 `vinsertps` for 11
  multiplies).
- Separate *layout* effects from *compiler* effects: AoSoA looked bad only because MSVC generated poor code for it.
- In DRAM-bound code, time ≈ bytes actually moved. Count useful vs fetched bytes, including prefetcher pairs.

**Problems.** v1 suggested AoSoA ≈ AoS. The asm showed it was the compiler's element-by-element code.

**Resolution / next.** Added an intrinsics AoSoA → matches SoA. **Module 3 is complete.** Checkpoint questions are in
`03_simd/NOTES.md`.
**Next section: Module 4, CPU memory hierarchy & GEMM:** strided access, transpose, loop order, cache blocking/tiling
(arithmetic intensity of a tile [ECE226 p504–506]), SIMD + threads, compared with a BLAS library.
