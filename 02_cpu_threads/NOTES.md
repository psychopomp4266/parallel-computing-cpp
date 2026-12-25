# Module 2: Threads with OpenMP (lab record)

Toolchain: MSVC 19.52, `/O2 /arch:AVX2 /openmp` (OpenMP 2.0). Threads pinned with `common/topology.h`
(cores = {0,1} {2,3} {4,5} {6,7}). "Spread" = thread t on core t; threads 5–8 go on the second siblings.

---

## Experiment 2.1: Memory bandwidth vs thread count (2026-12-25)

`bandwidth_threads.cpp`, built by `build.bat`. AC power. Each thread gets one contiguous, cache-line-aligned chunk
and repeats it `inner` times inside one parallel region (so starting threads isn't what we time). AXPY and copy
results are verified at every size and thread count. Raw data: `results/bandwidth_threads.csv`.

**Predictions (written before running):** in-cache ~linear to 4 threads; DRAM → 45–50 GB/s, flat by 2–3 threads;
copy_nt pulls ahead of copy at DRAM if 1.2's tie was a per-core limit.

GB/s (median, bytes the program asks for):

| axpy, working set | T=1 | T=2 | T=3 | T=4 | T=6 | T=8 |
|---|---|---|---|---|---|---|
| 32 KB | 331 | 333 | 529 | 662 | 686 | 483 |
| 128 KB | 176 | 356 | 846 | **1229** | 892 | 1180 |
| 2 MB | 70 | 322 | 504 | 681 | 525 | 698 |
| 8 MB | 82 | 165 | 238 | 280 | 236 | 309 |
| 32 MB | 35 | 43 | 43 | 46 | 46 | 40 |
| 512 MB | 27 | 35 | 36 | 32 | 35 | 34 |

| DRAM (256–512 MB) | T=1 | T=2 | T=4 | best |
|---|---|---|---|---|
| read | 21 | 36 | 43 | ~44–50 |
| axpy | 27 | 35 | 32 | ~35–36 |
| copy | 28 | 35 | 37 | ~38–40 |
| copy_nt | 27 | 38 | 35 | ~39 |

**Observations**
1. **Superlinear speedup from caches.** axpy at 128 KB: 7× on 4 threads; read at 4 MB: 9.4×. Splitting the data
   moved each thread's share into a faster cache (128 KB / 4 = 32 KB < 48 KB L1).
2. **T=6 < T=4 almost everywhere in cache.** Spread placement puts 2 threads on cores 0–1 and 1 on cores 2–3. Equal
   chunks mean the doubled-up threads finish last, and the loop waits for the slowest. This is load imbalance
   caused by placement.
3. **DRAM saturates by ~2 threads**, at 35–40 GB/s for read+write kernels and ~44–50 GB/s for pure reads, never the
   51.2 theoretical. Reasons: the bus loses time switching between reads and writes, plus refresh and other overhead.
4. **copy == copy_nt even with DRAM saturated.** If copy paid the hidden RFO read, 40 GB/s requested would mean
   60 GB/s real, which is above the 51.2 GB/s maximum. So the core must avoid the RFO for full-line writes. That
   settles 1.2: hypothesis (b). Intel documents an RFO-avoiding mechanism for full-line stores on Ice Lake server
   cores ("SpecI2M"); this client core appears to behave similarly. That is not confirmed with hardware counters.
5. One thread reading from DRAM (21–25 GB/s) is *slower* than one thread doing axpy (27–31 GB/s). Hypothesis: two
   input streams let the hardware prefetchers keep more misses in flight than one stream. Untested.
6. T=8 at the smallest sizes (16–32 KB) is erratic (e.g. copy 234 GB/s). Chunks are only 2–4 KB, two threads
   share each core, and background tasks also compete for those logical CPUs.
7. Streaming stores are still bad in cache (~70 GB/s at any thread count): they always go to DRAM.

**Predictions:** DRAM saturation by 2–3 threads ✓; ceiling 45–50 ✗ (35–40 for read+write); in-cache scaling
"linear" ✗ (superlinear); copy_nt ahead ✗ (that's how we learned the RFO is avoided).

---

## Experiment 2.2: When do threads pay off? (2026-12-25)

`scaling.cpp` (`build.bat`). Poly = degree-256 Horner, 8 AVX2 chains per core, 64 FLOP/byte; checked against a
scalar `std::fma` reference. Raw data: `results/scaling.csv`.

**Predictions:** poly ≈ 3.7× on 4 cores; axpy (DRAM) ≈ 1.3× then flat; empty region a few µs; parallel AXPY wins
above ~100 K elements; Amdahl matches when using the measured 4-core speedup.

### Part A: strong scaling (Spread placement)
| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| axpy speedup (64 M) | 1.00 | 1.12 | 1.25 | 1.22 | 1.21 | 1.06 | 1.10 | 1.16 |
| poly speedup (4 M) | 1.00 | 1.76* | 3.08 | **4.03** | 2.98 | 2.96 | 2.59 | 3.60 |
| poly GFLOP/s | 114 | 200 | 351 | **459** | 339 | 337 | 295 | 410 |

\* Part C measured 2.04 for the same configuration; this run of T=2 was an outlier (background load).

- Memory-bound code stalls at ~1.2× (DRAM bus saturated, 2.1). Compute-bound code scales with cores: 459 GFLOP/s
  ≈ the 4-core peak from Module 1.
- **T=5–7 drop to ~3×.** Static schedule = equal chunks. Threads that share a core run at ~0.6 speed each (the pair
  gets ~1.2×), and the loop waits for them. Model: time = (1/5)/0.6 = 0.33 → **3.0×**, measured 2.98×.
- T=8 (balanced, every core shared) = 3.6×, less than T=4. SMT gains nothing for an already-~80%-busy core, and
  8 pinned threads collide with background processes on the same logical CPUs.

### Part B: fork-join overhead
- First parallel region in the process (creates 8 threads): **507 µs**.
- Later empty regions: 0.03 µs (1 thread), **0.38–0.53 µs** (2–8 threads). MSVC keeps the thread pool alive and
  spinning between regions.

| AXPY N | 256 | 1 K | 4 K | 16 K | 64 K | 256 K | 1 M | 4 M |
|---|---|---|---|---|---|---|---|---|
| serial µs | 0.02 | 0.07 | 0.24 | 1.14 | 4.5 | 39.6 | 169 | 2002 |
| 4 threads µs | 0.68 | 0.81 | 0.89 | 1.30 | 2.9 | 8.8 | 55 | 1761 |
| speedup | 0.03 | 0.08 | 0.27 | 0.87 | **1.56** | **4.50** | 3.06 | 1.14 |

Break-even between 16 K and 64 K elements (predicted ~100 K). The peak at 256 K is the superlinear cache effect
from 2.1; by 4 M (48 MB) it's DRAM-bound again.

### Part C: Amdahl's law (poly, serial fraction s on one thread)
| s | T=2 | T=4 | T=8 | Amdahl T=4 (ideal) | Amdahl T=∞ |
|---|---|---|---|---|---|
| 0 | 2.04 | 3.90 | 4.02 | 4.00 | ∞ |
| 0.05 | 1.55 | 3.16 | 3.34 | 3.48 | 20 |
| 0.10 | 1.84 | 2.97 | 3.12 | 3.08 | 10 |
| 0.25 | 1.82 | 2.52 | 1.43 | 2.29 | 4 |
| 0.50 | 1.22 | 1.58 | 1.42 | 1.60 | 2 |

The T=4 column follows Amdahl within ~10%. The T=8 column is noisy (same SMT + background-load issue as Part A).
Even a 10% serial part caps any machine at 10×.

**Predictions:** poly scaling ✓ (better: 4.0×); axpy ✓; region cost ✗ (0.4 µs, not "a few µs", but 500 µs for the
first one); break-even ✓ roughly (30–60 K vs 100 K); Amdahl ✓ at T=4.

---

## Investigation 2.2b: Reruns on a quieter machine, and the 8-thread collapse (2026-12-25)

Background apps closed: idle load ~32 % → ~12 % (VS Code and two vendor services remain). The earlier runs are
saved as `results/*_noisy.csv`.

**What stayed the same** (so it's real): 4-thread poly 438–459 GFLOP/s over 3 runs; AXPY scaling ~1.2×; DRAM
35–40 GB/s read+write and 44–50 read; region overhead 0.4–0.6 µs; first region 0.5–0.67 ms; parallel-AXPY
break-even 16–64 K; superlinear in-cache speedups; T=5/6 < T=4; copy == copy_nt at DRAM.
**What improved:** Amdahl at T=8 now tracks the formula (e.g. s = 0.10: 2.96 vs 2.92).

**New anomaly:** 8 threads at the smallest size gave **0.0–0.5 GB/s**, reproducibly (3 runs). The CSV showed
`inner` = 1–5 and 0.7–3.9 ms per call for those points (normal: ~2000–3500 reps, ~0.02–0.07 µs per element pass).

**Diagnosis** (`diag_small_regions.cpp`, 2000 tiny-AXPY regions per mode, µs per region):

| Mode | median | p90 | worst |
|---|---|---|---|
| A 8 threads, re-pin every region | 2.2–2.3 | 2.4–2.6 | 10 – **34 065** |
| B 8 threads, pin once | 0.7 | 0.7–0.8 | 5 – 1163 |
| C 8 threads, no pinning | 0.7 | 0.7–4.7 | 4 – 498 |
| D 4 threads, re-pin every region | 1.4–1.5 | 1.5–1.7 | 379 – 662 |
| E 8 threads, `pin_cached` | 0.7 | 0.7 | 566 – 3058 |

1. Re-pinning every region (`SetThreadAffinityMask` × 8) costs ~1.6 µs per region and can cause long stalls.
   → Added `topo::pin_cached` (pin only when the target CPU changes). The collapse **moved** to 256–512 KB, so this
   was a contributor, not the root cause.
2. Every 8-thread mode has multi-ms worst cases, even unpinned. When our team fills all 8 logical CPUs (and
   spin-waits between regions), any other runnable thread forces Windows to pause one of ours, and the whole team
   waits at the join barrier.
3. **Root cause of the poisoned medians:** `calibrate_inner` timed ONE call. If that call hit a background burst,
   `inner` became 1–5, the whole measurement shrank to ~10–40 ms, fitted inside the same burst, and even the median
   was disturbed.
   → `bench.h` v2: calibrate with the **fastest of 7 calls**, and `is_noisy()` flags results where the median is
   more than 2× the minimum (marked `*`).

**After the fixes:** two full runs: 1 and 3 flagged points respectively, all at T=8; the rest consistent. The
remaining T=8 disturbance is genuine OS noise. Leave a hardware thread free, or expect it.

---

## Experiment 2.3: Data races and correct shared updates (2026-12-25)

`races.cpp`. Integer sum of `i % 1000`, N = 4 M, expected 1 998 000 000; 5 runs per version. Raw: `results/races.csv`.

**Predictions:** races wrong and varying (race_opt might look right); critical 100–1000× slower; atomic 10–100×
slower; reduction correct and fast; float result depends on T.

| version | T=1 ns/elem | T=4 ns/elem | T=8 ns/elem | correct (T=4/8) | race results |
|---|---|---|---|---|---|
| serial | 0.19 | – | – | 5/5 | |
| race_opt | 0.36 | 0.10 | 0.11 | **0/5** | ≈ 499.5 M (= ¼) / 249.75 M (= ⅛) |
| race_mem | 0.41 | 0.26 | 0.75 | **0/5** | 520–537 M (~26 %) / 412–415 M (~21 %), all distinct |
| critical | 16.1 | **154** | 195 | 5/5 | |
| atomic | 4.9 | 12.1 | 11.6 | 5/5 | |
| local + atomic | 0.20 | 0.04 | 0.06 | 5/5 | |
| reduction | 0.19 | **0.04** | 0.04 | 5/5 | |

- **race_opt** returns *exactly* one thread's share. Because the race is undefined behaviour, the compiler kept
  `total` in a register per thread and stored it once at the end. The last store wins, so (T−1)/T of the work is
  lost. A race doesn't just lose "a few" updates: anything can happen.
- **race_mem** (every update a real load+store) keeps only 21–27 % of updates, different every run.
- **critical** = a lock per element: 16 ns uncontended, 154–195 ns contended, ~800–1000× slower than serial.
- **atomic** = one locked instruction: 4.9 ns uncontended, ~12 ns contended. 4 threads take *longer in total* than
  1 (48 vs 19 ms): the cache line holding `total` bounces between cores on every update.
- **Private accumulation + one combine** (by hand, or `reduction`) is correct and 4.8× faster than serial.

Float version (same values as float, reduction), double reference 2 398 000.132:

| | serial | T=1 | T=2 | T=4 | T=8 |
|---|---|---|---|---|---|
| error | −4.13 | −4.13 | +0.87 | −0.88 | +0.62 |

The result depends on T but repeats exactly for a given T (static schedule → fixed order). Parallel sums are *more*
accurate: smaller partial sums lose less precision (the idea behind pairwise summation).

**Predictions:** race wrong ✓, but race_opt did *not* look right (it lost ¾ systematically) ✗; critical ✓ (~800×);
atomic ✓ (~60×); reduction ✓; float depends on T ✓ (and more accurate ✗ unexpected).

---

## Experiment 2.4: False sharing (2026-12-25)

`false_sharing.cpp` (v2). Each thread increments its own counter 20 M times; counters are `stride` bytes apart in
one 64 B-aligned buffer; every counter is checked = 20 M. Raw: `results/false_sharing.csv`.

**Predictions:** packed counters on 4 cores 10–50× slower than padded; 64 B fixes it, 128 B maybe matters
(adjacent-line prefetch); SMT siblings barely affected (shared L1).

**v1 (plain `*c = *c + 1`, volatile) failed the prediction:** 2 cores same line 1.62 ns vs padded 1.63 ns (no
effect); 4 cores ~10 %; SMT siblings same line **2× slower** (3.1 vs 1.57 ns). Hypothesis: the store buffer hides
it, by forwarding each load from the thread's own previous store and committing queued stores in batches whenever
it owns the line.

**v2: added atomic increments (`lock inc`, must own the line to execute):**

| ATOMIC, ns/increment, stride → | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| 1 thread | 4.4 | 4.3 | 4.5 | 4.7 | 4.9 | 4.5 |
| 2 threads, same core | 8.4 | 8.3 | 8.5 | 8.9 | 8.6 | 8.5 |
| 2 threads, 2 cores | **17.7** | 18.3 | 17.9 | 4.6 | 4.8 | 4.6 |
| 4 threads, 4 cores | **46.8** | 46.3 | 28.2 | 5.4 | 4.9 | 4.8 |
| 8 threads, 4 cores | **96.9** | 100.8 | 57.4 | 10.5 | 10.5 | 10.2 |

| PLAIN (v2 build), stride → | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| 1 thread | 0.26 | 0.26 | 0.28 | 0.25 | 0.25 | 0.23 |
| 2 threads, same core | 3.6 | 3.7 | 4.7 | 1.7 | 1.7 | 1.7 |
| 2 threads, 2 cores | 1.46 | 1.58 | 1.57 | 1.43* | 0.66 | 0.90* |
| 4 threads, 4 cores | **2.01** | 2.01 | 1.94 | 0.61 | **0.30** | 0.29 |
| 8 threads, 4 cores | 5.75 | 2.43 | 2.32 | 2.00 | 1.92 | 1.92 |

- **Atomics show classic false sharing:** 4× (2 cores), 10.6× (4 cores), 22× (8 threads) for counters in one line.
  64 B spacing removes it. Stride 32 halves it (2 counters per line instead of 4).
- **SMT siblings on one core:** 8.4 ns whatever the stride. No line bouncing (shared L1); the two threads just
  share one core's atomic throughput.
- **The 128 B effect is real:** plain, 4 threads: 0.61 ns at 64 B vs 0.30 ns at 128 B (the adjacent-line
  prefetcher pairs lines).
- **The plain loop got 6× faster in the v2 build** (1.6 → 0.26 ns, about 1 cycle per dependent load→inc→store
  through memory). Asm: `mov rcx,[rax] / inc rcx / mov [rax],rcx`. About 1 cycle is faster than normal store
  forwarding (4–5 cycles), consistent with memory renaming. v1's asm wasn't kept, so the cause of v1's 1.6 ns is
  **unverified**. With the faster loop, plain false sharing becomes visible (6.7× at 4 threads).

**Predictions:** 10–50× ✓ only with atomics (and with a fast enough plain loop); 64 B fix ✓; 128 B ✓; SMT siblings
"barely affected" ✗ (shared-line SMT costs 2× for plain stores, and atomics halve throughput regardless).

---

## Experiment 2.5: Loop scheduling (2026-12-25)

`scheduling.cpp`. Raw: `results/scheduling.csv`.

**Predictions:** on Mandelbrot, dynamic/guided 1.5–2× faster than static; dynamic fixes the T=6 placement imbalance;
on uniform cheap work, dynamic,1 slower than static (a contended atomic per grab).

Mandelbrot 2048×1024, max 2000 iterations. Serial 2836 ms. Row cost 6 896 … 2 884 864 iterations (418×); the image
quarters hold 9 % / 41 % / 42 % / 9 % of the work. Checksum identical for every schedule.

| schedule | T=4 speedup | imbalance (max/mean busy) | T=6 | T=8 (4 cores + SMT) |
|---|---|---|---|---|
| static | 2.29 | 1.66 | 3.05 | 3.41 |
| static,1 | 3.51 | 1.03 | 4.77 | 5.16 |
| dynamic,1 | **3.73** | **1.00** | **5.30** | **6.69** |
| dynamic,16 | 3.68 | 1.00 | 5.29 | 6.34 |
| guided | 3.09 | 1.20 | 4.34 | 5.45 |

- **static** gives 4 contiguous blocks, and the two middle ones hold 83 % of the work. Imbalance 1.66 → 2.29×.
- **dynamic** balances to 1.00 and fixes the unequal-hardware case at T=6 too (5.3× vs 3.05×).
- **SMT wins big here** (6.69× on 4 cores). Each pixel is a dependent scalar FP chain (latency-bound, like the
  1-chain FMA in 1.3), so a second thread fills idle units. Compare the 8-chain poly in 2.2, where SMT gained ~0.
- **static,1** (round-robin) is a cheap fix that spreads heavy rows across threads.
- **guided** starts with big chunks (~remaining/T), which swallow the heavy middle rows.

Uniform cheap work, 1 M items, T=4:

| schedule | static | static,1 | dynamic,1 | dynamic,16 | guided |
|---|---|---|---|---|---|
| ns/item | **0.016** | 0.22 | **10.6** | 1.2 | 0.055 |

- dynamic,1 = one contended atomic per item (~10.6 ns, matching 2.3's ~12 ns atomic): 660× slower.
- static,1 interleaves *elements*: neighbours belong to different threads, so no SIMD and false sharing (2.4).

**Predictions:** dynamic better ✓ (1.6× at T=4, 2× at T=8); fixes T=6 ✓; dynamic,1 overhead ✓ (much larger than
expected: 660×); guided "as good as dynamic" ✗.

---

## Module 2 summary and checkpoint

What was covered: fork-join, static partitioning, pinning and placement, shared vs private resources, superlinear
speedup, DRAM saturation, Amdahl, fork-join overhead and break-even size, OS noise with all hardware threads busy,
data races (and UB), critical / atomic / reduction costs, float reduction order, false sharing (plain vs atomic,
64 vs 128 B), loop scheduling.

**Not done (optional, later):** OpenMP tasks and `/openmp:llvm` (OpenMP 3+ features), `OMP_PLACES`/`OMP_PROC_BIND`
instead of manual pinning, battery-power runs.

**Checkpoint questions (answer in your own words):**
1. Why did AXPY at 128 KB run 7× faster on 4 threads, but AXPY at 512 MB only 1.2× faster?
2. Why were 6 threads slower than 4 in 2.1/2.2, and which schedule fixed it in 2.5?
3. The racy sum returned exactly ¼ of the right answer with 4 threads. Explain the mechanism.
4. Order these by cost per update and explain: reduction, atomic, critical, racy-but-wrong.
5. Why did false sharing appear for atomics but (in v1) not for plain stores?
6. When does SMT help (Mandelbrot: 6.7× on 4 cores) and when doesn't it (poly: ~0)?
7. Using Amdahl, what is the maximum speedup on any machine if 20 % of a program is serial?
