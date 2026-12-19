# Module 1: Measurement & the roofline (lab record)

Machine state for every result below: plugged in (AC), 100 % charge, RAM 2 × 8 GB DDR4-3200
(theoretical peak 2 channels × 3200 MT/s × 8 B = **51.2 GB/s**), MSVC 19.52.37032 x64.
(VS has updated since Chat 1, which recorded 19.51. Record the version every time.)

---

## Experiment 1.1: Do compiler flags matter? (2026-12-17)

Same source (`axpy_test/axpy_serial.cpp`, Experiment 7/8 code: N = 10 M, 2 warm-up, 50 runs), built 4 ways.
Two complete runs per build:

| Build | Median per pass | ≈ GB/s (12 B/elem) |
|---|---|---|
| `/Od` | 53–56 ms | 2.2 |
| original `axpy_serial.exe` (flags unrecorded) | 5.7–6.6 ms | 18–21 |
| `/O2` (SSE2 default) | 4.9–5.1 ms | 24 |
| `/O2 /arch:AVX2` | 4.2–4.5 ms | 28 |
| `/O2 /arch:AVX512` | 5.8–6.1 ms | 20 |

`/O2 /Qvec-report:2` reports `axpy_serial.cpp(404) : loop vectorized`. Line 404 is the timed AXPY loop.

**What it means**
- The original exe was optimised. `/Od` is 10× slower: every variable goes through memory and there is no SIMD,
  so it is limited by **instruction count**, not memory. The same source hits a different limit depending on flags.
- Vector width 4 → 8 → 16 floats changes speed by only −20 % … +15 %. AXPY is **memory-bound**: the core mostly waits
  for data, so faster arithmetic barely matters.
- Repeating the same build gave medians that differed by up to 15 % (5.7 vs 6.6 ms). Differences smaller than the
  run-to-run spread are not real. Always run more than once.

---

## Experiment 1.2: Size sweep: see the cache hierarchy (2026-12-17)

`axpy_size_sweep.cpp`, built by `build.bat` (`/O2 /arch:AVX2 /W4`). N from 1 K to 64 M floats in √2 steps;
working set = 2 arrays × 4 B × N; 3 warm-up + 15 samples per point, each sample ≥ 5 ms (small N repeated `inner`
times, because the ~100 ns timer can't time a 1 µs kernel). Correctness is checked at every N before timing.
Raw data: `results/axpy_size_sweep.csv`.

GB/s below = bytes the *program asks for* / median time (AXPY 12 B/elem, copy 8 B/elem):

| Working set | Level | axpy | axpy_nt | copy | copy_nt |
|---|---|---|---|---|---|
| 8–45 KB | L1 (48 KB) | 270–320 | ~40 | 310–430 | 63–81 |
| 64 KB–1 MB | L2 (1.25 MB) | ~175 | ~40 | ~120 | 50–77 |
| 1.4–8 MB | L3 (12 MB) | 106 → 69 | ~35 | ~60 | ~65 |
| 11–16 MB | L3 edge | 51 → 40 | ~35–40 | ~55–60 | ~55–63 |
| ≥ 23 MB | DRAM | **~30–33** | ~32–34 | ~32 | ~32 |

**What it means**
1. **The cache hierarchy is visible.** AXPY drops in clear steps at the L1 → L2 boundary (between 45 and 64 KB) and
   L2 → L3 (between 1.0 and 1.4 MB). The L3 → DRAM step is gradual from ~8 MB, because L3 is shared with the other
   cores and the OS, so this program never gets the full 12 MB.
2. **"AXPY bandwidth" is not one number.** The same kernel runs at ~300 GB/s in L1 and ~32 GB/s from DRAM, a 10× range.
   Your old N = 10 M (80 MB) measurement was the DRAM case.
3. **One core gets ~32 GB/s from DRAM, about 63 % of the 51.2 GB/s peak.** A single core can only have a limited
   number of cache misses in flight. By Little's law, bandwidth = bytes in flight / latency, so one core can't fill
   the memory bus. **Prediction for Module 2:** more threads raise AXPY bandwidth at large N toward ~45–50 GB/s,
   then it flattens. In L1/L2 it should scale almost linearly per *core*, because each core has its own L1/L2.
4. **In L2, axpy and copy process elements at the same rate** (175/12 ≈ 120/8 ≈ 15 G elements/s). Both move 3 cache
   lines per 16 elements: axpy reads x, reads y and writes y back; copy reads x, *reads z for ownership* and writes z
   back. This is the hidden read showing up in the L2 numbers.
5. **Streaming stores are terrible for data that fits in cache** (axpy_nt ~40 GB/s even in L1): they send every
   write out to DRAM. At DRAM sizes they are about the same as normal stores.
6. **Prediction failed: copy_nt did *not* beat copy at DRAM sizes** (expected ~1.5×, because copy's real traffic is
   12 B instead of 8 B). Two candidate explanations:
   - (a) both are capped by the single-core limit in point 3, not by DRAM;
   - (b) the CPU recognises full-line overwrites and skips the read (newer Intel cores can do this).

   **Test that tells them apart (Module 2):** repeat with 4 threads. If (a), copy_nt pulls ahead once the threads
   saturate DRAM. If (b), copy and copy_nt stay equal.

**Corrections to PLAN.md made after this experiment:** (1) the original build *was* optimised; (2) AXPY really is
12 B/element, and the hidden read applies to write-only destinations.

---

## Experiment 1.3: Peak FLOP/s (2026-12-17/18)

`peak_flops.cpp` (3 versions; full story in `LEARNING_LOG.md` §1.3). Raw data: `results/peak_flops.csv`,
`results/peak_flops_run1.csv` (two runs, agree within 2 %).

- AVX2 chains 1→12: 14 → 136 GFLOP/s (linear up to ~8, saturating at 10–12); 16/24 chains spill registers → ~106.
- scalar 15.5, SSE 62, AVX2 136, AVX-512 136 GFLOP/s (1 core).
- 1/2/3/4 cores: 128 / 254 / 375 / 472 GFLOP/s.
- SMT: 2-chain kernel doubles with 2 threads on one core; 10-chain kernel gains ≈ nothing.
- Windows counter under 12-chain load: 4.26 GHz → 31.5 FLOP/cycle (limit 32). Dependent FMA ≈ 5 cycles.

## Experiment 1.4: Dead-code elimination (2026-12-18)

`dce_demo.cpp`, 100 M-float sum, `/O2` vs `/Od`:

| Version | /O2 | /Od |
|---|---|---|
| result unused | **0.000000 s** (loop deleted) | 0.33 s |
| `keep(result)` | 0.145 s (2.8 GB/s) | 0.27 s |
| result printed | 0.116 s (3.5 GB/s) | 0.25 s |

- An unused result lets the optimiser delete the work. The benchmark harness's `keep()` prevents that.
- Even when kept, the float sum runs at ~3 GB/s: one dependent add chain (no reordering allowed for floats, so no SIMD
  and no ILP). That's the same latency limit as the 1-chain FMA in 1.3, and Module 3 fixes it.
- The sum prints 16777216 = 2²⁴, not 10⁸: above 2²⁴, adding 1.0f to a float changes nothing.

## Still to do in Module 1
- [x] Peak-FLOP microbenchmark → `peak_flops.cpp`
- [x] Measured CPU roofline → `results/machine_profile.md`
- [x] Dead-code-elimination demo → `dce_demo.cpp`
- [ ] Battery vs AC run of the sweep (**you**: unplug, run `build\axpy_size_sweep.exe`, compare with the CSV)
- [x] ~~Move `axpy_serial.cpp` / `axpy_openmp.cpp` onto `common/bench.h`~~ Decision: keep them unchanged as the
  historical record of your first experiments; all new code uses `common/bench.h`.

## Checkpoint questions (answer in your own words below)
1. Why is `/Od` limited by instructions while `/O2` is limited by memory, for identical source?
2. Why did 16-wide AVX-512 not beat 8-wide AVX2 on AXPY at N = 10 M?
3. Given ~32 GB/s from DRAM, what is the fastest possible time for one AXPY pass at N = 10 M? Compare with your measurement.
4. Why do streaming stores hurt when the data fits in cache?
5. What is read-for-ownership, and why doesn't it cost AXPY anything extra?
