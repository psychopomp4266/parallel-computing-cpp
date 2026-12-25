# Machine profile (measured)

Measured 2026-12-17/18, plugged in (AC), Windows "Balanced" power plan, ~30 % background CPU load
(browser, editor). Re-measure when any of these change.

## CPU: Intel i7-11370H (Tiger Lake, 4 cores / 8 threads)

| Quantity | Measured | How |
|---|---|---|
| Clock, 1 core, full AVX2 load | **4.26 GHz** | Windows `% Processor Performance` × 3.30 GHz base, during `peak_flops burn 12` |
| Clock, 1 core, light load | 4.63 GHz | same, `burn 1` |
| Dependent FMA latency | **≈ 5 cycles** (0.917 G FMA/s at 4.63 GHz) | `burn 1` |
| Peak FP32, 1 core | **136 GFLOP/s** = 31.5 FLOP/cycle (theory 32) | `peak_flops` Part A/B, ≥ 10 AVX2 or ≥ 8 AVX-512 chains |
| Peak FP32, 4 cores | **≈ 470–530 GFLOP/s** (3.7× one core) | Part C/D |
| AVX-512 vs AVX2 peak | equal (one 512-bit FMA unit = two 256-bit units) | Part B |
| SMT benefit | 2× when one thread can't fill the units, ≈ 0 when it can | Part D |
| L1 / L2 / L3 / DRAM AXPY bandwidth, 1 core | ~300 / ~175 / 100→50 / **~32 GB/s** | `axpy_size_sweep` |
| DRAM theoretical | 51.2 GB/s (2 × DDR4-3200) | spec |
| **DRAM achievable, all cores** | **~44–50 GB/s read-only, ~35–40 GB/s read+write**; saturated by 2 threads | `bandwidth_threads` (2.1) |
| L1/L2 aggregate, 4 cores | up to ~1.2 TB/s (axpy, 32 KB per core) | `bandwidth_threads` |
| Dependent float sum (no SIMD) | ~3 GB/s | `dce_demo` |

**CPU roofline (FP32):** single core 136 GFLOP/s ÷ 32 GB/s → ridge ≈ **4 FLOP/byte**;
all cores ≈ 500 GFLOP/s ÷ ~40 GB/s (measured, 2.1) → ridge ≈ **12 FLOP/byte**.
AXPY intensity = 2 FLOP / 12 B ≈ 0.17 → deeply memory-bound.

## GPU: RTX 3050 Laptop (GA107, sm_86)

Not measured yet (Module 5). Spec-sheet values are in PLAN.md §1.
