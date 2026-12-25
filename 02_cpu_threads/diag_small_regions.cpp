// ====================================================================
// Module 2 -- Diagnostic for the 2.1 anomaly (2026-12-25)
//
// Symptom: after background apps were closed, bandwidth_threads showed
// ~0.1 GB/s (1000x too slow) for the SMALLEST size with 8 threads,
// reproducibly. Larger sizes and fewer threads were fine.
//
// This program times individual parallel-region calls of a tiny AXPY
// (4096 floats, 512 per thread) under four set-ups, to find which
// ingredient causes the slow calls:
//   A  8 threads, re-pinned inside EVERY region  (what 2.1 does)
//   B  8 threads, pinned ONCE, then never touched
//   C  8 threads, never pinned
//   D  4 threads, re-pinned every region
//   E  8 threads, topo::pin_cached every region (the fix)
// Reports min / median / p90 / max per-call time in microseconds.
// ====================================================================

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

static float g_x[4096], g_y[4096];

static void axpy_chunk(int t, int T)
{
    const int per = 4096 / T;
    for (int i = t * per; i < (t + 1) * per; ++i) g_y[i] = 2.0f * g_x[i] + g_y[i];
}

enum Mode { REPIN, PIN_ONCE, NO_PIN, PIN_CACHED };

static void report(const char* label, int T, Mode mode)
{
    if (mode == PIN_ONCE)
    {
        #pragma omp parallel num_threads(T)
        topo::pin(topo::cpu_for(omp_get_thread_num(), topo::Placement::Spread));
    }
    if (mode == NO_PIN)
    {
        #pragma omp parallel num_threads(T)
        topo::unpin();
    }

    std::vector<double> us;
    for (int call = 0; call < 2000; ++call)
    {
        auto t0 = benchmark::Clock::now();
        #pragma omp parallel num_threads(T)
        {
            const int t = omp_get_thread_num();
            if (mode == REPIN) topo::pin(topo::cpu_for(t, topo::Placement::Spread));
            if (mode == PIN_CACHED) topo::pin_cached(topo::cpu_for(t, topo::Placement::Spread));
            axpy_chunk(t, T);
        }
        us.push_back(benchmark::seconds_since(t0) * 1e6);
    }
    std::sort(us.begin(), us.end());
    const auto n = us.size();
    std::printf("%-38s min %8.2f  median %8.2f  p90 %8.2f  max %9.1f us\n", label,
                us[0], us[n / 2], us[n * 9 / 10], us[n - 1]);
}

int main()
{
    for (int i = 0; i < 4096; ++i) { g_x[i] = 1.0f; g_y[i] = 0.0f; }
    for (int rep = 0; rep < 2; ++rep)
    {
        std::printf("-- round %d --\n", rep + 1);
        report("A  8 threads, re-pin every region", 8, REPIN);
        report("B  8 threads, pin once", 8, PIN_ONCE);
        report("C  8 threads, no pinning", 8, NO_PIN);
        report("D  4 threads, re-pin every region", 4, REPIN);
        report("E  8 threads, pin_cached every region", 8, PIN_CACHED);
    }
    benchmark::keep(g_y[100]);
    return 0;
}
