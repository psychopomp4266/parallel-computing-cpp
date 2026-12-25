// ====================================================================
// Module 2, Experiment 2.4 -- False sharing
//
// Each thread increments ITS OWN counter -- no variable is shared, so
// there is no race. But caches track 64-byte LINES, not variables. If
// two threads' counters live in the same line, each write by one core
// invalidates the line in the other core's cache (MESI coherence), and
// the line ping-pongs between cores.
//
// Counters are placed `stride` bytes apart in one array:
//   stride 8   -> all 8 counters in one 64 B line   (worst case)
//   stride 64  -> one counter per line              (the usual fix)
//   stride 128 -> one counter per line PAIR (Intel's spatial prefetcher
//                 fetches lines in 128 B pairs, which can cause
//                 "false sharing" across neighbouring lines)
// Placements: Spread (one thread per core) and Pack (2 threads on the
// two SMT siblings of one core, which share one L1 -> no ping-pong).
//
// Two increment styles:
//   plain   *c = *c + 1 through a volatile pointer (really reaches memory;
//           otherwise the compiler keeps it in a register, see 2.3)
//   atomic  _InterlockedIncrement64(c) = `lock inc`: must own the cache
//           line at the moment it executes, and drains the store buffer
//
// v2 (2026-12-25): v1 had only `plain`, and false sharing across cores
// cost ~nothing (1.62 vs 1.63 ns). Hypothesis: the store buffer forwards
// each load from the thread's own previous store and commits queued
// stores in batches whenever it owns the line, so ping-pong is hidden.
// `atomic` can't be hidden that way -> tests the hypothesis.
//
// Build: build.bat      Output: console + ..\results\false_sharing.csv
// ====================================================================

#include <intrin.h>   // _InterlockedIncrement64
#include <malloc.h>
#include <omp.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

static const long long M = 20'000'000;    // increments per thread

// Returns ns per increment (per thread) for this configuration.
static double run(char* buf, int stride, int T, topo::Placement p, bool atomic)
{
    std::memset(buf, 0, 8 * 256);
    auto t0 = benchmark::Clock::now();
    #pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        topo::pin_cached(topo::cpu_for(t, p));
        volatile long long* c = reinterpret_cast<volatile long long*>(buf + t * stride);
        if (atomic)
        {
            for (long long i = 0; i < M; ++i) _InterlockedIncrement64(c);
        }
        else
        {
            for (long long i = 0; i < M; ++i) *c = *c + 1;
        }
    }
    const double s = benchmark::seconds_since(t0);
    // correctness: every counter must equal M
    for (int t = 0; t < T; ++t)
    {
        if (*reinterpret_cast<long long*>(buf + t * stride) != M)
        {
            std::fprintf(stderr, "counter %d wrong\n", t);
            std::exit(1);
        }
    }
    return s * 1e9 / M;
}

int main()
{
    // 64-byte aligned so stride 8 really puts counters in ONE line.
    char* buf = static_cast<char*>(_aligned_malloc(8 * 256, 64));

    std::ofstream csv("../results/false_sharing.csv");
    csv << "mode,stride_bytes,threads,placement,cores_used,ns_per_increment_median,ns_min\n";
    const int strides[] = {8, 16, 32, 64, 128, 256};

    struct Cfg { int T; topo::Placement p; const char* label; };
    const Cfg cfgs[] = {
        {1, topo::Placement::Spread, "1 thread"},
        {2, topo::Placement::Pack,   "2 threads, same core (SMT)"},
        {2, topo::Placement::Spread, "2 threads, 2 cores"},
        {4, topo::Placement::Spread, "4 threads, 4 cores"},
        {8, topo::Placement::Spread, "8 threads, 4 cores"},
    };
    for (bool atomic : {false, true})
    {
    std::printf("\n%s increments: ns per increment (median of 5)\n",
                atomic ? "ATOMIC (lock inc)" : "PLAIN (volatile load+store)");
    std::printf("%-26s", "stride (bytes) ->");
    for (int s : strides) std::printf("%8d", s);
    std::printf("\n");
    for (const auto& c : cfgs)
    {
        std::printf("%-26s", c.label);
        for (int s : strides)
        {
            std::vector<double> v;
            run(buf, s, c.T, c.p, atomic);                 // warm-up
            for (int r = 0; r < 5; ++r) v.push_back(run(buf, s, c.T, c.p, atomic));
            const auto st = benchmark::analyze(v);
            std::printf("%7.2f%c", st.median, benchmark::is_noisy(st.median, st.min) ? '*' : ' ');
            csv << (atomic ? "atomic" : "plain") << ',' << s << ',' << c.T << ',' << (c.p == topo::Placement::Pack ? "pack" : "spread")
                << ',' << topo::cores_used(c.T, c.p) << ',' << st.median << ',' << st.min << '\n';
        }
        std::printf("\n");
    }
    }
    _aligned_free(buf);
    return 0;
}
