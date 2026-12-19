// ====================================================================
// Module 1 -- Peak FLOP/s microbenchmark: "what is the compute ceiling?"
//
// The roofline needs two numbers: memory bandwidth (axpy_size_sweep)
// and peak compute (this file). Peak compute is
//
//      FLOP/s = cores x FMA-units x lanes x 2 (mul+add) x clock
//
// but each factor is only reachable under conditions, and this program
// measures them one at a time:
//
//  Part A  Latency vs throughput (instruction-level parallelism)
//          An FMA result is ready ~4 cycles after it starts (latency),
//          but a new FMA can start every cycle on each FMA unit
//          (throughput). One dependent chain waits for itself:
//              acc = acc*m + a;  acc = acc*m + a;  ...
//          C independent chains (acc0, acc1, ...) can overlap. Needed:
//              C >= latency x units = 4 x 2 = 8   (expected)
//          Too many chains run out of the 16 ymm registers and spill
//          to the stack (confirmed in build\peak_flops.asm).
//
//  Part B  SIMD width: scalar (1 lane), SSE (4), AVX2 (8), AVX-512 (16).
//          Prediction: on this client chip the two 256-bit FMA units
//          act as ONE 512-bit unit for AVX-512, so AVX-512 FLOP/cycle
//          equals AVX2's (32).
//
//  Part C  Cores: 1, 2, 4, 8 threads, each pinned to a chosen core.
//          Prediction: power limits lower the clock as more cores work.
//
//  Part D  SMT (2 hardware threads per core). Two threads on the SAME
//          core vs on DIFFERENT cores, with too few chains (2) and with
//          enough chains (8).
//
//  Clock:  The CPU changes its clock constantly (turbo, power limits).
//          A dependent AVX2 FMA chain runs at exactly 1 FMA per 4 cycles
//          (Willow Cove FMA latency), so
//              clock = (chain FMAs per second) x 4.
//          It is measured right before each result, on the same number
//          of threads. A light 1-chain load draws less power than the
//          full benchmark, so this slightly OVER-estimates the clock
//          under heavy load. FLOP/cycle values are therefore estimates.
//
//  v1 -> v2: v1 measured the clock only once at start (3.68 GHz) while
//          turbo was still ramping (4.10 GHz at the end), giving an
//          impossible 36.5 FLOP/cycle; it also ran Part A in one order
//          only, and left thread placement to Windows. See LEARNING_LOG.
//
// Build:  build.bat   (/O2 /arch:AVX2 /openmp; AVX-512 via intrinsics)
// Output: console + ..\results\peak_flops.csv
// ====================================================================

#include <immintrin.h>
#include <intrin.h>      // __cpuidex
#include <omp.h>
#include <windows.h>     // affinity + topology

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../common/bench.h"

// --------------------------------------------------------------------
// One "ISA" description per SIMD width; the kernel is a template.
// --------------------------------------------------------------------

struct Scalar
{
    using V = __m128;
    static constexpr int lanes = 1;
    static V set(float f) { return _mm_set_ss(f); }
    static V fma(V a, V b, V c) { return _mm_fmadd_ss(a, b, c); }  // lane 0 only
    static float first(V v) { return _mm_cvtss_f32(v); }
};

struct Sse
{
    using V = __m128;
    static constexpr int lanes = 4;
    static V set(float f) { return _mm_set1_ps(f); }
    static V fma(V a, V b, V c) { return _mm_fmadd_ps(a, b, c); }
    static float first(V v) { return _mm_cvtss_f32(v); }
};

struct Avx2
{
    using V = __m256;
    static constexpr int lanes = 8;
    static V set(float f) { return _mm256_set1_ps(f); }
    static V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
    static float first(V v) { return _mm256_cvtss_f32(v); }
};

struct Avx512
{
    using V = __m512;
    static constexpr int lanes = 16;
    static V set(float f) { return _mm512_set1_ps(f); }
    static V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    static float first(V v) { return _mm512_cvtss_f32(v); }
};

// Read through volatile so the compiler can't precompute the loop.
// acc = acc*m + a converges to a/(1-m) = 1.0: no overflow, no denormals
// (denormal numbers are slow on many CPUs and would distort timing).
static volatile float g_mul = 0.999999f;
static volatile float g_add = 0.000001f;

// C independent FMA chains, `iters` steps each.
// FLOPs = iters * C * lanes * 2.
template <class I, int C>
static float fma_chains(long long iters)
{
    using V = typename I::V;
    const V m = I::set(g_mul);
    const V a = I::set(g_add);

    V acc[C];
    for (int c = 0; c < C; ++c)
    {
        acc[c] = I::set(1.0f + 0.001f * c);
    }

    for (long long i = 0; i < iters; ++i)
    {
        for (int c = 0; c < C; ++c)       // fixed C -> fully unrolled
        {
            acc[c] = I::fma(acc[c], m, a);
        }
    }

    float s = 0.0f;
    for (int c = 0; c < C; ++c)
    {
        s += I::first(acc[c]);
    }
    return s;   // returned and kept, so the loop can't be deleted
}

// A kernel plus what one iteration of it is worth.
struct Kernel
{
    std::string name;
    int chains;
    int lanes;
    float (*fn)(long long);
};

template <class I, int C>
static Kernel K(const char* isa)
{
    return { isa, C, I::lanes, &fma_chains<I, C> };
}

// --------------------------------------------------------------------
// Topology and thread placement
// --------------------------------------------------------------------

// One entry per physical core: the logical CPUs (SMT siblings) on it.
static std::vector<std::vector<int>> g_cores;

static void read_topology()
{
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(
        len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    GetLogicalProcessorInformation(info.data(), &len);

    for (auto& e : info)
    {
        if (e.Relationship != RelationProcessorCore) continue;
        std::vector<int> cpus;
        for (int b = 0; b < 64; ++b)
        {
            if (e.ProcessorMask & (ULONG_PTR(1) << b)) cpus.push_back(b);
        }
        g_cores.push_back(cpus);
    }
}

// Where each OpenMP thread should run.
//   Spread:  thread k -> core k (first sibling); threads 4..7 -> second
//            siblings. Up to 4 threads therefore never share a core.
//   Pack:    fill both siblings of core 0, then core 1, ...
enum class Placement { Spread, Pack };

static int cpu_for(int thread, Placement p)
{
    const int ncores = static_cast<int>(g_cores.size());
    if (p == Placement::Spread)
    {
        const auto& core = g_cores[thread % ncores];
        return core[(thread / ncores) % core.size()];
    }
    const auto& core = g_cores[(thread / 2) % ncores];
    return core[thread % core.size()];
}

static void pin_current_thread(int cpu)
{
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
}

static void unpin_current_thread()
{
    DWORD_PTR proc = 0, sys = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys);
    SetThreadAffinityMask(GetCurrentThread(), proc);
}

// Run fn(iters) on `threads` threads, each pinned per `p`.
static void run_parallel(const Kernel& k, long long iters, int threads, Placement p)
{
    #pragma omp parallel num_threads(threads)
    {
        pin_current_thread(cpu_for(omp_get_thread_num(), p));
        benchmark::keep(k.fn(iters));
    }
}

// --------------------------------------------------------------------
// Measurement
// --------------------------------------------------------------------

static long long calibrate(const Kernel& k, double target)
{
    long long iters = 1 << 16;
    for (;;)
    {
        auto t0 = benchmark::Clock::now();
        benchmark::keep(k.fn(iters));
        const double t = benchmark::seconds_since(t0);
        if (t > target / 4) return static_cast<long long>(iters * target / t);
        iters *= 4;
    }
}

static double time_once(const Kernel& k, long long iters, int threads, Placement p)
{
    auto t0 = benchmark::Clock::now();
    run_parallel(k, iters, threads, p);
    return benchmark::seconds_since(t0);
}

static const Kernel g_clock_kernel = K<Avx2, 1>("avx2");
static long long g_clock_iters = 0;

static std::ofstream g_csv;

// PAIRED measurement (v3). The clock on this laptop moves within tens of
// milliseconds (Balanced power plan + ~30 % background load), so a clock
// measured "before" the kernel doesn't describe the kernel's run. Instead,
// alternate short slices:  [clock probe ~3 ms][kernel ~3 ms] x kPairs
// and compute FLOP/cycle inside each pair, from two measurements taken
// milliseconds apart. Report medians over the pairs.
static constexpr int kPairs = 21;

static void measure(const char* part, const Kernel& k, int threads,
                    Placement p, const char* pname)
{
    const long long iters = calibrate(k, 0.003);
    const long long citers = g_clock_iters;
    run_parallel(k, iters, threads, p);              // warm this config

    std::vector<double> clocks, gflops_v, ratio_v;
    for (int i = 0; i < kPairs; ++i)
    {
        const double sc = time_once(g_clock_kernel, citers, threads, p);
        const double sk = time_once(k, iters, threads, p);
        const double clock = double(citers) * 4.0 / sc / 1e9;          // GHz
        const double gf = double(iters) * k.chains * k.lanes * 2.0 * threads / sk / 1e9;
        clocks.push_back(clock);
        gflops_v.push_back(gf);
        ratio_v.push_back(gf / clock);       // FLOP per cycle, all threads
    }
    const double clock  = benchmark::analyze(clocks).median;
    const double gflops = benchmark::analyze(gflops_v).median;
    const double ratio  = benchmark::analyze(ratio_v).median;
    const double s = 0.0;   // per-call time no longer meaningful; kept in CSV as 0

    // Physical cores actually in use under this placement.
    std::vector<int> used;
    for (int t = 0; t < threads; ++t)
    {
        const int cpu = cpu_for(t, p);
        for (int c = 0; c < (int)g_cores.size(); ++c)
        {
            if (std::find(g_cores[c].begin(), g_cores[c].end(), cpu) != g_cores[c].end()
                && std::find(used.begin(), used.end(), c) == used.end())
            {
                used.push_back(c);
            }
        }
    }
    const int ncores = static_cast<int>(used.size());
    const double per_cycle = ratio / ncores;

    std::printf("  %-7s chains=%-3d threads=%d (%s, %d core%s)  clock %.2f GHz  "
                "%7.1f GFLOP/s  %5.1f FLOP/cycle/core\n",
                k.name.c_str(), k.chains, threads, pname, ncores,
                ncores == 1 ? "" : "s", clock, gflops, per_cycle);
    g_csv << part << ',' << k.name << ',' << k.chains << ',' << threads << ','
          << pname << ',' << ncores << ',' << clock << ',' << s << ','
          << gflops << ',' << per_cycle << '\n';
}

static bool cpu_has_avx512f()
{
    int r[4];
    __cpuidex(r, 7, 0);
    return (r[1] >> 16) & 1;     // CPUID.(EAX=7,ECX=0):EBX bit 16
}

// --------------------------------------------------------------------

// "burn" mode: a steady single-thread load for an outside tool to watch.
//   peak_flops.exe burn <chains: 1 or 12> <seconds>
// Prints GFLOP/s every second. Pinned to logical CPU 2 (core 1), away
// from CPU 0 where Windows handles most interrupts.
static int burn(int chains, int seconds)
{
    const Kernel k = chains == 1 ? K<Avx2, 1>("avx2") : K<Avx2, 12>("avx2");
    pin_current_thread(2);
    const long long it = calibrate(k, 0.05);
    auto start = benchmark::Clock::now();
    for (int s = 0; s < seconds; ++s)
    {
        long long n = 0;
        auto t0 = benchmark::Clock::now();
        while (benchmark::seconds_since(t0) < 1.0) { benchmark::keep(k.fn(it)); ++n; }
        const double t = benchmark::seconds_since(t0);
        const double gf = double(n) * it * k.chains * k.lanes * 2.0 / t / 1e9;
        std::printf("t=%5.1fs  chains=%d  %7.1f GFLOP/s  (%.3f G FMA-instr/s)\n",
                    benchmark::seconds_since(start), k.chains, gf, gf / 16.0);
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc == 4 && std::string(argv[1]) == "burn")
    {
        return burn(std::atoi(argv[2]), std::atoi(argv[3]));
    }

    read_topology();
    std::printf("Topology: %zu physical cores:", g_cores.size());
    for (auto& c : g_cores)
    {
        std::printf(" {");
        for (size_t i = 0; i < c.size(); ++i) std::printf(i ? ",%d" : "%d", c[i]);
        std::printf("}");
    }
    const bool avx512 = cpu_has_avx512f();
    std::printf("\nAVX-512F supported: %s\n", avx512 ? "yes" : "no");

    g_csv.open("../results/peak_flops.csv");
    g_csv << "part,isa,chains,threads,placement,cores_used,clock_GHz,median_s_unused,"
             "GFLOPs,FLOP_per_cycle_per_core\n";

    // Warm-up: keep one core busy ~2 s so turbo reaches a steady state
    // before anything is measured (v1 skipped this).
    {
        const Kernel w = K<Avx2, 8>("avx2");
        const long long it = calibrate(w, 0.1);
        auto t0 = benchmark::Clock::now();
        while (benchmark::seconds_since(t0) < 2.0) benchmark::keep(w.fn(it));
    }
    g_clock_iters = calibrate(g_clock_kernel, 0.003);

    const Placement S = Placement::Spread;
    const Placement P = Placement::Pack;

    // ---- Part A: chains, swept forward then backward ----
    std::printf("\nPart A: independent chains (AVX2, 1 thread), forward then backward\n");
    std::vector<Kernel> a = {
        K<Avx2, 1>("avx2"), K<Avx2, 2>("avx2"), K<Avx2, 4>("avx2"),
        K<Avx2, 6>("avx2"), K<Avx2, 8>("avx2"), K<Avx2, 10>("avx2"),
        K<Avx2, 12>("avx2"), K<Avx2, 16>("avx2"), K<Avx2, 24>("avx2"),
    };
    for (auto& k : a) measure("A_fwd", k, 1, S, "spread");
    std::printf("  -- backward --\n");
    for (auto it = a.rbegin(); it != a.rend(); ++it) measure("A_bwd", *it, 1, S, "spread");

    // ---- Part B: SIMD width ----
    std::printf("\nPart B: SIMD width (1 thread)\n");
    measure("B", K<Scalar, 8>("scalar"), 1, S, "spread");
    measure("B", K<Sse, 8>("sse"), 1, S, "spread");
    measure("B", K<Avx2, 8>("avx2"), 1, S, "spread");
    measure("B", K<Avx2, 12>("avx2"), 1, S, "spread");
    if (avx512)
    {
        measure("B", K<Avx512, 4>("avx512"), 1, S, "spread");
        measure("B", K<Avx512, 8>("avx512"), 1, S, "spread");
        measure("B", K<Avx512, 16>("avx512"), 1, S, "spread");
    }

    // ---- Part C: cores (spread placement, one thread per core) ----
    std::printf("\nPart C: cores (AVX2, 10 chains, one thread per core)\n");
    for (int t : {1, 2, 3, 4}) measure("C", K<Avx2, 10>("avx2"), t, S, "spread");
    if (avx512)
    {
        for (int t : {1, 4}) measure("C", K<Avx512, 8>("avx512"), t, S, "spread");
    }

    // ---- Part D: SMT ----
    std::printf("\nPart D: SMT -- 2 threads on one core (pack) vs two cores (spread)\n");
    for (auto& k : {K<Avx2, 2>("avx2"), K<Avx2, 4>("avx2"), K<Avx2, 10>("avx2")})
    {
        measure("D", k, 1, S, "spread");
        measure("D", k, 2, P, "pack");
        measure("D", k, 2, S, "spread");
    }
    std::printf("  all 8 hardware threads vs 4:\n");
    for (auto& k : {K<Avx2, 2>("avx2"), K<Avx2, 10>("avx2")})
    {
        measure("D", k, 4, S, "spread");
        measure("D", k, 8, S, "spread");
    }

    unpin_current_thread();
    return 0;
}
