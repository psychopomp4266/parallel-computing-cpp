// ====================================================================
// Module 2, Experiment 2.1 -- Memory bandwidth vs number of threads
//
// Question:  Module 1 found ONE core gets ~32 GB/s from DRAM (63 % of
//            the 51.2 GB/s peak). Do more threads get more? And does
//            the answer depend on where the data lives (L1/L2/L3/DRAM)?
//
// Predictions (written before running, see LEARNING_LOG 2.1):
//   - in L1/L2 (private per core): ~linear up to 4 threads, little
//     from 5..8 (SMT siblings share that core's L1/L2)
//   - DRAM: rises toward ~45-50 GB/s and flattens by 2-3 threads
//   - copy vs copy_nt at DRAM: if 1.2's tie came from a per-core limit,
//     copy_nt pulls ahead once DRAM saturates (copy really moves 12 B
//     per 8 B requested because of read-for-ownership)
//
// Kernels (bytes the program asks for, per element):
//   read     s += x[i]                4 B   (8 independent AVX2 sums)
//   axpy     y = a*x + y             12 B
//   copy     z = x                    8 B   (+4 B hidden RFO read)
//   copy_nt  z = x, streaming stores  8 B
//
// How the work is split: each thread gets ONE contiguous chunk of the
// arrays (static partitioning, chunk boundaries on 64-byte cache-line
// multiples) and is pinned to a core (common/topology.h, Spread).
// Each thread repeats its own chunk `inner` times inside one parallel
// region, so small sizes measure the caches, not the cost of starting
// threads (that cost is measured separately in Experiment 2.2).
//
// Build: build.bat     Output: console + ..\results\bandwidth_threads.csv
// ====================================================================

#include <immintrin.h>
#include <malloc.h>
#include <omp.h>

#include <cstdio>
#include <fstream>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

// ---------------- kernels on a range [b, e) ----------------

static float k_read(const float* __restrict x, std::size_t b, std::size_t e)
{
    // 8 independent accumulators: the dependent-add latency from
    // Module 1 (1.3/1.4) would otherwise cap this far below bandwidth.
    __m256 s[8];
    for (auto& v : s) v = _mm256_setzero_ps();
    std::size_t i = b;
    for (; i + 64 <= e; i += 64)
    {
        for (int k = 0; k < 8; ++k)
            s[k] = _mm256_add_ps(s[k], _mm256_load_ps(x + i + 8 * k));
    }
    __m256 t = _mm256_setzero_ps();
    for (auto& v : s) t = _mm256_add_ps(t, v);
    float out = _mm256_cvtss_f32(t);
    for (; i < e; ++i) out += x[i];
    return out;
}

static void k_axpy(float a, const float* __restrict x, float* __restrict y,
                   std::size_t b, std::size_t e)
{
    for (std::size_t i = b; i < e; ++i) y[i] = a * x[i] + y[i];
}

static void k_copy(const float* __restrict x, float* __restrict z,
                   std::size_t b, std::size_t e)
{
    for (std::size_t i = b; i < e; ++i) z[i] = x[i];
}

static void k_copy_nt(const float* __restrict x, float* __restrict z,
                      std::size_t b, std::size_t e)
{
    std::size_t i = b;
    for (; i + 8 <= e; i += 8) _mm256_stream_ps(z + i, _mm256_load_ps(x + i));
    for (; i < e; ++i) z[i] = x[i];
    _mm_sfence();
}

// ---------------- partitioning ----------------

// Thread t's chunk of [0, n): boundaries rounded to 16 floats (64 B), so
// no two threads ever write the same cache line (see false sharing, 2.4).
static void chunk(std::size_t n, int t, int T, std::size_t& b, std::size_t& e)
{
    const std::size_t per = (n / T + 15) / 16 * 16;
    b = std::min(n, per * t);
    e = (t == T - 1) ? n : std::min(n, per * (t + 1));
}

enum Kernel { READ, AXPY, COPY, COPY_NT, NKERNELS };
static const char* kName[NKERNELS] = {"read", "axpy", "copy", "copy_nt"};
static const double kBytes[NKERNELS] = {4.0, 12.0, 8.0, 8.0};
static const int kArrays[NKERNELS] = {1, 2, 2, 2};   // arrays touched

static float* g_x;
static float* g_y;
static float* g_z;

// One timed "call": every thread runs its chunk `inner` times.
static void run(Kernel k, std::size_t n, int T, int inner)
{
    #pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        topo::pin_cached(topo::cpu_for(t, topo::Placement::Spread));
        std::size_t b, e;
        chunk(n, t, T, b, e);
        float acc = 0.0f;
        for (int r = 0; r < inner; ++r)
        {
            switch (k)
            {
            case READ:    acc += k_read(g_x, b, e); break;
            case AXPY:    k_axpy(2.0f, g_x, g_y, b, e); break;
            case COPY:    k_copy(g_x, g_z, b, e); break;
            case COPY_NT: k_copy_nt(g_x, g_z, b, e); break;
            default: break;
            }
        }
        benchmark::keep(acc);
    }
}

// Fill with the same partition the kernels use ("first touch": the
// thread that first writes a page decides where it is placed. On this
// one-socket laptop that changes nothing, but on multi-socket servers it
// decides which socket's memory holds the data).
static void init(std::size_t n, int T)
{
    #pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        topo::pin_cached(topo::cpu_for(t, topo::Placement::Spread));
        std::size_t b, e;
        chunk(n, t, T, b, e);
        for (std::size_t i = b; i < e; ++i)
        {
            g_x[i] = static_cast<float>(i % 1000);
            g_y[i] = static_cast<float>((i * 7) % 1000);
            g_z[i] = 0.0f;
        }
    }
}

static bool verify(std::size_t n, int T)
{
    init(n, T);
    run(AXPY, n, T, 1);
    run(COPY, n, T, 1);
    for (std::size_t i = 0; i < n; ++i)
    {
        const float x = static_cast<float>(i % 1000);
        const float y = static_cast<float>((i * 7) % 1000);
        if (g_y[i] != 2.0f * x + y || g_z[i] != x)
        {
            std::fprintf(stderr, "mismatch N=%zu T=%d i=%zu\n", n, T, i);
            return false;
        }
    }
    return true;
}

int main()
{
    const std::size_t n_max = std::size_t(1) << 26;    // 64 M floats
    g_x = static_cast<float*>(_aligned_malloc(n_max * 4, 64));
    g_y = static_cast<float*>(_aligned_malloc(n_max * 4, 64));
    g_z = static_cast<float*>(_aligned_malloc(n_max * 4, 64));

    const std::vector<int> threads = {1, 2, 3, 4, 6, 8};
    std::vector<std::size_t> sizes;   // 16 K floats ... 64 M floats, x4
    for (std::size_t n = std::size_t(1) << 12; n <= n_max; n *= 4) sizes.push_back(n);

    std::ofstream csv("../results/bandwidth_threads.csv");
    csv << "kernel,N,working_set_bytes,threads,cores_used,inner,median_s,GBps_median,GBps_min\n";

    // results[k][size][thread]
    std::vector<std::vector<std::vector<double>>> res(
        NKERNELS, std::vector<std::vector<double>>(sizes.size(),
                                                   std::vector<double>(threads.size())));
    std::vector<std::vector<std::vector<bool>>> noisy(
        NKERNELS, std::vector<std::vector<bool>>(sizes.size(),
                                                 std::vector<bool>(threads.size())));

    for (std::size_t si = 0; si < sizes.size(); ++si)
    {
        const std::size_t n = sizes[si];
        for (std::size_t ti = 0; ti < threads.size(); ++ti)
        {
            const int T = threads[ti];
            if (!verify(n, T)) return 1;
            init(n, T);
            for (int k = 0; k < NKERNELS; ++k)
            {
                auto once = [&] { run(Kernel(k), n, T, 1); };
                const int inner = benchmark::calibrate_inner(once, 5e-3);
                auto f = [&] { run(Kernel(k), n, T, inner); };
                auto st = benchmark::analyze(benchmark::time_samples(f, 2, 11, 1));
                const double bytes = kBytes[k] * double(n) * inner;
                const double gb_med = bytes / st.median / 1e9;
                res[k][si][ti] = gb_med;
                noisy[k][si][ti] = benchmark::is_noisy(st.median, st.min);
                csv << kName[k] << ',' << n << ',' << kArrays[k] * 4.0 * n << ',' << T
                    << ',' << topo::cores_used(T, topo::Placement::Spread) << ','
                    << inner << ',' << st.median / inner << ',' << gb_med << ','
                    << bytes / st.min / 1e9 << '\n';
            }
        }
        std::printf(".");
        std::fflush(stdout);
    }
    std::printf("\n");

    std::printf("(* = noisy: median more than 2x slower than the fastest sample)\n");
    // Print one table per kernel: rows = size, columns = threads.
    for (int k = 0; k < NKERNELS; ++k)
    {
        std::printf("\n%s  (GB/s, median; bytes the program asks for: %.0f B/elem)\n",
                    kName[k], kBytes[k]);
        std::printf("%12s", "working set");
        for (int T : threads) std::printf("  T=%-6d", T);
        std::printf("\n");
        for (std::size_t si = 0; si < sizes.size(); ++si)
        {
            const double ws = kArrays[k] * 4.0 * double(sizes[si]);
            if (ws < 1024.0 * 1024) std::printf("%9.0f KB", ws / 1024);
            else std::printf("%9.0f MB", ws / 1024 / 1024);
            for (std::size_t ti = 0; ti < threads.size(); ++ti)
                std::printf("  %7.1f%c", res[k][si][ti], noisy[k][si][ti] ? '*' : ' ');
            std::printf("\n");
        }
    }

    _aligned_free(g_x);
    _aligned_free(g_y);
    _aligned_free(g_z);
    return 0;
}
