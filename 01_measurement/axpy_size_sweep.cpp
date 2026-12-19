// ====================================================================
// Module 1 -- AXPY size sweep:  "see your cache hierarchy"
//
// Question:  does AXPY run at one fixed speed, or does its speed depend
//            on how much data it touches?
//
// Method:    run y = a*x + y for N = 1 K ... 64 M floats and report
//            effective bandwidth for each N. Working set = 2 arrays *
//            4 bytes * N. When the working set outgrows a cache level,
//            the data has to come from the next, slower level, and
//            bandwidth should drop in a step.
//
//            Expected steps on the i7-11370H (per core):
//              L1d  48 KB   ->  N ~ 6 K
//              L2   1.25 MB ->  N ~ 160 K
//              L3   12 MB   ->  N ~ 1.5 M   (L3 is shared by all cores)
//              DRAM beyond that
//
// The hidden read (read-for-ownership, RFO):
//            A CPU cache works in whole 64-byte lines. To store into a
//            line that isn't in cache, a normal store must first READ
//            that line from memory, then modify it, then later write it
//            back. "Streaming" (non-temporal) stores skip the read and
//            write full lines straight to memory.
//
//   axpy     y = a*x + y   y is read anyway, so no extra read happens:
//            4 (x) + 4 (y in) + 4 (y out) = 12 B/elem real traffic.
//   axpy_nt  same maths, streaming stores. Still 12 B in DRAM, but it
//            no longer leaves y in the cache.
//   copy     z = x         program asks for 4 + 4 = 8 B, but the RFO
//            on z makes real DRAM traffic 4 + 4 + 4 = 12 B.
//   copy_nt  z = x         streaming stores: real traffic is 8 B.
//
// All four are reported with the bytes the *program* asks for (12, 12,
// 8, 8). Predict before running: at DRAM sizes, which kernels gain from
// streaming stores, and by roughly what factor? And in cache?
//
// Build:     see build.bat  (/O2 /arch:AVX2)
// Output:    console table + ..\results\axpy_size_sweep.csv
// ====================================================================

#include <immintrin.h>   // AVX2 intrinsics: _mm256_*
#include <malloc.h>      // _aligned_malloc / _aligned_free

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "../common/bench.h"

// --------------------------------------------------------------------
// Kernels
// --------------------------------------------------------------------

// Plain loop. The compiler vectorises it (check with /Qvec-report:2).
static void axpy_plain(std::size_t n, float a,
                       const float* __restrict x, float* __restrict y)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        y[i] = a * x[i] + y[i];
    }
}

// Same maths with AVX2 intrinsics and streaming stores.
// Requires y to be 32-byte aligned (we allocate 64-byte aligned).
static void axpy_stream(std::size_t n, float a,
                        const float* __restrict x, float* __restrict y)
{
    const __m256 va = _mm256_set1_ps(a);   // [a a a a a a a a]
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
    {
        __m256 vx = _mm256_load_ps(x + i);
        __m256 vy = _mm256_load_ps(y + i);
        // mul then add (not FMA) so results match axpy_plain bit-for-bit
        __m256 r  = _mm256_add_ps(_mm256_mul_ps(va, vx), vy);
        _mm256_stream_ps(y + i, r);        // bypass the cache
    }
    for (; i < n; ++i)                     // tail: fewer than 8 left
    {
        y[i] = a * x[i] + y[i];
    }
    _mm_sfence();  // make streaming stores visible before returning
}

static void copy_plain(std::size_t n,
                       const float* __restrict x, float* __restrict y)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        y[i] = x[i];
    }
}

static void copy_stream(std::size_t n,
                        const float* __restrict x, float* __restrict y)
{
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
    {
        _mm256_stream_ps(y + i, _mm256_load_ps(x + i));
    }
    for (; i < n; ++i)
    {
        y[i] = x[i];
    }
    _mm_sfence();
}

// --------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------

static float* alloc_floats(std::size_t n)
{
    // 64-byte alignment = one cache line; also satisfies AVX (32 B).
    void* p = _aligned_malloc(n * sizeof(float), 64);
    if (!p)
    {
        std::fprintf(stderr, "allocation of %zu floats failed\n", n);
        std::exit(1);
    }
    return static_cast<float*>(p);
}

static const char* level_for(double working_set_bytes)
{
    if (working_set_bytes <= 48.0 * 1024)          return "L1";
    if (working_set_bytes <= 1.25 * 1024 * 1024)   return "L2";
    if (working_set_bytes <= 12.0 * 1024 * 1024)   return "L3";
    return "DRAM";
}

// Integer-valued inputs keep every result exactly representable, so the
// correctness check can compare with == and mean it.
static void fill(std::size_t n, float* x, float* y)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = static_cast<float>(i % 1000);
        y[i] = static_cast<float>((i * 7) % 1000);
    }
}

static bool check_axpy(std::size_t n, float a, const float* y_result)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const float x = static_cast<float>(i % 1000);
        const float y = static_cast<float>((i * 7) % 1000);
        if (y_result[i] != a * x + y)
        {
            std::fprintf(stderr, "mismatch at %zu\n", i);
            return false;
        }
    }
    return true;
}

// --------------------------------------------------------------------
// Main
// --------------------------------------------------------------------

int main()
{
    const float alpha = 2.0f;
    const std::size_t n_max = std::size_t(1) << 26;  // 64 M floats
    const int warmup = 3;
    const int samples = 15;

    float* x = alloc_floats(n_max);
    float* y = alloc_floats(n_max);
    float* z = alloc_floats(n_max);   // destination for the copy tests

    // Sizes: powers of sqrt(2) from 1 K to 64 M -> 33 points.
    std::vector<std::size_t> sizes;
    for (double n = 1024; n <= double(n_max) * 1.0001; n *= std::sqrt(2.0))
    {
        std::size_t s = (static_cast<std::size_t>(n) + 7) / 8 * 8;
        sizes.push_back(s);
    }

    std::ofstream csv("../results/axpy_size_sweep.csv");
    csv << "kernel,N,working_set_bytes,level,inner,median_s,min_s,"
           "GBps_median,GBps_min,bytes_per_elem_model\n";

    std::printf("%10s %10s %5s | %9s %9s | %9s %9s   (GB/s, median)\n",
                "N", "set", "lvl", "axpy", "axpy_nt", "copy", "copy_nt");

    for (std::size_t n : sizes)
    {
        // ---- correctness, once per size, before any timing ----
        fill(n, x, y);
        axpy_plain(n, alpha, x, y);
        bool ok = check_axpy(n, alpha, y);
        fill(n, x, y);
        axpy_stream(n, alpha, x, y);
        ok = ok && check_axpy(n, alpha, y);
        if (!ok)
        {
            std::fprintf(stderr, "CORRECTNESS FAILED at N=%zu\n", n);
            return 1;
        }
        fill(n, x, y);

        // ---- timing ----
        // y keeps growing (y += 2x every call). That's fine for timing:
        // values stay far from float overflow and never become
        // denormal, so speed is unaffected.
        struct Case
        {
            const char* name;
            double bytes_per_elem;   // traffic the *program* asks for
            std::function<void()> f;
        };
        // (std::function adds one indirect call per kernel call; that
        //  is negligible next to even the 1 K-element kernel.)
        std::vector<Case> cases = {
            {"axpy",    12.0, [&] { axpy_plain (n, alpha, x, y); }},
            {"axpy_nt", 12.0, [&] { axpy_stream(n, alpha, x, y); }},
            {"copy",     8.0, [&] { copy_plain (n, x, z); }},
            {"copy_nt",  8.0, [&] { copy_stream(n, x, z); }},
        };

        const double set_bytes = 2.0 * sizeof(float) * double(n);
        double gbps[4];

        for (int c = 0; c < 4; ++c)
        {
            auto& k = cases[c];
            const int inner = benchmark::calibrate_inner(k.f, 5e-3);
            auto t = benchmark::time_samples(k.f, warmup, samples, inner);
            auto st = benchmark::analyze(t);

            const double bytes = k.bytes_per_elem * double(n);
            gbps[c] = bytes / st.median / 1e9;

            csv << k.name << ',' << n << ',' << set_bytes << ','
                << level_for(set_bytes) << ',' << inner << ','
                << st.median << ',' << st.min << ','
                << gbps[c] << ',' << bytes / st.min / 1e9 << ','
                << k.bytes_per_elem << '\n';
        }

        std::printf("%10zu %8.0fKB %5s | %9.1f %9.1f | %9.1f %9.1f\n",
                    n, set_bytes / 1024, level_for(set_bytes),
                    gbps[0], gbps[1], gbps[2], gbps[3]);
    }

    benchmark::keep(y[n_max / 2]);
    benchmark::keep(z[n_max / 2]);
    _aligned_free(x);
    _aligned_free(y);
    _aligned_free(z);
    return 0;
}
