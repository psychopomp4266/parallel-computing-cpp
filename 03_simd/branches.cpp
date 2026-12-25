// ====================================================================
// Module 3, Experiment 3.3 -- Branches vs masks
//
// A branch (`if`) is GUESSED by the CPU's branch predictor so it can run
// ahead speculatively. A wrong guess throws that work away (~15-20
// cycles). A MASK computes both outcomes for every element and selects
// with a bitmask -- no guessing; it's what SIMD must do (8 lanes can't
// take different branches) and what a GPU warp does on divergence.
//
// Part A  filtered sum: s += a[i] if a[i] > 128   (a[i] in [0, 256))
//   branchy     scalar `if`, vectorisation disabled
//   branchless  scalar: s += (a[i] > 128) ? a[i] : 0  written as mask math
//   avx2_mask   cmp -> and -> add, 4 vector accumulators
// Part B  conditional store: if (a[i] > 128) b[i] = 2*a[i]
//   branchy     scalar `if` (MSVC refused to vectorise it, 3.1: 1100)
//   blend       AVX2: load b, blendv(b, 2a, mask), store
//   maskstore   AVX2: _mm256_maskstore_ps writes only selected lanes
// Data patterns (same values, different order):
//   sorted      ascending -> branch taken pattern 000..0111..1
//   random      uniform   -> 50 % taken, unpredictable
//   periodic    T,F,T,F...-> 50 % taken but perfectly predictable
//   mostly      99 % above the threshold, random positions
//
// n = 65536 floats (256 KB, L2). Build: build.bat (/fp:precise)
// Output: console + ..\results\branches.csv
// ====================================================================

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#include "../common/bench.h"

static const float T = 128.0f;

using SumFn = float (*)(const float*, int);
using StoreFn = void (*)(const float*, float*, int);

__declspec(noinline) static float sum_branchy(const float* a, int n)
{
    float s = 0.0f;
    __pragma(loop(no_vector))
    for (int i = 0; i < n; ++i)
    {
        if (a[i] > T) s += a[i];
    }
    return s;
}

__declspec(noinline) static float sum_branchless(const float* a, int n)
{
    float s = 0.0f;
    __pragma(loop(no_vector))
    for (int i = 0; i < n; ++i)
    {
        // all-ones bit pattern if a[i] > T, else zero; AND keeps or zeroes a[i]
        const unsigned mask = 0u - unsigned(a[i] > T);
        unsigned bits;
        std::memcpy(&bits, &a[i], 4);
        bits &= mask;
        float v;
        std::memcpy(&v, &bits, 4);
        s += v;
    }
    return s;
}

__declspec(noinline) static float sum_avx2_mask(const float* a, int n)
{
    const __m256 t = _mm256_set1_ps(T);
    __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    int i = 0;
    for (; i + 32 <= n; i += 32)
    {
        for (int k = 0; k < 4; ++k)
        {
            const __m256 x = _mm256_loadu_ps(a + i + 8 * k);
            const __m256 m = _mm256_cmp_ps(x, t, _CMP_GT_OQ);    // lane = all ones if x > T
            s[k] = _mm256_add_ps(s[k], _mm256_and_ps(x, m));    // add x or 0
        }
    }
    __m256 v = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
    alignas(32) float l[8];
    _mm256_store_ps(l, v);
    float r = 0.0f;
    for (float x : l) r += x;
    for (; i < n; ++i) if (a[i] > T) r += a[i];
    return r;
}

__declspec(noinline) static void store_branchy(const float* a, float* b, int n)
{
    __pragma(loop(no_vector))
    for (int i = 0; i < n; ++i)
    {
        if (a[i] > T) b[i] = 2.0f * a[i];
    }
}

__declspec(noinline) static void store_blend(const float* a, float* b, int n)
{
    const __m256 t = _mm256_set1_ps(T), two = _mm256_set1_ps(2.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8)
    {
        const __m256 x = _mm256_loadu_ps(a + i);
        const __m256 m = _mm256_cmp_ps(x, t, _CMP_GT_OQ);
        const __m256 old = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(b + i, _mm256_blendv_ps(old, _mm256_mul_ps(two, x), m));
    }
    for (; i < n; ++i) if (a[i] > T) b[i] = 2.0f * a[i];
}

__declspec(noinline) static void store_mask(const float* a, float* b, int n)
{
    const __m256 t = _mm256_set1_ps(T), two = _mm256_set1_ps(2.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8)
    {
        const __m256 x = _mm256_loadu_ps(a + i);
        const __m256i m = _mm256_castps_si256(_mm256_cmp_ps(x, t, _CMP_GT_OQ));
        _mm256_maskstore_ps(b + i, m, _mm256_mul_ps(two, x));   // writes only masked lanes
    }
    for (; i < n; ++i) if (a[i] > T) b[i] = 2.0f * a[i];
}

int main()
{
    const int n = 65536;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.0f, 256.0f);

    // Four orderings. Values are whole numbers + 0.5 so no value equals T.
    std::vector<float> base(n);
    for (auto& x : base) x = std::floor(u(rng)) + 0.5f;
    std::vector<std::vector<float>> data(4);
    const char* names[] = {"sorted", "random", "periodic", "mostly(99%)"};
    data[1] = base;
    data[0] = base;
    std::sort(data[0].begin(), data[0].end());
    data[2].resize(n);
    for (int i = 0; i < n; ++i) data[2][i] = (i % 2) ? 64.5f : 192.5f;   // T,F alternating... F,T
    data[3].resize(n);
    for (int i = 0; i < n; ++i) data[3][i] = (rng() % 100 == 0) ? 10.5f : 200.5f;

    std::ofstream csv("../results/branches.csv");
    csv << "part,method,pattern,ns_per_elem\n";

    struct S { const char* name; SumFn f; };
    const S sums[] = {{"branchy", sum_branchy}, {"branchless", sum_branchless},
                      {"avx2_mask", sum_avx2_mask}};
    struct W { const char* name; StoreFn f; };
    const W stores[] = {{"branchy", store_branchy}, {"blend", store_blend},
                        {"maskstore", store_mask}};

    double errs[3][4] = {};
    std::printf("Part A: filtered sum  (ns per element, median)\n%-12s", "method");
    for (auto nm : names) std::printf("%13s", nm);
    std::printf("\n");
    for (const auto& m : sums)
    {
        std::printf("%-12s", m.name);
        for (int p = 0; p < 4; ++p)
        {
            const float* a = data[p].data();
            // Correctness against a DOUBLE reference. v1 compared against the
            // branchy float sum and "failed" on `mostly` (sum ~13 M, near 2^24,
            // where floats are 1.0 apart): the float REFERENCE was the inaccurate
            // one (3.2 lesson). Tolerance 2e-3 covers float-sum rounding here.
            double ref = 0.0;
            for (int i = 0; i < n; ++i) if (a[i] > T) ref += a[i];
            const float got = m.f(a, n);
            const double rel = std::fabs((double(got) - ref) / ref);
            if (rel > 2e-3)
            {
                std::fprintf(stderr, "\nmismatch %s %s: %f vs %f\n", m.name, names[p], got, ref);
                return 1;
            }
            errs[&m - sums][p] = rel;
            SumFn volatile f = m.f;
            auto call = [&] { benchmark::keep(f(a, n)); };
            const int inner = benchmark::calibrate_inner(call, 3e-3);
            const auto st = benchmark::analyze(benchmark::time_samples(call, 2, 11, inner));
            const double ns = st.median * 1e9 / n;
            std::printf("%12.3f%c", ns, benchmark::is_noisy(st.median, st.min) ? '*' : ' ');
            csv << "A," << m.name << ',' << names[p] << ',' << ns << '\n';
        }
        std::printf("\n");
    }

    std::printf("\nPart A accuracy: relative error vs double reference\n");
    for (int m = 0; m < 3; ++m)
    {
        std::printf("%-12s", sums[m].name);
        for (int p = 0; p < 4; ++p) std::printf("%13.1e", errs[m][p]);
        std::printf("\n");
    }

    std::printf("\nPart B: conditional store  (ns per element, median)\n%-12s", "method");
    for (auto nm : names) std::printf("%13s", nm);
    std::printf("\n");
    std::vector<float> b(n), bref(n);
    for (const auto& m : stores)
    {
        std::printf("%-12s", m.name);
        for (int p = 0; p < 4; ++p)
        {
            const float* a = data[p].data();
            std::fill(b.begin(), b.end(), -1.0f);
            std::fill(bref.begin(), bref.end(), -1.0f);
            store_branchy(a, bref.data(), n);
            m.f(a, b.data(), n);
            if (std::memcmp(b.data(), bref.data(), n * 4) != 0)
            {
                std::fprintf(stderr, "\nstore mismatch %s %s\n", m.name, names[p]);
                return 1;
            }
            StoreFn volatile f = m.f;
            auto call = [&] { f(a, b.data(), n); };
            const int inner = benchmark::calibrate_inner(call, 3e-3);
            const auto st = benchmark::analyze(benchmark::time_samples(call, 2, 11, inner));
            const double ns = st.median * 1e9 / n;
            std::printf("%12.3f%c", ns, benchmark::is_noisy(st.median, st.min) ? '*' : ' ');
            csv << "B," << m.name << ',' << names[p] << ',' << ns << '\n';
        }
        std::printf("\n");
    }
    benchmark::keep(b[n / 2]);
    return 0;
}
