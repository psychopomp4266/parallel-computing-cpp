// ====================================================================
// Module 3, Experiment 3.2 -- Reductions by hand: speed AND accuracy
//
// A sum is a chain: s = ((a0 + a1) + a2) + ... Each add waits ~4 cycles
// for the previous one (1.3: latency vs throughput). Ways to break the
// chain, each changing the ORDER of additions (so the rounding):
//   naive           1 scalar accumulator (what /fp:precise must do)
//   scalar_x4/x8    4 / 8 independent scalar accumulators (ILP only)
//   avx2_x1         1 vector accumulator  = 8 chains (lanes)
//   avx2_x4/x8      4 / 8 vector accumulators = 32 / 64 chains
//   avx512_x8       8 x 16 lanes
//   kahan           scalar compensated sum (tracks the lost low bits)
//   kahan_avx2      8-lane x 4-acc compensated sum
//   double          scalar double accumulator
//   avx2_x8_omp4    avx2_x8 on 4 threads (+ a final combine)
// Accuracy is measured against a reference computed in double with
// Kahan compensation (error ~1e-16 relative, far below float's 6e-8).
//
// Sizes: 4 K (L1), 64 K (L2), 2 M (L3 edge... 8 MB), 64 M (DRAM).
// Build: build.bat (/fp:precise, so the compiler keeps `naive` serial)
// Output: console + ..\results\reductions.csv
// ====================================================================

#include <immintrin.h>
#include <malloc.h>
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

using Sum = float (*)(const float*, std::size_t);

__declspec(noinline) static float naive(const float* a, std::size_t n)
{
    float s = 0.0f;
    for (std::size_t i = 0; i < n; ++i) s += a[i];
    return s;
}

template <int K>
__declspec(noinline) static float scalar_multi(const float* a, std::size_t n)
{
    float s[K] = {};
    std::size_t i = 0;
    for (; i + K <= n; i += K)
        for (int k = 0; k < K; ++k) s[k] += a[i + k];
    float t = 0.0f;
    for (int k = 0; k < K; ++k) t += s[k];
    for (; i < n; ++i) t += a[i];
    return t;
}

static float hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);                       // 4 lanes
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));    // 2
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1)); // 1
    return _mm_cvtss_f32(lo);
}

template <int K>
__declspec(noinline) static float avx2_multi(const float* a, std::size_t n)
{
    __m256 s[K];
    for (int k = 0; k < K; ++k) s[k] = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 * K <= n; i += 8 * K)
        for (int k = 0; k < K; ++k) s[k] = _mm256_add_ps(s[k], _mm256_load_ps(a + i + 8 * k));
    for (int k = 1; k < K; ++k) s[0] = _mm256_add_ps(s[0], s[k]);
    float t = hsum256(s[0]);
    for (; i < n; ++i) t += a[i];
    return t;
}

__declspec(noinline) static float avx512_x8(const float* a, std::size_t n)
{
    __m512 s[8];
    for (auto& v : s) v = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 128 <= n; i += 128)
        for (int k = 0; k < 8; ++k) s[k] = _mm512_add_ps(s[k], _mm512_load_ps(a + i + 16 * k));
    for (int k = 1; k < 8; ++k) s[0] = _mm512_add_ps(s[0], s[k]);
    float t = _mm512_reduce_add_ps(s[0]);
    for (; i < n; ++i) t += a[i];
    return t;
}

// Kahan: c holds the low-order bits lost by the previous add.
// (Must NOT be compiled with /fp:fast: the compiler would simplify
//  (t - s) - y to 0 and silently delete the compensation.)
__declspec(noinline) static float kahan(const float* a, std::size_t n)
{
    float s = 0.0f, c = 0.0f;
    for (std::size_t i = 0; i < n; ++i)
    {
        const float y = a[i] - c;
        const float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}

__declspec(noinline) static float kahan_avx2(const float* a, std::size_t n)
{
    __m256 s[4], c[4];
    for (int k = 0; k < 4; ++k) { s[k] = _mm256_setzero_ps(); c[k] = _mm256_setzero_ps(); }
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        for (int k = 0; k < 4; ++k)
        {
            const __m256 y = _mm256_sub_ps(_mm256_load_ps(a + i + 8 * k), c[k]);
            const __m256 t = _mm256_add_ps(s[k], y);
            c[k] = _mm256_sub_ps(_mm256_sub_ps(t, s[k]), y);
            s[k] = t;
        }
    }
    // combine the 32 partial sums (and their compensations) in double
    double total = 0.0;
    alignas(32) float ps[8], pc[8];
    for (int k = 0; k < 4; ++k)
    {
        _mm256_store_ps(ps, s[k]);
        _mm256_store_ps(pc, c[k]);
        for (int l = 0; l < 8; ++l) total += double(ps[l]) - double(pc[l]);
    }
    for (; i < n; ++i) total += a[i];
    return float(total);
}

__declspec(noinline) static float double_acc(const float* a, std::size_t n)
{
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += a[i];
    return float(s);
}

__declspec(noinline) static float avx2_x8_omp4(const float* a, std::size_t n)
{
    float total = 0.0f;
    #pragma omp parallel num_threads(4) reduction(+ : total)
    {
        const int t = omp_get_thread_num();
        topo::pin_cached(topo::cpu_for(t, topo::Placement::Spread));
        const std::size_t per = (n / 4 + 63) / 64 * 64;
        const std::size_t b = std::min(n, per * t), e = (t == 3) ? n : std::min(n, per * (t + 1));
        total += avx2_multi<8>(a + b, e - b);
    }
    return total;
}

// Reference: double + Kahan.
static double reference(const float* a, std::size_t n)
{
    double s = 0.0, c = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const double y = double(a[i]) - c;
        const double t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}

int main()
{
    const std::size_t n_max = std::size_t(1) << 26;     // 64 M floats = 256 MB
    float* a = static_cast<float*>(_aligned_malloc(n_max * 4, 64));
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (std::size_t i = 0; i < n_max; ++i) a[i] = u(rng);

    struct M { const char* name; Sum f; };
    const M methods[] = {
        {"naive", naive},
        {"scalar_x4", scalar_multi<4>}, {"scalar_x8", scalar_multi<8>},
        {"avx2_x1", avx2_multi<1>}, {"avx2_x4", avx2_multi<4>}, {"avx2_x8", avx2_multi<8>},
        {"avx512_x8", avx512_x8},
        {"kahan", kahan}, {"kahan_avx2", kahan_avx2},
        {"double", double_acc},
        {"avx2_x8_omp4", avx2_x8_omp4},
    };
    const std::size_t sizes[] = {std::size_t(1) << 12, std::size_t(1) << 16,
                                 std::size_t(1) << 21, n_max};
    const char* level[] = {"L1 16KB", "L2 256KB", "L3 8MB", "DRAM 256MB"};

    std::ofstream csv("../results/reductions.csv");
    csv << "method,N,GBps_median,ns_per_elem,rel_error\n";

    std::vector<std::vector<double>> gbs(std::size(methods), std::vector<double>(4));
    std::vector<std::vector<double>> err(std::size(methods), std::vector<double>(4));
    std::vector<std::vector<bool>> noisy(std::size(methods), std::vector<bool>(4));

    for (int si = 0; si < 4; ++si)
    {
        const std::size_t n = sizes[si];
        const double ref = reference(a, n);
        for (std::size_t m = 0; m < std::size(methods); ++m)
        {
            Sum volatile f = methods[m].f;          // no hoisting (3.1)
            const float r = f(a, n);
            err[m][si] = std::fabs((double(r) - ref) / ref);
            auto call = [&] { benchmark::keep(f(a, n)); };
            const int inner = benchmark::calibrate_inner(call, 5e-3);
            const auto st = benchmark::analyze(benchmark::time_samples(call, 2, 9, inner));
            gbs[m][si] = 4.0 * n / st.median / 1e9;
            noisy[m][si] = benchmark::is_noisy(st.median, st.min);
            csv << methods[m].name << ',' << n << ',' << gbs[m][si] << ','
                << st.median * 1e9 / n << ',' << err[m][si] << '\n';
        }
    }

    std::printf("Bandwidth (GB/s, median; * = noisy)\n%-14s", "method");
    for (auto l : level) std::printf("%13s", l);
    std::printf("\n");
    for (std::size_t m = 0; m < std::size(methods); ++m)
    {
        std::printf("%-14s", methods[m].name);
        for (int si = 0; si < 4; ++si) std::printf("%12.1f%c", gbs[m][si], noisy[m][si] ? '*' : ' ');
        std::printf("\n");
    }
    std::printf("\nRelative error vs double-Kahan reference (float epsilon = 6.0e-08)\n%-14s", "method");
    for (auto l : level) std::printf("%13s", l);
    std::printf("\n");
    for (std::size_t m = 0; m < std::size(methods); ++m)
    {
        std::printf("%-14s", methods[m].name);
        for (int si = 0; si < 4; ++si) std::printf("%13.1e", err[m][si]);
        std::printf("\n");
    }
    _aligned_free(a);
    return 0;
}
