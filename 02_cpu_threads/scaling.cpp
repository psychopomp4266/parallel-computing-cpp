// ====================================================================
// Module 2, Experiment 2.2 -- When do threads pay off?
//
// Part A  Strong scaling (fixed problem, more threads), 1..8 threads:
//           axpy  N = 64 M  (DRAM, 0.17 FLOP/byte -> memory-bound)
//           poly  N = 4 M, degree 256 per element (512 FLOP per 8 B
//                 moved = 64 FLOP/byte, far right of the ~12 ridge ->
//                 compute-bound)
//         Speedup S(T) = time(1 thread) / time(T threads).
//
// Part B  Fork-join overhead: cost of an empty parallel region, cost
//         of the FIRST region in the process (thread creation), and
//         the problem size where parallel AXPY starts beating serial.
//
// Part C  Amdahl's law. A fraction s of the poly work runs on one thread
//         (a serial phase), the rest in parallel. Amdahl predicts
//             S(T) = 1 / (s + (1 - s) / T)
//         We also use the measured S0(T) (s = 0) in place of the ideal T,
//         because 4 cores don't give 4x here (power limit, 1.3).
//
// OpenMP used: #pragma omp parallel, #pragma omp for schedule(static),
//              num_threads(), omp_get_thread_num(), omp_get_wtime().
// Build: build.bat      Output: console + ..\results\scaling.csv
// ====================================================================

#include <immintrin.h>
#include <malloc.h>
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

static constexpr int kDeg = 256;
static float g_coef[kDeg];

// ---------------- kernels ----------------

// Polynomial (Horner) for 64 elements at a time: 8 AVX2 vectors = 8
// independent FMA chains (Module 1: >= ~10 chains saturate a core; 8
// gets ~80 %). n must be a multiple of 64.
static void poly_block(const float* __restrict x, float* __restrict y,
                       std::size_t b, std::size_t e)
{
    for (std::size_t i = b; i < e; i += 64)
    {
        __m256 xv[8], p[8];
        for (int k = 0; k < 8; ++k)
        {
            xv[k] = _mm256_load_ps(x + i + 8 * k);
            p[k] = _mm256_set1_ps(g_coef[0]);
        }
        for (int d = 1; d < kDeg; ++d)
        {
            const __m256 c = _mm256_set1_ps(g_coef[d]);
            for (int k = 0; k < 8; ++k) p[k] = _mm256_fmadd_ps(p[k], xv[k], c);
        }
        for (int k = 0; k < 8; ++k) _mm256_store_ps(y + i + 8 * k, p[k]);
    }
}

static float poly_ref(float x)
{
    float p = g_coef[0];
    for (int d = 1; d < kDeg; ++d) p = std::fma(p, x, g_coef[d]);
    return p;
}

// ---------------- parallel drivers ----------------

// Team pinned with the Spread placement; static schedule over blocks.
static void poly_parallel(const float* x, float* y, std::size_t b, std::size_t e, int T)
{
    const long long blocks = static_cast<long long>((e - b) / 64);
    #pragma omp parallel num_threads(T)
    {
        topo::pin_cached(topo::cpu_for(omp_get_thread_num(), topo::Placement::Spread));
        #pragma omp for schedule(static)
        for (long long blk = 0; blk < blocks; ++blk)
        {
            const std::size_t i = b + std::size_t(blk) * 64;
            poly_block(x, y, i, i + 64);
        }
    }
}

static void axpy_parallel(float a, const float* x, float* y, std::size_t n, int T, bool pin)
{
    #pragma omp parallel num_threads(T)
    {
        if (pin) topo::pin_cached(topo::cpu_for(omp_get_thread_num(), topo::Placement::Spread));
        #pragma omp for schedule(static)
        for (long long i = 0; i < (long long)n; ++i) y[i] = a * x[i] + y[i];
    }
}

static void axpy_serial(float a, const float* __restrict x, float* __restrict y, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

static double median_time(const std::function<void()>& f, int samples = 11)
{
    const int inner = benchmark::calibrate_inner(f, 5e-3);
    auto t = benchmark::time_samples(f, 2, samples, inner);
    return benchmark::analyze(t).median;
}

// --------------------------------------------------------------------

int main()
{
    // ---- Part B(i): the very first parallel region (must run first) ----
    double first_region_us;
    {
        auto t0 = benchmark::Clock::now();
        #pragma omp parallel num_threads(8)
        {
            benchmark::keep(omp_get_thread_num());
        }
        first_region_us = benchmark::seconds_since(t0) * 1e6;
    }

    for (int d = 0; d < kDeg; ++d) g_coef[d] = 1.0f / float(d + 1);

    const std::size_t n_axpy = std::size_t(1) << 26;   // 64 M
    const std::size_t n_poly = std::size_t(1) << 22;   // 4 M
    float* x = static_cast<float*>(_aligned_malloc(n_axpy * 4, 64));
    float* y = static_cast<float*>(_aligned_malloc(n_axpy * 4, 64));
    for (std::size_t i = 0; i < n_axpy; ++i)
    {
        x[i] = float(i % 1000) / 1000.0f;          // in [0, 1): poly stays bounded
        y[i] = 1.0f;
    }

    // Correctness of the parallel poly against a scalar reference.
    poly_parallel(x, y, 0, n_poly, 4);
    for (std::size_t i = 0; i < n_poly; i += 997)
    {
        const float r = poly_ref(x[i]);
        if (std::fabs(y[i] - r) > 1e-5f * std::fabs(r) + 1e-6f)
        {
            std::fprintf(stderr, "poly mismatch at %zu: %g vs %g\n", i, y[i], r);
            return 1;
        }
    }

    std::ofstream csv("../results/scaling.csv");
    csv << "part,kernel,threads,serial_fraction,N,median_s,speedup,predicted\n";

    // ---------------- Part A ----------------
    std::printf("Part A: strong scaling (Spread placement)\n");
    std::printf("%8s | %10s %8s %6s | %10s %8s %6s\n", "threads",
                "axpy ms", "speedup", "GB/s", "poly ms", "speedup", "GFLOP/s");
    const std::vector<int> Ts = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<double> s0(9, 1.0);      // measured poly speedups for Part C
    double ta1 = 0, tp1 = 0;
    for (int T : Ts)
    {
        const double ta = median_time([&] { axpy_parallel(2.0f, x, y, n_axpy, T, true); }, 7);
        const double tp = median_time([&] { poly_parallel(x, y, 0, n_poly, T); });
        if (T == 1) { ta1 = ta; tp1 = tp; }
        s0[T] = tp1 / tp;
        const double gbs = 12.0 * n_axpy / ta / 1e9;
        const double gfl = 2.0 * (kDeg - 1) * n_poly / tp / 1e9;
        std::printf("%8d | %10.2f %8.2f %6.1f | %10.2f %8.2f %6.1f\n",
                    T, ta * 1e3, ta1 / ta, gbs, tp * 1e3, tp1 / tp, gfl);
        csv << "A,axpy," << T << ",0," << n_axpy << ',' << ta << ',' << ta1 / ta << ",\n";
        csv << "A,poly," << T << ",0," << n_poly << ',' << tp << ',' << tp1 / tp << ",\n";
    }

    // ---------------- Part B ----------------
    std::printf("\nPart B: fork-join overhead\n");
    std::printf("  first parallel region in the process (creates 8 threads): %.1f us\n",
                first_region_us);
    for (int T : {1, 2, 4, 8})
    {
        const double t = median_time([&] {
            #pragma omp parallel num_threads(T)
            {
                benchmark::keep(omp_get_thread_num());
            }
        });
        std::printf("  empty parallel region, %d thread%s: %6.2f us\n",
                    T, T == 1 ? " " : "s", t * 1e6);
        csv << "B,empty_region," << T << ",0,0," << t << ",,\n";
    }

    std::printf("\n  AXPY: serial vs parallel-for (4 threads, unpinned)\n");
    std::printf("  %10s %12s %12s %8s\n", "N", "serial us", "4 thr us", "speedup");
    for (std::size_t n = 256; n <= (std::size_t(1) << 22); n *= 4)
    {
        const double ts = median_time([&] { axpy_serial(2.0f, x, y, n); });
        const double tpar = median_time([&] { axpy_parallel(2.0f, x, y, n, 4, false); });
        std::printf("  %10zu %12.2f %12.2f %8.2f%s\n", n, ts * 1e6, tpar * 1e6, ts / tpar,
                    ts / tpar < 1.0 ? "   <- parallel is SLOWER" : "");
        csv << "B,axpy_serial,1,0," << n << ',' << ts << ",,\n";
        csv << "B,axpy_par4,4,0," << n << ',' << tpar << ',' << ts / tpar << ",\n";
    }

    // ---------------- Part C ----------------
    std::printf("\nPart C: Amdahl's law (poly, N = 4 M; fraction s runs on one thread)\n");
    std::printf("  %5s %3s %9s %10s %16s\n", "s", "T", "measured", "Amdahl", "Amdahl w/ S0(T)");
    for (double s : {0.0, 0.05, 0.10, 0.25, 0.50})
    {
        // Serial part: first s*N elements (rounded to 64) on the calling thread.
        const std::size_t ns = std::size_t(s * n_poly) / 64 * 64;
        double t1 = 0;
        for (int T : {1, 2, 4, 8})
        {
            const double t = median_time([&] {
                poly_block(x, y, 0, ns);                   // serial phase
                poly_parallel(x, y, ns, n_poly, T);        // parallel phase
            });
            if (T == 1) t1 = t;
            const double meas = t1 / t;
            const double amdahl = 1.0 / (s + (1.0 - s) / T);
            const double amdahl_real = 1.0 / (s + (1.0 - s) / s0[T]);
            std::printf("  %5.2f %3d %9.2f %10.2f %16.2f\n", s, T, meas, amdahl, amdahl_real);
            csv << "C,poly," << T << ',' << s << ',' << n_poly << ',' << t << ','
                << meas << ',' << amdahl_real << '\n';
        }
    }

    _aligned_free(x);
    _aligned_free(y);
    return 0;
}
