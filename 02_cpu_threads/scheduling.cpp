// ====================================================================
// Module 2, Experiment 2.5 -- Loop scheduling: static vs dynamic vs guided
//
// schedule(static)     T equal contiguous blocks, decided before the loop
// schedule(static,1)   rows dealt round-robin (0,T,2T.. to thread 0 ...)
// schedule(dynamic,c)  idle threads grab the next c iterations from a
//                      shared counter (cost: one atomic per grab)
// schedule(guided)     dynamic, but chunks start big and shrink
//
// Part A  Mandelbrot, 2048 x 1024, max 2000 iterations, one row = one
//         loop iteration. Row cost varies from ~1 to ~2000 iterations per
//         pixel: very uneven work. Per-thread busy time is recorded to
//         show the imbalance (max / mean).
// Part B  Uniform cheap work (1 M items, ~a few ns each): what does the
//         scheduling overhead cost when there is nothing to balance?
//
// Threads pinned Spread; T = 4 (one per core), 6 (2 cores doubled ->
// unequal hardware, see 2.2), 8.
// Build: build.bat      Output: console + ..\results\scheduling.csv
// ====================================================================

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

static const int W = 2048, H = 1024, MAXIT = 2000;
static std::vector<int> g_iters(W * H);

// Iterations for one row; returns total iterations (the work done).
static long long mandel_row(int y)
{
    long long work = 0;
    const double ci = -1.0 + 2.0 * y / H;
    for (int x = 0; x < W; ++x)
    {
        const double cr = -2.2 + 3.2 * x / W;
        double zr = 0, zi = 0;
        int it = 0;
        while (it < MAXIT && zr * zr + zi * zi <= 4.0)
        {
            const double t = zr * zr - zi * zi + cr;
            zi = 2.0 * zr * zi + ci;
            zr = t;
            ++it;
        }
        g_iters[y * W + x] = it;
        work += it;
    }
    return work;
}

enum Sched { STATIC, STATIC1, DYN1, DYN16, GUIDED };
static const char* kSched[] = {"static", "static,1", "dynamic,1", "dynamic,16", "guided"};

// Runs Mandelbrot with one schedule. Fills busy[t] = seconds thread t
// spent working. Returns total iterations (checksum).
static long long mandel(int T, Sched s, std::vector<double>& busy)
{
    busy.assign(T, 0.0);
    long long total = 0;
    #pragma omp parallel num_threads(T) reduction(+ : total)
    {
        const int t = omp_get_thread_num();
        topo::pin_cached(topo::cpu_for(t, topo::Placement::Spread));
        auto t0 = benchmark::Clock::now();
        // OpenMP 2.0 needs a compile-time schedule clause, hence the switch.
        switch (s)
        {
        case STATIC:
            #pragma omp for schedule(static) nowait
            for (int y = 0; y < H; ++y) total += mandel_row(y);
            break;
        case STATIC1:
            #pragma omp for schedule(static, 1) nowait
            for (int y = 0; y < H; ++y) total += mandel_row(y);
            break;
        case DYN1:
            #pragma omp for schedule(dynamic, 1) nowait
            for (int y = 0; y < H; ++y) total += mandel_row(y);
            break;
        case DYN16:
            #pragma omp for schedule(dynamic, 16) nowait
            for (int y = 0; y < H; ++y) total += mandel_row(y);
            break;
        case GUIDED:
            #pragma omp for schedule(guided) nowait
            for (int y = 0; y < H; ++y) total += mandel_row(y);
            break;
        }
        // `nowait`: no barrier at the end of the for, so this thread's
        // clock stops when IT runs out of work (shows the imbalance).
        busy[t] = benchmark::seconds_since(t0);
    }
    return total;
}

// Part B: uniform cheap items.
static const int NB = 1 << 20;
static std::vector<float> g_b(NB, 1.0f);

static double uniform(int T, Sched s)
{
    auto body = [](int i) { g_b[i] = g_b[i] * 1.0001f + 0.5f; };
    auto t0 = benchmark::Clock::now();
    #pragma omp parallel num_threads(T)
    {
        topo::pin_cached(topo::cpu_for(omp_get_thread_num(), topo::Placement::Spread));
        switch (s)
        {
        case STATIC:
            #pragma omp for schedule(static)
            for (int i = 0; i < NB; ++i) body(i);
            break;
        case STATIC1:
            #pragma omp for schedule(static, 1)
            for (int i = 0; i < NB; ++i) body(i);
            break;
        case DYN1:
            #pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < NB; ++i) body(i);
            break;
        case DYN16:
            #pragma omp for schedule(dynamic, 16)
            for (int i = 0; i < NB; ++i) body(i);
            break;
        case GUIDED:
            #pragma omp for schedule(guided)
            for (int i = 0; i < NB; ++i) body(i);
            break;
        }
    }
    return benchmark::seconds_since(t0);
}

int main()
{
    std::ofstream csv("../results/scheduling.csv");
    csv << "part,schedule,threads,median_s,speedup_vs_serial,imbalance_max_over_mean,checksum\n";

    // Serial reference (also the checksum every schedule must match).
    std::vector<double> busy;
    long long ref = 0;
    std::vector<double> ts;
    for (int r = 0; r < 3; ++r)
    {
        auto t0 = benchmark::Clock::now();
        ref = mandel(1, STATIC, busy);
        ts.push_back(benchmark::seconds_since(t0));
    }
    const double t_serial = benchmark::analyze(ts).median;

    // Show how uneven the rows are.
    std::vector<long long> row_work(H);
    for (int y = 0; y < H; ++y)
    {
        long long w = 0;
        for (int x = 0; x < W; ++x) w += g_iters[y * W + x];
        row_work[y] = w;
    }
    const auto mm = std::minmax_element(row_work.begin(), row_work.end());
    std::printf("Mandelbrot %dx%d, max %d it. Serial: %.1f ms, %lld iterations total.\n",
                W, H, MAXIT, t_serial * 1e3, ref);
    std::printf("Row cost: min %lld, max %lld iterations (%.0fx). Quarter totals:",
                *mm.first, *mm.second, double(*mm.second) / double(*mm.first));
    for (int q = 0; q < 4; ++q)
    {
        long long s = 0;
        for (int y = q * H / 4; y < (q + 1) * H / 4; ++y) s += row_work[y];
        std::printf(" %.0f%%", 100.0 * s / ref);
    }
    std::printf("\n\nPart A: Mandelbrot (uneven rows)\n");
    std::printf("%-11s %2s %9s %8s %20s\n", "schedule", "T", "ms", "speedup", "imbalance max/mean");

    for (int T : {4, 6, 8})
    {
        for (int s = STATIC; s <= GUIDED; ++s)
        {
            std::vector<double> times, imb;
            long long chk = 0;
            for (int r = 0; r < 5; ++r)
            {
                auto t0 = benchmark::Clock::now();
                chk = mandel(T, Sched(s), busy);
                times.push_back(benchmark::seconds_since(t0));
                const double mx = *std::max_element(busy.begin(), busy.end());
                const double mean = std::accumulate(busy.begin(), busy.end(), 0.0) / T;
                imb.push_back(mx / mean);
            }
            if (chk != ref) { std::fprintf(stderr, "checksum mismatch\n"); return 1; }
            const auto st = benchmark::analyze(times);
            const double im = benchmark::analyze(imb).median;
            std::printf("%-11s %2d %9.1f %8.2f %20.2f%s\n", kSched[s], T, st.median * 1e3,
                        t_serial / st.median, im,
                        benchmark::is_noisy(st.median, st.min) ? "  *noisy" : "");
            csv << "A,\"" << kSched[s] << "\"," << T << ',' << st.median << ','
                << t_serial / st.median << ',' << im << ',' << chk << '\n';
        }
        std::printf("\n");
    }

    std::printf("Part B: uniform cheap work (%d items, ~1 FMA each), T=4\n", NB);
    std::printf("%-11s %10s %12s\n", "schedule", "us", "ns/item");
    for (int s = STATIC; s <= GUIDED; ++s)
    {
        std::vector<double> v;
        uniform(4, Sched(s));
        for (int r = 0; r < 11; ++r) v.push_back(uniform(4, Sched(s)));
        const double m = benchmark::analyze(v).median;
        std::printf("%-11s %10.1f %12.3f\n", kSched[s], m * 1e6, m * 1e9 / NB);
        csv << "B,\"" << kSched[s] << "\",4," << m << ",,,\n";
    }
    benchmark::keep(g_b[NB / 2]);
    return 0;
}
