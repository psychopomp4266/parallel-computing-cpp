// ====================================================================
// Module 2, Experiment 2.3 -- Data races and correct shared updates
//
// All threads add into ONE shared total. `total += a[i]` is three steps
// (load, add, store); if two threads interleave them, one update is
// lost. That is a DATA RACE -- in C++ also undefined behaviour, so the
// compiler may assume it never happens (and optimise accordingly).
//
// Integer sum of a[i] = i % 1000 over N elements -> the exact answer is
// known, so "wrong" is unambiguous. Each version runs 5 times:
//   race_opt     shared total, no sync; compiler free to keep it in a
//                register (UB lets it) -> may LOOK right
//   race_mem     same, but through a volatile pointer: every update
//                really goes to memory -> updates get lost
//   critical     #pragma omp critical around each add (a lock)
//   atomic       #pragma omp atomic on each add (one locked instruction)
//   local+atomic each thread sums privately, ONE atomic add at the end
//   reduction    reduction(+:total): OpenMP does local+combine for you
// Then a float experiment: same values as float, reduction with 1/2/4/8
// threads vs a double reference -> the order of additions changes the
// rounding, so the answer depends on the thread count.
//
// Build: build.bat      Output: console + ..\results\races.csv
// ====================================================================

#include <omp.h>

#include <cstdio>
#include <fstream>
#include <functional>
#include <set>
#include <vector>

#include "../common/bench.h"
#include "../common/topology.h"

static const long long N = 4'000'000;
static std::vector<int> g_a;

static void pin_team()
{
    topo::pin_cached(topo::cpu_for(omp_get_thread_num(), topo::Placement::Spread));
}

static long long race_opt(int T)
{
    long long total = 0;
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        #pragma omp for
        for (long long i = 0; i < N; ++i) total += g_a[i];     // RACE
    }
    return total;
}

static long long race_mem(int T)
{
    long long total = 0;
    volatile long long* p = &total;          // force a real load+store per add
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        #pragma omp for
        for (long long i = 0; i < N; ++i) *p = *p + g_a[i];     // RACE
    }
    return total;
}

static long long with_critical(int T)
{
    long long total = 0;
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        #pragma omp for
        for (long long i = 0; i < N; ++i)
        {
            #pragma omp critical
            total += g_a[i];
        }
    }
    return total;
}

static long long with_atomic(int T)
{
    long long total = 0;
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        #pragma omp for
        for (long long i = 0; i < N; ++i)
        {
            #pragma omp atomic
            total += g_a[i];
        }
    }
    return total;
}

static long long local_then_atomic(int T)
{
    long long total = 0;
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        long long mine = 0;                   // private to this thread
        #pragma omp for
        for (long long i = 0; i < N; ++i) mine += g_a[i];
        #pragma omp atomic
        total += mine;                         // T atomic adds in total
    }
    return total;
}

static long long with_reduction(int T)
{
    long long total = 0;
    #pragma omp parallel num_threads(T)
    {
        pin_team();
        #pragma omp for reduction(+ : total)
        for (long long i = 0; i < N; ++i) total += g_a[i];
    }
    return total;
}

static long long serial()
{
    long long total = 0;
    for (long long i = 0; i < N; ++i) total += g_a[i];
    return total;
}

int main()
{
    g_a.resize(N);
    for (long long i = 0; i < N; ++i) g_a[i] = int(i % 1000);
    // exact: N/1000 full cycles of 0..999 (N is a multiple of 1000)
    const long long expected = (N / 1000) * (999LL * 1000 / 2);

    std::ofstream csv("../results/races.csv");
    csv << "version,threads,run,result,correct,seconds\n";

    struct V { const char* name; std::function<long long(int)> f; };
    std::vector<V> versions = {
        {"serial",       [](int) { return serial(); }},
        {"race_opt",     race_opt},
        {"race_mem",     race_mem},
        {"critical",     with_critical},
        {"atomic",       with_atomic},
        {"local+atomic", local_then_atomic},
        {"reduction",    with_reduction},
    };

    std::printf("Integer sum, N = %lld, expected = %lld\n\n", N, expected);
    std::printf("%-13s %2s  %-9s %8s %10s  %s\n", "version", "T", "correct", "ms", "ns/elem",
                "results of 5 runs (distinct values)");
    for (int T : {1, 4, 8})
    {
        for (auto& v : versions)
        {
            if (T > 1 && std::string(v.name) == "serial") continue;
            std::vector<double> times;
            std::set<long long> distinct;
            int correct = 0;
            for (int run = 0; run < 5; ++run)
            {
                auto t0 = benchmark::Clock::now();
                const long long r = v.f(T);
                const double s = benchmark::seconds_since(t0);
                times.push_back(s);
                distinct.insert(r);
                correct += (r == expected);
                csv << v.name << ',' << T << ',' << run << ',' << r << ','
                    << (r == expected) << ',' << s << '\n';
            }
            const double med = benchmark::analyze(times).median;
            std::printf("%-13s %2d  %d/5      %8.2f %10.2f  ", v.name, T, correct, med * 1e3,
                        med * 1e9 / N);
            int shown = 0;
            for (long long r : distinct)
            {
                if (shown++ == 3) { std::printf("..."); break; }
                std::printf("%lld ", r);
            }
            std::printf("(%zu distinct)\n", distinct.size());
        }
        std::printf("\n");
    }

    // ---------------- float: order of additions changes the answer ----------------
    std::printf("Float sum of the same values (reduction), vs double reference\n");
    std::vector<float> f(N);
    for (long long i = 0; i < N; ++i) f[i] = float(i % 1000) * 0.001f + 0.1f;
    double ref = 0.0;
    for (long long i = 0; i < N; ++i) ref += f[i];
    float fs = 0.0f;
    for (long long i = 0; i < N; ++i) fs += f[i];
    std::printf("  double, serial         : %.4f\n", ref);
    std::printf("  float,  serial         : %.4f   (error %+.4f)\n", fs, fs - ref);
    for (int T : {1, 2, 4, 8})
    {
        std::set<float> seen;
        float last = 0.0f;
        for (int run = 0; run < 5; ++run)
        {
            float s = 0.0f;
            #pragma omp parallel num_threads(T)
            {
                pin_team();
                #pragma omp for reduction(+ : s)
                for (long long i = 0; i < N; ++i) s += f[i];
            }
            seen.insert(s);
            last = s;
        }
        std::printf("  float,  reduction T=%d  : %.4f   (error %+.4f)  %zu distinct over 5 runs\n",
                    T, last, last - ref, seen.size());
        csv << "float_reduction," << T << ",-1," << last << ",," << '\n';
    }
    return 0;
}
