// ====================================================================
// Module 3, Experiment 3.1 -- What can the auto-vectoriser do?
//
// 16 small loops, each one typical situation. Every loop is compiled
// twice from the same macro:
//   NAME_v : the compiler may vectorise it
//   NAME_s : #pragma loop(no_vector) forces scalar code
// The speedup NAME_s / NAME_v is what vectorisation buys for that loop.
// The compiler's own verdict comes from /Qvec-report:2 (see build.bat
// and report.py, which joins the report with these timings).
//
// Data: n = 2048 floats per array (8 KB) -> everything sits in L1, so we
// measure the core, not memory.
//
// Build: build.bat (twice: /fp:precise and /fp:fast)
// Output: ..\results\vec_cases_<fp>.csv
// ====================================================================

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../common/bench.h"

#define NOVEC __pragma(loop(no_vector))
#define VEC   /* nothing: compiler may vectorise */

using Fn = float (*)(const float* a, float* b, const int* ia, const int* idx, int n);

__declspec(noinline) static float opaque(float x) { return x * 1.5f + 0.25f; }

// ---- each case: one loop, HINT is empty (vectorisable) or NOVEC ----
#define C_SCALE(HINT)   { HINT for (int i = 0; i < n; ++i) b[i] = 2.0f * a[i] + 1.0f; return 0; }
#define C_SQRT(HINT)    { HINT for (int i = 0; i < n; ++i) b[i] = std::sqrt(a[i]); return 0; }
#define C_SIN(HINT)     { HINT for (int i = 0; i < n; ++i) b[i] = std::sin(a[i]); return 0; }
#define C_CALL(HINT)    { HINT for (int i = 0; i < n; ++i) b[i] = opaque(a[i]); return 0; }
#define C_RECUR(HINT)   { HINT for (int i = 1; i < n; ++i) b[i] = b[i - 1] * 0.5f + a[i]; return 0; }
#define C_RELU(HINT)    { HINT for (int i = 0; i < n; ++i) b[i] = a[i] > 0.0f ? a[i] : 0.0f; return 0; }
#define C_CSTORE(HINT)  { HINT for (int i = 0; i < n; ++i) if (a[i] > 0.0f) b[i] = 2.0f * a[i]; return 0; }
#define C_STRIDE2(HINT) { HINT for (int i = 0; i < n / 2; ++i) b[i] = 2.0f * a[2 * i]; return 0; }
#define C_FSUM(HINT)    { float s = 0; HINT for (int i = 0; i < n; ++i) s += a[i]; return s; }
#define C_ISUM(HINT)    { int s = 0; HINT for (int i = 0; i < n; ++i) s += ia[i]; return float(s); }
#define C_SEARCH(HINT)  { HINT for (int i = 0; i < n; ++i) if (a[i] > 1e9f) return float(i); return -1; }
#define C_SCATTER(HINT) { HINT for (int i = 0; i < n; ++i) b[idx[i]] += a[i]; return 0; }
#define C_CONVERT(HINT) { HINT for (int i = 0; i < n; ++i) b[i] = float(ia[i]) * 0.5f; return 0; }
// cond_store rewritten: always store, choose the value (a "blend")
#define C_CBLEND(HINT)  { HINT for (int i = 0; i < n; ++i) b[i] = a[i] > 0.0f ? 2.0f * a[i] : b[i]; return 0; }
#define C_GATHER(HINT)  { HINT for (int i = 0; i < n; ++i) b[i] = a[idx[i]]; return 0; }

// Generic signature: a, b may alias (the compiler must check at run time)
#define SIG ([[maybe_unused]] const float* a, [[maybe_unused]] float* b,   \
             [[maybe_unused]] const int* ia, \
             [[maybe_unused]] const int* idx, int n)
// Same, but promising no aliasing
#define SIGR ([[maybe_unused]] const float* __restrict a,                  \
              [[maybe_unused]] float* __restrict b,                        \
              [[maybe_unused]] const int* __restrict ia,                   \
              [[maybe_unused]] const int* __restrict idx, int n)

#define DEFINE(NAME, BODY, S)                                                  \
    __declspec(noinline) static float NAME##_v S BODY(VEC)                        \
    __declspec(noinline) static float NAME##_s S BODY(NOVEC)

// One definition per line: the report's line numbers identify the case.
DEFINE(scale, C_SCALE, SIG)
DEFINE(scale_restrict, C_SCALE, SIGR)
DEFINE(sqrt, C_SQRT, SIGR)
DEFINE(sin, C_SIN, SIGR)
DEFINE(call_noinline, C_CALL, SIGR)
DEFINE(recurrence, C_RECUR, SIGR)
DEFINE(relu_select, C_RELU, SIGR)
DEFINE(cond_store, C_CSTORE, SIGR)
DEFINE(cond_blend, C_CBLEND, SIGR)
DEFINE(stride2, C_STRIDE2, SIGR)
DEFINE(sum_float, C_FSUM, SIGR)
DEFINE(sum_int, C_ISUM, SIGR)
DEFINE(search_break, C_SEARCH, SIGR)
DEFINE(scatter, C_SCATTER, SIGR)
DEFINE(convert_int, C_CONVERT, SIGR)
DEFINE(gather, C_GATHER, SIGR)

struct Case { const char* name; Fn v; Fn s; };
#define CASE(NAME) { #NAME, NAME##_v, NAME##_s }

int main(int argc, char** argv)
{
    const std::string tag = argc > 1 ? argv[1] : "precise";
    const int n = 2048;
    std::vector<float> a(2 * n), b(2 * n), b2(2 * n);
    std::vector<int> ia(n), idx(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int i = 0; i < 2 * n; ++i) a[i] = u(rng);
    for (int i = 0; i < n; ++i) ia[i] = int(rng() % 1000);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);   // a permutation: no repeats

    const Case cases[] = {
        CASE(scale), CASE(scale_restrict), CASE(sqrt), CASE(sin), CASE(call_noinline),
        CASE(recurrence), CASE(relu_select), CASE(cond_store), CASE(cond_blend), CASE(stride2),
        CASE(sum_float), CASE(sum_int), CASE(search_break), CASE(scatter),
        CASE(convert_int), CASE(gather),
    };

    std::ofstream csv("../results/vec_cases_" + tag + ".csv");
    csv << "case,ns_per_elem_vec,ns_per_elem_scalar,speedup,same_result\n";
    std::printf("[%s]  n = %d (L1-resident)\n", tag.c_str(), n);
    std::printf("%-16s %12s %12s %9s  %s\n", "case", "vec ns/el", "scalar ns/el", "speedup",
                "results match?");

    for (const auto& c : cases)
    {
        // Correctness: both versions from the same starting b must agree
        // (bit-for-bit, except float sums, which may legally differ).
        std::fill(b.begin(), b.end(), 0.5f);
        std::fill(b2.begin(), b2.end(), 0.5f);
        const float rv = c.v(a.data(), b.data(), ia.data(), idx.data(), n);
        const float rs = c.s(a.data(), b2.data(), ia.data(), idx.data(), n);
        bool same = (rv == rs) && std::memcmp(b.data(), b2.data(), b.size() * 4) == 0;
        float rel = (rs != 0) ? std::fabs((rv - rs) / rs) : std::fabs(rv);

        // Call through VOLATILE function pointers: otherwise the compiler can
        // see that e.g. sum_int_v always gets the same inputs and hoist the
        // call out of the timing loop (seen: 0.000 ns/elem, "inf" speedup --
        // the Module 1 dead-code lesson again).
        Fn volatile pv = c.v;
        Fn volatile ps = c.s;
        auto fv = [&] { benchmark::keep(pv(a.data(), b.data(), ia.data(), idx.data(), n)); };
        auto fs = [&] { benchmark::keep(ps(a.data(), b.data(), ia.data(), idx.data(), n)); };
        const int iv = benchmark::calibrate_inner(fv, 2e-3);
        const int is = benchmark::calibrate_inner(fs, 2e-3);
        const double tv = benchmark::analyze(benchmark::time_samples(fv, 2, 11, iv)).median;
        const double ts = benchmark::analyze(benchmark::time_samples(fs, 2, 11, is)).median;
        const double nv = tv * 1e9 / n, ns = ts * 1e9 / n;

        char match[64];
        if (same) std::snprintf(match, sizeof match, "identical");
        else std::snprintf(match, sizeof match, "DIFFER (rel %.1e)", rel);
        std::printf("%-16s %12.3f %12.3f %9.2f  %s\n", c.name, nv, ns, ns / nv, match);
        csv << c.name << ',' << nv << ',' << ns << ',' << ns / nv << ',' << same << '\n';
    }
    return 0;
}
