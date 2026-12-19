// ====================================================================
// Module 1 -- Dead-code elimination (DCE): "timing nothing"
//
// The optimiser may delete any computation whose result is never used,
// because deleting it doesn't change what the program prints. A
// benchmark that forgets to use its result can therefore report an
// impossible time -- the loop never ran.
//
// Three versions of the same 100 M-element float sum:
//   1. result unused            -> loop may be deleted
//   2. result passed to keep()  -> loop must run (volatile store)
//   3. result printed           -> loop must run
//
// Build: build.bat (/O2 /arch:AVX2). Try /Od too: then nothing is
// deleted and all three take the same (slow) time.
// ====================================================================

#include <cstdio>
#include <vector>

#include "../common/bench.h"

int main()
{
    const int n = 100'000'000;
    std::vector<float> a(n, 1.0f);

    // 1. Result unused.
    auto t0 = benchmark::Clock::now();
    {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += a[i];
        // sum is never read again
    }
    const double t_unused = benchmark::seconds_since(t0);

    // 2. Result kept through a volatile store.
    t0 = benchmark::Clock::now();
    {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += a[i];
        benchmark::keep(sum);
    }
    const double t_kept = benchmark::seconds_since(t0);

    // 3. Result printed.
    t0 = benchmark::Clock::now();
    float sum3 = 0.0f;
    for (int i = 0; i < n; ++i) sum3 += a[i];
    const double t_printed = benchmark::seconds_since(t0);

    const double gb = double(n) * sizeof(float) / 1e9;
    std::printf("1. result unused : %10.6f s  -> %10.1f GB/s  <- impossible if > ~300\n",
                t_unused, gb / t_unused);
    std::printf("2. keep(result)  : %10.6f s  -> %10.1f GB/s\n", t_kept, gb / t_kept);
    std::printf("3. printed       : %10.6f s  -> %10.1f GB/s   (sum = %.0f)\n",
                t_printed, gb / t_printed, sum3);
    // Note the sum: 1e8 ones added in float order gives 16777216 = 2^24,
    // not 100000000. Once sum reaches 2^24, adding 1.0f no longer changes
    // it (the 1 is below float precision). See LEARNING_LOG 1.4.
    return 0;
}
