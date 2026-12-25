// ====================================================================
// topology.h -- which logical CPUs share a physical core, and how to
// pin threads to them (Windows).
//
// Why: Windows may put two of our threads on the two hardware threads
// (SMT siblings) of ONE core, which halves what each gets and makes
// scaling curves meaningless. Pinning makes placement an experiment
// variable instead of an accident. (First used in peak_flops.cpp v2.)
//
//   topo::cores()            -> {{0,1},{2,3},{4,5},{6,7}} on this laptop
//   topo::cpu_for(t, Spread) -> thread t on core t, second siblings
//                               only after every core has one thread
//   topo::cpu_for(t, Pack)   -> fill both siblings of a core first
//   topo::pin(cpu) / topo::unpin()
// ====================================================================
#ifndef PARALLEL_TOPOLOGY_H
#define PARALLEL_TOPOLOGY_H

#ifndef NOMINMAX
#define NOMINMAX   // stop windows.h defining min/max macros (break std::min)
#endif
#include <windows.h>

#include <algorithm>
#include <vector>

namespace topo
{
    enum class Placement { Spread, Pack };

    // One entry per physical core: the logical CPUs on it.
    inline const std::vector<std::vector<int>>& cores()
    {
        static const std::vector<std::vector<int>> result = [] {
            std::vector<std::vector<int>> out;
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
                out.push_back(cpus);
            }
            return out;
        }();
        return result;
    }

    inline int cpu_for(int thread, Placement p)
    {
        const auto& c = cores();
        const int n = static_cast<int>(c.size());
        if (p == Placement::Spread)
        {
            const auto& core = c[thread % n];
            return core[(thread / n) % core.size()];
        }
        const auto& core = c[(thread / 2) % n];
        return core[thread % core.size()];
    }

    // Number of distinct physical cores used by threads 0..threads-1.
    inline int cores_used(int threads, Placement p)
    {
        std::vector<int> used;
        const auto& c = cores();
        for (int t = 0; t < threads; ++t)
        {
            const int cpu = cpu_for(t, p);
            for (int i = 0; i < (int)c.size(); ++i)
            {
                if (std::find(c[i].begin(), c[i].end(), cpu) != c[i].end() &&
                    std::find(used.begin(), used.end(), i) == used.end())
                {
                    used.push_back(i);
                }
            }
        }
        return static_cast<int>(used.size());
    }

    inline void pin(int cpu)
    {
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
    }

    // Pin only if this thread isn't already pinned to `cpu`.
    // Why (2026-12-25, Module 2 diagnostic): calling SetThreadAffinityMask
    // in EVERY parallel region costs ~1.6 us per region, and with all 8
    // logical CPUs occupied it can deschedule a thread for milliseconds.
    // The 8-thread small-size results in bandwidth_threads collapsed to
    // ~0.1 GB/s because of it. OpenMP reuses the same pool threads, so a
    // thread needs pinning once per (thread, cpu) change.
    inline void pin_cached(int cpu)
    {
        thread_local int current = -1;
        if (current != cpu)
        {
            pin(cpu);
            current = cpu;
        }
    }

    inline void unpin()
    {
        DWORD_PTR proc = 0, sys = 0;
        GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys);
        SetThreadAffinityMask(GetCurrentThread(), proc);
    }
}

#endif
