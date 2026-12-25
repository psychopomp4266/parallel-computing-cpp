// ====================================================================
// Module 3, Experiment 3.4 -- Data layout: AoS vs SoA vs AoSoA
//
// One particle = 8 floats: x y z vx vy vz mass charge (32 bytes).
//   AoS    struct Particle p[N]           fields of ONE particle together
//   SoA    float x[N], y[N], ... (8 arrays) the same field contiguous
//   AoSoA  struct Block { float x[8], y[8], ... } b[N/8]   (hybrid)
//
// Operations (plain C++ -- we let the AUTO-vectoriser decide, and the
// /Qvec-report:2 verdicts are saved in build\layout_vec_report.txt):
//   move    x += vx*dt; y += vy*dt; z += vz*dt     (touches 6 of 8 fields)
//   energy  e[i] = 0.5*m*(vx^2+vy^2+vz^2)        (4 fields + 1 output)
//   scale_x x *= 1.0001                          (1 field of 8)
// Sizes: 8 K particles (256 KB: L2) and 8 M particles (256 MB: DRAM).
// All layouts must produce identical results (same float ops, same order).
//
// Build: build.bat     Output: console + ..\results\layout.csv
// ====================================================================

#include <immintrin.h>
#include <malloc.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <vector>

#include "../common/bench.h"

struct Particle { float x, y, z, vx, vy, vz, m, q; };

struct SoA
{
    float *x, *y, *z, *vx, *vy, *vz, *m, *q;
};

struct Block { float x[8], y[8], z[8], vx[8], vy[8], vz[8], m[8], q[8]; };

static const float dt = 0.001f;

// ---------------- AoS ----------------
__declspec(noinline) static void move_aos(Particle* __restrict p, int n)
{
    for (int i = 0; i < n; ++i)
    {
        p[i].x += p[i].vx * dt;
        p[i].y += p[i].vy * dt;
        p[i].z += p[i].vz * dt;
    }
}
__declspec(noinline) static void energy_aos(const Particle* __restrict p, float* __restrict e, int n)
{
    for (int i = 0; i < n; ++i)
        e[i] = 0.5f * p[i].m * (p[i].vx * p[i].vx + p[i].vy * p[i].vy + p[i].vz * p[i].vz);
}
__declspec(noinline) static void scalex_aos(Particle* __restrict p, int n)
{
    for (int i = 0; i < n; ++i) p[i].x *= 1.0001f;
}

// ---------------- SoA ----------------
__declspec(noinline) static void move_soa(float* __restrict x, float* __restrict y, float* __restrict z,
                                          const float* __restrict vx, const float* __restrict vy,
                                          const float* __restrict vz, int n)
{
    for (int i = 0; i < n; ++i)
    {
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
    }
}
__declspec(noinline) static void energy_soa(const float* __restrict m, const float* __restrict vx,
                                            const float* __restrict vy, const float* __restrict vz,
                                            float* __restrict e, int n)
{
    for (int i = 0; i < n; ++i) e[i] = 0.5f * m[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
}
__declspec(noinline) static void scalex_soa(float* __restrict x, int n)
{
    for (int i = 0; i < n; ++i) x[i] *= 1.0001f;
}

// ---------------- AoSoA ----------------
__declspec(noinline) static void move_aosoa(Block* __restrict b, int nb)
{
    for (int k = 0; k < nb; ++k)
        for (int l = 0; l < 8; ++l)
        {
            b[k].x[l] += b[k].vx[l] * dt;
            b[k].y[l] += b[k].vy[l] * dt;
            b[k].z[l] += b[k].vz[l] * dt;
        }
}
__declspec(noinline) static void energy_aosoa(const Block* __restrict b, float* __restrict e, int nb)
{
    for (int k = 0; k < nb; ++k)
        for (int l = 0; l < 8; ++l)
            e[8 * k + l] = 0.5f * b[k].m[l] *
                           (b[k].vx[l] * b[k].vx[l] + b[k].vy[l] * b[k].vy[l] + b[k].vz[l] * b[k].vz[l]);
}
__declspec(noinline) static void scalex_aosoa(Block* __restrict b, int nb)
{
    for (int k = 0; k < nb; ++k)
        for (int l = 0; l < 8; ++l) b[k].x[l] *= 1.0001f;
}

// ---------------- AoSoA, explicit intrinsics ----------------
// v2 (2026-12-25): MSVC "vectorised" the AoSoA loops above but built each
// vector one float at a time (vmovss + vinsertps, seen in the asm), so
// AoSoA looked almost as slow as AoS. These versions load each 8-float
// field with ONE instruction -- separating the layout from the compiler.
__declspec(noinline) static void move_aosoa_i(Block* __restrict b, int nb)
{
    const __m256 vdt = _mm256_set1_ps(dt);
    for (int k = 0; k < nb; ++k)
    {
        _mm256_store_ps(b[k].x, _mm256_add_ps(_mm256_load_ps(b[k].x), _mm256_mul_ps(_mm256_load_ps(b[k].vx), vdt)));
        _mm256_store_ps(b[k].y, _mm256_add_ps(_mm256_load_ps(b[k].y), _mm256_mul_ps(_mm256_load_ps(b[k].vy), vdt)));
        _mm256_store_ps(b[k].z, _mm256_add_ps(_mm256_load_ps(b[k].z), _mm256_mul_ps(_mm256_load_ps(b[k].vz), vdt)));
    }
}
__declspec(noinline) static void energy_aosoa_i(const Block* __restrict b, float* __restrict e, int nb)
{
    const __m256 half = _mm256_set1_ps(0.5f);
    for (int k = 0; k < nb; ++k)
    {
        const __m256 vx = _mm256_load_ps(b[k].vx), vy = _mm256_load_ps(b[k].vy), vz = _mm256_load_ps(b[k].vz);
        // same operation order as the scalar code: (vx*vx + vy*vy) + vz*vz
        const __m256 v2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vx, vx), _mm256_mul_ps(vy, vy)),
                                        _mm256_mul_ps(vz, vz));
        _mm256_store_ps(e + 8 * k, _mm256_mul_ps(_mm256_mul_ps(half, _mm256_load_ps(b[k].m)), v2));
    }
}
__declspec(noinline) static void scalex_aosoa_i(Block* __restrict b, int nb)
{
    const __m256 c = _mm256_set1_ps(1.0001f);
    for (int k = 0; k < nb; ++k) _mm256_store_ps(b[k].x, _mm256_mul_ps(_mm256_load_ps(b[k].x), c));
}

// ---------------- setup / checks ----------------
static float init_val(int i, int f) { return float((i * 7 + f * 13) % 1000) * 0.001f + 0.5f; }

int main()
{
    std::ofstream csv("../results/layout.csv");
    csv << "op,layout,particles,ns_per_particle,GBps_touched\n";

    const int sizes[] = {8 * 1024, 8 * 1024 * 1024};
    const char* lvl[] = {"L2 (256 KB)", "DRAM (256 MB)"};

    for (int si = 0; si < 2; ++si)
    {
        const int n = sizes[si];
        const int nb = n / 8;
        Particle* aos = static_cast<Particle*>(_aligned_malloc(sizeof(Particle) * n, 64));
        Block* aosoa = static_cast<Block*>(_aligned_malloc(sizeof(Block) * nb, 64));
        Block* aosoa2 = static_cast<Block*>(_aligned_malloc(sizeof(Block) * nb, 64));
        float* e4 = static_cast<float*>(_aligned_malloc(4 * n, 64));
        std::vector<float*> soa_mem(8);
        for (auto& p : soa_mem) p = static_cast<float*>(_aligned_malloc(4 * n, 64));
        SoA s{soa_mem[0], soa_mem[1], soa_mem[2], soa_mem[3], soa_mem[4], soa_mem[5], soa_mem[6], soa_mem[7]};
        float* e1 = static_cast<float*>(_aligned_malloc(4 * n, 64));
        float* e2 = static_cast<float*>(_aligned_malloc(4 * n, 64));
        float* e3 = static_cast<float*>(_aligned_malloc(4 * n, 64));

        auto reset = [&] {
            for (int i = 0; i < n; ++i)
            {
                float v[8];
                for (int f = 0; f < 8; ++f) v[f] = init_val(i, f);
                std::memcpy(&aos[i], v, 32);
                for (int f = 0; f < 8; ++f) soa_mem[f][i] = v[f];
                Block& b = aosoa[i / 8];
                float* bf = reinterpret_cast<float*>(&b);
                for (int f = 0; f < 8; ++f) bf[f * 8 + i % 8] = v[f];
            }
            std::memcpy(aosoa2, aosoa, sizeof(Block) * nb);
        };

        // Correctness: run each op once on fresh data, compare all layouts.
        reset();
        move_aos(aos, n); move_soa(s.x, s.y, s.z, s.vx, s.vy, s.vz, n); move_aosoa(aosoa, nb);
        energy_aos(aos, e1, n); energy_soa(s.m, s.vx, s.vy, s.vz, e2, n); energy_aosoa(aosoa, e3, nb);
        scalex_aos(aos, n); scalex_soa(s.x, n); scalex_aosoa(aosoa, nb);
        move_aosoa_i(aosoa2, nb); energy_aosoa_i(aosoa2, e4, nb); scalex_aosoa_i(aosoa2, nb);
        for (int i = 0; i < n; ++i)
        {
            const Block& b = aosoa[i / 8];
            const int l = i % 8;
            if (aos[i].x != s.x[i] || aos[i].x != b.x[l] || aos[i].y != s.y[i] || aos[i].z != b.z[l] ||
                e1[i] != e2[i] || e1[i] != e3[i] || e1[i] != e4[i] ||
                aosoa2[i / 8].x[l] != b.x[l] || aosoa2[i / 8].y[l] != b.y[l])
            {
                std::fprintf(stderr, "layout mismatch at %d\n", i);
                return 1;
            }
        }

        struct Op { const char* op; const char* layout; double bytes; std::function<void()> f; };
        // bytes = what the operation logically needs per particle (read+write)
        std::vector<Op> ops = {
            {"move", "AoS", 0, [&] { move_aos(aos, n); }},
            {"move", "SoA", 0, [&] { move_soa(s.x, s.y, s.z, s.vx, s.vy, s.vz, n); }},
            {"move", "AoSoA", 0, [&] { move_aosoa(aosoa, nb); }},
            {"move", "AoSoA+intr", 0, [&] { move_aosoa_i(aosoa2, nb); }},
            {"energy", "AoS", 0, [&] { energy_aos(aos, e1, n); }},
            {"energy", "SoA", 0, [&] { energy_soa(s.m, s.vx, s.vy, s.vz, e2, n); }},
            {"energy", "AoSoA", 0, [&] { energy_aosoa(aosoa, e3, nb); }},
            {"energy", "AoSoA+intr", 0, [&] { energy_aosoa_i(aosoa2, e4, nb); }},
            {"scale_x", "AoS", 0, [&] { scalex_aos(aos, n); }},
            {"scale_x", "SoA", 0, [&] { scalex_soa(s.x, n); }},
            {"scale_x", "AoSoA", 0, [&] { scalex_aosoa(aosoa, nb); }},
            {"scale_x", "AoSoA+intr", 0, [&] { scalex_aosoa_i(aosoa2, nb); }},
        };
        // Bytes the operation NEEDS (useful bytes), per particle:
        //   move: read 6 floats, write 3 -> 36 B; energy: read 4, write 1 -> 20 B;
        //   scale_x: read 1, write 1 -> 8 B. AoS actually moves whole 32 B particles.
        const double need[] = {36, 36, 36, 36, 20, 20, 20, 20, 8, 8, 8, 8};

        std::printf("\n%s, %d particles: ns per particle (useful GB/s)\n", lvl[si], n);
        std::printf("%-8s %16s %16s %16s %16s\n", "op", "AoS", "SoA", "AoSoA", "AoSoA+intr");
        for (int o = 0; o < 12; o += 4)
        {
            std::printf("%-8s", ops[o].op);
            for (int k = 0; k < 4; ++k)
            {
                reset();
                auto& op = ops[o + k];
                const int inner = benchmark::calibrate_inner(op.f, 5e-3);
                const auto st = benchmark::analyze(benchmark::time_samples(op.f, 2, 9, inner));
                const double ns = st.median * 1e9 / n;
                const double gbs = need[o + k] / ns;
                std::printf("   %6.3f (%5.1f)%c", ns, gbs, benchmark::is_noisy(st.median, st.min) ? '*' : ' ');
                csv << op.op << ',' << op.layout << ',' << n << ',' << ns << ',' << gbs << '\n';
            }
            std::printf("\n");
        }

        _aligned_free(aos); _aligned_free(aosoa); _aligned_free(aosoa2); _aligned_free(e4);
        for (auto p : soa_mem) _aligned_free(p);
        _aligned_free(e1); _aligned_free(e2); _aligned_free(e3);
    }
    return 0;
}
