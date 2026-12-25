# Parallel — Project Plan (v2)

> Learn parallel computing from zero, on this laptop, by building and measuring.
> Course companion: ECE 226 *Optimization and Acceleration of Deep Learning on Various Hardware Platforms*
> (slides: `ECE226_merged.pdf`; page numbers below such as **[p208]** refer to that merged PDF).

---

## 0. What changed from v1, and why

The v1 plan (Chat 1 log, section 66) was: serial → OpenMP → SIMD → CUDA → compare, using AXPY. That is a
good **first lap**, but AXPY alone can only teach one lesson: *memory-bound code is limited by bandwidth*.
Every device gives the same answer for it. To learn "all possible scenarios" you need workloads that behave
differently. v2 keeps the v1 method (understand → do one step → inspect → explain) and adds:

| Change | Reason |
|---|---|
| **A workload ladder** (AXPY → reduction → stencil → GEMM → softmax → attention → tiny-LLM inference) | Each rung adds a new problem: memory-bound, sync-bound, reuse, compute-bound, fusion, all of them at once |
| **Roofline as the organising idea from Module 1** | It is the central model of the course [p208–220]: every result gets a predicted value, then a measured one |
| **"Break it on purpose" experiments in every module** | You learn a failure mode properly only by causing it, seeing its symptom, and fixing it (see §5 catalogue) |
| **A shared benchmark harness** (`common/`) | `benchmark_utils.h` exists but both AXPY files copy its logic by hand |
| **CUDA C++ first, then Triton/PyTorch** | The course teaches Triton on AMD. Writing CUDA by hand first shows what Triton does for you [p488] |
| **Translate the course to your silicon** | Ridge point, tensor-core formats and the "hardware gate" [p811] all differ on an RTX 3050 vs MI300X |
| **WSL2 instead of a separate Linux box** | WSL2 has CUDA passthrough on your WDDM driver. The Chat 1 note ("VM gives no GPU") applies to VirtualBox, not WSL2 |
| **A results log per module** | No numbers from the AXPY runs were recorded. Without a record you can't compare later results |

---

## 1. Your machine: the numbers every experiment is judged against

Values marked ≈ come from the spec sheet. Module 1 **measures** them, and you replace them with your own numbers.

| | CPU: i7-11370H (Tiger Lake) | GPU: RTX 3050 Laptop (GA107, sm_86) |
|---|---|---|
| Parallel units | 4 cores / 8 hardware threads (SMT) | ≈16 SMs × 128 FP32 lanes = 2048 "CUDA cores", 64 tensor cores |
| SIMD / lockstep width | AVX-512: 16 floats per instruction (AVX2: 8) | warp = 32 threads |
| Peak FP32 | **Measured:** 136 GFLOP/s per core (2 × 256-bit FMA units × 8 lanes × 2 × 4.26 GHz); **≈ 0.5 TFLOP/s** on 4 cores. AVX-512 gives no extra peak on this chip | ≈ 2048 × 2 × 2.1 GHz ≈ **8.6 TFLOP/s** at max boost (60 W cap → less when sustained) |
| Tensor-core peak | — | FP16→FP32 acc ≈ **17 TFLOP/s**; also TF32, BF16, INT8. **No FP8/FP4** (needs sm_89+) |
| Memory | 2 × 8 GB DDR4-3200 = **51.2 GB/s** theoretical; **measured ~32 GB/s from one core** | 4 GB GDDR6, 128-bit, 12 Gbps → ≈ **192 GB/s** |
| Caches | L1d 48 KB/core, L2 1.25 MB/core, L3 12 MB shared | L1/shared 128 KB/SM (≤100 KB shared), L2 ≈ 2 MB |
| Link between them | — | PCIe Gen4 (×16 reported max; laptops often run ×8) ≈ 16–25 GB/s |
| **Ridge point (FP32)** | measured: ≈ **4 FLOP/byte** (1 core), ≈ 10–15 (all cores); see `results/machine_profile.md` | ≈ 8.6T / 192G ≈ **45 FLOP/byte** |

Compare with the course's MI300X ridge of **247** [p211, p222]. Your GPU becomes compute-bound at much lower
arithmetic intensity. Your PCIe link is ~10× slower than your GPU memory, which leads to Lesson 1 of GPU
computing: *data that has to cross PCIe often costs more than the compute does.*

---

## 2. How each module is run

Each module is one or more "chats", like Chat 1. Every module uses the same template:

1. **Concepts from zero.** Read the notes in the module folder plus the listed slides.
2. **Predict.** Before running anything, write down the expected time/bandwidth/FLOP/s using the roofline.
3. **Build.** Start with the smallest correct version and add one change at a time.
4. **Verify correctness.** Compare against a reference (serial CPU or a library) with an explicit tolerance.
5. **Measure.** Use the shared harness (warm-up, N runs, median, min, spread) and record the result in `results/`.
6. **Explain the gap** between prediction and measurement. The explanation is the main learning output.
7. **Break it on purpose.** Cause the module's failure modes, record the symptom, fix them.
8. **Checkpoint questions.** You should be able to answer them without notes before moving on.
9. **Write `NOTES.md`** in the module folder, like `Chat_1_Toolchain_and_GPU_Baseline.txt`.

### Proposed layout (target, migrate gradually)

```
Parallel/
  PLAN.md                  this file
  common/                  bench.h (from benchmark_utils.h), cuda_check.h, timers, verify helpers
  results/                 one CSV per experiment + machine_profile.md
  00_toolchain/            (today: toolchain_setup/)  ← keep cuda_hello as known-good diagnostic
  01_measurement/          (today: axpy_test/axpy_serial.cpp)
  02_cpu_threads/          (today: axpy_test/axpy_openmp.cpp)
  03_simd/
  04_cpu_memory_gemm/
  05_gpu_first_kernels/
  ... one folder per module
  CMakeLists.txt           added in Module 15; until then, a build.bat per folder recording exact flags
```

---

## 3. Modules

### Part A: Foundations on the CPU (you can see everything here)

#### Module 0: Mental model of a computer (concepts only, ~1 session)
**Why:** "parallelism" has no meaning without knowing what runs in parallel.
**Learn:**
- core, clock, instruction, register; latency vs throughput vs bandwidth; FLOP, byte, FLOP/s, GB/s
- the memory hierarchy as a pyramid of capacity vs speed
- the kinds of parallelism: instruction-level (pipelining, superscalar, out-of-order), data (SIMD/SIMT),
  thread (multicore), task, pipeline, and across devices (CPU + GPU, multi-GPU)
- concurrency ≠ parallelism; Flynn's taxonomy (SISD/SIMD/MIMD, SIMT)
- **Amdahl's law** (fixed problem size) and **Gustafson's law** (problem size grows with the machine)
- why hardware went parallel: the end of Dennard scaling, and why domain-specific accelerators exist **[p21–47, esp. p36–38]**

**Checkpoint:** If 10% of a program is serial, what is the maximum speedup on 8 threads? On infinitely many threads?
Why does a GPU have thousands of lanes but a CPU only dozens?

#### Module 1: Measurement & the roofline ✅ done 2026-12-18 (see 01_measurement/NOTES.md)
**What you already have:** `axpy_serial.cpp` experiments 1–8: warm-up, repeated runs, min/mean/median,
Tukey IQR outlier filtering, effective bandwidth.

**Review of your existing code (things to understand, not just fix):**
1. **Compiler flags.** The flags used for the AXPY builds were never recorded. → Experiment: `/Od` vs `/O2` vs
   `/O2 /arch:AVX2` vs `/arch:AVX512`. *(Done: the original exe turned out to be optimised; `/Od` is 10× slower.
   See `01_measurement/NOTES.md`.)*
2. **The hidden read (read-for-ownership).** Storing to a cache line that isn't cached first *reads* it. For AXPY
   this costs nothing extra, because `y` is read anyway (12 B/element is correct). For write-only destinations
   (`copy`, `fill`) the real traffic is larger than the program's byte count. Streaming stores skip the read.
   *(Corrected 2026-12-17: an earlier version wrongly said AXPY moves 16 B/element.)*
3. **Working-set size.** N = 10 M floats × 2 arrays = 80 MB, far bigger than the 12 MB L3, so you measured DRAM.
   → Experiment: sweep N from 1 K to 100 M and plot bandwidth. Steps appear at 48 KB, 1.25 MB and 12 MB:
   **you will see your cache hierarchy.**
4. **Float precision.** `y[i] = 3i + 100` exceeds 2²⁴ ≈ 16.7 M near the end of the array, where floats can no
   longer hold every integer. Your exact `==` check passes only because the reference does the same float
   operations in the same order. That stops being true with SIMD reductions (Module 3) and on GPUs (Module 7).
5. **Statistics.** Report the **median** (typical) and **min** (best achievable). Keep the outlier filter but always
   print how many runs it dropped. Never hide them silently.
6. **Duplication.** Move both AXPY programs onto `benchmark_utils.h` → `common/bench.h`.

**Learn:** timers (`steady_clock`, `QueryPerformanceCounter`), warm-up and why (page faults, frequency ramp,
cold caches), dead-code elimination (the compiler deleting the code you're timing), laptop variance (power plan,
plugged in vs battery, turbo, thermal throttling), **arithmetic intensity**, **roofline** **[p208–220]**,
"three integers make a peak" **[p209]**, spec-sheet traps **[p228–229]**.

**Build:** `machine_profile`: a STREAM-style benchmark (copy/scale/add/triad) for the CPU and a peak-FLOP
microbenchmark (independent FMA chains). Output your **measured CPU roofline**. Later modules plot every kernel on it.

**Break it:** time a loop whose result is never used (watch it take 0 s); time on battery vs plugged in;
run with a browser playing video.
**Checkpoint:** Is AXPY compute-bound or memory-bound? What arithmetic intensity does it have? What is the best
time you can hope for at N = 10 M given your measured bandwidth?

#### Module 2: Threads with OpenMP ✅ done 2026-12-25 (see 02_cpu_threads/NOTES.md)
**What you already have:** `openmp_test.cpp` (parallel region, `critical`) and `axpy_openmp.cpp`
(`parallel for` + the same stats).

**Learn:** process vs thread; fork-join; shared vs private variables; work-sharing (`for`, `sections`,
`single`, `master`); scheduling (`static`, `dynamic`, `guided`, chunk size); `reduction`, `atomic`,
`critical`, `barrier`, `nowait`; data races and why they are undefined behaviour; **false sharing**;
load imbalance; oversubscription; SMT (4 cores ≠ 8 cores); thread affinity (`OMP_PLACES`/`OMP_PROC_BIND`
with `/openmp:llvm`); first-touch and NUMA (concept only: your laptop has one socket);
MSVC limits: `/openmp` = OpenMP 2.0 (signed `int` loop counters only, no tasks/`simd`) vs `/openmp:llvm`.

**Experiments (predict first):**
- **Thread-scaling curves (1, 2, 4, 8 threads)** for (a) AXPY and (b) a compute-heavy kernel (e.g. evaluating a
  degree-50 polynomial per element). AXPY flattens after ~2 threads because DRAM is saturated. The compute kernel
  scales to ~4, with a smaller gain from 4→8 (SMT). This is the most important CPU result of the project.
- **Mandelbrot** (uneven work per row): `static` vs `dynamic` vs `guided`, with chunk sizes.
- **Parallel sum** done four ways: race (wrong!) → `critical` (slow) → `atomic` → `reduction`.
- Measure your own **Amdahl serial fraction** from the scaling curve.

**Break it:** remove `reduction` and watch the sum vary from run to run; **false sharing**: per-thread counters
in a packed array vs padded to 64 B (several times slower for identical work); 64 threads on 8 hardware threads.
**Checkpoint:** Why didn't AXPY get 8× faster? What does `critical` guarantee, and what doesn't it guarantee?
(Your Chat 1 log already answered part of this: mutual exclusion ≠ ordering.)

#### Module 3: SIMD / vectorisation ✅ done 2026-12-25 (see 03_simd/NOTES.md)
**Learn:** SIMD registers (SSE 128, AVX2 256, AVX-512 512 bits; your CPU has all three); auto-vectorisation and
reading the compiler report (`/Qvec-report:2`); why a loop fails to vectorise (aliasing → `__restrict`,
loop-carried dependencies, function calls, branches); alignment; tail handling (the same idea as Triton's
`mask` **[p491–492]**); AoS vs SoA layout; intrinsics (`_mm256_fmadd_ps`); FMA contraction;
**floating-point non-associativity**: a vectorised sum gives a *different* (not wrong) answer.
SIMD lanes ↔ warp lanes: this is the bridge to the GPU **[p194, p199]**.

**Build:** AXPY, dot product and polynomial kernels in scalar / auto-vectorised / AVX2 intrinsics /
AVX-512 intrinsics versions, each combined with OpenMP.
**Experiments:** speedup of SIMD for the memory-bound AXPY (≈ none) vs the compute-bound polynomial (large).
Watch for AVX-512 frequency effects.
**Break it:** create a pointer-aliasing case where the vectoriser gives up; compare float vs double sums of
10 M values against a Kahan-summation reference.
**Checkpoint:** Why does `sum += a[i]` resist vectorisation without fast-math? What is the GPU equivalent of a SIMD lane?

#### Module 4: CPU memory hierarchy & the first GEMM
**Learn:** cache lines (64 B), spatial/temporal locality, strided access, TLB and pages, hardware prefetching;
matrix layout (row-major, strides **[p508]**); GEMM as *the* kernel of deep learning **[p200]**;
**tiling/blocking creates reuse**: arithmetic intensity of a tile = BM·BN/(BM+BN) **[p504–506]**;
GEMM intensity grows with N **[p215]**.
**Build:** matrix transpose (naive vs blocked); matmul: naive ijk → loop reordering (ikj) → cache blocking →
+SIMD → +OpenMP. Compare against a BLAS library (e.g. OpenBLAS via vcpkg) for a target number.
**Experiments:** strided-read bandwidth vs stride (1, 2, 4, … 1024); GFLOP/s vs N for every matmul version,
plotted on your roofline.
**Break it:** column-wise traversal of a row-major matrix; a tile size that doesn't fit in L1/L2.
**Checkpoint:** Why can loop *order* alone change matmul speed 10×? Where does matmul sit on your CPU roofline?

---

### Part B: The GPU (CUDA C++ on sm_86)

> Every CUDA build uses `nvcc -O3 -arch=sm_86 -lineinfo`. Without `-arch`, nvcc embeds generic PTX that gets
> JIT-compiled at start-up, which is a hidden cost and a common source of confusing timings.

#### Module 5: GPU execution model & the first real kernels
**Learn:** why GPUs exist (throughput machine vs latency machine) **[p192]**; grid → block → warp → thread
**[p193–194]**; inside an SM: warp schedulers, register file, shared memory, tensor cores **[p195–197]**;
SIMT and **latency hiding by having many warps resident** (occupancy); NVIDIA vs AMD vocabulary
(warp 32 vs wavefront 64, SM vs CU, shared memory vs LDS) **[p198–199]**; host vs device memory;
`cudaMalloc`/`cudaMemcpy`/`cudaFree`; global index = `blockIdx.x * blockDim.x + threadIdx.x`; bounds checks;
grid-stride loops; launch limits (1024 threads/block); error-checking macro (extends your `cuda_hello`);
timing with `cudaEvent` (CPU timers lie for asynchronous work).
**Course Lab 0 equivalent:** "Ask the device" **[p226–227]**: print `cudaGetDeviceProperties` (SM count, warp size,
shared memory, registers, clocks, bus width) and **compute your GPU's two roofline numbers yourself**.
Fill in §1 of this plan with measured values.
**Build:** CUDA AXPY → measure (a) the kernel alone and (b) end to end, including the copies.
**Experiments:** block size sweep (32…1024); kernel vs `memcpy` time; GPU vs your best CPU AXPY.
Prediction: the kernel runs near 192 GB/s, but end to end it **loses to the CPU** because PCIe dominates.
Arithmetic intensity has to include the transfer.
**Break it:** launch 2000 threads per block (configuration error); index without a bounds check (silent memory
corruption → find it with `compute-sanitizer`); skip `cudaDeviceSynchronize` before timing.
**Checkpoint:** Why does a GPU need far more threads than it has cores? What is a warp, physically?

#### Module 6: The GPU memory system
**Learn:** coalescing (32 threads → as few 32-byte sectors as possible); vectorised loads (`float4`);
L2 and the L1/read-only paths; **shared memory** and **bank conflicts**; pinned vs pageable host memory;
Unified Memory, and why it is slow on Windows (**no on-demand page migration under WDDM**:
check `concurrentManagedAccess`); the GPU memory hierarchy vs the course's MI300X table **[p203–207]**.
**Build:** device bandwidth benchmark (copy kernel → % of 192 GB/s, your practical ceiling); matrix transpose:
naive → shared-memory tile → padded tile (no bank conflicts).
**Experiments:** bandwidth vs access stride; pageable vs pinned `memcpy` speed; managed vs explicit memory.
**Break it:** stride-32 access (bandwidth collapses); a 32×32 shared tile without padding (bank conflicts).
**Checkpoint:** Why is "consecutive threads touch consecutive addresses" the first rule of CUDA?

#### Module 7: Synchronisation, reductions, scans, atomics
**Learn:** `__syncthreads` and its rule (every thread in the block must reach it); warp divergence; warp
shuffles (`__shfl_down_sync`); atomics and contention; cooperative groups; why blocks cannot sync with each
other inside one kernel (they may run in any order **[p194]**); determinism and FP-order differences.
**Build:** reduction progression: global atomics → shared-memory tree → sequential addressing →
warp shuffle → multi-block two-pass. Then a prefix sum (scan) and a histogram (shared-memory privatisation).
**Experiments:** GB/s of each reduction version; histogram speed vs input distribution (uniform vs all-same-bin).
**Break it:** `__syncthreads` inside an `if` that only some threads take (hang or garbage → `compute-sanitizer
--tool synccheck`); missing sync between shared-memory write and read (`--tool racecheck`); run the GPU sum twice
and compare its last bits with the CPU sum.
**Checkpoint:** Why is a reduction harder in parallel than in serial? What is the cost of divergence?

#### Module 8: Profiling & low-level inspection (tooling module, used in every later module)
**Learn:** **Nsight Systems** (timeline: kernels, copies, CPU gaps, launch overhead); **Nsight Compute**
(per-kernel: achieved bandwidth/FLOP/s, its built-in **roofline chart**, occupancy, stall reasons, memory
workload analysis); `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck); reading **PTX** and **SASS**
(`cuobjdump -sass`, `nvdisasm`); register usage and spills (`-Xptxas -v`); the occupancy calculator.
**Windows specifics:** enable GPU performance counters for non-admin users (NVIDIA Control Panel / NVIDIA App
developer settings), or Nsight Compute reports `ERR_NVGPUCTRPERM`.
**Exercise:** profile every kernel from Modules 5–7 and place each on the Nsight Compute roofline next to your
hand-calculated position.
**Checkpoint:** Given an Nsight Compute report, say whether the kernel is memory-bound, compute-bound or
latency-bound, and what to change.

#### Module 9: GEMM on the GPU, from naive to tensor cores
**Learn:** why matmul is the one kernel that can approach peak **[p215, p217]**; tiling in shared memory;
register tiling (each thread computes a small block of outputs); double buffering / software pipelining
(overlap the next tile's load with this tile's math **[p510]**); `cp.async` (Ampere); tensor cores and WMMA
**[p201–202, p503]**; accumulate in FP32 **[p503]**; why tile dimensions must be multiples of the instruction shape;
L2-friendly block ordering / swizzling (the `GROUP_M` idea) **[p506]**; occupancy vs registers trade-off.
**Build:** naive → shared-memory tiled → 2-D register tiling → vectorised loads → double buffered →
WMMA FP16 tensor cores. Reference: cuBLAS (`cublasSgemm`, `cublasGemmEx`).
**Experiments:** GFLOP/s vs N for every version, as % of FP32 peak and of tensor peak; TF32 vs FP32 accuracy and speed.
**Break it:** tile too large (registers spill, occupancy collapses); N not a multiple of the tile (missing edge masks).
**Checkpoint:** Using the tile-intensity formula, why does a 128×128 tile beat a 16×16 one? Where is the ceiling for your GPU?

#### Module 10: Asynchrony & CPU+GPU together
**Learn:** CUDA streams; async copies (need pinned memory); overlapping copy and compute (pipelining in chunks);
events for cross-stream dependencies; **launch overhead** and CUDA Graphs; WDDM launch batching; the
**TDR watchdog** (Windows kills kernels running longer than ~2 s; your kernels must be designed around it);
splitting work between OpenMP threads and the GPU (this is v1's "use both CPU and GPU").
**Build:** chunked AXPY/stencil with 2–4 streams; a heterogeneous workload where the CPU and GPU each take a
fraction of the data, with the split ratio tuned from your measured throughput of each.
**Experiments:** timeline in Nsight Systems before/after overlap; tiny-kernel launch rate with and without graphs.
**Break it:** an async copy from pageable memory (silently synchronous); a deliberately long kernel to trigger TDR
(save your work first: the display driver resets).
**Checkpoint:** When does splitting work between CPU and GPU help, and when does the coordination cost more than it saves?

---

### Part C: Deep-learning kernels (where the course content applies directly)

#### Module 11: Fusion, softmax, layer-norm
**Learn:** element-wise ops are bandwidth problems, so the only lever is bytes moved **[p214, p483–484]**;
kernel fusion; numerically stable softmax (subtract the max; FP16 `exp` overflows above ≈11) **[p495]**;
the three softmax versions **[p496–499]**; **online softmax** (running max + rescaled denominator,
the core of FlashAttention) **[p499]**; layer-norm/RMS-norm with Welford statistics; correctness-first testing **[p500]**.
**Build (CUDA):** unfused `norm → *w → +b` vs fused; softmax v1/v2/v3 (online); report % of measured bandwidth **[p501]**.
**Break it:** softmax without max subtraction on FP16 inputs (inf/NaN); a row too long for v2 (spills).

#### Module 12: Precision, quantisation & sparsity on your hardware
**Learn:** number formats: int, two's complement, fixed point, FP32/TF32/FP16/BF16/FP8/FP4/MX **[p264–271]**;
quantisation: linear vs non-linear, scale and zero-point, symmetric vs asymmetric, clipping, static vs
dynamic, per-tensor/per-channel/group granularity, QAT vs PTQ **[p272–310]**; binary nets and XNOR/popcount
**[p315–337]**; SVD / low-rank **[p375–384]**; pruning granularity **[p242–249]**; **the hardware gate**: a format is
fast only if the silicon has units for it **[p811–812]**. On sm_86 that means TF32/FP16/BF16/INT8/INT4 tensor ops,
**no FP8**, and 2:4 structured sparsity.
**Build:** quantise/dequantise kernels (symmetric/asymmetric, per-tensor/per-channel), measure error vs bits;
INT8 dot products with `__dp4a`; W8A16 GEMV (dequantise in registers); unstructured sparse (CSR SpMV) vs dense
to show why random pruning gives no speedup; 2:4 structured sparsity with cuSPARSELt (optional).
**Experiments:** GEMV time FP32 vs FP16 vs INT8 weights. It's memory-bound, so time ≈ bytes.
**Checkpoint:** Why does weight-only quantisation speed up decode but not prefill **[p812]**?

#### Module 13: The Python layer: PyTorch, custom ops, Triton (the course's own toolchain)
**Setup:** install the **CUDA build** of PyTorch (yours is `+cpu`). For Triton, either use WSL2 (official
Linux wheels, recommended) or the community `triton-windows` package.
**Learn:** what PyTorch does per op **[p483]**; `torch.cuda` timing and `torch.profiler`; wrap your own CUDA
kernels as PyTorch extensions (`load_inline`); `torch.compile` → Inductor → generated Triton **[p485]**;
the Triton model: one program, one tile, masks **[p489–493]**; `tl.dot`, strides, the tiled matmul **[p502–510]**;
autotuning (a search problem like the HPO grid/random search in **[p410]**) **[p511–512]**; Triton's place among
CUDA / Gluon / Helion **[p515–516]**.
**Build:** re-implement vector add, softmax (3 versions) and matmul in Triton. **Compare against your CUDA versions
and against PyTorch.** Show which decisions Triton made for you (inspect its generated PTX).
**Checkpoint:** What does Triton hide that you managed by hand in Modules 6–9 **[p488, p493]**?

#### Module 14: A neural network on your own kernels (training)
**Learn:** forward/backward computation, chain rule, backprop **[p55–100]**; gradient descent, SGD, mini-batch
**[p101–112]**; layers and losses (linear, ReLU, softmax, cross-entropy) **[p113–123]**; mixed precision and loss scaling.
**Build:** a 2–3 layer MLP for MNIST written with your own GEMM / element-wise / softmax kernels, forward and
backward; check gradients against PyTorch autograd.
**Experiments:** time per step vs batch size (GEMM shapes grow with batch size, so arithmetic intensity grows too);
where the time goes (Nsight Systems).

#### Module 15 (capstone): Transformer inference on a 4 GB GPU
**Learn:** attention, multi-head, masking, layer norm, the modern decoder block **[p566–618]**; attention intensity,
fused vs unfused **[p216]**; **KV cache** and its memory cost **[p656–662]**; **prefill = GEMM (compute-bound),
decode = GEMV (memory-bound); decode intensity = batch size** **[p795–797]**; memory as the budget, paged KV
**[p799–803]**; continuous batching, TTFT/ITL/throughput **[p804–807]**; speculative decoding **[p679–690, p808]**;
LoRA serving (optional) **[p781–789]**.
**Build:**
1. Naive attention (materialise S×S) → **FlashAttention-style fused kernel** (tiling + online softmax) in CUDA,
   then Triton. Measure the 17× traffic reduction claimed in **[p216]** at your sizes.
2. A small GPT-style model (e.g. GPT-2 small, 124 M params ≈ 250 MB FP16) running on your kernels:
   prefill + decode loop with a KV cache.
3. Redo the **[p800]** KV-cache budget for *your* model and 4 GB. How many concurrent sequences fit?
4. **Measure tokens/s vs batch size** and find *your* GPU's batch-size knee (predicted near the ridge point).
5. W8A16 weights from Module 12 → measure decode speedup. Optional: tiny draft model + speculative decoding.

**Checkpoint:** Explain, using numbers you measured, why batch-1 chat leaves most of the GPU idle.

---

### Part D: Portability and scale (planned in v1 as Chats 3–4)

#### Module 16: Toolchains & portability
CMake for the whole repo (MSVC + nvcc); **WSL2 Ubuntu** with GCC/Clang + OpenMP 5.x (`task`, `simd`, and
**`target` offload to the GPU**) and Linux CUDA; compare the same code across MSVC/GCC/Clang. Survey other
ways to write parallel code, one small example each: C++17 parallel algorithms (`std::execution::par`), OpenMP
offload, SYCL, HIP (`hipify` your CUDA code: this is how the course's AMD world maps onto yours **[p198]**), Vulkan compute.
Check CUDA's host-compiler compatibility table before mixing compilers (Chat 1 lesson).

#### Module 17: Distributed / multi-device concepts (simulated locally)
**Learn:** data vs model vs pipeline vs tensor parallelism **[p697–701]**; topologies (parameter server, ring,
P2P/gossip) **[p702–713]**; communication cost and BSP/SSP/ASP synchronisation **[p714–725]**; all-reduce;
why one GPU is or is not enough **[p813–815]**.
**Build:** MS-MPI (or multiple processes) on your 4 cores: a ring all-reduce; data-parallel training of your
Module 14 MLP across processes; measure compute vs communication time; treat CPU + GPU as two unequal "devices".

#### Optional extensions
- FFT convolution with cuFFT vs direct convolution **[p865–870]**; linear attention / scan-based models **[p874–888]**
- Stencils (heat equation): halo exchange, shared-memory tiling, temporal blocking
- Course topics not tied to kernels (NAS, distillation, RLHF/GRPO): read for context. Distillation connects to
  speculative-decoding drafts **[p562]**; GRPO's memory section **[p842]** is a roofline-style budget exercise.

---

## 4. Course ↔ project map

| Course topic | Pages | Where it is applied |
|---|---|---|
| Why acceleration, Moore's law, DSAs | 21–47 | M0 |
| DNN forward/backward, backprop, SGD, layers | 55–125 | M14 |
| CNNs, ResNet, transformers overview | 126–141 | M14, M15 |
| GPU execution model, warp vs wavefront, matrix cores | 191–202 | M5, M9 |
| Memory hierarchy, bytes per FLOP | 203–207 | M1, M4, M6 |
| Peak, arithmetic intensity, roofline, worked examples | 208–220 | **all modules** (M1 builds it) |
| Architecture as parameters, ask the device, spec traps | 221–229 | M1, M5 |
| Pruning | 237–263 | M12 |
| Number formats, quantisation | 264–310 | M12 |
| BNNs, encoding, SVD/low-rank | 311–395 | M12 |
| NAS, HPO search | 396–478 | M13 (autotuning as search) |
| Triton kernels, fusion, softmax, tiled matmul, autotune | 479–517 | M11, M13, M9 |
| Knowledge distillation | 518–563 | M15 (draft models) |
| Attention, transformers | 564–649 | M15 |
| KV cache, throughput vs latency, batch size | 650–675 | M15 |
| Speculative decoding, distributed learning | 676–727 | M15, M17 |
| LoRA / PEFT | 728–789 | M15 (optional) |
| Serving: prefill/decode, KV budget, batching, low precision | 790–816 | M15, M12 |
| GRPO | 817–844 | optional reading |
| Long convolutions, SSMs, linear attention | 845–889 | optional extension |

**Not covered by the course, and covered here:** CPU threading and OpenMP, SIMD, CPU caches and benchmarking
methodology, CUDA C++ itself (the course uses Triton/HIP), synchronisation and races, reductions/scans/atomics,
streams and asynchrony, profilers and sanitisers, PCIe and host↔device transfers, Windows/WDDM behaviour,
floating-point determinism, heterogeneous CPU+GPU work splitting, toolchain portability.

---

## 5. Failure-mode catalogue ("all possible scenarios")

Each scenario is reproduced deliberately in the listed module. Its symptom and fix go in that module's `NOTES.md`.

| Scenario | Symptom | Diagnose with | Module |
|---|---|---|---|
| Unoptimised build / dead-code elimination | Implausibly slow or 0 s timings | Compiler flags, look at assembly | 1 |
| Cold start, turbo, thermals, battery | High variance, first run slow | Warm-up, median, power plan | 1 |
| Memory-bandwidth saturation | Thread/SIMD scaling flattens | Roofline, STREAM | 1–3 |
| Data race | Wrong result that changes from run to run | Reasoning; `racecheck` on GPU | 2, 7 |
| False sharing | Parallel code slower than serial | Pad to 64 B | 2 |
| Load imbalance | Some threads idle | `schedule(dynamic)` | 2 |
| Oversubscription / SMT limits | Gains stop at 4 threads | Scaling curve | 2 |
| Failed vectorisation (aliasing, dependencies) | No SIMD speedup | `/Qvec-report:2` | 3 |
| FP non-associativity | Parallel sum ≠ serial sum | Tolerance-based compare, Kahan | 3, 7 |
| Poor locality / bad stride | 10× slowdown | Loop order, tiling | 4, 6 |
| Missing bounds check / out-of-bounds | Silent corruption, crash later | `compute-sanitizer` memcheck | 5 |
| Async error reporting | Error appears at a later, unrelated call | Check after sync; `CUDA_LAUNCH_BLOCKING=1` | 5 |
| Wrong `-arch` / PTX JIT | Slow first launch | `-arch=sm_86`, `cuobjdump` | 5 |
| PCIe-bound offload | GPU slower than CPU end to end | Nsight Systems | 5, 10 |
| Uncoalesced access | Low achieved bandwidth | Nsight Compute memory chart | 6 |
| Shared-memory bank conflicts | Shared tile slower than expected | Nsight Compute, padding | 6 |
| Divergence | Warp efficiency drops | Nsight Compute | 7 |
| Barrier in divergent code / missing sync | Hang or garbage | `synccheck`, `racecheck` | 7 |
| Atomic contention | Histogram slows on skewed data | Privatisation | 7 |
| Register spills / low occupancy | GEMM slows as tile grows | `-Xptxas -v`, occupancy | 9 |
| Launch-overhead bound | Many tiny kernels, idle GPU | Nsight Systems, CUDA Graphs | 10 |
| Pageable async copy | No overlap | Pinned memory | 10 |
| TDR watchdog | Display flickers, kernel killed | Split long kernels | 10 |
| Overflow / underflow in low precision | inf/NaN | Max subtraction, FP32 accumulation | 11, 12 |
| Format without hardware support | Low precision but no speedup | Check sm_86 capabilities | 12 |
| Out of memory on 4 GB | `cudaErrorMemoryAllocation` | KV-cache budget maths | 15 |
| Non-contiguous tensor in a custom kernel | Wrong only for transposed inputs | Pass strides **[p508]** | 13 |

---

## 6. Suggested order & effort

| Phase | Modules | Rough effort |
|---|---|---|
| Finish what was started | 1 (review + harness + cache sweep), 2 (scaling, races, false sharing) | 2–3 weeks |
| CPU foundations | 0 (in parallel with 1), 3, 4 | 2–3 weeks |
| GPU core | 5, 6, 7, 8 | 4–5 weeks |
| GPU performance | 9, 10 | 3–4 weeks |
| DL kernels | 11, 12, 13 | 3–4 weeks |
| Capstone | 14, 15 | 3–5 weeks |
| Portability/scale | 16, 17 | 2–3 weeks, or interleave |

**Immediate next steps:**
1. Rebuild both AXPY programs with explicit `/O2` and record the flags in a `build.bat`.
2. Create `common/bench.h` from `benchmark_utils.h` and switch both programs to it.
3. Add the N-sweep (1 K → 100 M) and the 1/2/4/8 thread-scaling run, writing CSVs into `results/`.
4. Write `01_measurement/NOTES.md` explaining the five review points in Module 1 in your own words.
