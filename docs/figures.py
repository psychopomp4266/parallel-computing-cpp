"""Figures for learn.pdf: charts from results/*.csv, concept diagrams, flowcharts.

make_all(out_dir) -> {section_id: [(svg_path_relative_to_docs, caption), ...]}

Style (dataviz skill, static-print variant): validated categorical palette in
fixed slot order, one y-axis per chart, 2 px lines, >= 8 px markers, thin bars
with surface gaps, recessive grid, legend for >= 2 series, text in text inks.
Numbers that exist only in a module's NOTES.md (not in a CSV) are hard-coded
below with a comment saying so.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Validated categorical palette (dataviz references/palette.md, light mode), fixed order.
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TINT = ["#e3effc", "#fdebe1", "#dcf6ef", "#fdf2d6", "#fcebf2", "#dcefe0", "#e9e4fb", "#fce3e3"]
TEXT, TEXT2, GRID, SURF = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5,
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
    "lines.markersize": 6, "svg.fonttype": "none", "figure.facecolor": SURF,
})

OUT: Path = None
FIGS = defaultdict(list)


def rows(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name, section, caption):
    path = OUT / f"{name}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    FIGS[section].append((f"learn_assets/{path.name}", caption))


def bar_labels(ax, bars, fmt="{:.1f}", inside=False):
    for b in bars:
        w = b.get_width() if b.get_width() > b.get_height() and ax.name != "polar" and False else None
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT)


def hbar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        w = b.get_width()
        ax.annotate(fmt.format(w), (w, b.get_y() + b.get_height() / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)


# ----------------------------------------------------------------------------
# Diagram helpers (boxes + arrows)
# ----------------------------------------------------------------------------

def box(ax, x, y, w, h, text, slot=0, kind="step", fs=8.5):
    """kind: step (rounded), decision (yellow tint), end (green), bad (red)."""
    slot = {"decision": 3, "end": 5, "bad": 7}.get(kind, slot)
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       linewidth=1.2, edgecolor=S[slot], facecolor=TINT[slot])
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=TEXT, wrap=True)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.0, ly=0.0):
    ax.annotate("", (x2, y2), (x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.1, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8, color=TEXT2,
                ha="center", va="center", backgroundcolor=SURF)


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------------
# Front matter
# ----------------------------------------------------------------------------

def fig_method():
    fig, ax = canvas(9.5, 2.3, (0, 10), (0, 2.4))
    steps = ["1. Predict\n(write it down)", "2. Build the\nsmallest version", "3. Verify\ncorrectness",
             "4. Measure\n(warm-up, median)", "5. Explain\nthe gap", "6. Break it\non purpose"]
    xs = [0.85 + i * 1.66 for i in range(6)]
    for i, (x, t) in enumerate(zip(xs, steps)):
        box(ax, x, 1.55, 1.4, 0.9, t, slot=i)
        if i:
            arrow(ax, xs[i - 1] + 0.7, 1.55, x - 0.7, 1.55)
    ax.annotate("", (xs[0], 1.05), (xs[4], 1.05),
                arrowprops=dict(arrowstyle="-|>", color=S[7], lw=1.1, connectionstyle="arc3,rad=0.25"))
    ax.text(5.0, 0.25, "prediction failed?  form hypotheses, design a test that tells them apart, "
            "then go round again", ha="center", fontsize=8.5, color=S[7])
    save(fig, "method_flow", "front", "The method used for every experiment in this project.")


def fig_roadmap():
    fig, ax = canvas(9.5, 3.2, (0, 10), (0, 3.4))
    parts = [("A. CPU foundations", ["0 Mental model", "1 Measurement", "2 Threads", "3 SIMD", "4 Memory & GEMM"], 0),
             ("B. GPU (CUDA)", ["5 First kernels", "6 Memory", "7 Sync/reduce", "8 Profiling", "9 GEMM", "10 Async"], 1),
             ("C. DL kernels", ["11 Fusion", "12 Precision", "13 Triton", "14 Training", "15 LLM inference"], 2),
             ("D. Scale", ["16 Portability", "17 Distributed"], 6)]
    y = 3.0
    for title, mods, slot in parts:
        ax.text(0.05, y, title, fontsize=9.5, fontweight="bold", color=S[slot], va="center")
        for i, m in enumerate(mods):
            done = m.split()[0] in {"1", "2", "3"}
            box(ax, 2.55 + i * 1.25, y, 1.15, 0.5, m + ("  ✓" if done else ""), slot=slot,
                kind="end" if done else "step", fs=7.8)
        y -= 0.85
    save(fig, "roadmap", "front", "Project roadmap (PLAN.md). Green = finished modules.")


# ----------------------------------------------------------------------------
# Module 1
# ----------------------------------------------------------------------------

def fig_1_1():
    # values from 01_measurement/NOTES.md (Experiment 1.1), medians of two runs
    names = ["/Od", "original exe", "/O2 (SSE2)", "/O2 /arch:AVX2", "/O2 /arch:AVX512"]
    ms = [54.5, 6.1, 5.0, 4.3, 5.9]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bars = ax.barh(names[::-1], ms[::-1], height=0.55, color=S[0])
    hbar_labels(ax, bars, "{:.1f} ms")
    ax.set_xlabel("median time per AXPY pass, N = 10 M (ms)  -  lower is faster")
    ax.set_title("Same source, five builds")
    ax.grid(axis="y", visible=False)
    save(fig, "1_1_flags", "1.1", "Build flags decide which limit you hit: /Od is instruction-bound, "
         "every /O2 build is memory-bound, so SIMD width barely matters.")


def fig_1_2():
    data = defaultdict(list)
    for r in rows("axpy_size_sweep.csv"):
        data[r["kernel"]].append((float(r["working_set_bytes"]) / 1024, float(r["GBps_median"])))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, k in enumerate(["axpy", "axpy_nt", "copy", "copy_nt"]):
        xs, ys = zip(*data[k])
        ax.plot(xs, ys, marker="o", markersize=3.5, color=S[i], label=k)
    ax.set_xscale("log", base=2)
    for kb, name in [(48, "L1 48 KB"), (1280, "L2 1.25 MB"), (12288, "L3 12 MB")]:
        ax.axvline(kb, color=TEXT2, lw=0.8, ls="--")
        ax.text(kb * 1.08, 400, name, fontsize=8, color=TEXT2)
    ax.set_xlabel("working set (KB, log scale)")
    ax.set_ylabel("GB/s (bytes the program asks for)")
    ax.set_title("One core: bandwidth falls in steps as data leaves each cache level")
    ax.legend(loc="upper right", ncol=4)
    save(fig, "1_2_sweep", "1.2", "AXPY ~300 GB/s in L1, ~175 in L2, 100→50 in L3, ~32 GB/s from DRAM. "
         "Streaming stores (_nt) bypass the cache and lose whenever data would have fitted. "
         "Data: results/axpy_size_sweep.csv")


def fig_1_3():
    pf = rows("peak_flops.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    ax = axs[0]
    for part, slot, lab in [("A_fwd", 0, "forward sweep"), ("A_bwd", 1, "backward sweep")]:
        pts = sorted((int(r["chains"]), float(r["GFLOPs"])) for r in pf if r["part"] == part)
        ax.plot(*zip(*pts), marker="o", color=S[slot], label=lab)
    ax.axhline(136, color=TEXT2, ls="--", lw=0.8)
    ax.text(1, 139, "peak 32 FLOP/cycle × 4.26 GHz ≈ 136", fontsize=8, color=TEXT2)
    ax.axvspan(14, 25, color=TINT[7])
    ax.text(19.5, 30, "registers\nspill", ha="center", fontsize=8, color=S[7])
    ax.set_xlabel("independent FMA chains (AVX2, 1 core)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("ILP: more independent chains fill the FMA units")
    ax.legend(loc="lower right")

    ax = axs[1]
    best = defaultdict(float)
    for r in pf:
        if r["part"] == "B":
            best[r["isa"]] = max(best[r["isa"]], float(r["GFLOPs"]))
    names = ["scalar", "sse", "avx2", "avx512"]
    lanes = ["1 lane", "4 lanes", "8 lanes", "16 lanes"]
    bars = ax.bar([f"{n}\n{l}" for n, l in zip(names, lanes)], [best[n] for n in names], width=0.5, color=S[0])
    bar_labels(ax, bars, "{:.0f}")
    ax.set_ylabel("GFLOP/s (1 core)")
    ax.set_title("SIMD width: AVX-512 = AVX2 at peak on this chip")
    ax.grid(axis="x", visible=False)
    save(fig, "1_3_ilp_simd", "1.3", "Left: one dependent chain uses ~1/10 of the core; ~10–12 chains saturate it; "
         "16+ spill registers. Right: lanes multiply throughput until the FMA units are full. "
         "Data: results/peak_flops.csv")

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    ax = axs[0]
    c = sorted((int(r["threads"]), float(r["GFLOPs"])) for r in pf
               if r["part"] == "C" and r["isa"] == "avx2")
    ax.plot(*zip(*c), marker="o", color=S[0], label="measured")
    ax.plot([1, 4], [c[0][1], 4 * c[0][1]], ls="--", color=TEXT2, label="perfect scaling")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("cores (one pinned thread each)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Cores: 3.7× on 4 (clock drops under load)")
    ax.legend()
    ax = axs[1]
    groups = [2, 4, 10]
    labels = [("1 thread", "spread", 1), ("2 threads, same core", "pack", 2), ("2 threads, 2 cores", "spread", 2)]
    w = 0.26
    for i, (lab, pl, t) in enumerate(labels):
        vals = []
        for ch in groups:
            v = [float(r["GFLOPs"]) for r in pf if r["part"] == "D" and int(r["chains"]) == ch
                 and r["placement"] == pl and int(r["threads"]) == t]
            vals.append(v[0] if v else 0)
        ax.bar([g + (i - 1) * w for g in range(3)], vals, width=w - 0.03, color=S[i], label=lab)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{g} chains" for g in groups])
    ax.set_ylabel("GFLOP/s")
    ax.set_title("SMT helps only when one thread leaves units idle")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "1_3_cores_smt", "1.3", "Left: core scaling. Right: two threads on one core (SMT, orange) double "
         "a 2-chain kernel but add nothing to a 10-chain kernel that already fills the units. "
         "Data: results/peak_flops.csv")

    # Measured roofline
    fig, ax = plt.subplots(figsize=(8, 3.8))
    import numpy as np
    x = np.logspace(-2, 3, 200)
    for peak, bw, lab, slot in [(136, 32, "1 core: 136 GFLOP/s, 32 GB/s", 0), (500, 40, "4 cores: ~500 GFLOP/s, ~40 GB/s", 1)]:
        ax.plot(x, np.minimum(peak, bw * x), color=S[slot], lw=2, label=lab)
        ax.annotate(f"ridge {peak / bw:.0f}", (peak / bw, peak), xytext=(4, -12), textcoords="offset points",
                    fontsize=8, color=S[slot])
    pts = [("AXPY (DRAM)", 2 / 12, 32 * 2 / 12, 2), ("float sum, naive\n(latency-bound)", 0.25, 1.05, 7),
           ("poly, 4 cores", 64, 459, 5), ("sum AVX2 ×8, L1", 0.25, 52, 6)]
    for lab, xi, yi, slot in pts:
        ax.plot(xi, yi, "o", color=S[slot], markersize=8, markeredgecolor=SURF, markeredgewidth=1.5)
        ax.annotate(lab, (xi, yi), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte from DRAM)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("This laptop's measured CPU roofline")
    ax.legend(loc="lower right")
    save(fig, "1_3_roofline", "1.3", "Measured roofline. Points below the roof are limited by something else "
         "(e.g. the naive sum by add latency). The L1 sum sits above the DRAM roof because its data comes from "
         "L1, not DRAM. Course: ECE226 p208–220. Numbers: results/machine_profile.md")


def fig_1_4():
    # values from 01_measurement/NOTES.md (Experiment 1.4)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    cats = ["result unused", "keep(result)", "result printed"]
    o2, od = [0.0, 145, 116], [331, 270, 250]
    xs = range(3)
    b1 = ax.bar([x - 0.17 for x in xs], o2, width=0.3, color=S[0], label="/O2")
    b2 = ax.bar([x + 0.17 for x in xs], od, width=0.3, color=S[1], label="/Od")
    for b, v in zip(b1, o2):
        ax.annotate("0 ms: loop deleted" if v == 0 else f"{v:.0f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    bar_labels(ax, b2, "{:.0f}")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(cats)
    ax.set_ylabel("ms for 100 M-float sum")
    ax.set_title("Dead-code elimination: an unused result lets the optimiser delete the work")
    ax.legend()
    ax.grid(axis="x", visible=False)
    save(fig, "1_4_dce", "1.4", "Always consume results (benchmark::keep) and sanity-check against "
         "physical limits.")


# ----------------------------------------------------------------------------
# Module 2
# ----------------------------------------------------------------------------

def fig_2_1():
    bw = rows("bandwidth_threads.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axs[0]
    # match on N (elements): working_set_bytes is written as e.g. 5.36871e+08 in the CSV
    sel = [(16384, "128 KB"), (262144, "2 MB"), (4194304, "32 MB"), (67108864, "512 MB")]
    for i, (n, lab) in enumerate(sel):
        pts = sorted((int(r["threads"]), float(r["GBps_median"])) for r in bw
                     if r["kernel"] == "axpy" and int(r["N"]) == n)
        ax.plot(*zip(*pts), marker="o", color=S[i], label=f"working set {lab}")
    ax.set_yscale("log")
    ax.set_xlabel("threads (pinned, spread)")
    ax.set_ylabel("AXPY GB/s (log)")
    ax.set_title("In cache: scales (even superlinearly). DRAM: flat")
    ax.legend(fontsize=8)
    ax = axs[1]
    for i, k in enumerate(["read", "axpy", "copy", "copy_nt"]):
        pts = sorted((int(r["threads"]), float(r["GBps_median"])) for r in bw
                     if r["kernel"] == k and float(r["working_set_bytes"]) >= 2.6e8)
        ax.plot(*zip(*pts), marker="o", color=S[i], label=k)
    ax.axhline(51.2, color=TEXT2, ls="--", lw=0.8)
    ax.text(1.1, 52.5, "theoretical 51.2 GB/s", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 60)
    ax.set_xlabel("threads")
    ax.set_ylabel("GB/s, largest working set")
    ax.set_title("DRAM saturates after ~2 threads")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    save(fig, "2_1_threads_bw", "2.1", "Left: 128 KB split over 4 cores fits in each L1 → 7× on 4 threads. "
         "Right: the shared DRAM bus saturates at 35–50 GB/s. Data: results/bandwidth_threads.csv")


def fig_2_2():
    sc = rows("scaling.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax = axs[0]
    for i, k in enumerate(["poly", "axpy"]):
        pts = sorted((int(r["threads"]), float(r["speedup"])) for r in sc if r["part"] == "A" and r["kernel"] == k)
        ax.plot(*zip(*pts), marker="o", color=S[i], label=f"{k} ({'compute' if k == 'poly' else 'memory'}-bound)")
    ax.plot([1, 4], [1, 4], ls="--", color=TEXT2, label="perfect (up to 4 cores)")
    ax.axvspan(4.5, 8.5, color=TINT[3])
    ax.text(6.5, 0.6, "threads share cores", ha="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_title("Strong scaling")
    ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    ser = {int(r["N"]): float(r["median_s"]) for r in sc if r["part"] == "B" and r["kernel"] == "axpy_serial"}
    par = {int(r["N"]): float(r["median_s"]) for r in sc if r["part"] == "B" and r["kernel"] == "axpy_par4"}
    ns = sorted(ser)
    ax.plot(ns, [ser[n] * 1e6 for n in ns], marker="o", color=S[0], label="serial")
    ax.plot(ns, [par[n] * 1e6 for n in ns], marker="o", color=S[1], label="4 threads")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("AXPY elements")
    ax.set_ylabel("µs (log)")
    ax.set_title("Fork-join overhead: parallel loses below ~16–64 K")
    ax.legend()
    save(fig, "2_2_scaling", "2.2", "Left: compute-bound work scales with cores, memory-bound stalls at ~1.2×; "
         "5–7 threads are stragglers under a static schedule. Right: each parallel region costs ~0.4 µs, so "
         "small loops lose. Data: results/scaling.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    sfrac = [0.0, 0.05, 0.10, 0.25, 0.50]
    for i, T in enumerate([2, 4, 8]):
        meas = []
        for s in sfrac:
            v = [float(r["speedup"]) for r in sc if r["part"] == "C" and int(r["threads"]) == T
                 and abs(float(r["serial_fraction"]) - s) < 1e-9]
            meas.append(v[0] if v else float("nan"))
        ax.plot(sfrac, meas, marker="o", color=S[i], label=f"measured, {T} threads")
        ax.plot(sfrac, [1 / (s + (1 - s) / min(T, 4)) for s in sfrac], ls="--", color=S[i], lw=1)
    ax.set_xlabel("serial fraction s")
    ax.set_ylabel("speedup")
    ax.set_title("Amdahl's law: dashed = 1 / (s + (1−s)/cores)")
    ax.legend(fontsize=8)
    save(fig, "2_2_amdahl", "2.2", "Measured speedups follow Amdahl's law; any serial part caps the gain "
         "(s = 0.5 → never above 2×). Dashed lines use min(T, 4) cores. Data: results/scaling.csv")

    # Decision tree: will more threads help?
    fig, ax = canvas(9.5, 4.6, (0, 10), (0, 5))
    box(ax, 5, 4.5, 3.6, 0.6, "Will more threads make this loop faster?", slot=0)
    box(ax, 5, 3.55, 3.4, 0.6, "Is the loop big enough?\n(≳ 30–60 K cheap elements here)", kind="decision")
    box(ax, 1.4, 3.55, 2.2, 0.6, "No: fork-join overhead\nwins. Stay serial.", kind="bad")
    box(ax, 5, 2.55, 3.4, 0.6, "What limits it? (roofline:\nintensity vs ridge)", kind="decision")
    box(ax, 1.6, 1.55, 2.8, 0.75, "Memory-bound (DRAM):\n~2 threads saturate the bus.\nFix data movement instead.", kind="bad")
    box(ax, 5, 1.55, 2.6, 0.75, "Compute-bound:\nscales with cores\n(SMT only if latency-bound)", kind="end")
    box(ax, 8.4, 1.55, 2.6, 0.75, "Shared writes?\nuse reduction / private,\npad against false sharing", kind="decision")
    box(ax, 5, 0.4, 6.4, 0.55, "Uneven work or uneven cores?  →  schedule(dynamic, chunk ≫ 10 ns of work)", kind="decision")
    arrow(ax, 5, 4.2, 5, 3.85)
    arrow(ax, 3.3, 3.55, 2.5, 3.55, "no")
    arrow(ax, 5, 3.25, 5, 2.85, "yes", lx=0.25)
    arrow(ax, 3.9, 2.35, 2.3, 1.95, "low intensity", lx=-0.35, ly=0.1)
    arrow(ax, 5, 2.25, 5, 1.95, "high", lx=0.25)
    arrow(ax, 6.2, 2.35, 7.6, 1.95, "also check", lx=0.4, ly=0.1)
    arrow(ax, 5, 1.17, 5, 0.68)
    save(fig, "2_tree_threads", "2.5", "Decision tree distilled from Module 2 (experiments 2.1–2.5).")


def fig_2_2b():
    # values from 02_cpu_threads/NOTES.md (Investigation 2.2b), round 1, µs per region
    modes = ["A: re-pin\nevery region", "B: pin once", "C: no pinning", "D: 4 threads,\nre-pin", "E: pin_cached\n(the fix)"]
    med = [2.3, 0.7, 0.7, 1.5, 0.7]
    p90 = [2.6, 0.7, 0.7, 1.6, 0.7]
    worst = [34065, 1163, 39, 662, 566]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    xs = range(5)
    for i, (vals, lab) in enumerate([(med, "median"), (p90, "p90"), (worst, "worst of 2000")]):
        ax.bar([x + (i - 1) * 0.26 for x in xs], vals, width=0.23, color=S[i], label=lab)
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(modes, fontsize=8)
    ax.set_ylabel("µs per parallel region (log)")
    ax.set_title("8-thread regions: typical cost is tiny, the worst case is milliseconds")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "2_2b_regions", "2.2b", "Per-region times for a tiny 8-thread AXPY (2000 regions per mode). "
         "Re-pinning adds ~1.6 µs; every mode with all 8 logical CPUs busy has multi-ms outliers (OS noise). "
         "Source: 02_cpu_threads/diag_small_regions.cpp, numbers from NOTES.md")

    fig, ax = canvas(9.5, 3.6, (0, 10), (0, 3.8))
    nodes = [(1.1, 3.2, "Symptom: 8-thread\nresults 1000× slow"), (3.4, 3.2, "Reproduce\n(3 runs: yes)"),
             (5.7, 3.2, "Read raw columns:\ninner = 1–5, ms/call"), (8.3, 3.2, "Isolate: time single\nregions, 5 modes")]
    for i, (x, y, t) in enumerate(nodes):
        box(ax, x, y, 2.0, 0.75, t, slot=0)
        if i:
            arrow(ax, nodes[i - 1][0] + 1.0, y, x - 1.0, y)
    box(ax, 8.3, 1.9, 2.3, 0.75, "Hypothesis 1: re-pinning\n→ pin_cached", kind="decision")
    box(ax, 5.7, 1.9, 2.3, 0.75, "Symptom MOVED\n(other sizes)", kind="bad")
    box(ax, 3.2, 1.9, 2.4, 0.75, "Hypothesis 2: OS noise +\n1-call calibration poisons\nthe whole measurement", kind="decision")
    box(ax, 3.2, 0.6, 2.6, 0.75, "Fix harness: best-of-7\ncalibration + is_noisy flag", kind="end")
    box(ax, 7.0, 0.6, 3.6, 0.75, "Residual T=8 outliers = real OS noise\n(flagged, not hidden)", kind="end")
    arrow(ax, 8.3, 2.82, 8.3, 2.28)
    arrow(ax, 7.15, 1.9, 6.85, 1.9)
    arrow(ax, 4.55, 1.9, 4.4, 1.9)
    arrow(ax, 3.2, 1.52, 3.2, 0.98)
    arrow(ax, 4.5, 0.6, 5.2, 0.6)
    save(fig, "2_2b_debug_flow", "2.2b", "How the anomaly was debugged: reproduce, read the raw data, isolate, "
         "test one hypothesis at a time. The first fix only moved the symptom.")


def fig_2_3():
    rc = rows("races.csv")
    order = ["serial", "race_opt", "race_mem", "critical", "atomic", "local+atomic", "reduction"]
    import statistics
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for i, T in enumerate([1, 4]):
        vals = []
        for v in order:
            t = [float(r["seconds"]) for r in rc if r["version"] == v and r["threads"] == str(T)]
            vals.append(statistics.median(t) * 1e9 / 4e6 if t else 0)
        ax.bar([x + (i - 0.5) * 0.36 for x in range(len(order))], vals, width=0.33, color=S[i],
               label=f"{T} thread{'s' if T > 1 else ''}")
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("ns per element (log)")
    ax.set_title("Cost of each way to update a shared sum")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    exp = 1998000000
    labs, fr = [], []
    for v in ["race_opt", "race_mem"]:
        for T in [4, 8]:
            res = [int(r["result"]) for r in rc if r["version"] == v and r["threads"] == str(T)]
            labs.append(f"{v}\nT={T}")
            fr.append(100 * statistics.median(res) / exp)
    bars = ax.bar(labs, fr, width=0.5, color=S[7])
    bar_labels(ax, bars, "{:.0f}%")
    ax.axhline(100, color=TEXT2, ls="--", lw=0.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of the correct answer")
    ax.set_title("Racy sums lose most of the work")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", visible=False)
    save(fig, "2_3_races", "2.3", "Left: lock ≫ atomic ≫ private + combine (reduction). Right: race_opt returns "
         "exactly 1/T (the compiler kept per-thread totals in registers; the last store wins). "
         "Data: results/races.csv")

    fig, ax = canvas(9.5, 2.6, (0, 10), (0, 2.8))
    ax.text(0.2, 2.45, "total = 5", fontsize=9, color=TEXT)
    steps = [(0, "Thread A: load total → 5"), (1, "Thread B: load total → 5"), (0, "Thread A: add 1 → 6"),
             (1, "Thread B: add 1 → 6"), (0, "Thread A: store 6"), (1, "Thread B: store 6")]
    for i, (th, t) in enumerate(steps):
        y = 1.85 if th == 0 else 0.95
        box(ax, 1.1 + i * 1.55, y, 1.45, 0.6, t, slot=th, fs=7.5)
    ax.text(0.05, 1.85, "A", fontsize=10, fontweight="bold", color=S[0], va="center")
    ax.text(0.05, 0.95, "B", fontsize=10, fontweight="bold", color=S[1], va="center")
    ax.annotate("", (9.7, 0.35), (0.4, 0.35), arrowprops=dict(arrowstyle="-|>", color=TEXT2))
    ax.text(5, 0.12, "time →", fontsize=8, color=TEXT2, ha="center")
    ax.text(9.9, 2.45, "result 6, not 7: one update lost", fontsize=9, color=S[7], ha="right")
    save(fig, "2_3_race_timeline", "2.3", "A data race: `total += 1` is load, add, store. Interleaved, one "
         "thread's update overwrites the other's.")


def fig_2_4():
    fs_ = rows("false_sharing.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    cfg = [("1", "spread", "1 thread"), ("2", "pack", "2 threads, same core"), ("2", "spread", "2 cores"),
           ("4", "spread", "4 cores"), ("8", "spread", "8 threads")]
    for ax, mode in zip(axs, ["atomic", "plain"]):
        for i, (t, pl, lab) in enumerate(cfg):
            pts = sorted((int(r["stride_bytes"]), float(r["ns_per_increment_median"])) for r in fs_
                         if r["mode"] == mode and r["threads"] == t and r["placement"] == pl)
            ax.plot(*zip(*pts), marker="o", color=S[i], label=lab)
        ax.set_xscale("log", base=2)
        ax.axvline(64, color=TEXT2, ls="--", lw=0.8)
        ax.text(68, ax.get_ylim()[1] * 0.92, "64 B = one cache line", fontsize=7.5, color=TEXT2)
        ax.set_xlabel("distance between counters (bytes)")
        ax.set_ylabel("ns per increment")
        ax.set_title(f"{mode} increments")
    axs[0].legend(fontsize=7.5)
    save(fig, "2_4_false_sharing", "2.4", "Counters closer than 64 B share a cache line. Atomics (left) show "
         "classic false sharing: 4× on 2 cores, 10.6× on 4, 22× on 8 threads. Plain stores (right) show it once "
         "the loop is fast, plus the 128 B adjacent-line effect. Data: results/false_sharing.csv")

    fig, ax = canvas(9.5, 2.5, (0, 10), (0, 2.6))
    for i in range(8):
        slot = 0 if i < 4 else 1
        ax.add_patch(Rectangle((1.2 + i * 0.95, 1.2), 0.9, 0.6, facecolor=TINT[i % 4 if False else (0 if i % 2 == 0 else 1)],
                               edgecolor=S[0 if i % 2 == 0 else 1], lw=1))
        ax.text(1.65 + i * 0.95, 1.5, f"cnt[{i}]", ha="center", va="center", fontsize=8, color=TEXT)
    ax.add_patch(Rectangle((1.15, 1.15), 7.65, 0.7, fill=False, edgecolor=S[7], lw=1.6, ls="--"))
    ax.text(5, 2.1, "ONE 64-byte cache line holds 8 counters (8 B each)", ha="center", fontsize=9, color=S[7])
    box(ax, 1.65, 0.4, 1.6, 0.45, "core 0 writes cnt[0]", slot=0, fs=7.5)
    box(ax, 3.55, 0.4, 1.6, 0.45, "core 1 writes cnt[2]", slot=1, fs=7.5)
    ax.text(7.4, 0.4, "each write needs exclusive ownership →\nthe line bounces between cores (MESI)",
            fontsize=8, color=TEXT2, ha="center", va="center")
    ax.text(5, -0.05, "Fix: pad each counter to its own line (alignas(64), or 128 on Intel)",
            ha="center", fontsize=8.5, color=S[5])
    save(fig, "2_4_cacheline", "2.4", "False sharing: different variables, same cache line.")


def fig_2_5():
    sc = rows("scheduling.csv")
    order = ["static", "static,1", "dynamic,1", "dynamic,16", "guided"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for i, T in enumerate(["4", "6", "8"]):
        vals = [next(float(r["speedup_vs_serial"]) for r in sc if r["part"] == "A" and r["schedule"] == s
                     and r["threads"] == T) for s in order]
        ax.bar([x + (i - 1) * 0.27 for x in range(5)], vals, width=0.24, color=S[i], label=f"{T} threads")
    ax.set_xticks(range(5))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("speedup vs serial")
    ax.set_title("Mandelbrot (418× uneven rows)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    vals = [next(float(r["median_s"]) for r in sc if r["part"] == "B" and r["schedule"] == s) * 1e9 / (1 << 20)
            for s in order]
    bars = ax.bar(order, vals, width=0.5, color=S[0])
    ax.set_yscale("log")
    bar_labels(ax, bars, "{:.3f}")
    ax.set_ylabel("ns per item (log)")
    ax.set_title("Uniform cheap work: schedule overhead")
    ax.tick_params(axis="x", labelsize=7.5, rotation=20)
    ax.grid(axis="x", visible=False)
    save(fig, "2_5_scheduling", "2.5", "Left: dynamic balances uneven rows (and uneven cores at 6 threads); SMT "
         "pushes Mandelbrot to 6.7× on 4 cores. Right: dynamic,1 pays one contended atomic per item (660× "
         "slower than static). Data: results/scheduling.csv")

    import numpy as np
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 1.9))
    rows_cost = np.concatenate([np.full(4, 0.1), np.full(8, 1.0), np.full(4, 0.1)])
    for ax, (title, owner) in zip(axs, [("static: 4 contiguous blocks", [i // 4 for i in range(16)]),
                                        ("static,1 / dynamic: interleaved", [i % 4 for i in range(16)])]):
        for i, (c, o) in enumerate(zip(rows_cost, owner)):
            ax.add_patch(Rectangle((i, 0), 0.92, c, facecolor=S[o], edgecolor=SURF))
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 1.15)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        loads = [sum(c for c, o in zip(rows_cost, owner) if o == t) for t in range(4)]
        ax.set_xlabel("rows (height = cost); colour = thread.  per-thread load: " +
                      " / ".join(f"{x:.1f}" for x in loads), fontsize=7.5)
    save(fig, "2_5_assign", "2.5", "Why static loses on Mandelbrot: the expensive middle rows all land on two "
         "threads. Interleaving or dynamic hand-out spreads them.")


# ----------------------------------------------------------------------------
# Module 3
# ----------------------------------------------------------------------------

def fig_3_1():
    pr = {r["case"]: float(r["speedup"]) for r in rows("vec_cases_precise_r1.csv")}
    fa = {r["case"]: float(r["speedup"]) for r in rows("vec_cases_fast_r1.csv")}
    cases = list(pr)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = range(len(cases))
    ax.barh([i + 0.2 for i in y], [pr[c] for c in cases], height=0.36, color=S[0], label="/fp:precise")
    ax.barh([i - 0.2 for i in y], [fa[c] for c in cases], height=0.36, color=S[1], label="/fp:fast")
    ax.set_xscale("log")
    ax.axvline(1, color=TEXT2, lw=0.8)
    ax.axvline(8, color=TEXT2, lw=0.8, ls="--")
    ax.text(8.3, len(cases) - 0.6, "8 lanes", fontsize=8, color=TEXT2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(cases, fontsize=8)
    ax.set_xlabel("speedup of vectorised vs forced-scalar (log)")
    ax.set_title("What the MSVC auto-vectoriser buys, loop by loop")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "3_1_vec_cases", "3.1", "1× = not vectorised (see the reason codes in the table). sqrt's 40× under "
         "/fp:precise is an errno artefact; float sum 19× and sin 7× need /fp:fast. "
         "Data: results/vec_cases_*_r1.csv")

    fig, ax = canvas(9.5, 5.3, (0, 10), (-0.35, 5.2))
    box(ax, 4.6, 4.85, 6.6, 0.42, "Loop not vectorised? Ask in order (each question names a problem):", slot=0, fs=8)
    qs = [("Non-unit stride, while/do loop,\nor a complicated counter?", "506 / 1301 / 1203: rewrite as a\nplain for-loop over contiguous data"),
          ("Iteration i needs a result\nfrom iteration i-1?", "1200: a recurrence. Restructure, or\nuse several accumulators"),
          ("Calls a non-inlined function,\nif/else, or exits early?", "1200 / 1100 / 506: inline it, or use\nmask / blend intrinsics (3.3)"),
          ("A float reduction (s += ...)\nunder /fp:precise?", "1105: /fp:fast, or several\naccumulators by hand (3.2)"),
          ("Pointers that might overlap?", "compiler adds a run-time check;\n__restrict removes it")]
    ys = [4.05 - i * 0.82 for i in range(len(qs))]
    for i, ((q, a), y) in enumerate(zip(qs, ys)):
        box(ax, 2.9, y, 3.4, 0.58, q, kind="decision", fs=7.8)
        box(ax, 7.5, y, 3.8, 0.58, a, kind="bad" if i < 3 or i == 3 else "step", fs=7.8)
        arrow(ax, 4.6, y, 5.6, y, "yes", ly=0.14)
        end_y = ys[i + 1] + 0.29 if i + 1 < len(ys) else -0.02
        arrow(ax, 2.9, y - 0.29, 2.9, end_y, "no", lx=0.22)
    arrow(ax, 2.9, 4.85 - 0.21, 2.9, ys[0] + 0.29)
    box(ax, 2.9, -0.27, 3.4, 0.5, "Vectorised. Now check the asm:\nreal vector loads, or vinsertps (3.4)?", kind="end", fs=7.8)
    save(fig, "3_1_vec_flow", "3.1", "Checklist distilled from 3.1 and 3.4, with MSVC reason codes "
         "(learn.microsoft.com, Vectorizer and parallelizer messages).")


def fig_3_2():
    rd = rows("reductions.csv")
    lv = {4096: "L1", 65536: "L2", 2097152: "L3", 67108864: "DRAM"}
    methods = ["naive", "scalar_x8", "avx2_x1", "avx2_x8", "avx512_x8", "kahan_avx2", "avx2_x8_omp4"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axs[0]
    for i, m in enumerate(methods):
        pts = [(list(lv).index(int(r["N"])), float(r["GBps_median"])) for r in rd if r["method"] == m]
        ax.plot(*zip(*sorted(pts)), marker="o", color=S[i], label=m)
    ax.set_xticks(range(4))
    ax.set_xticklabels(list(lv.values()))
    ax.set_yscale("log")
    ax.set_ylabel("GB/s (log)")
    ax.set_title("Breaking the dependency chain")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax = axs[1]
    ms2 = ["naive", "scalar_x4", "avx2_x8", "avx512_x8", "avx2_x8_omp4", "kahan_avx2", "double"]
    errs = [next(float(r["rel_error"]) for r in rd if r["method"] == m and int(r["N"]) == 67108864) for m in ms2]
    bars = ax.barh(ms2[::-1], errs[::-1], height=0.5, color=S[7])
    ax.set_xscale("log")
    ax.axvline(6e-8, color=TEXT2, ls="--", lw=0.8)
    ax.text(7e-8, 6.3, "float rounding floor", fontsize=7.5, color=TEXT2)
    ax.set_xlabel("relative error, 64 M floats (log)")
    ax.set_title("…and accuracy improves too")
    ax.grid(axis="y", visible=False)
    save(fig, "3_2_reductions", "3.2", "Left: naive is latency-bound at 4.2 GB/s regardless of cache level; "
         "8 chains = 8 lanes; 64 chains reach 208–249 GB/s in L1. Right: naive float sum of 64 M values is 50% "
         "wrong; more partial sums → smaller error; Kahan/double reach the floor. Data: results/reductions.csv")

    fig, ax = canvas(9.5, 2.4, (0, 10), (0, 2.5))
    ax.text(0.1, 2.2, "1 accumulator: every add waits ~4 cycles for the previous one", fontsize=8.5, color=TEXT)
    for i in range(7):
        box(ax, 0.6 + i * 1.3, 1.75, 1.0, 0.4, f"s += a[{i}]", slot=7, fs=7.5)
        if i:
            arrow(ax, 0.6 + (i - 1) * 1.3 + 0.5, 1.75, 0.6 + i * 1.3 - 0.5, 1.75)
    ax.text(0.1, 1.15, "4 accumulators: 4 independent chains run in parallel, combined at the end", fontsize=8.5, color=TEXT)
    for k in range(4):
        for i in range(2):
            x = 0.6 + i * 1.3 + k * 2.6
            box(ax, x, 0.55, 1.0, 0.4, f"s{k} += a[{k + 4 * i}]", slot=k, fs=7)
            if i:
                arrow(ax, x - 0.8, 0.55, x - 0.5, 0.55)
    save(fig, "3_2_chains", "3.2", "Why multiple accumulators (or SIMD lanes) help: they turn one long "
         "dependency chain into several that overlap.")


def fig_3_3():
    br = rows("branches.csv")
    pats = ["sorted", "random", "periodic", "mostly(99%)"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for ax, part, methods, title in [(axs[0], "A", ["branchy", "branchless", "avx2_mask"], "filtered sum"),
                                     (axs[1], "B", ["branchy", "blend", "maskstore"], "conditional store")]:
        for i, m in enumerate(methods):
            vals = [next(float(r["ns_per_elem"]) for r in br if r["part"] == part and r["method"] == m
                         and r["pattern"] == p) for p in pats]
            ax.bar([x + (i - 1) * 0.27 for x in range(4)], vals, width=0.24, color=S[i], label=m)
        ax.set_yscale("log")
        ax.set_xticks(range(4))
        ax.set_xticklabels(pats, fontsize=8)
        ax.set_ylabel("ns per element (log)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
    save(fig, "3_3_branches", "3.3", "Branch cost depends on the data: random input costs ~20 cycles per "
         "misprediction; the predictor learns sorted and periodic patterns. SIMD masks are flat and fastest. "
         "Data: results/branches.csv")


def fig_3_4():
    lay = rows("layout.csv")
    layouts = ["AoS", "SoA", "AoSoA", "AoSoA+intr"]
    ops = ["move", "energy", "scale_x"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for ax, n, title in [(axs[0], "8192", "L2 (8 K particles)"), (axs[1], "8388608", "DRAM (8 M particles)")]:
        for i, L in enumerate(layouts):
            vals = [next(float(r["ns_per_particle"]) for r in lay if r["op"] == o and r["layout"] == L
                         and r["particles"] == n) for o in ops]
            ax.bar([x + (i - 1.5) * 0.2 for x in range(3)], vals, width=0.18, color=S[i], label=L)
        ax.set_xticks(range(3))
        ax.set_xticklabels(ops)
        ax.set_ylabel("ns per particle")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=8)
    save(fig, "3_4_layout", "3.4", "SoA wins in cache (clean vector loads) and in DRAM (only useful bytes "
         "move: scale_x 8.6× faster than AoS). AoSoA needs intrinsics to show its potential with MSVC. "
         "Data: results/layout.csv")

    fig, ax = canvas(9.5, 2.3, (0, 10), (0, 2.4))
    fields = ["x", "y", "z", "vx", "vy", "vz", "m", "q"]
    ax.text(0.05, 2.1, "AoS: particle after particle", fontsize=8.5, color=TEXT)
    for i in range(16):
        f = fields[i % 8]
        ax.add_patch(Rectangle((0.1 + i * 0.6, 1.45), 0.56, 0.45, facecolor=S[0] if f == "x" else TINT[0],
                               edgecolor=SURF))
        ax.text(0.38 + i * 0.6, 1.67, f + str(i // 8), ha="center", va="center", fontsize=7,
                color=SURF if f == "x" else TEXT)
    ax.text(0.05, 1.05, "SoA: field after field", fontsize=8.5, color=TEXT)
    for i in range(16):
        ax.add_patch(Rectangle((0.1 + i * 0.6, 0.4), 0.56, 0.45, facecolor=S[0] if i < 8 else TINT[0],
                               edgecolor=SURF))
        ax.text(0.38 + i * 0.6, 0.62, ("x" if i < 8 else "y") + str(i % 8), ha="center", va="center",
                fontsize=7, color=SURF if i < 8 else TEXT)
    ax.text(9.85, 1.67, "8 x values are 32 B apart:\nshuffles + 8× the bytes", fontsize=7.5, color=S[7], ha="right", va="center")
    ax.text(9.85, 0.62, "8 x values contiguous:\none vector load", fontsize=7.5, color=S[5], ha="right", va="center")
    save(fig, "3_4_aos_soa", "3.4", "AoS vs SoA in memory. An operation on x (dark) touches every particle's "
         "whole record in AoS, but one contiguous run in SoA.")


def make_all(out_dir):
    global OUT
    OUT = Path(out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.clear()
    for f in [fig_method, fig_roadmap, fig_1_1, fig_1_2, fig_1_3, fig_1_4, fig_2_1, fig_2_2, fig_2_2b,
              fig_2_3, fig_2_4, fig_2_5, fig_3_1, fig_3_2, fig_3_3, fig_3_4]:
        f()
    return dict(FIGS)


if __name__ == "__main__":
    figs = make_all(Path(__file__).parent / "learn_assets")
    for k, v in figs.items():
        print(k, len(v))
