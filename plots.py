"""plots.py -- make the report's figures from results/timings.csv.
    python3 plots.py      -> results/fig_*.png
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "lines.linewidth": 2.2, "lines.markersize": 8})

rows = list(csv.DictReader(open("results/timings.csv")))
for r in rows:
    for k, v in r.items():
        if k not in ("impl", "graph"):
            r[k] = float(v)
    r["total"] = sum(r[k] for k in ("t_P", "t_attr", "t_build", "t_com",
                                    "t_walk", "t_grad"))
rows = [r for r in rows if r["t_direct"] == 0]      # leave out the -d runs

GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
IMPLS = ["omp", "cilk", "pthreads"]
PHASES = [("t_P", "P"), ("t_attr", "attraction"), ("t_build", "build"),
          ("t_com", "centers of mass"), ("t_walk", "walk")]
MARK = {"omp": "o", "cilk": "s", "pthreads": "^"}


def pick(impl, graph):
    rs = sorted((r for r in rows if r["impl"] == impl and r["graph"] == graph),
                key=lambda r: r["p"])
    return rs


def seq(graph):
    return pick("seq", graph)[0]


# 1. total time vs threads, one panel per graph
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, g in zip(axes, GRAPHS):
    for impl in IMPLS:
        rs = pick(impl, g)
        ax.plot([r["p"] for r in rs], [r["total"] for r in rs],
                marker=MARK[impl], label=impl)
    ax.axhline(seq(g)["total"], color="gray", ls="--", label="seq")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(g)
    ax.set_xlabel("threads p")
axes[0].set_ylabel("total time [s]")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/fig_total_time.png", dpi=150)

# 2. speedup over seq vs threads, one panel per graph
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, g in zip(axes, GRAPHS):
    t1 = seq(g)["total"]
    for impl in IMPLS:
        rs = pick(impl, g)
        ax.plot([r["p"] for r in rs], [t1 / r["total"] for r in rs],
                marker=MARK[impl], label=impl)
    ax.plot([1, 16], [1, 16], color="gray", ls=":", label="ideal")
    ax.set_xscale("log", base=2)
    ax.set_title(g)
    ax.set_xlabel("threads p")
axes[0].set_ylabel("speedup over seq")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/fig_speedup.png", dpi=150)

# 3. time of each phase vs threads, DBLP, one panel per version
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, impl in zip(axes, IMPLS):
    rs = pick(impl, "coPapersDBLP")
    for key, name in PHASES:
        ax.plot([r["p"] for r in rs], [r[key] for r in rs], marker="o",
                label=name)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(f"{impl}, coPapersDBLP")
    ax.set_xlabel("threads p")
axes[0].set_ylabel("time [s]")
axes[0].legend(fontsize=11)
fig.tight_layout()
fig.savefig("results/fig_phases_dblp.png", dpi=150)

# 4. speedup of each phase at p = 8, per graph (OpenMP)
fig, ax = plt.subplots(figsize=(7, 3.6))
width = 0.25
for k, g in enumerate(GRAPHS):
    s = seq(g)
    r8 = next(r for r in pick("omp", g) if r["p"] == 8)
    xs = [i + (k - 1) * width for i in range(len(PHASES))]
    ax.bar(xs, [s[key] / r8[key] for key, _ in PHASES], width, label=g)
ax.set_xticks(range(len(PHASES)))
ax.set_xticklabels([name for _, name in PHASES])
ax.axhline(8, color="gray", ls=":")
ax.set_ylabel("speedup at p = 8 (omp)")
ax.legend(fontsize=11)
fig.tight_layout()
fig.savefig("results/fig_phase_speedup_p8.png", dpi=150)

print("wrote results/fig_total_time.png, fig_speedup.png, "
      "fig_phases_dblp.png, fig_phase_speedup_p8.png")
