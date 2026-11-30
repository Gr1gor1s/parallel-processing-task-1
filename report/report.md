---
title: "t-SNE gradient with Barnes–Hut"
subtitle: "PDS 2026, Homework 1"
author: "Grigorios Daios, AEM 10334"
geometry: margin=1.2cm
documentclass: extarticle
fontsize: 14pt
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{titlesec}
  - \titlespacing*{\section}{0pt}{10pt}{4pt}
  - \setlength{\abovecaptionskip}{2pt}
---

Code and data: <https://github.com/Gr1gor1s/parallel-processing-task-1>

# 1. From the math to our code

The math for one node, cell or point is in `src/kernels.h`, shared by all
four versions. Each version only decides **how the loops are split**.

| Math | Our code |
|---|---|
| $W$ (sparse, symmetric) | CSC: `colptr`, `row`, `val`; column $i$ = neighbors of $i$ |
| $\beta_i$: $H_i = \log\min(u,d_i)$ | `row_conditional`: bisection, double $\beta$ then halve the gap |
| $H = -\sum p\log p$ | $\log S - \beta E/S$: one `exp` per neighbor, no overflow |
| $p_{j\mid i}$ | temporary array `cond` |
| $p_{ij} = (p_{j\mid i}+p_{i\mid j})/2n$ | `symmetrize_col`: binary search for $i$ in column $j$ → `Pval` |
| $F^{attr}$ (sparse × dense) | `attr_row`: one pass over the neighbors |
| quadtree | `split_cell`: a cell's points into 4 quadrants |
| $N_{cell}$, $y_{cell}$ | cell = range `start`, `count` of the points; leaves first, then parents |
| $r_{cell}/d < \theta$ | `bh_point`: `diag2 < theta^2 * d2` |
| $F^{rep}$, $Z$ | same walk; divide by $Z$ at the end |
| gradient | `4 * (Fattr - Frep)` |

**Accuracy** (all versions): $\beta$, $F^{attr}$ to $10^{-5}$ (k49) and
$10^{-15}$ (unweighted). $F^{rep}$, $Z$ within $0.4$–$0.9\%$: normal
Barnes–Hut error at $\theta=0.5$.

**Machine:** Ryzen 7 5700U, 8 cores / 16 threads, 14 GB, performance mode.
gcc 13.3, OpenCilk clang 19, `-O3 -march=native`. Best of 5 runs.

# 2. How we parallelized

Same idea in all three: **each thread takes a piece of the loop**, and no
two threads write the same thing.

- **Loops** (bisection, symmetrize, attraction, walk): chunks of 256; a
  thread that finishes early takes the next (degrees go from 1 to 3,299).
  OpenMP and Pthreads hand out chunks from one shared counter; in Cilk an
  idle worker *steals* half of a busy worker's remaining range.
- **Sums** ($Z$, max, min): each thread its own copy, added at the end.
- **Waiting:** symmetrize starts only after every bisection is done.

**Building the tree in parallel.** After a cell is split, its 4 quadrants
are separate ranges of the point array, so different threads can split
them at the same time with no lock. Only adding the new cells to the
shared cell list is locked (the list can grow and move in memory). Cells
under 4,096 points are built by the same thread: a new task would cost
more than it saves. Pthreads has no tasks, so the main thread splits the
top 3 levels and the threads then take whole subtrees from that list.

**Walking it in parallel.** Every point walks the tree on its own and the
tree is only read, so no locks. Each point writes only its own $F^{rep}$
entry; $Z$ is a sum, so each thread keeps its own. Chunks of neighboring
points visit the same cells, which stay in cache.

| | OpenMP | OpenCilk | Pthreads |
|---|---|---|---|
| loop | `omp for` | `cilk_for` | start/join by hand |
| uneven work | `dynamic, 256` | work stealing | atomic counter |
| sums | `reduction` | `cilk_reducer` | slot per thread |
| tree | `omp task` | `cilk_spawn` | threads take subtrees |
| lock | `critical` | mutex | mutex |

# 3. Results

| Graph | seq | omp 16 | cilk 16 | pthreads 16 |
|---|---|---|---|---|
| k49 (38 K) | 0.165 s | 7.5× | 7.1× | 6.0× |
| Amazon (335 K) | 0.964 s | 7.0× | 7.5× | 6.5× |
| DBLP (540 K) | 2.552 s | 5.8× | 6.3× | 5.7× |

![Speedup over sequential.](../results/fig_speedup.png){width=85%}

![Each phase vs threads, DBLP.](../results/fig_phases_dblp.png){width=100%}

**Per phase** (OpenMP, 8 threads):

- **Walk ~7×:** independent points, read-only tree.
- **P 6.4× (k49), 4.5× (others):** k49 is weighted, so mostly bisection
  (math); unweighted graphs only symmetrize (memory jumps).
- **Attraction 3.5–4.5×:** limited by memory.
- **Build 1.1–1.8×:** the first split goes over all $n$ points with one
  thread, and later threads wait for the lock.
- **16 threads:** little gain, only 8 real cores.
- **Cilk faster at 1 thread:** clang vs gcc, not Cilk itself.

**Direct vs Barnes–Hut (k49):** direct 2.30 s (0.31 s on 16 threads),
Barnes–Hut 0.070 s (0.009 s): **33–35× faster**, $0.9\%$ difference.

# 4. Predict, then measure

Sequential, from Amazon (also unweighted): DBLP has 16.5× the edges
(P, attraction) and 1.6× the points (walk).

| Phase | rule | predicted | measured |
|---|---|---|---|
| P | × 16.5 | 1.56 s | 1.07 s |
| attraction | × 16.5 | 0.26 s | 0.067 s |
| walk | × 1.6 | 1.32 s | 1.36 s |

The walk is right (3% under: a slightly deeper tree). **We overestimated
P and attraction**, attraction the most (3.9×). Only part of the work
is per edge; the rest is per node. On Amazon's short rows (5.5 neighbors)
the per-node part probably dominates, so ×16 was too much. k49 is a bad reference for P: it is weighted, so its P is mostly
bisection, which DBLP never runs.

# 5. One bug

To see what a race does, I removed `reduction(+:Z)` from the OpenMP walk,
so all threads add to one shared $Z$. With 1 thread nothing changes. With
8 threads $Z$ comes out 1–3% too small (73.0–73.2 M instead of 73.75 M)
and **different on every run**: additions are lost when two threads update
$Z$ at once. The error is near the README's $10^{-2}$ tolerance, so it can
pass a quick check; comparing with the sequential $Z$ and running twice
catches it. Fix: `reduction(+:Z)`.

# 6. How to run

```bash
make                                         # all four, in bin/
./bin/tsne_seq data/k49_norm_10NN
./bin/tsne_omp data/k49_norm_10NN -p 8            # -p threads
CILK_NWORKERS=8 ./bin/tsne_cilk data/k49_norm_10NN -p 8
./bin/tsne_pthreads data/k49_norm_10NN -p 8
./bin/tsne_omp data/k49_norm_10NN -p 8 -d    # + direct O(n^2)
./bench.sh && python3 plots.py               # all timings, figures
```


# 7. Use of AI

I used Claude heavily to understand the math and how it all connects. It
built a rough first version of the code, which I studied, commented and
changed, and made most supporting scripts (benchmarks, plots, build). It
helped me see how and where the parallelization works.

**References.** Homework 1 description (course README). L. van der
Maaten, Accelerating t-SNE using tree-based algorithms, JMLR 15, 2014.
J. Barnes, P. Hut, A hierarchical $O(N\log N)$ force-calculation
algorithm, Nature 324, 1986.
