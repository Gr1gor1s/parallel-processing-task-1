/* tsne_cilk.c -- the OpenCilk implementation. Same steps and same kernels
 * (kernels.h) as tsne_seq.c. Loops become cilk_for, the tree recursion
 * becomes cilk_spawn / cilk_sync, sums become reducers.
 *
 * The number of workers is read from the environment when the program
 * starts:   CILK_NWORKERS=8 ./bin/tsne_cilk data/k49_norm_10NN -p 8
 * (-p cannot change it; the printed p is the real number of workers). */
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#include "kernels.h"

int nthreads = 1;
const char *impl_name = "cilk";

/* cilk_for hands out iterations by work stealing: an idle worker steals
 * half of a busy worker's remaining range. That balances rows of very
 * different cost by itself; GRAIN only sets the smallest piece. */
#define GRAIN 256

/* ---- reducers: Cilk's version of reduction(+ / max / min) ------------- *
 * Each worker gets its own copy, starting at the identity (0, or the
 * smallest/largest possible value); copies are combined with the
 * reduce function when workers' pieces finish. */
static void zero_d(void *v) { *(double *)v = 0.0; }
static void add_d(void *l, void *r) { *(double *)l += *(double *)r; }
static void zero_i(void *v) { *(int64_t *)v = 0; }
static void max_i(void *l, void *r) {
  if (*(int64_t *)r > *(int64_t *)l) *(int64_t *)l = *(int64_t *)r;
}
static void inf_d(void *v) { *(double *)v = INFINITY; }
static void min_d(void *l, void *r) {
  if (*(double *)r < *(double *)l) *(double *)l = *(double *)r;
}
static void ninf_d(void *v) { *(double *)v = -INFINITY; }
static void max_d(void *l, void *r) {
  if (*(double *)r > *(double *)l) *(double *)l = *(double *)r;
}

/* ---- Step 1 ------------------------------------------------------------ */

#define PBLOCK 64     /* nodes per block in the bisection loop */

void compute_P(const graph_t *W, double u, double *beta, double *Pval) {
  unsigned nw = __cilkrts_get_nworkers();
  if (nthreads != (int)nw)
    fprintf(stderr, "cilk: running on %u workers (set CILK_NWORKERS)\n", nw);
  nthreads = (int)nw;

  int64_t cilk_reducer(zero_i, max_i) dmax = 0;
#pragma cilk grainsize GRAIN
  cilk_for (int64_t i = 0; i < W->n; i++)
    if (W->colptr[i + 1] - W->colptr[i] > dmax)
      dmax = W->colptr[i + 1] - W->colptr[i];
  double *cond = malloc(W->nnz * sizeof *cond);
  /* Blocks of PBLOCK nodes; each block gets its own scratch r, so no two
   * workers ever share one (Cilk has no "one copy per thread" region). */
  const int64_t nblocks = (W->n + PBLOCK - 1) / PBLOCK;
  const int64_t rlen = dmax + 1;
  cilk_for (int64_t blk = 0; blk < nblocks; blk++) {  /* bisection per node */
    double *r = malloc(rlen * sizeof *r);
    int64_t end = (blk + 1) * PBLOCK < W->n ? (blk + 1) * PBLOCK : W->n;
    for (int64_t i = blk * PBLOCK; i < end; i++)
      beta[i] = row_conditional(W, i, u, cond, r);
    free(r);
  }
  /* a cilk_for returns only when all its iterations are done, so all of
   * cond is written before anyone symmetrizes */
#pragma cilk grainsize GRAIN
  cilk_for (int64_t i = 0; i < W->n; i++)                /* symmetrize */
    symmetrize_col(W, i, cond, Pval);
  free(cond);
}

/* ---- Step 2 ------------------------------------------------------------ */

void attraction(const graph_t *W, const double *Pval, const double *Y,
                double *Fattr) {
  /* row i writes only Fattr[2i], Fattr[2i+1]: no two workers share one */
#pragma cilk grainsize GRAIN
  cilk_for (int64_t i = 0; i < W->n; i++) attr_row(W, Pval, Y, i, Fattr);
}

/* ---- Step 3a: tree construction --------------------------------------- */

/* Below this many points a cell is built by the worker that split it;
 * a spawn for a small subtree costs more than it saves. */
#define SPAWN_CUTOFF 4096

/* Cilk has no critical section; a mutex does the same job. */
static pthread_mutex_t cells_lock = PTHREAD_MUTEX_INITIALIZER;

static void reserve_cells(tree_t *T, int32_t extra) {
  if (T->ncells + extra <= T->cap) return;
  while (T->ncells + extra > T->cap) T->cap *= 2;
  T->cell = realloc(T->cell, (size_t)T->cap * sizeof *T->cell);
}

/* Same as in tsne_omp.c: splitting a cell touches only its own range of
 * points, so it runs unlocked; the shared cell array (which realloc may
 * move) is only touched while holding cells_lock. Big quadrants are
 * spawned; cilk_sync waits for them. */
static void build_rec(tree_t *T, int32_t id) {
  pthread_mutex_lock(&cells_lock);
  cell_t c = T->cell[id];
  pthread_mutex_unlock(&cells_lock);
  if (c.count <= T->m || c.depth >= TREE_MAXDEPTH) return;   /* leaf */
  int32_t lim[5];
  split_cell(T, &c, lim);
  int nc = 0;
  for (int q = 0; q < 4; q++) nc += lim[q + 1] > lim[q];
  const double half = c.side / 2;
  pthread_mutex_lock(&cells_lock);
  reserve_cells(T, nc);
  int32_t first = T->ncells;
  T->ncells += nc;
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;   /* empty quadrant: no cell */
    cell_t *ch = &T->cell[first + k++];
    ch->x0 = c.x0 + (q & 1) * half;       /* q = 1, 3: right half */
    ch->y0 = c.y0 + (q >> 1) * half;      /* q = 2, 3: top half   */
    ch->side = half;
    ch->diag2 = c.diag2 / 4.0;
    ch->start = lim[q];
    ch->count = lim[q + 1] - lim[q];
    ch->depth = c.depth + 1;
    ch->nchild = 0;
    ch->first = -1;
    ch->cx = ch->cy = 0.0;
  }
  T->cell[id].first = first;
  T->cell[id].nchild = nc;
  pthread_mutex_unlock(&cells_lock);
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;
    int32_t child = first + k++;
    if (lim[q + 1] - lim[q] > SPAWN_CUTOFF)
      cilk_spawn build_rec(T, child);     /* may run on another worker */
    else
      build_rec(T, child);
  }
  cilk_sync;                              /* wait for the spawned children */
}

void tree_build(const double *Y, int64_t n, int m, tree_t *T) {
  T->n = n;
  T->m = m;
  double cilk_reducer(inf_d, min_d) xmin = INFINITY;
  double cilk_reducer(inf_d, min_d) ymin = INFINITY;
  double cilk_reducer(ninf_d, max_d) xmax = -INFINITY;
  double cilk_reducer(ninf_d, max_d) ymax = -INFINITY;
#pragma cilk grainsize GRAIN
  cilk_for (int64_t i = 0; i < n; i++) {         /* bounding square */
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double side = (xmax - xmin > ymax - ymin) ? xmax - xmin : ymax - ymin;
  if (side <= 0) side = 1.0;

  T->perm = malloc(n * sizeof *T->perm);
  T->xy = malloc(2 * n * sizeof *T->xy);
#pragma cilk grainsize GRAIN
  cilk_for (int64_t i = 0; i < n; i++) {
    T->perm[i] = (int32_t)i;
    T->xy[2 * i] = Y[2 * i];
    T->xy[2 * i + 1] = Y[2 * i + 1];
  }

  T->cap = 1024;
  T->cell = malloc((size_t)T->cap * sizeof *T->cell);
  T->ncells = 1;
  cell_t *root = &T->cell[0];
  root->x0 = xmin;
  root->y0 = ymin;
  root->side = side;
  root->diag2 = 2.0 * side * side;
  root->start = 0;
  root->count = (int32_t)n;
  root->depth = 0;
  root->nchild = 0;
  root->first = -1;
  build_rec(T, 0);      /* returns after all its spawns have synced */
}

/* ---- Step 3b: centers of mass ----------------------------------------- */

void tree_com(tree_t *T) {
  /* Leaves first, all at once: each sums only its own points. */
#pragma cilk grainsize GRAIN
  cilk_for (int32_t id = 0; id < T->ncells; id++) {
    cell_t *c = &T->cell[id];
    if (c->nchild != 0) continue;
    double sx = 0.0, sy = 0.0;
    for (int32_t s = c->start; s < c->start + c->count; s++) {
      sx += T->xy[2 * s];
      sy += T->xy[2 * s + 1];
    }
    c->cx = sx / c->count;
    c->cy = sy / c->count;
  }
  /* Then the inner cells, children before parents (children always have
   * larger indices). Cheap, so sequential. */
  for (int32_t id = T->ncells - 1; id >= 0; id--) {
    cell_t *c = &T->cell[id];
    if (c->nchild == 0) continue;
    double sx = 0.0, sy = 0.0;
    for (int k = 0; k < c->nchild; k++) {
      const cell_t *ch = &T->cell[c->first + k];
      sx += ch->count * ch->cx;
      sy += ch->count * ch->cy;
    }
    c->cx = sx / c->count;
    c->cy = sy / c->count;
  }
}

/* ---- Step 3c: the walk ------------------------------------------------- */

double bh_repulsion(const tree_t *T, double theta, double *Frep) {
  const double theta2 = theta * theta;
  /* Every point walks the read-only tree on its own; Z is a reducer. */
  double cilk_reducer(zero_d, add_d) Z = 0.0;
#pragma cilk grainsize GRAIN
  cilk_for (int32_t s = 0; s < T->n; s++) {
    double fx, fy;
    Z += bh_point(T, s, theta2, &fx, &fy);
    Frep[2 * T->perm[s]] = fx;
    Frep[2 * T->perm[s] + 1] = fy;
  }
  const double Ztot = Z;
#pragma cilk grainsize GRAIN
  cilk_for (int64_t t = 0; t < 2 * T->n; t++) Frep[t] /= Ztot;
  return Ztot;
}

void tree_free(tree_t *T) {
  free(T->perm);
  free(T->xy);
  free(T->cell);
}

double direct_repulsion(const double *Y, int64_t n, double *Frep) {
  double cilk_reducer(zero_d, add_d) Z = 0.0;
  cilk_for (int64_t i = 0; i < n; i++)
    Z += direct_point(Y, n, i, &Frep[2 * i], &Frep[2 * i + 1]);
  const double Ztot = Z;
#pragma cilk grainsize GRAIN
  cilk_for (int64_t t = 0; t < 2 * n; t++) Frep[t] /= Ztot;
  return Ztot;
}

/* ---- Step 4 ------------------------------------------------------------ */

void gradient(int64_t n, const double *Fattr, const double *Frep, double *g) {
#pragma cilk grainsize GRAIN
  cilk_for (int64_t t = 0; t < 2 * n; t++) g[t] = 4.0 * (Fattr[t] - Frep[t]);
}
