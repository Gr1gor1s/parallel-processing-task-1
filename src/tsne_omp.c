/* tsne_omp.c -- the OpenMP implementation. Same steps and same kernels
 * (kernels.h) as tsne_seq.c; only the loops are shared among threads.
 * Every parallel region uses num_threads(nthreads), set by -p. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>    // OpenMP header file
#include "kernels.h"

int nthreads = 1;
const char *impl_name = "omp";

/* Rows (and walks) cost very different amounts: degree 1 vs 3,299 in
 * coPapersDBLP. With schedule(dynamic, CHUNK) a thread that finishes
 * its chunk takes the next one, so no thread sits idle while another
 * still has a pile of expensive rows. */
#define CHUNK 256

/* ---- Step 1 ------------------------------------------------------------ */

void compute_P(const graph_t *W, double u, double *beta, double *Pval) {
  int64_t dmax = 0;
#pragma omp parallel for num_threads(nthreads) reduction(max : dmax)
  for (int64_t i = 0; i < W->n; i++){
    if (W->colptr[i + 1] - W->colptr[i] > dmax)
      dmax = W->colptr[i + 1] - W->colptr[i];
    //printf("i=%ld thread=%d\n", i, omp_get_thread_num());
    }
  double *cond = malloc(W->nnz * sizeof *cond);
#pragma omp parallel num_threads(nthreads)
  {
    /* r is scratch space: each thread needs its own, or two threads
     * would overwrite each other's logs. */
    double *r = malloc((dmax + 1) * sizeof *r);
#pragma omp for schedule(dynamic, 64)            /* bisection per node */
    for (int64_t i = 0; i < W->n; i++)
      beta[i] = row_conditional(W, i, u, cond, r);
    /* implicit barrier here: all of cond is written before anyone
     * symmetrizes, because symmetrize_col reads other nodes' columns */
#pragma omp for schedule(dynamic, CHUNK)         /* symmetrize */
    for (int64_t i = 0; i < W->n; i++)
      symmetrize_col(W, i, cond, Pval);
    free(r);
  }
  free(cond);
}

/* ---- Step 2 ------------------------------------------------------------ */

void attraction(const graph_t *W, const double *Pval, const double *Y,
                double *Fattr) {
  /* row i writes only Fattr[2i], Fattr[2i+1]: no two threads share one */
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, CHUNK)
  for (int64_t i = 0; i < W->n; i++) attr_row(W, Pval, Y, i, Fattr);
}

/* ---- Step 3a: tree construction --------------------------------------- */

/* Below this many points a cell is built by the task that split it;
 * a new task for a small subtree costs more than it saves. */
#define TASK_CUTOFF 4096

static void reserve_cells(tree_t *T, int32_t extra) {
  if (T->ncells + extra <= T->cap) return;
  while (T->ncells + extra > T->cap) T->cap *= 2;
  T->cell = realloc(T->cell, (size_t)T->cap * sizeof *T->cell);
}

/* Same as in tsne_seq.c, but the four quadrants become tasks. Each task
 * rearranges only its own range of points, so splitting needs no lock.
 * The cell array is shared and realloc may move it, so every access to
 * T->cell happens inside one critical section; it is short (a few
 * writes per cell), while the expensive part, split_cell, stays outside. */
static void build_rec(tree_t *T, int32_t id) {
  cell_t c;
#pragma omp critical(cells)
  c = T->cell[id];
  if (c.count <= T->m || c.depth >= TREE_MAXDEPTH) return;   /* leaf */
  int32_t lim[5];
  split_cell(T, &c, lim);
  int nc = 0;
  for (int q = 0; q < 4; q++) nc += lim[q + 1] > lim[q];
  int32_t first;
  const double half = c.side / 2;
#pragma omp critical(cells)
  {
    reserve_cells(T, nc);
    first = T->ncells;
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
  }
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;
    int32_t child = first + k++;
    if (lim[q + 1] - lim[q] > TASK_CUTOFF) {
#pragma omp task firstprivate(child)
      build_rec(T, child);
    } else {
      build_rec(T, child);
    }
  }
}

void tree_build(const double *Y, int64_t n, int m, tree_t *T) {
  T->n = n;
  T->m = m;
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
#pragma omp parallel for num_threads(nthreads) \
    reduction(min : xmin, ymin) reduction(max : xmax, ymax)
  for (int64_t i = 0; i < n; i++) {               /* bounding square */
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
#pragma omp parallel for num_threads(nthreads)
  for (int64_t i = 0; i < n; i++) {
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
  /* one thread starts the recursion; the others pick up its tasks. The
   * end of the parallel region waits until every task is done. */
#pragma omp parallel num_threads(nthreads)
#pragma omp single
  build_rec(T, 0);
}

/* ---- Step 3b: centers of mass ----------------------------------------- */

void tree_com(tree_t *T) {
  /* Leaves first, all at once: each sums only its own points. */
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, CHUNK)
  for (int32_t id = 0; id < T->ncells; id++) {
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
   * larger indices). At most 4 children each, so this is cheap and stays
   * sequential. */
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
  double Z = 0.0;
  /* Every point walks the tree on its own: the tree is only read. Each
   * thread adds to a private copy of Z; reduction(+ : Z) adds the copies
   * at the end. Chunks of consecutive points keep a thread on nearby
   * points, which visit the same cells (cache). */
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, CHUNK) \
    reduction(+ : Z)
  for (int32_t s = 0; s < T->n; s++) {
    double fx, fy;
    Z += bh_point(T, s, theta2, &fx, &fy);
    Frep[2 * T->perm[s]] = fx;
    Frep[2 * T->perm[s] + 1] = fy;
  }
#pragma omp parallel for num_threads(nthreads)
  for (int64_t t = 0; t < 2 * T->n; t++) Frep[t] /= Z;
  return Z;
}

void tree_free(tree_t *T) {
  free(T->perm);
  free(T->xy);
  free(T->cell);
}

double direct_repulsion(const double *Y, int64_t n, double *Frep) {
  double Z = 0.0;
  /* every point costs the same (n - 1 pairs), so static is enough */
#pragma omp parallel for num_threads(nthreads) schedule(static) \
    reduction(+ : Z)
  for (int64_t i = 0; i < n; i++)
    Z += direct_point(Y, n, i, &Frep[2 * i], &Frep[2 * i + 1]);
#pragma omp parallel for num_threads(nthreads)
  for (int64_t t = 0; t < 2 * n; t++) Frep[t] /= Z;
  return Z;
}

/* ---- Step 4 ------------------------------------------------------------ */

void gradient(int64_t n, const double *Fattr, const double *Frep, double *g) {
#pragma omp parallel for num_threads(nthreads)
  for (int64_t t = 0; t < 2 * n; t++) g[t] = 4.0 * (Fattr[t] - Frep[t]);
}
