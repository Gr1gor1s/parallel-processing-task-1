/* tsne_seq.c -- the sequential reference implementation. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

int nthreads = 1;
const char *impl_name = "seq";

/* ---- Step 1 ------------------------------------------------------------ */

void compute_P(const graph_t *W, double u, double *beta, double *Pval) {
  int64_t dmax = 0;
  for (int64_t i = 0; i < W->n; i++)
    if (W->colptr[i + 1] - W->colptr[i] > dmax)
      dmax = W->colptr[i + 1] - W->colptr[i];
  double *cond = malloc(W->nnz * sizeof *cond);
  double *r = malloc((dmax + 1) * sizeof *r);
  for (int64_t i = 0; i < W->n; i++)            /* bisection per node */
    beta[i] = row_conditional(W, i, u, cond, r);
  for (int64_t i = 0; i < W->n; i++)            /* symmetrize */
    symmetrize_col(W, i, cond, Pval);
  free(r);
  free(cond);
}

/* ---- Step 2 ------------------------------------------------------------ */

void attraction(const graph_t *W, const double *Pval, const double *Y,
                double *Fattr) {
  for (int64_t i = 0; i < W->n; i++) attr_row(W, Pval, Y, i, Fattr);
}

/* ---- Step 3a: tree construction --------------------------------------- */

/* LSD radix sort of (key, index) pairs, 8 bits per pass. Passes where
 * every key has the same digit are skipped. */
static void radix_sort(uint64_t *key, int32_t *idx, int64_t n) {
  uint64_t *k2 = malloc(n * sizeof *k2);
  int32_t *i2 = malloc(n * sizeof *i2);
  for (int shift = 0; shift < 64; shift += 8) {
    int64_t cnt[257] = {0};
    for (int64_t t = 0; t < n; t++) cnt[((key[t] >> shift) & 255) + 1]++;
    int skip = 0;
    for (int b = 1; b <= 256; b++) if (cnt[b] == n) skip = 1;
    if (skip) continue;
    for (int b = 0; b < 256; b++) cnt[b + 1] += cnt[b];
    for (int64_t t = 0; t < n; t++) {
      int64_t pos = cnt[(key[t] >> shift) & 255]++;
      k2[pos] = key[t];
      i2[pos] = idx[t];
    }
    memcpy(key, k2, n * sizeof *key);
    memcpy(idx, i2, n * sizeof *idx);
  }
  free(k2);
  free(i2);
}

static void reserve_nodes(tree_t *T, int32_t extra) {
  if (T->nnodes + extra <= T->cap) return;
  while (T->nnodes + extra > T->cap) T->cap *= 2;
  T->node = realloc(T->node, (size_t)T->cap * sizeof *T->node);
}

/* Split cell `id` into its nonempty quadrants, recursively, while it
 * holds more than m points. Siblings are stored contiguously and after
 * their parent, so a reverse sweep over the nodes is a bottom-up order. */
static void build_rec(tree_t *T, int32_t id) {
  node_t c = T->node[id];
  if (c.count <= T->m || c.depth >= TREE_MAXDEPTH) return;   /* leaf */
  int32_t lim[5];
  split_ranges(T, &c, lim);
  int nc = 0;
  for (int q = 0; q < 4; q++) nc += lim[q + 1] > lim[q];
  reserve_nodes(T, nc);
  int32_t first = T->nnodes;
  T->nnodes += nc;
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;
    node_t *ch = &T->node[first + k++];
    ch->start = lim[q];
    ch->count = lim[q + 1] - lim[q];
    ch->depth = c.depth + 1;
    ch->diag2 = c.diag2 / 4.0;            /* half the side each level */
    ch->nchild = 0;
    ch->first = -1;
    ch->cx = ch->cy = 0.0;
  }
  T->node[id].first = first;
  T->node[id].nchild = nc;
  for (int k = 0; k < nc; k++) build_rec(T, first + k);
}

void tree_build(const double *Y, int64_t n, int m, tree_t *T) {
  T->n = n;
  T->m = m;
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int64_t i = 0; i < n; i++) {               /* bounding square */
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  T->x0 = xmin;
  T->y0 = ymin;
  T->side = (xmax - xmin > ymax - ymin) ? xmax - xmin : ymax - ymin;
  if (T->side <= 0) T->side = 1.0;

  T->code = malloc(n * sizeof *T->code);           /* Morton sort */
  T->perm = malloc(n * sizeof *T->perm);
  for (int64_t i = 0; i < n; i++) {
    T->code[i] = morton(Y[2 * i], Y[2 * i + 1], T);
    T->perm[i] = (int32_t)i;
  }
  radix_sort(T->code, T->perm, n);
  T->xy = malloc(2 * n * sizeof *T->xy);
  for (int64_t s = 0; s < n; s++) {
    T->xy[2 * s] = Y[2 * T->perm[s]];
    T->xy[2 * s + 1] = Y[2 * T->perm[s] + 1];
  }

  T->cap = 1024;                                   /* the cells */
  T->node = malloc((size_t)T->cap * sizeof *T->node);
  T->nnodes = 1;
  node_t *root = &T->node[0];
  root->start = 0;
  root->count = (int32_t)n;
  root->depth = 0;
  root->diag2 = 2.0 * T->side * T->side;
  root->nchild = 0;
  root->first = -1;
  build_rec(T, 0);
}

/* ---- Step 3b: centers of mass, bottom-up ------------------------------ */

void tree_com(tree_t *T) {
  for (int32_t id = T->nnodes - 1; id >= 0; id--) {
    node_t *c = &T->node[id];
    double sx = 0.0, sy = 0.0;
    if (c->nchild == 0) {
      for (int32_t s = c->start; s < c->start + c->count; s++) {
        sx += T->xy[2 * s];
        sy += T->xy[2 * s + 1];
      }
    } else {
      for (int k = 0; k < c->nchild; k++) {
        const node_t *ch = &T->node[c->first + k];
        sx += ch->count * ch->cx;
        sy += ch->count * ch->cy;
      }
    }
    c->cx = sx / c->count;
    c->cy = sy / c->count;
  }
}

/* ---- Step 3c: the walk ------------------------------------------------- */

double bh_repulsion(const tree_t *T, double theta, double *Frep) {
  const double theta2 = theta * theta;
  double Z = 0.0;
  /* Points in Morton order: consecutive points walk similar paths, so
   * the cells they touch stay in cache. */
  for (int32_t s = 0; s < T->n; s++) {
    double fx, fy;
    Z += bh_point(T, s, theta2, &fx, &fy);
    Frep[2 * T->perm[s]] = fx;
    Frep[2 * T->perm[s] + 1] = fy;
  }
  for (int64_t t = 0; t < 2 * T->n; t++) Frep[t] /= Z;
  return Z;
}

void tree_free(tree_t *T) {
  free(T->code);
  free(T->perm);
  free(T->xy);
  free(T->node);
}

double direct_repulsion(const double *Y, int64_t n, double *Frep) {
  double Z = 0.0;
  for (int64_t i = 0; i < n; i++)
    Z += direct_point(Y, n, i, &Frep[2 * i], &Frep[2 * i + 1]);
  for (int64_t t = 0; t < 2 * n; t++) Frep[t] /= Z;
  return Z;
}

/* ---- Step 4 ------------------------------------------------------------ */

void gradient(int64_t n, const double *Fattr, const double *Frep, double *g) {
  for (int64_t t = 0; t < 2 * n; t++) g[t] = 4.0 * (Fattr[t] - Frep[t]);
}
