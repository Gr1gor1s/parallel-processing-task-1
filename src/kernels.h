/* kernels.h -- the per-node and per-point computations, shared by every
 * implementation. The sequential, OpenMP, Pthreads and OpenCilk versions
 * differ only in how they distribute calls to these functions, so they
 * do the same arithmetic and agree with each other.
 */
#ifndef KERNELS_H
#define KERNELS_H
#include <math.h>
#include <stdint.h>
#include "tsne.h"

#define BISECT_TOL   1e-5
#define BISECT_MAXIT 200

/* ---- Step 1: conditional probabilities of one node ------------------- *
 * Row i of W has d neighbors with weights w_j. We want
 *     p_{j|i} = (w_j / wmax)^beta / sum_k (w_k / wmax)^beta
 * with entropy H(beta) = log min(u, d). Write r_j = log(w_j / wmax) <= 0,
 * e_j = exp(beta r_j), S = sum e_j. Then p_j = e_j / S and
 *     H = -sum p_j log p_j = log S - beta * (sum e_j r_j) / S,
 * so each bisection step costs one exp per neighbor and no pow.
 * Dividing by wmax keeps e_j <= 1 and the largest e_j = 1: no overflow,
 * S >= 1. H decreases as beta grows, from log d at beta = 0 toward
 * log(#maxima) as beta -> infinity.
 * Writes p_{j|i} into cond[colptr[i] .. colptr[i+1]-1] and returns beta
 * (0 for a uniform row). r is scratch of length >= d.
 */
static inline double row_conditional(const graph_t *W, int64_t i, double u,
                                     double *cond, double *r) {
  const int64_t a = W->colptr[i], b = W->colptr[i + 1], d = b - a;
  if (d == 0) return 0.0;
  double wmax = W->val[a], wmin = W->val[a];
  for (int64_t k = a; k < b; k++) {
    if (W->val[k] > wmax) wmax = W->val[k];
    if (W->val[k] < wmin) wmin = W->val[k];
  }
  if (u >= (double)d || wmin == wmax) {          /* uniform row */
    for (int64_t k = a; k < b; k++) cond[k] = 1.0 / (double)d;
    return 0.0;
  }
  for (int64_t k = a; k < b; k++) r[k - a] = log(W->val[k] / wmax);
  const double target = log(u);                  /* here u < d */
  double beta = 1.0, lo = 0.0, hi = INFINITY, S = 1.0;
  for (int it = 0; it < BISECT_MAXIT; it++) {
    double E = 0.0;
    S = 0.0;
    for (int64_t k = 0; k < d; k++) {
      double e = exp(beta * r[k]);
      S += e;
      E += e * r[k];
    }
    double H = log(S) - beta * E / S;
    double diff = H - target;
    if (fabs(diff) < BISECT_TOL) break;
    if (diff > 0) {               /* too flat: sharpen, larger beta */
      lo = beta;
      beta = isinf(hi) ? 2.0 * beta : 0.5 * (beta + hi);
    } else {                      /* too sharp: smaller beta */
      hi = beta;
      beta = 0.5 * (beta + lo);
    }
  }
  S = 0.0;                        /* probabilities at the final beta */
  for (int64_t k = 0; k < d; k++) S += exp(beta * r[k]);
  for (int64_t k = a; k < b; k++) cond[k] = exp(beta * r[k - a]) / S;
  return beta;
}

/* Position of row `i` in column `j` (binary search: rows are sorted).
 * W is symmetric, so if j is in column i then i is in column j. */
static inline int64_t find_entry(const graph_t *W, int64_t j, int64_t i) {
  int64_t lo = W->colptr[j], hi = W->colptr[j + 1] - 1;
  while (lo <= hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (W->row[mid] < i) lo = mid + 1;
    else if (W->row[mid] > i) hi = mid - 1;
    else return mid;
  }
  return -1;
}

/* p_ij = (p_{j|i} + p_{i|j}) / 2n for all entries of column i. */
static inline void symmetrize_col(const graph_t *W, int64_t i,
                                  const double *cond, double *Pval) {
  const double s = 1.0 / (2.0 * (double)W->n);
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
    int64_t kt = find_entry(W, W->row[k], i);
    Pval[k] = (cond[k] + cond[kt]) * s;
  }
}

/* ---- Step 2: one row of the sparse x dense product -------------------- *
 * Fattr_i = sum_j A_ij (y_i - y_j), with A_ij = p_ij / (1 + d_ij^2)
 * computed on the fly. This is row i of (D - A) Y^T.
 */
static inline void attr_row(const graph_t *W, const double *Pval,
                            const double *Y, int64_t i, double *F) {
  const double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
    int64_t j = W->row[k];
    double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
    double a = Pval[k] / (1.0 + dx * dx + dy * dy);
    fx += a * dx;
    fy += a * dy;
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* ---- Step 3: Morton codes --------------------------------------------- *
 * Interleave the bits of the quantized x and y: bit pairs from the top
 * of the code are the quadrant at depth 1, 2, ... Sorting by the code
 * puts the points of every quadtree cell in one contiguous range.
 */
static inline uint64_t spread_bits(uint32_t v) {
  uint64_t x = v;
  x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
  x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
  x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x << 2))  & 0x3333333333333333ULL;
  x = (x | (x << 1))  & 0x5555555555555555ULL;
  return x;
}

static inline uint32_t quantize(double v, double v0, double side) {
  double t = (v - v0) / side * 4294967296.0;      /* 2^32 */
  if (t < 0) t = 0;
  if (t > 4294967295.0) t = 4294967295.0;
  return (uint32_t)t;
}

static inline uint64_t morton(double x, double y, const tree_t *T) {
  return spread_bits(quantize(x, T->x0, T->side)) |
         (spread_bits(quantize(y, T->y0, T->side)) << 1);
}

/* Quadrant (0..3) of a code at the level below a cell of depth `depth`. */
static inline int quadrant(uint64_t code, int depth) {
  return (int)((code >> (62 - 2 * depth)) & 3);
}

/* Split a cell: find the ranges of its four quadrants in the sorted
 * order (they are contiguous and in order 0..3). lim[q]..lim[q+1]-1 is
 * the range of quadrant q. */
static inline void split_ranges(const tree_t *T, const node_t *c,
                                int32_t lim[5]) {
  int32_t s = c->start, e = c->start + c->count;
  lim[0] = s;
  lim[4] = e;
  for (int q = 1; q < 4; q++) {      /* first point with quadrant >= q */
    int32_t lo = lim[q - 1], hi = e;
    while (lo < hi) {
      int32_t mid = lo + (hi - lo) / 2;
      if (quadrant(T->code[mid], c->depth) < q) lo = mid + 1;
      else hi = mid;
    }
    lim[q] = lo;
  }
}

/* ---- Step 3c: the Barnes-Hut walk for one point ----------------------- *
 * For sorted point s, walk the tree from the root. A cell is accepted
 * when r_cell / ||y_i - y_cell|| < theta, i.e. diag2 < theta^2 * d^2,
 * and then adds N q^2 (y_i - y_cell) to the force and N q to Z, with
 * q = 1 / (1 + d^2). Otherwise it is opened; a leaf adds its points one
 * by one, skipping s itself. A cell that contains y_i is never accepted
 * for theta < 1: both y_i and the center of mass lie in the cell, so
 * their distance is at most the diagonal. Returns this point's part of
 * Z and writes the unnormalized force.
 */
static inline double bh_point(const tree_t *T, int32_t s, double theta2,
                              double *fx_out, double *fy_out) {
  const double xi = T->xy[2 * s], yi = T->xy[2 * s + 1];
  double fx = 0.0, fy = 0.0, z = 0.0;
  int32_t stack[4 * TREE_MAXDEPTH + 8];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const node_t *c = &T->node[stack[--sp]];
    double dx = xi - c->cx, dy = yi - c->cy;
    double d2 = dx * dx + dy * dy;
    if (c->diag2 < theta2 * d2) {                 /* far: one body */
      double q = 1.0 / (1.0 + d2), nq = c->count * q;
      z += nq;
      fx += nq * q * dx;
      fy += nq * q * dy;
    } else if (c->nchild == 0) {                  /* near leaf: direct */
      for (int32_t t = c->start; t < c->start + c->count; t++) {
        if (t == s) continue;
        double ex = xi - T->xy[2 * t], ey = yi - T->xy[2 * t + 1];
        double q = 1.0 / (1.0 + ex * ex + ey * ey);
        z += q;
        fx += q * q * ex;
        fy += q * q * ey;
      }
    } else {                                      /* near cell: open */
      for (int k = 0; k < c->nchild; k++) stack[sp++] = c->first + k;
    }
  }
  *fx_out = fx;
  *fy_out = fy;
  return z;
}

/* Exact sum for point i over all j != i (unnormalized). */
static inline double direct_point(const double *Y, int64_t n, int64_t i,
                                  double *fx_out, double *fy_out) {
  const double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0, z = 0.0;
  for (int64_t j = 0; j < n; j++) {
    if (j == i) continue;
    double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
    double q = 1.0 / (1.0 + dx * dx + dy * dy);
    z += q;
    fx += q * q * dx;
    fy += q * q * dy;
  }
  *fx_out = fx;
  *fy_out = fy;
  return z;
}

#endif
