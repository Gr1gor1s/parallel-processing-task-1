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
  double wmax = W->val[a], wmin = W->val[a]; // find max and min weights in each colum 
  for (int64_t k = a; k < b; k++) {
    if (W->val[k] > wmax) wmax = W->val[k]; 
    if (W->val[k] < wmin) wmin = W->val[k];
  }
  if (u >= (double)d || wmin == wmax) {          /* uniform row */
    for (int64_t k = a; k < b; k++) cond[k] = 1.0 / (double)d;
    return 0.0;     // exit early if uniform row
  }
  
  for (int64_t k = a; k < b; k++)   r[k - a] = log(W->val[k] / wmax);
  const double target = log(u);                  /* here u < d */
  double beta = 1.0, lo = 0.0, hi = INFINITY, S = 1.0;
  for (int it = 0; it < BISECT_MAXIT; it++) {
    double E = 0.0;
    S = 0.0;
    for (int64_t k = 0; k < d; k++) {   //clever math avoid pow and log
      double e = exp(beta * r[k]);      // e_j = (w_j / wmax)^beta
      S += e;                           // total sum of e_j
      E += e * r[k];                    // sum of e_j * r_j
    }
    double H = log(S) - beta * E / S;   // compute entropy H = Σ(p log p) = log S - beta * E/S 
    double diff = H - target;           //
    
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

// Use for symmetrization 
// binary search of node i in column j of W 
static inline int64_t find_entry(const graph_t *W, int64_t j, int64_t i) {
  int64_t lo = W->colptr[j], hi = W->colptr[j + 1] - 1;
  while (lo <= hi) {        //binary search for the row index i in column j
    int64_t mid = lo + (hi - lo) / 2;
    if (W->row[mid] < i) lo = mid + 1;
    else if (W->row[mid] > i) hi = mid - 1;
    else return mid;
  }
  return -1;      // does not happen (not finding the i W is symmetric)
}

// symmetrize column , for one node symmetrize its probability for neighbors 

static inline void symmetrize_col(const graph_t *W, int64_t i,    // i = node
                                  const double *cond, double *Pval) {
  const double s = 1.0 / (2.0 * (double)W->n);  // division here faster (than in the loop)
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) { // loop over neighbors of i
    int64_t kt = find_entry(W, W->row[k], i);   // row[k] = j neighbor of i , so we look for the position of i in column j (row[k])
    Pval[k] = (cond[k] + cond[kt]) * s;         // p_ij = (p_{j|i} + p_{i|j}) / 2n
  }
}

// compute force for node i in each respective direction for all its neighbors

static inline void attr_row(const graph_t *W, const double *Pval,
                            const double *Y, int64_t i, double *F) {
  const double xi = Y[2 * i], yi = Y[2 * i + 1];  // x and y points in 2d plane 
  double fx = 0.0, fy = 0.0;                      // forces in x and y direction
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
    int64_t j = W->row[k];
    double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];    // disance between points
    double a = Pval[k] / (1.0 + dx * dx + dy * dy);       // A_ij = p_ij / (1 + d_ij^2)
    fx += a * dx;
    fy += a * dy;
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* ---- Step 3a: split one cell into its four quadrants ------------------ *
 change the x ,y and label to rearrange the ponts in a cell into four quandrants
 */
static inline void swap_points(tree_t *T, int32_t a, int32_t b) {
  double x = T->xy[2 * a], y = T->xy[2 * a + 1];
  T->xy[2 * a] = T->xy[2 * b];
  T->xy[2 * a + 1] = T->xy[2 * b + 1];
  T->xy[2 * b] = x;
  T->xy[2 * b + 1] = y;
  int32_t p = T->perm[a];
  T->perm[a] = T->perm[b];
  T->perm[b] = p;
}

/* Move the points of lo .. hi-1 whose coordinate `dim` (0 = x, 1 = y) is
 * below `mid` to the front. Returns the position of the first other one. */
static inline int32_t partition_points(tree_t *T, int32_t lo, int32_t hi,
                                       int dim, double mid) {
  while (lo < hi) {
    if (T->xy[2 * lo + dim] < mid) lo++;     // already on the low side ,we check the next one
    else swap_points(T, lo, --hi);           // the tree is not sorted as we want , so we make the node in lo become 
                                              //the last unchecked node in --hi and node in --hi become the new lo 
  }
  return lo;
}

static inline void split_cell(tree_t *T, const cell_t *c, int32_t lim[5]) {
  const double mx = c->x0 + c->side / 2, my = c->y0 + c->side / 2;
  lim[0] = c->start;
  lim[4] = c->start + c->count;
  lim[2] = partition_points(T, lim[0], lim[4], 1, my);  /* bottom | top  */
  lim[1] = partition_points(T, lim[0], lim[2], 0, mx);  /* bottom: L | R */
  lim[3] = partition_points(T, lim[2], lim[4], 0, mx);  /* top:    L | R */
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
    const cell_t *c = &T->cell[stack[--sp]];
    double dx = xi - c->cx, dy = yi - c->cy;      // distance from point to center of mass of cell
    double d2 = dx * dx + dy * dy;                // squared above distance
    if (c->diag2 < theta2 * d2) {                 /* far: one body */
      double q = 1.0 / (1.0 + d2), nq = c->count * q;
      z += nq;
      fx += nq * q * dx;
      fy += nq * q * dy;
    } else if (c->nchild == 0) {                  /* near leaf: direct */
      for (int32_t t = c->start; t < c->start + c->count; t++) {
        if (t == s) continue;   // skip self-interaction
        double ex = xi - T->xy[2 * t], ey = yi - T->xy[2 * t + 1];  // find f for each poin in leaf cell
        double q = 1.0 / (1.0 + ex * ex + ey * ey);
        z += q;
        fx += q * q * ex;
        fy += q * q * ey;
      }
    } else {                                      /* near cell: open  */
      for (int k = 0; k < c->nchild; k++) stack[sp++] = c->first + k;
    }
  }
  *fx_out = fx;
  *fy_out = fy;
  return z;
}

/* Exact sum for point i over all j != i (unnormalized). NO BARNES HUT . PURE COMPUTE*/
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
