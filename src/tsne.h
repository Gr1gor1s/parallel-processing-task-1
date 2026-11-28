/* tsne.h -- the interface every implementation (seq, omp, pthreads, cilk)
 * provides. The driver (main.c) is shared; only the kernels differ.
 *
 * Layouts (same as starter/data.h):
 *   W, P : CSC, 0-based, symmetric pattern, rows sorted in each column.
 *          Column i lists the neighbors j of node i, so "column i" = "row i".
 *          P shares colptr/row with W; only the values differ (Pval).
 *   Y, F : 2 x n, column-major: point i is (Y[2i], Y[2i+1]).
 */
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>
#include "../starter/data.h"

/* ---- quadtree -------------------------------------------------------- */

#define TREE_MAXDEPTH 32        /* 32 bits per coordinate in the Morton code */

typedef struct {
  double  cx, cy;   /* center of mass of the points in the cell          */
  double  diag2;    /* (length of the cell's diagonal)^2                 */
  int32_t start;    /* first point of the cell in the sorted order       */
  int32_t count;    /* N_cell: number of points in the cell              */
  int32_t first;    /* index of the first child; children are contiguous */
  int16_t nchild;   /* number of nonempty children; 0 means leaf         */
  int16_t depth;    /* root is depth 0                                   */
} node_t;

typedef struct {
  int64_t   n;
  int       m;          /* leaf capacity: split cells with more points     */
  double    x0, y0;     /* lower-left corner of the root square            */
  double    side;       /* side of the root square                         */
  uint64_t *code;       /* Morton code of each point, in sorted order      */
  int32_t  *perm;       /* perm[s] = original index of sorted point s      */
  double   *xy;         /* sorted coordinates: point s is xy[2s], xy[2s+1] */
  node_t   *node;
  int32_t   nnodes, cap;
} tree_t;

/* ---- kernels (one implementation per programming model) -------------- */

extern int nthreads;   /* set by the driver; ignored by the sequential code */
extern const char *impl_name;

/* Step 1: beta by bisection per node, then P = (P_cond + P_cond^T) / 2n. */
void compute_P(const graph_t *W, double u, double *beta, double *Pval);

/* Step 2: Fattr_i = sum_j P_ij (1+d_ij^2)^-1 (y_i - y_j): sparse x dense. */
void attraction(const graph_t *W, const double *Pval, const double *Y,
                double *Fattr);

/* Step 3a: sort the points by Morton code and build the adaptive tree. */
void tree_build(const double *Y, int64_t n, int m, tree_t *T);
/* Step 3b: counts are set by tree_build; this fills the centers of mass. */
void tree_com(tree_t *T);
/* Step 3c: Barnes-Hut walk. Writes normalized Frep (original order),
 * returns Z. */
double bh_repulsion(const tree_t *T, double theta, double *Frep);
void tree_free(tree_t *T);

/* Exact O(n^2) repulsion, for checking and for the comparison on k49. */
double direct_repulsion(const double *Y, int64_t n, double *Frep);

/* Step 4: grad = 4 (Fattr - Frep). */
void gradient(int64_t n, const double *Fattr, const double *Frep, double *g);

#endif
