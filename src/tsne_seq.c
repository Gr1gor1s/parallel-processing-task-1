/* tsne_seq.c -- the sequential reference implementation. */
#include <stdio.h>
#include <stdlib.h>
#include "kernels.h"

int nthreads = 1;
const char *impl_name = "seq";

/* ---- Step 1 ------------------------------------------------------------ */

void compute_P(const graph_t *W, double u, double *beta, double *Pval) {
  int64_t dmax = 0;
  for (int64_t i = 0; i < W->n; i++)          // find the maximum degree of the graph
    if (W->colptr[i + 1] - W->colptr[i] > dmax)
      dmax = W->colptr[i + 1] - W->colptr[i];
  
  double *cond = malloc(W->nnz * sizeof *cond);
  double *r = malloc((dmax + 1) * sizeof *r);   // temporary storage for log(w_j / wmax) for each row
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

static void reserve_cells(tree_t *T, int32_t extra) {
  if (T->ncells + extra <= T->cap) return;            // double the capacity when not enough
  while (T->ncells + extra > T->cap) T->cap *= 2;
  T->cell = realloc(T->cell, (size_t)T->cap * sizeof *T->cell);
}

/* Split cell `id` into its nonempty quadrants, recursively, while it
 * holds more than m points. Siblings are stored contiguously and after
 * their parent, so a reverse sweep over the cells is a bottom-up order. */
static void build_rec(tree_t *T, int32_t id) {
  cell_t c = T->cell[id];            /* a copy: reserve_cells may move T->cell */
  if (c.count <= T->m || c.depth >= TREE_MAXDEPTH) return;   /* leaf */
  int32_t lim[5];     // rearrange cells points to SW | SE | NW | NE quadrants, and store the limits in lim[0..4]
  split_cell(T, &c, lim);
  int nc = 0;
  for (int q = 0; q < 4; q++) nc += lim[q + 1] > lim[q]; // count nonempty quadrants
  reserve_cells(T, nc);
  int32_t first = T->ncells;
  T->ncells += nc;
  const double half = c.side / 2;
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;   /* empty quadrant: no cell */
    cell_t *ch = &T->cell[first + k++];
    ch->x0 = c.x0 + (q & 1) * half;       /* q = 1, 3: right half ,, CELL STARTS AT BOTTOM LEFT */
    ch->y0 = c.y0 + (q >> 1) * half;      /* q = 2, 3: top half   */
    ch->side = half;
    ch->diag2 = c.diag2 / 4.0;            /* half the side each level */
    ch->start = lim[q];
    ch->count = lim[q + 1] - lim[q];
    ch->depth = c.depth + 1;
    ch->nchild = 0;
    ch->first = -1;
    ch->cx = ch->cy = 0.0;
  }
  T->cell[id].first = first;
  T->cell[id].nchild = nc;
  for (int k = 0; k < nc; k++) build_rec(T, first + k); // depth first recursion to build the tree
  // finish that child entire subtree before moving to the next child
}

void tree_build(const double *Y, int64_t n, int m, tree_t *T) {
  T->n = n;// num of points
  T->m = m;//leaf capacity
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int64_t i = 0; i < n; i++) {               /* bounding square */
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;   //find smallest and largest x and y coordinates to find the bounding square
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double side = (xmax - xmin > ymax - ymin) ? xmax - xmin : ymax - ymin;
  if (side <= 0) side = 1.0;

  /* Copy the points; splitting the cells rearranges this copy. */
  T->perm = malloc(n * sizeof *T->perm);
  T->xy = malloc(2 * n * sizeof *T->xy);
  for (int64_t i = 0; i < n; i++) {
    T->perm[i] = (int32_t)i;
    T->xy[2 * i] = Y[2 * i];
    T->xy[2 * i + 1] = Y[2 * i + 1];
  }

  T->cap = 1024;                                   /* the cells */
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
  build_rec(T, 0);
}

/* ---- Step 3b: centers of mass, bottom-up ------------------------------ */

void tree_com(tree_t *T) {
  for (int32_t id = T->ncells - 1; id >= 0; id--) {
    cell_t *c = &T->cell[id];
    double sx = 0.0, sy = 0.0;// sum of x and y coordinates of all points in the cell
    if (c->nchild == 0) { // leaf: sum the points in the cell
      for (int32_t s = c->start; s < c->start + c->count; s++) {
        sx += T->xy[2 * s];
        sy += T->xy[2 * s + 1];
      }
    } else {  // non-leaf: sum the centers of mass of the children, weighted by their counts
      for (int k = 0; k < c->nchild; k++) {
        const cell_t *ch = &T->cell[c->first + k];
        sx += ch->count * ch->cx;   // center of mass of child cell weighted by its count of points
        sy += ch->count * ch->cy;   //same for y coordinate
      }
    }
    c->cx = sx / c->count;  // center of mass x coordinate of the cell
    c->cy = sy / c->count;  // center of mass y coordinate of the cell
  }
}

/* ---- Step 3c: the walk ------------------------------------------------- */

double bh_repulsion(const tree_t *T, double theta, double *Frep) {
  const double theta2 = theta * theta;
  double Z = 0.0;
  /* Points in tree order: the points of a cell are next to each other,
   * so consecutive points walk similar paths and the cells they touch
   * stay in cache. */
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
  free(T->perm);
  free(T->xy);
  free(T->cell);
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
