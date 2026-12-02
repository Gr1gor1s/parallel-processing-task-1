/* tsne_pthreads.c -- the Pthreads implementation. Same steps and same
 * kernels (kernels.h) as tsne_seq.c. Here we do by hand what OpenMP did
 * for us:
 *   - run_threads(): start nthreads threads on one function, wait for all
 *     (waiting = the barrier between steps)
 *   - grab(): each thread takes the next CHUNK items from a shared counter
 *     (= schedule(dynamic, CHUNK))
 *   - sums and max/min: each thread writes its own slot of an array, the
 *     main thread combines the slots after the join (= reduction)
 *   - a mutex around the shared cell array of the tree (= critical)
 *   - a mutex around the shared counter that grab() reads and moves on
 */
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include "kernels.h"

int nthreads = 1;
const char *impl_name = "pthreads";

#define MAXT  256     /* most threads we allow */
#define CHUNK 256     /* items a thread takes at a time */

/* Everything the threads of one step need. Each step fills in the
 * fields it uses and leaves the rest alone. */
typedef struct {
  /* inputs and outputs of the step */
  const graph_t *W;
  double u, *beta, *Pval, *cond;
  int64_t dmax, n;
  const double *Y, *Fattr, *Frep;
  double *F, *g;
  tree_t *T;
  double theta2, Z;
  int32_t *todo;            /* tree: list of cells still to build */
  /* one slot per thread: no two threads ever write the same slot */
  int64_t dmax_part[MAXT];
  double z_part[MAXT];
  double xmin_part[MAXT], xmax_part[MAXT], ymin_part[MAXT], ymax_part[MAXT];
  /* the first item nobody has taken yet, read and moved only while
   * holding next_lock */
  int64_t next;
  pthread_mutex_t next_lock;
} job_t;

typedef struct {
  job_t *job;
  int id;                   /* 0 .. nthreads-1 */
} targ_t;

/* Start nthreads threads running fn, and wait until all have finished. */
static void run_threads(void *(*fn)(void *), job_t *job) {
  pthread_t th[MAXT];
  targ_t arg[MAXT];
  int p = nthreads < MAXT ? nthreads : MAXT;
  job->next = 0;
  pthread_mutex_init(&job->next_lock, NULL);
  for (int t = 0; t < p; t++) {
    arg[t].job = job;
    arg[t].id = t;
    pthread_create(&th[t], NULL, fn, &arg[t]);
  }
  for (int t = 0; t < p; t++) pthread_join(th[t], NULL);
  pthread_mutex_destroy(&job->next_lock);
}

/* Take the next `chunk` items out of 0..n-1. Returns 0 when none are left.
 * The counter is read and increased while holding the lock, so two
 * threads can never get the same items. */
static int grab(job_t *job, int64_t n, int64_t chunk, int64_t *lo,
                int64_t *hi) {
  pthread_mutex_lock(&job->next_lock);
  int64_t start = job->next;
  job->next += chunk;
  pthread_mutex_unlock(&job->next_lock);
  if (start >= n) return 0;
  *lo = start;
  *hi = start + chunk < n ? start + chunk : n;
  return 1;
}

/* ---- Step 1 ------------------------------------------------------------ */

static void *max_degree_worker(void *a) {
  targ_t *arg = a;
  job_t *job = arg->job;
  int64_t lo, hi, best = 0;
  while (grab(job, job->W->n, CHUNK, &lo, &hi))
    for (int64_t i = lo; i < hi; i++) {
      int64_t d = job->W->colptr[i + 1] - job->W->colptr[i];
      if (d > best) best = d;
    }
  job->dmax_part[arg->id] = best;            /* my own slot */
  return NULL;
}

static void *bisection_worker(void *a) {
  targ_t *arg = a;
  job_t *job = arg->job;
  double *r = malloc((job->dmax + 1) * sizeof *r);   /* my own scratch */
  int64_t lo, hi;
  while (grab(job, job->W->n, 64, &lo, &hi))
    for (int64_t i = lo; i < hi; i++)
      job->beta[i] = row_conditional(job->W, i, job->u, job->cond, r);
  free(r);
  return NULL;
}

static void *symmetrize_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, job->W->n, CHUNK, &lo, &hi))
    for (int64_t i = lo; i < hi; i++)
      symmetrize_col(job->W, i, job->cond, job->Pval);
  return NULL;
}

void compute_P(const graph_t *W, double u, double *beta, double *Pval) {
  job_t job = {0};
  job.W = W;
  job.u = u;
  job.beta = beta;
  job.Pval = Pval;

  run_threads(max_degree_worker, &job);
  job.dmax = 0;
  for (int t = 0; t < nthreads && t < MAXT; t++)
    if (job.dmax_part[t] > job.dmax) job.dmax = job.dmax_part[t];

  job.cond = malloc(W->nnz * sizeof *job.cond);
  run_threads(bisection_worker, &job);
  /* all threads have been joined: every bisection is done, so all of
   * cond is ready before anyone symmetrizes */
  run_threads(symmetrize_worker, &job);
  free(job.cond);
}

/* ---- Step 2 ------------------------------------------------------------ */

static void *attraction_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, job->W->n, CHUNK, &lo, &hi))
    for (int64_t i = lo; i < hi; i++)
      attr_row(job->W, job->Pval, job->Y, i, job->F);
  return NULL;
}

void attraction(const graph_t *W, const double *Pval, const double *Y,
                double *Fattr) {
  job_t job = {0};
  job.W = W;
  job.Pval = (double *)Pval;
  job.Y = Y;
  job.F = Fattr;
  run_threads(attraction_worker, &job);
}

/* ---- Step 3a: tree construction --------------------------------------- */

/* The cell array is shared and realloc may move it: only touch it while
 * holding this lock. */
static pthread_mutex_t cells_lock = PTHREAD_MUTEX_INITIALIZER;

static void reserve_cells(tree_t *T, int32_t extra) {
  if (T->ncells + extra <= T->cap) return;
  while (T->ncells + extra > T->cap) T->cap *= 2;
  T->cell = realloc(T->cell, (size_t)T->cap * sizeof *T->cell);
}

/* Split cell `id` into its quadrants once (if it has more than m points).
 * Returns the number of children, and their first index in *first. */
static int split_once(tree_t *T, int32_t id, int32_t *first) {
  pthread_mutex_lock(&cells_lock);
  cell_t c = T->cell[id];
  pthread_mutex_unlock(&cells_lock);
  if (c.count <= T->m || c.depth >= TREE_MAXDEPTH) return 0;   /* leaf */
  int32_t lim[5];
  split_cell(T, &c, lim);        /* only my own points: no lock needed */
  int nc = 0;
  for (int q = 0; q < 4; q++) nc += lim[q + 1] > lim[q];
  const double half = c.side / 2;
  pthread_mutex_lock(&cells_lock);
  reserve_cells(T, nc);
  *first = T->ncells;
  T->ncells += nc;
  for (int q = 0, k = 0; q < 4; q++) {
    if (lim[q + 1] == lim[q]) continue;   /* empty quadrant: no cell */
    cell_t *ch = &T->cell[*first + k++];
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
  T->cell[id].first = *first;
  T->cell[id].nchild = nc;
  pthread_mutex_unlock(&cells_lock);
  return nc;
}

/* Build the whole subtree under cell `id` (one thread, recursively). */
static void build_rec(tree_t *T, int32_t id) {
  int32_t first;
  int nc = split_once(T, id, &first);
  for (int k = 0; k < nc; k++) build_rec(T, first + k);
}

static void *build_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, job->n, 1, &lo, &hi))     /* one subtree at a time */
    build_rec(job->T, job->todo[lo]);
  return NULL;
}

static void *bbox_worker(void *a) {
  targ_t *arg = a;
  job_t *job = arg->job;
  double xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
  int64_t lo, hi;
  while (grab(job, job->n, CHUNK, &lo, &hi))
    for (int64_t i = lo; i < hi; i++) {
      double x = job->Y[2 * i], y = job->Y[2 * i + 1];
      if (x < xmin) xmin = x;
      if (x > xmax) xmax = x;
      if (y < ymin) ymin = y;
      if (y > ymax) ymax = y;
    }
  job->xmin_part[arg->id] = xmin;            /* my own slots */
  job->xmax_part[arg->id] = xmax;
  job->ymin_part[arg->id] = ymin;
  job->ymax_part[arg->id] = ymax;
  return NULL;
}

static void *copy_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, job->n, CHUNK, &lo, &hi))
    for (int64_t i = lo; i < hi; i++) {
      job->T->perm[i] = (int32_t)i;
      job->T->xy[2 * i] = job->Y[2 * i];
      job->T->xy[2 * i + 1] = job->Y[2 * i + 1];
    }
  return NULL;
}

#define TOP_LEVELS 3     /* split this many levels before the threads start */

void tree_build(const double *Y, int64_t n, int m, tree_t *T) {
  T->n = n;
  T->m = m;
  job_t job = {0};
  job.Y = Y;
  job.n = n;
  job.T = T;

  run_threads(bbox_worker, &job);                 /* bounding square */
  double xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
  for (int t = 0; t < nthreads && t < MAXT; t++) {
    if (job.xmin_part[t] < xmin) xmin = job.xmin_part[t];
    if (job.xmax_part[t] > xmax) xmax = job.xmax_part[t];
    if (job.ymin_part[t] < ymin) ymin = job.ymin_part[t];
    if (job.ymax_part[t] > ymax) ymax = job.ymax_part[t];
  }
  double side = (xmax - xmin > ymax - ymin) ? xmax - xmin : ymax - ymin;
  if (side <= 0) side = 1.0;

  T->perm = malloc(n * sizeof *T->perm);
  T->xy = malloc(2 * n * sizeof *T->xy);
  run_threads(copy_worker, &job);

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

  /* The main thread splits the top TOP_LEVELS levels alone (at most
   * 4^3 = 64 cells). Their subtrees do not overlap, so then each thread
   * builds whole subtrees from that list. */
  int32_t list[1 << (2 * TOP_LEVELS)], nlist = 1;
  list[0] = 0;
  for (int level = 0; level < TOP_LEVELS; level++) {
    int32_t next[1 << (2 * TOP_LEVELS)], nnext = 0;
    for (int k = 0; k < nlist; k++) {
      int32_t first;
      int nc = split_once(T, list[k], &first);
      for (int c = 0; c < nc; c++) next[nnext++] = first + c;
    }
    for (int k = 0; k < nnext; k++) list[k] = next[k];
    nlist = nnext;
  }
  job.todo = list;
  job.n = nlist;
  run_threads(build_worker, &job);
}

/* ---- Step 3b: centers of mass ----------------------------------------- */

static void *leaf_com_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  tree_t *T = job->T;
  int64_t lo, hi;
  while (grab(job, T->ncells, CHUNK, &lo, &hi))
    for (int64_t id = lo; id < hi; id++) {
      cell_t *c = &T->cell[id];
      if (c->nchild != 0) continue;            /* leaves only */
      double sx = 0.0, sy = 0.0;
      for (int32_t s = c->start; s < c->start + c->count; s++) {
        sx += T->xy[2 * s];
        sy += T->xy[2 * s + 1];
      }
      c->cx = sx / c->count;
      c->cy = sy / c->count;
    }
  return NULL;
}

void tree_com(tree_t *T) {
  job_t job = {0};
  job.T = T;
  run_threads(leaf_com_worker, &job);           /* leaves, in parallel */
  /* inner cells: children before parents (children have larger indices);
   * at most 4 children each, so cheap and sequential */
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

static void *walk_worker(void *a) {
  targ_t *arg = a;
  job_t *job = arg->job;
  const tree_t *T = job->T;
  double z = 0.0;                               /* my part of Z */
  int64_t lo, hi;
  while (grab(job, T->n, CHUNK, &lo, &hi))
    for (int64_t s = lo; s < hi; s++) {
      double fx, fy;
      z += bh_point(T, (int32_t)s, job->theta2, &fx, &fy);
      job->F[2 * T->perm[s]] = fx;
      job->F[2 * T->perm[s] + 1] = fy;
    }
  job->z_part[arg->id] = z;                     /* my own slot */
  return NULL;
}

static void *normalize_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, 2 * job->n, CHUNK, &lo, &hi))
    for (int64_t t = lo; t < hi; t++) job->F[t] /= job->Z;
  return NULL;
}

/* add up the threads' parts of Z, then divide the forces by it */
static double finish_Z(job_t *job) {
  job->Z = 0.0;
  for (int t = 0; t < nthreads && t < MAXT; t++) job->Z += job->z_part[t];
  run_threads(normalize_worker, job);
  return job->Z;
}

double bh_repulsion(const tree_t *T, double theta, double *Frep) {
  job_t job = {0};
  job.T = (tree_t *)T;
  job.theta2 = theta * theta;
  job.F = Frep;
  job.n = T->n;
  run_threads(walk_worker, &job);
  return finish_Z(&job);
}

void tree_free(tree_t *T) {
  free(T->perm);
  free(T->xy);
  free(T->cell);
}

static void *direct_worker(void *a) {
  targ_t *arg = a;
  job_t *job = arg->job;
  double z = 0.0;
  int64_t lo, hi;
  while (grab(job, job->n, 16, &lo, &hi))
    for (int64_t i = lo; i < hi; i++)
      z += direct_point(job->Y, job->n, i, &job->F[2 * i], &job->F[2 * i + 1]);
  job->z_part[arg->id] = z;
  return NULL;
}

double direct_repulsion(const double *Y, int64_t n, double *Frep) {
  job_t job = {0};
  job.Y = Y;
  job.n = n;
  job.F = Frep;
  run_threads(direct_worker, &job);
  return finish_Z(&job);
}

/* ---- Step 4 ------------------------------------------------------------ */

static void *gradient_worker(void *a) {
  job_t *job = ((targ_t *)a)->job;
  int64_t lo, hi;
  while (grab(job, 2 * job->n, CHUNK, &lo, &hi))
    for (int64_t t = lo; t < hi; t++)
      job->g[t] = 4.0 * (job->Fattr[t] - job->Frep[t]);
  return NULL;
}

void gradient(int64_t n, const double *Fattr, const double *Frep, double *g) {
  job_t job = {0};
  job.n = n;
  job.Fattr = Fattr;
  job.Frep = Frep;
  job.g = g;
  run_threads(gradient_worker, &job);
}
