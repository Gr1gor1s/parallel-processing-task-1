/* main.c -- shared driver: read a graph, compute the gradient at Y0 phase
 * by phase, time each phase, compare with the reference, save results.
 *
 *   ./bin/tsne_seq data/k49_norm_10NN [-p threads] [-m leafcap]
 *                  [-d] [-o outdir] [-r reps]
 *     -d   also compute the exact O(n^2) repulsion and compare
 *     -o   directory for <graph>-<impl>.mat (default results; "-" = none)
 *     -r   repeat the timed phases and keep the fastest of each
 */
#define _GNU_SOURCE   /* clock_gettime, and getopt that accepts options
                         after the graph name */
#include <math.h>
#include <matio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "tsne.h"

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* max |x - xref| / max |xref| */
static double rel_err(const double *x, const double *ref, int64_t len,
                      double *maxabs) {
  double e = 0.0, m = 0.0;
  for (int64_t t = 0; t < len; t++) {
    double d = fabs(x[t] - ref[t]);
    if (d > e) e = d;
    if (fabs(ref[t]) > m) m = fabs(ref[t]);
  }
  if (maxabs) *maxabs = e;
  return m > 0 ? e / m : e;
}

/* The kernels assume sorted rows within each column, and a symmetric
 * pattern; check once, untimed. */
static int check_pattern(const graph_t *W) {
  for (int64_t j = 0; j < W->n; j++)
    for (int64_t k = W->colptr[j] + 1; k < W->colptr[j + 1]; k++)
      if (W->row[k] <= W->row[k - 1]) {
        fprintf(stderr, "column %lld: rows not strictly increasing\n",
                (long long)j);
        return -1;
      }
  return 0;
}

static void write_var(mat_t *f, const char *name, double *x, size_t r,
                      size_t c) {
  size_t dims[2] = {r, c};
  matvar_t *v = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, x,
                              MAT_F_DONT_COPY_DATA);
  Mat_VarWrite(f, v, MAT_COMPRESSION_ZLIB);
  Mat_VarFree(v);
}

static void save(const char *path, int64_t n, double *beta, double *Fattr,
                 double *Frep, double Z) {
  mat_t *f = Mat_CreateVer(path, NULL, MAT_FT_MAT73);
  if (!f) { fprintf(stderr, "cannot write %s\n", path); return; }
  write_var(f, "beta", beta, n, 1);
  write_var(f, "Fattr", Fattr, 2, n);
  write_var(f, "Frep", Frep, 2, n);
  write_var(f, "Z", &Z, 1, 1);
  Mat_Close(f);
}

int main(int argc, char **argv) {
  int m = 16, reps = 1, direct = 0;   /* m = 16: fastest walk in our sweep */
  const char *outdir = "results";
  int opt;
  while ((opt = getopt(argc, argv, "p:m:do:r:")) != -1) {
    switch (opt) {
      case 'p': nthreads = atoi(optarg); break;
      case 'm': m = atoi(optarg); break;
      case 'd': direct = 1; break;
      case 'o': outdir = optarg; break;
      case 'r': reps = atoi(optarg); break;
      default:
        fprintf(stderr, "usage: %s data/<graph> [-p threads] [-m leafcap] "
                        "[-d] [-o outdir] [-r reps]\n", argv[0]);
        return 1;
    }
  }
  if (optind != argc - 1) {
    fprintf(stderr, "usage: %s data/<graph> [options]\n", argv[0]);
    return 1;
  }
  const char *base = argv[optind];
  const char *gname = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;
  if (nthreads < 1) nthreads = 1;

  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R))
    return 1;
  if (S.n != W.n || R.n != W.n || check_pattern(&W)) return 1;
  const int64_t n = W.n;

  double *beta = malloc(n * sizeof *beta);
  double *Pval = malloc(W.nnz * sizeof *Pval);
  double *Fattr = malloc(2 * n * sizeof *Fattr);
  double *Frep = malloc(2 * n * sizeof *Frep);
  double *grad = malloc(2 * n * sizeof *grad);
  double Z = 0.0;
  /* best (minimum) time of each phase over the repetitions */
  double tP = 1e30, tA = 1e30, tB = 1e30, tC = 1e30, tW = 1e30, tG = 1e30;
  int32_t ncells = 0;

  for (int rep = 0; rep < reps; rep++) {
    double t0 = now();
    compute_P(&W, S.u, beta, Pval);
    double t1 = now();
    attraction(&W, Pval, S.Y0, Fattr);
    double t2 = now();
    tree_t T;
    tree_build(S.Y0, n, m, &T);
    double t3 = now();
    tree_com(&T);
    double t4 = now();
    Z = bh_repulsion(&T, S.theta, Frep);
    double t5 = now();
    gradient(n, Fattr, Frep, grad);
    double t6 = now();
    ncells = T.ncells;
    tree_free(&T);
    if (t1 - t0 < tP) tP = t1 - t0;
    if (t2 - t1 < tA) tA = t2 - t1;
    if (t3 - t2 < tB) tB = t3 - t2;
    if (t4 - t3 < tC) tC = t4 - t3;
    if (t5 - t4 < tW) tW = t5 - t4;
    if (t6 - t5 < tG) tG = t6 - t5;
  }

  double ebA, eA_abs, eF_abs;
  double eb = rel_err(beta, R.beta, n, &ebA);
  double eA = rel_err(Fattr, R.Fattr, 2 * n, &eA_abs);
  double eF = rel_err(Frep, R.Frep, 2 * n, &eF_abs);
  double eZ = fabs(Z - R.Z) / R.Z;

  printf("%s on %s: n = %lld, nnz = %lld, u = %g, theta = %g, p = %d, "
         "m = %d, cells = %d\n", impl_name, gname, (long long)n,
         (long long)W.nnz, S.u, S.theta, nthreads, m, ncells);
  printf("  time [s]  P %.4f | attr %.4f | build %.4f | com %.4f | "
         "walk %.4f | grad %.4f | total %.4f\n",
         tP, tA, tB, tC, tW, tG, tP + tA + tB + tC + tW + tG);
  printf("  beta   max abs err %.3e  (rel %.3e)\n", ebA, eb);
  printf("  Fattr  max abs err %.3e  (rel %.3e)\n", eA_abs, eA);
  printf("  Frep   rel err %.3e   Z = %.10g  rel err %.3e\n", eF, Z, eZ);

  double tD = 0.0, eFD = 0.0, eZD = 0.0, eDB = 0.0;
  if (direct) {
    double *FrepD = malloc(2 * n * sizeof *FrepD);
    double t0 = now();
    double ZD = direct_repulsion(S.Y0, n, FrepD);
    tD = now() - t0;
    eFD = rel_err(FrepD, R.Frep, 2 * n, NULL);
    eZD = fabs(ZD - R.Z) / R.Z;
    eDB = rel_err(Frep, FrepD, 2 * n, NULL);     /* BH vs exact */
    /* both repulsions side by side, each against the reference */
    printf("  repulsion        time [s]   Frep err vs ref   Z                 "
           "Z err vs ref\n");
    printf("  Barnes-Hut       %8.4f   %.3e         %-16.10g  %.3e\n",
           tB + tC + tW, eF, Z, eZ);
    printf("  direct O(n^2)    %8.4f   %.3e         %-16.10g  %.3e\n",
           tD, eFD, ZD, eZD);
    printf("  Barnes-Hut vs direct: Frep err %.3e, speedup %.1fx\n",
           eDB, tD / (tB + tC + tW));
    free(FrepD);
  }

  /* one machine-readable line for the benchmark script; the last two
   * columns are the direct sum's errors (0 without -d) */
  printf("CSV,%s,%s,%lld,%lld,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
         "%.3e,%.3e,%.3e,%.3e,%.3e,%.3e\n",
         impl_name, gname, (long long)n, (long long)W.nnz, nthreads, m, tP,
         tA, tB, tC, tW, tG, tD, eb, eA, eF, eZ, eFD, eZD);

  if (strcmp(outdir, "-") != 0) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s-%s.mat", outdir, gname, impl_name);
    save(path, n, beta, Fattr, Frep, Z);
  }

  free(beta); free(Pval); free(Fattr); free(Frep); free(grad);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
