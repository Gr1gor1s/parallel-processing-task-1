#!/bin/bash
# bench.sh -- run every version on every graph and thread count, and
# collect the CSV lines of all runs into results/timings.csv.
#   ./bench.sh            (about 5 minutes; plug in, performance mode)
# Each run repeats every phase 5 times and keeps the best time (-r 5).
cd "$(dirname "$0")"
make -s || exit 1

OUT=results/timings.csv
REPS=5
THREADS="1 2 4 8 16 32"
GRAPHS="k49_norm_10NN com-Amazon coPapersDBLP"

echo "impl,graph,n,nnz,p,m,t_P,t_attr,t_build,t_com,t_walk,t_grad,t_direct,err_beta,err_Fattr,err_Frep,err_Z,err_Frep_direct,err_Z_direct" > $OUT

run() {   # run <program> <graph> <threads> [extra options]
  local prog=$1 g=$2 p=$3; shift 3
  echo "  $prog $g p=$p $*" >&2
  CILK_NWORKERS=$p ./bin/$prog data/$g -p $p -r $REPS -o - "$@" 2>/dev/null \
    | grep '^CSV,' | sed 's/^CSV,//' >> $OUT
}

for g in $GRAPHS; do
  run tsne_seq $g 1
  for prog in tsne_omp tsne_cilk tsne_pthreads; do
    for p in $THREADS; do run $prog $g $p; done
  done
done

# direct O(n^2) repulsion, k49 only (README)
run tsne_seq k49_norm_10NN 1 -d
for prog in tsne_omp tsne_cilk tsne_pthreads; do
  for p in 8 16; do run $prog k49_norm_10NN $p -d; done
done

# the machine, for the report
{
  echo "date: $(date)"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|MHz'
  free -h | head -2
  gcc --version | head -1
  /opt/opencilk-3.0.0/bin/clang --version | head -1
  echo "flags: $(grep '^CFLAGS' Makefile)"
  echo "power profile: $(distrobox-host-exec tuned-adm active 2>/dev/null)"
} > results/machine.txt

echo "done: $(($(wc -l < $OUT) - 1)) runs in $OUT" >&2
