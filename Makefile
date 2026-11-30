# Homework 1: t-SNE gradient with Barnes-Hut.
#   make            build every version into bin/
#   make seq        just the sequential one
#   make omp        just the OpenMP one
#   make cilk       just the OpenCilk one (CILK_NWORKERS=8 ./bin/tsne_cilk ...)
#   ./bin/tsne_seq data/k49_norm_10NN -d
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=c11
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
CILKCC  ?= /opt/opencilk-3.0.0/bin/clang
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

COMMON  := src/main.c starter/data.c
HEADERS := src/tsne.h src/kernels.h starter/data.h

all: seq omp cilk
seq: bin/tsne_seq
omp: bin/tsne_omp
cilk: bin/tsne_cilk

bin/tsne_seq: src/tsne_seq.c $(COMMON) $(HEADERS) | bin results
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ src/tsne_seq.c $(COMMON) $(MATIO_LIBS) -lm

bin/tsne_omp: src/tsne_omp.c $(COMMON) $(HEADERS) | bin results
	$(CC) $(CFLAGS) -fopenmp $(MATIO_CFLAGS) -o $@ src/tsne_omp.c $(COMMON) $(MATIO_LIBS) -lm

bin/tsne_cilk: src/tsne_cilk.c $(COMMON) $(HEADERS) | bin results
	$(CILKCC) $(CFLAGS) -fopencilk $(MATIO_CFLAGS) -o $@ src/tsne_cilk.c $(COMMON) $(MATIO_LIBS) -lm -lpthread

bin results:
	mkdir -p $@

clean:
	rm -rf bin
.PHONY: all seq omp cilk clean
