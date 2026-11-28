# Homework 1: t-SNE gradient with Barnes-Hut.
#   make            build every version into bin/
#   make seq        just the sequential one
#   ./bin/tsne_seq data/k49_norm_10NN -d
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=c11
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

COMMON  := src/main.c starter/data.c
HEADERS := src/tsne.h src/kernels.h starter/data.h

all: seq
seq: bin/tsne_seq

bin/tsne_seq: src/tsne_seq.c $(COMMON) $(HEADERS) | bin results
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ src/tsne_seq.c $(COMMON) $(MATIO_LIBS) -lm

bin results:
	mkdir -p $@

clean:
	rm -rf bin
.PHONY: all seq clean
