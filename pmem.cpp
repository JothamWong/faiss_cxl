/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <stdio.h>
#include <stdlib.h>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

#include <faiss/IndexFlat.h>

const std::string DEV_PATH = "/dev/dax0.0";

constexpr int D = 64;      // Dimension
constexpr int NB = 100000; // DB size
constexpr int NQ = 10000;  // # Queries
constexpr auto DEV_SIZE = (D * NB + D * NQ) * (2 * 1024 * 1024ull);

// 64-bit int
using idx_t = faiss::idx_t;

std::tuple<char *, int> map_dev() {
  size_t offset = 0;
  int fd = open(DEV_PATH.c_str(), O_RDWR);
  if (fd == -1) {
    perror("open");
    abort();
  }
  char *base = (char *)mmap(nullptr, DEV_SIZE, PROT_READ | PROT_WRITE,
                            MAP_SHARED, fd, offset);
  if (base == MAP_FAILED) {
    perror("mmap");
    abort();
  }
  return {base, fd};
}

void close_dev(char *base, int fd) {
  munmap(base, DEV_SIZE);
  close(fd);
}

int main() {
  auto [base, fd] = map_dev();
  float *xb = reinterpret_cast<float *>(base);
  float *xq = reinterpret_cast<float *>(base + (size_t)D * NB * sizeof(float));

  std::mt19937 rng;
  std::uniform_real_distribution<> distrib;

  for (int i = 0; i < NB; i++) {
    for (int j = 0; j < D; j++) {
      xb[D * i + j] = distrib(rng);
    }
    xb[D * i] += i / 1000.;
  }

  for (int i = 0; i < NQ; i++) {
    for (int j = 0; j < D; j++) {
      xq[D * i + j] = distrib(rng);
    }
    xq[D * i] += i / 1000.;
  }

  faiss::IndexFlatL2 index(D); // call constructor
  printf("is_trained = %s\n", index.is_trained ? "true" : "false");
  index.add(NB, xb); // add vectors to the index
  printf("ntotal = %zd\n", index.ntotal);

  int k = 4;

  { // sanity check: search 5 first vectors of xb
    idx_t *I = new idx_t[k * 5];
    float *D = new float[k * 5];

    index.search(5, xb, k, D, I);

    // print results
    printf("I=\n");
    for (int i = 0; i < 5; i++) {
      for (int j = 0; j < k; j++) {
        printf("%5zd ", I[i * k + j]);
      }
      printf("\n");
    }

    printf("D=\n");
    for (int i = 0; i < 5; i++) {
      for (int j = 0; j < k; j++) {
        printf("%7g ", D[i * k + j]);
      }
      printf("\n");
    }

    delete[] I;
    delete[] D;
  }

  { // search xq
    idx_t *I = new idx_t[k * NQ];
    float *D = new float[k * NQ];

    index.search(NQ, xq, k, D, I);

    // print results
    printf("I (5 first results)=\n");
    for (int i = 0; i < 5; i++) {
      for (int j = 0; j < k; j++) {
        printf("%5zd ", I[i * k + j]);
      }
      printf("\n");
    }

    printf("D (5 last results)=\n");
    for (int i = NQ - 5; i < NQ; i++) {
      for (int j = 0; j < k; j++) {
        printf("%5f ", D[i * k + j]);
      }
      printf("\n");
    }

    delete[] I;
    delete[] D;
  }

  close_dev(base, fd);
  return 0;
}