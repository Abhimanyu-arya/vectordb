// Checks exact search and HNSW against the ground truth that ships with SIFT.
// Usage: test_sift [folder]   (default: data/siftsmall)
#include "dataset_io.h"
#include "distance.h"
#include "exact_search.h"
#include "hnsw.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  std::string dir = (argc > 1) ? argv[1] : "data/siftsmall";
  const std::size_t K = 10;

  VecFile<float> base, query;
  VecFile<std::int32_t> gt;
  try {
    base = read_fvecs(dir + "/siftsmall_base.fvecs");
    query = read_fvecs(dir + "/siftsmall_query.fvecs");
    gt = read_ivecs(dir + "/siftsmall_groundtruth.ivecs");
  } catch (const std::exception &e) {
    std::cout << "could not load data: " << e.what() << "\n";
    return 1;
  }

  std::cout << "base: " << base.count << " x " << base.dim
            << ", queries: " << query.count << ", ground truth: " << gt.count
            << " x " << gt.dim << "\n";

  if (base.count != 10000 || base.dim != 128) {
    std::cout << "unexpected base shape\n";
    return 1;
  }
  if (query.count != 100 || query.dim != 128) {
    std::cout << "unexpected query shape\n";
    return 1;
  }
  if (gt.count != query.count || gt.dim < K) {
    std::cout << "unexpected ground truth shape\n";
    return 1;
  }

  VectorStore store(base.dim);
  for (std::size_t i = 0; i < base.count; ++i) {
    store.add(std::vector<float>(base.row(i), base.row(i) + base.dim));
  }

  auto query_vec = [&](std::size_t q) {
    return std::vector<float>(query.row(q), query.row(q) + query.dim);
  };
  // distance of the true k-th neighbour: anything at least this close counts as
  // a hit (comparing distances instead of ids keeps ties from causing false
  // alarms)
  auto kth_distance = [&](std::size_t q) {
    return l2_squared(query.row(q),
                      base.row(static_cast<std::size_t>(gt.row(q)[K - 1])),
                      base.dim);
  };

  // 1. Exact search must reproduce the true neighbour distances
  for (std::size_t q = 0; q < query.count; ++q) {
    auto res = exact_search(store, query_vec(q), K);
    for (std::size_t i = 0; i < K; ++i) {
      float expected = l2_squared(
          query.row(q), base.row(static_cast<std::size_t>(gt.row(q)[i])),
          base.dim);
      if (std::fabs(res[i].distance - expected) > 1e-3f * (1.0f + expected)) {
        std::cout << "exact search disagrees with ground truth: query " << q
                  << " rank " << i << "\n";
        return 1;
      }
    }
  }
  std::cout << "exact search matches ground truth\n";

  // 2. Build HNSW and measure recall@10
  auto t0 = std::chrono::steady_clock::now();
  HNSW index(store, 16, 200);
  for (std::size_t i = 0; i < base.count; ++i)
    index.insert(i);
  double build_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::cout << "HNSW build (M=16, ef_construction=200): " << build_s << " s\n";

  double best_recall = 0;
  for (std::size_t ef : {10, 20, 50, 100, 200}) {
    std::size_t hits = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (std::size_t q = 0; q < query.count; ++q) {
      float limit = kth_distance(q) + 1e-3f;
      for (const auto &r : index.search(query_vec(q), K, ef)) {
        if (r.distance <= limit)
          ++hits;
      }
    }
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t1)
                    .count() /
                query.count;
    double recall = static_cast<double>(hits) / (query.count * K);
    std::cout << "ef=" << ef << "  recall@10=" << recall << "  " << us
              << " us/query\n";
    best_recall = recall;
  }

  if (best_recall < 0.95) {
    std::cout << "HNSW recall too low\n";
    return 1;
  }
  std::cout << "all passed\n";
  return 0;
}