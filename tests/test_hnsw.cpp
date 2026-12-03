#include "hnsw.h"
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

static double recall_at(const VectorStore &store, const HNSW &index,
                        const std::vector<std::vector<float>> &queries,
                        std::size_t k, std::size_t ef) {
  std::size_t hits = 0;
  for (const auto &q : queries) {
    std::set<std::size_t> truth;
    for (const auto &r : exact_search(store, q, k))
      truth.insert(r.id);
    for (const auto &r : index.search(q, k, ef))
      hits += truth.count(r.id);
  }
  return static_cast<double>(hits) / (queries.size() * k);
}

int main() {
  const std::size_t N = 3000, DIM = 16, K = 10, Q = 100;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  auto random_vec = [&]() {
    std::vector<float> v(DIM);
    for (auto &x : v)
      x = u(rng);
    return v;
  };

  VectorStore store(DIM);
  HNSW index(store, 16, 100);

  if (!index.search(random_vec(), K, 50).empty()) {
    std::cout << "empty index failed\n";
    return 1;
  }

  for (std::size_t i = 0; i < N; ++i)
    index.insert(store.add(random_vec()));
  if (index.size() != N) {
    std::cout << "size failed\n";
    return 1;
  }

  std::vector<std::vector<float>> queries;
  for (std::size_t i = 0; i < Q; ++i)
    queries.push_back(random_vec());

  double r10 = recall_at(store, index, queries, K, 10);
  double r50 = recall_at(store, index, queries, K, 50);
  double r200 = recall_at(store, index, queries, K, 200);
  std::cout << "recall@10  ef=10: " << r10 << "  ef=50: " << r50
            << "  ef=200: " << r200 << "\n";

  if (r200 < 0.95) {
    std::cout << "recall too low\n";
    return 1;
  }
  if (r200 < r10) {
    std::cout << "more effort gave worse recall\n";
    return 1;
  }

  auto res = index.search(queries[0], K, 50);
  if (res.size() != K) {
    std::cout << "wrong result count\n";
    return 1;
  }
  for (std::size_t i = 1; i < res.size(); ++i)
    if (res[i].distance < res[i - 1].distance) {
      std::cout << "not sorted\n";
      return 1;
    }

  // a vector that is in the index should find itself first
  auto self =
      index.search(std::vector<float>(store.get(7), store.get(7) + DIM), 1, 50);
  if (self.size() != 1 || self[0].id != 7 || self[0].distance != 0) {
    std::cout << "self search failed\n";
    return 1;
  }

  try {
    index.search({1.0f}, K, 50);
    std::cout << "wrong length accepted\n";
    return 1;
  } catch (const std::invalid_argument &) {
  }

  try {
    index.insert(5);
    std::cout << "out-of-order insert accepted\n";
    return 1;
  } catch (const std::invalid_argument &) {
  }

  std::cout << "all passed\n";
  return 0;
}