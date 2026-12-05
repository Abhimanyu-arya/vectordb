#pragma once
#include "exact_search.h"
#include "vector_store.h"
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

class HNSW {
public:
  // M: links per node (layer 0 allows 2*M). ef_construction: search breadth
  // while building.
  HNSW(const VectorStore &store, std::size_t M = 16,
       std::size_t ef_construction = 200, unsigned seed = 42);

  // Add vector `id` to the graph. It must already be in the store,
  // and ids must be inserted in order: 0, 1, 2, ...
  void insert(std::size_t id);

  // Approximate k nearest neighbours. Bigger ef = better recall, slower search.
  std::vector<SearchResult> search(const std::vector<float> &query,
                                   std::size_t k, std::size_t ef) const;

  std::size_t size() const;

  // counts[l] = number of nodes present on layer l (every node is on layer 0).
  std::vector<std::size_t> nodes_per_layer() const;

private:
  using Candidate = std::pair<float, std::uint32_t>; // (distance, id)

  float dist(const float *q, std::uint32_t id) const;
  int random_level();
  Candidate greedy_closest(const float *q, Candidate cur, int layer) const;
  std::vector<Candidate> search_layer(const float *q,
                                      const std::vector<Candidate> &entries,
                                      std::size_t ef, int layer) const;
  std::vector<std::uint32_t>
  select_neighbors(const std::vector<Candidate> &sorted_candidates,
                   std::size_t max_count) const;
  void shrink(std::uint32_t node, int layer, std::size_t max_links);

  const VectorStore &store_;
  std::size_t M_;
  std::size_t ef_construction_;
  double level_mult_;
  std::mt19937 rng_;

  // links_[id][layer] = ids this node points to on that layer
  std::vector<std::vector<std::vector<std::uint32_t>>> links_;
  std::uint32_t entry_ = 0;
  int max_level_ = -1;

  // "Have I visited this node?" markers, reused between searches
  mutable std::vector<std::uint32_t> visited_;
  mutable std::uint32_t epoch_ = 0;
};