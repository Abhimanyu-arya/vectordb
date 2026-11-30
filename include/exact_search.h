#pragma once
#include "vector_store.h"
#include <cstddef>
#include <vector>

struct SearchResult {
  std::size_t id;
  float distance;
};

std::vector<SearchResult> exact_search(const VectorStore &store,
                                       const std::vector<float> &query,
                                       std::size_t k);