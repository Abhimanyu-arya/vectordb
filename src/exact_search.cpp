#include "exact_search.h"
#include "distance.h"
#include <algorithm>
#include <stdexcept>

std::vector<SearchResult> exact_search(const VectorStore &store,
                                       const std::vector<float> &query,
                                       std::size_t k) {
  if (query.size() != store.dim()) {
    throw std::invalid_argument("query has the wrong dimension");
  }

  std::vector<SearchResult> results;
  results.reserve(store.size());

  for (std::size_t id = 0; id < store.size(); ++id) {
    float dist = l2_squared(query.data(), store.get(id), store.dim());
    results.push_back({id, dist});
  }

  std::sort(results.begin(), results.end(),
            [](const SearchResult &a, const SearchResult &b) {
              if (a.distance != b.distance) {
                return a.distance < b.distance;
              }
              return a.id < b.id;
            });

  results.resize(std::min(k, results.size()));
  return results;
}