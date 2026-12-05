#include "hnsw.h"
#include "distance.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <stdexcept>

HNSW::HNSW(const VectorStore &store, std::size_t M, std::size_t ef_construction,
           unsigned seed)
    : store_(store), M_(M), ef_construction_(ef_construction), rng_(seed) {
  if (M < 2)
    throw std::invalid_argument("M must be at least 2");
  if (ef_construction < 1)
    throw std::invalid_argument("ef_construction must be at least 1");
  level_mult_ = 1.0 / std::log(static_cast<double>(M));
}

std::size_t HNSW::size() const { return links_.size(); }

// A node whose top level is L has L+1 link lists (layers 0..L), so it is
// counted on each of those layers.
std::vector<std::size_t> HNSW::nodes_per_layer() const {
  std::vector<std::size_t> counts(static_cast<std::size_t>(max_level_ + 1), 0);
  for (const auto &node_layers : links_)
    for (std::size_t l = 0; l < node_layers.size(); ++l)
      ++counts[l];
  return counts;
}

float HNSW::dist(const float *q, std::uint32_t id) const {
  return l2_squared(q, store_.get(id), store_.dim());
}

// Most nodes get level 0; each higher level is about M times rarer.
int HNSW::random_level() {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  double u = 1.0 - uni(rng_); // in (0, 1], so log(u) is safe
  return static_cast<int>(std::floor(-std::log(u) * level_mult_));
}

// Walk to whichever neighbour is closer to q, until none is closer.
HNSW::Candidate HNSW::greedy_closest(const float *q, Candidate cur,
                                     int layer) const {
  bool improved = true;
  while (improved) {
    improved = false;
    for (std::uint32_t nb : links_[cur.second][layer]) {
      float d = dist(q, nb);
      if (d < cur.first) {
        cur = {d, nb};
        improved = true;
      }
    }
  }
  return cur;
}

// Best-first search on one layer. Returns up to ef results, closest first.
std::vector<HNSW::Candidate>
HNSW::search_layer(const float *q, const std::vector<Candidate> &entries,
                   std::size_t ef, int layer) const {
  if (visited_.size() < links_.size())
    visited_.resize(links_.size(), 0);
  if (++epoch_ == 0) { // counter wrapped around: reset markers
    std::fill(visited_.begin(), visited_.end(), 0);
    epoch_ = 1;
  }

  // to_visit: closest on top. best: farthest of the current best on top.
  std::priority_queue<Candidate, std::vector<Candidate>,
                      std::greater<Candidate>>
      to_visit;
  std::priority_queue<Candidate> best;

  for (const Candidate &e : entries) {
    visited_[e.second] = epoch_;
    to_visit.push(e);
    best.push(e);
    if (best.size() > ef)
      best.pop();
  }

  while (!to_visit.empty()) {
    Candidate c = to_visit.top();
    // Closest unvisited candidate is already worse than our worst result: stop.
    if (best.size() >= ef && c.first > best.top().first)
      break;
    to_visit.pop();

    for (std::uint32_t nb : links_[c.second][layer]) {
      if (visited_[nb] == epoch_)
        continue;
      visited_[nb] = epoch_;
      float d = dist(q, nb);
      if (best.size() < ef || d < best.top().first) {
        to_visit.push({d, nb});
        best.push({d, nb});
        if (best.size() > ef)
          best.pop();
      }
    }
  }

  std::vector<Candidate> out(best.size());
  for (std::size_t i = out.size(); i > 0; --i) {
    out[i - 1] = best.top();
    best.pop();
  }
  return out;
}

// Heuristic neighbour choice: take a candidate only if it is closer to the
// new node than to every neighbour already chosen. This spreads links out
// in different directions instead of clumping them.
std::vector<std::uint32_t>
HNSW::select_neighbors(const std::vector<Candidate> &sorted_candidates,
                       std::size_t max_count) const {
  std::vector<std::uint32_t> chosen;
  for (const Candidate &c : sorted_candidates) {
    if (chosen.size() >= max_count)
      break;
    bool keep = true;
    for (std::uint32_t r : chosen) {
      if (l2_squared(store_.get(c.second), store_.get(r), store_.dim()) <
          c.first) {
        keep = false;
        break;
      }
    }
    if (keep)
      chosen.push_back(c.second);
  }
  return chosen;
}

// A node has too many links: keep the best ones.
void HNSW::shrink(std::uint32_t node, int layer, std::size_t max_links) {
  const float *base = store_.get(node);
  std::vector<Candidate> cands;
  for (std::uint32_t nb : links_[node][layer])
    cands.push_back({dist(base, nb), nb});
  std::sort(cands.begin(), cands.end());
  links_[node][layer] = select_neighbors(cands, max_links);
}

void HNSW::insert(std::size_t id) {
  if (id != links_.size())
    throw std::invalid_argument("ids must be inserted in order: 0, 1, 2, ...");
  if (id >= store_.size())
    throw std::out_of_range("id is not in the vector store");

  int level = random_level();
  links_.emplace_back(level + 1);
  std::uint32_t node = static_cast<std::uint32_t>(id);

  if (node == 0) { // first node: nothing to connect to
    entry_ = 0;
    max_level_ = level;
    return;
  }

  const float *q = store_.get(id);
  Candidate ep{dist(q, entry_), entry_};

  // Layers above the new node's top layer: just descend, no linking.
  for (int l = max_level_; l > level; --l)
    ep = greedy_closest(q, ep, l);

  // From the node's top layer down to 0: find neighbours and link both ways.
  std::vector<Candidate> entries{ep};
  for (int l = std::min(level, max_level_); l >= 0; --l) {
    std::vector<Candidate> found =
        search_layer(q, entries, ef_construction_, l);
    std::vector<std::uint32_t> neighbours = select_neighbors(found, M_);
    links_[node][l] = neighbours;

    std::size_t max_links = (l == 0) ? 2 * M_ : M_;
    for (std::uint32_t nb : neighbours) {
      links_[nb][l].push_back(node);
      if (links_[nb][l].size() > max_links)
        shrink(nb, l, max_links);
    }
    entries = found;
  }

  if (level > max_level_) { // new tallest node becomes the entry point
    max_level_ = level;
    entry_ = node;
  }
}

std::vector<SearchResult> HNSW::search(const std::vector<float> &query,
                                       std::size_t k, std::size_t ef) const {
  if (query.size() != store_.dim())
    throw std::invalid_argument("query has the wrong dimension");
  if (links_.empty() || k == 0)
    return {};

  ef = std::max(ef, k);
  const float *q = query.data();
  Candidate ep{dist(q, entry_), entry_};
  for (int l = max_level_; l >= 1; --l)
    ep = greedy_closest(q, ep, l);

  std::vector<Candidate> found = search_layer(q, {ep}, ef, 0);
  if (found.size() > k)
    found.resize(k);

  std::vector<SearchResult> results;
  results.reserve(found.size());
  for (const Candidate &c : found)
    results.push_back({c.second, c.first});
  return results;
}
