// layer_stats: build an HNSW index on a SIFT-format dataset and print how many
// nodes live on each layer, next to the theoretical expectation.
//
// Usage: layer_stats <dir> <prefix> [M] [ef_construction]
//   e.g. layer_stats data/siftsmall siftsmall 16 100
//
// Each node's top level is drawn as floor(-ln(u) / ln(M)), u uniform in (0,1],
// so P(level >= l) = M^-l and layer l should hold about N / M^l nodes.

#include "dataset_io.h"
#include "hnsw.h"
#include "vector_store.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: layer_stats <dir> <prefix> [M] [ef_construction]\n";
    return 1;
  }
  const std::string dir = argv[1], prefix = argv[2];
  const std::size_t M = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 16;
  const std::size_t efc = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 100;

  try {
    auto base = read_fvecs(dir + "/" + prefix + "_base.fvecs");
    VectorStore store(base.dim);
    for (std::size_t i = 0; i < base.count; ++i)
      store.add(std::vector<float>(base.row(i), base.row(i) + base.dim));

    HNSW index(store, M, efc, 42);
    for (std::size_t id = 0; id < base.count; ++id)
      index.insert(id);

    const auto counts = index.nodes_per_layer();
    const double N = static_cast<double>(base.count);
    std::printf("# %s  N=%zu  M=%zu  efC=%zu\n", prefix.c_str(), base.count, M,
                efc);
    std::printf("layer,nodes,expected,ratio_to_layer_below\n");
    for (std::size_t l = 0; l < counts.size(); ++l) {
      double expected = N / std::pow(static_cast<double>(M), double(l));
      double ratio = l == 0 ? 0.0
                            : static_cast<double>(counts[l - 1]) /
                                  static_cast<double>(counts[l]);
      std::printf("%zu,%zu,%.1f,%.1f\n", l, counts[l], expected, ratio);
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
