// bench_sift: exact-search baseline + HNSW sweep on a SIFT-format dataset.
//
// Usage:
//   bench_sift <dir> <prefix> [--M 8,16,32] [--efc 100,200,400]
//              [--ef 10,20,50,100,200] [--nq N] [--exact_nq N] [--out file.csv]
//
// Files read: <dir>/<prefix>_base.fvecs, _query.fvecs, _groundtruth.ivecs
//   siftsmall: prefix = siftsmall      SIFT1M: prefix = sift
//
// Recall@10 is tie-safe: a returned item counts as correct if its distance is
// <= the distance of the true 10th neighbour (from the ground-truth file).
// Single-threaded. Timings are best-of-3 passes over the query set.

#include "dataset_io.h"
#include "exact_search.h"
#include "hnsw.h"
#include "vector_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
// clang-format off
#include <windows.h> // must come before psapi.h
#include <psapi.h>
// clang-format on
#endif

using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

// Current working set in MB (0 on non-Windows).
static double working_set_mb() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
    return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
#endif
  return 0.0;
}

static std::vector<std::size_t> parse_list(const std::string &s) {
  std::vector<std::size_t> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (!tok.empty())
      out.push_back(static_cast<std::size_t>(std::stoul(tok)));
  return out;
}

static float l2sq(const float *a, const float *b, std::size_t dim) {
  float s = 0.f;
  for (std::size_t i = 0; i < dim; ++i) {
    float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

static double recall10(const std::vector<SearchResult> &res, float thr) {
  std::size_t hit = 0;
  for (const auto &r : res)
    if (r.distance <= thr + 1e-3f)
      ++hit;
  return static_cast<double>(std::min<std::size_t>(hit, 10)) / 10.0;
}

struct Csv {
  std::ofstream f;
  explicit Csv(const std::string &path) {
    bool fresh = true;
    {
      std::ifstream in(path);
      fresh = !in.good() || in.peek() == std::ifstream::traits_type::eof();
    }
    f.open(path, std::ios::app);
    if (fresh)
      f << "dataset,index,M,ef_construction,ef,recall10,us_per_query,qps,"
           "build_s,store_mb,index_overhead_mb\n";
  }
  void row(const std::string &ds, const std::string &index, std::size_t M,
           std::size_t efc, std::size_t ef, double recall, double us,
           double build_s, double store_mb, double over_mb) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s,%s,%zu,%zu,%zu,%.4f,%.1f,%.1f,%.2f,%.1f,%.1f", ds.c_str(),
                  index.c_str(), M, efc, ef, recall, us, 1e6 / us, build_s,
                  store_mb, over_mb);
    std::cout << buf << std::endl;
    f << buf << "\n";
    f.flush();
  }
};

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: bench_sift <dir> <prefix> [--M a,b] [--efc a,b] "
                 "[--ef a,b] [--nq N] [--exact_nq N] [--out file.csv]\n";
    return 1;
  }
#ifndef NDEBUG
  std::cerr << "WARNING: Debug build. Timings are not meaningful.\n";
#endif
  const std::string dir = argv[1], prefix = argv[2];
  std::vector<std::size_t> Ms{16}, efcs{200}, efs{10, 20, 50, 100, 200};
  std::size_t nq_arg = 0, exact_nq = 100;
  std::string out = "results.csv";
  for (int i = 3; i < argc; i += 2) {
    std::string key = argv[i];
    if (i + 1 >= argc) {
      std::cerr << "missing value for " << key << "\n";
      return 1;
    }
    std::string val = argv[i + 1];
    if (key == "--M")
      Ms = parse_list(val);
    else if (key == "--efc")
      efcs = parse_list(val);
    else if (key == "--ef")
      efs = parse_list(val);
    else if (key == "--nq")
      nq_arg = std::stoul(val);
    else if (key == "--exact_nq")
      exact_nq = std::stoul(val);
    else if (key == "--out")
      out = val;
    else {
      std::cerr << "unknown flag " << key << "\n";
      return 1;
    }
  }

  try {
    const double ws0 = working_set_mb();
    auto base = read_fvecs(dir + "/" + prefix + "_base.fvecs");
    auto query = read_fvecs(dir + "/" + prefix + "_query.fvecs");
    auto gt = read_ivecs(dir + "/" + prefix + "_groundtruth.ivecs");
    const std::size_t dim = base.dim, n = base.count;
    if (gt.dim < 10 || gt.count < query.count) {
      std::cerr << "ground truth too small\n";
      return 1;
    }
    std::size_t nq =
        (nq_arg == 0 || nq_arg > query.count) ? query.count : nq_arg;
    exact_nq = std::min(exact_nq, nq);
    std::cout << "# " << prefix << ": n=" << n << " dim=" << dim << " nq=" << nq
              << " exact_nq=" << exact_nq << std::endl;

    // Queries as vectors + distance of true 10th neighbour (tie-safe recall).
    std::vector<std::vector<float>> qs(nq);
    std::vector<float> thr(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      qs[q].assign(query.row(q), query.row(q) + dim);
      thr[q] = l2sq(query.row(q),
                    base.row(static_cast<std::size_t>(gt.row(q)[9])), dim);
    }

    VectorStore store(dim);
    for (std::size_t i = 0; i < n; ++i)
      store.add(std::vector<float>(base.row(i), base.row(i) + dim));
    base.data.clear();
    base.data.shrink_to_fit();
    const double ws_store = working_set_mb();
    const double store_mb = ws_store - ws0;
    Csv csv(out);

    // ---- Exact-search baseline ----
    {
      double rsum = 0;
      for (std::size_t q = 0; q < exact_nq; ++q)
        rsum += recall10(exact_search(store, qs[q], 10), thr[q]);
      double best = 1e30;
      std::size_t sink = 0;
      for (int rep = 0; rep < 3; ++rep) {
        auto t0 = Clock::now();
        for (std::size_t q = 0; q < exact_nq; ++q)
          sink += exact_search(store, qs[q], 10)[0].id;
        best = std::min(best, secs(t0, Clock::now()));
      }
      if (sink == static_cast<std::size_t>(-1))
        std::cout << ""; // keep sink alive
      csv.row(prefix, "exact", 0, 0, 0, rsum / exact_nq, best / exact_nq * 1e6,
              0.0, store_mb, 0.0);
    }

    // ---- HNSW sweep ----
    for (std::size_t M : Ms) {
      for (std::size_t efc : efcs) {
        double mem_before = working_set_mb();
        HNSW index(store, M, efc, 42);
        auto t0 = Clock::now();
        for (std::size_t id = 0; id < n; ++id) {
          index.insert(id);
          if (n >= 100000 && (id + 1) % 100000 == 0)
            std::cerr << "  M=" << M << " efc=" << efc << " inserted "
                      << (id + 1) << " in " << secs(t0, Clock::now()) << " s\n";
        }
        double build_s = secs(t0, Clock::now());
        double overhead = working_set_mb() - mem_before;

        for (std::size_t ef : efs) {
          double rsum = 0; // warm-up pass doubles as the recall pass
          for (std::size_t q = 0; q < nq; ++q)
            rsum += recall10(index.search(qs[q], 10, ef), thr[q]);
          double best = 1e30;
          std::size_t sink = 0;
          for (int rep = 0; rep < 3; ++rep) {
            auto t1 = Clock::now();
            for (std::size_t q = 0; q < nq; ++q)
              sink += index.search(qs[q], 10, ef).size();
            best = std::min(best, secs(t1, Clock::now()));
          }
          if (sink == static_cast<std::size_t>(-1))
            std::cout << "";
          csv.row(prefix, "hnsw", M, efc, ef, rsum / nq, best / nq * 1e6,
                  build_s, store_mb, overhead);
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}