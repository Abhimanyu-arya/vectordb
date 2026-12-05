# vectordb

A vector database engine written from scratch in C++17. It stores
fixed-dimension float vectors and finds the ones closest to a query, either
exactly (brute force) or approximately with an
[HNSW](https://arxiv.org/abs/1603.09320) graph index (Malkov & Yashunin).

No third-party libraries are used in the engine. Python is only used for the
dataset conversion and plotting scripts.

## Status

| Part | State |
|---|---|
| L2 distance, vector storage, exact top-k search | Done, tested |
| `.fvecs` / `.ivecs` dataset loader (rejects truncated / inconsistent files) | Done, tested |
| HNSW index (multi-layer graph, heuristic neighbour selection) | Done, tested |
| Benchmarks on SIFT10K and SIFT1M (recall, speed, memory, build time) | Done |
| Save / load to disk | Next |
| Profiling and optimisation | Planned |
| Comparison with FAISS | Planned |
| SIMD distances, Python bindings / REST API, text search demo, multithreading | Planned (v2.0) |

Deleting vectors from the index is out of scope.

## Results

SIFT1M: 1,000,000 base vectors, 10,000 queries, 128 dimensions, Euclidean
distance. Single thread, MSVC 19.38 Release build, AMD Ryzen 9 8945HS,
Windows 11.

![recall vs QPS on SIFT1M](results/recall_vs_qps_sift1m.png)

| Index | Build time | Extra memory | Recall@10 | Queries / s |
|---|---|---|---|---|
| Exact search | – | – | 1.000 | 3.1 |
| HNSW M=16, efC=100, ef=50 | 8.1 min | 164 MB | 0.938 | 3,510 |
| HNSW M=16, efC=100, ef=100 | 8.1 min | 164 MB | 0.978 | 1,984 |
| HNSW M=16, efC=100, ef=200 | 8.1 min | 164 MB | 0.994 | 1,119 |
| HNSW M=32, efC=200, ef=200 | 17.6 min | 212 MB | 0.999 | 802 |

The vectors themselves take 502 MB. Full sweep (M = 8/16/32,
efConstruction = 100/200, ef = 10…200): [`results/results_sift1m.csv`](results/results_sift1m.csv).
SIFT10K results: [`results/results_siftsmall.csv`](results/results_siftsmall.csv).

What the sweep shows:

- **M=16, efC=100 is the best all-round setting.** It reaches 0.978 recall at
  about 2,000 queries/s and builds fastest.
- **M=8 is too sparse.** It falls behind once recall above ~0.95 is needed.
- **M=32 and efC=200 buy the last bit of recall** (0.999) at the cost of more
  memory and roughly double the build time.

How to read these numbers:

- These are **baseline numbers before any optimisation**. Distances are scalar
  (no SIMD), and exact search sorts all n distances per query instead of keeping
  only the top k. That makes the exact baseline slower than it needs to be, so
  the HNSW speed-up over it (~640× at 0.978 recall) is larger than it will be
  after optimisation.
- **Recall@10 is tie-safe:** a returned vector counts as correct if its distance
  is no larger than the true 10th neighbour's.
- **Timings** are the best of 3 passes over the query set. Exact search is timed
  on the first 100 queries.
- **"Extra memory"** is the change in process working set while building the
  index, so treat it as approximate.

## How the layers thin out

Each node gets a random top layer, drawn so that P(level ≥ l) = M<sup>−l</sup>.
So every layer should hold about M times fewer nodes than the one below it. The
sparse upper layers let a search cover long distances in a few hops before the
dense bottom layer finds the exact neighbourhood. Measured with
`layer_stats` (M=16):

| Layer | SIFT1M nodes | Expected N/16<sup>l</sup> | Ratio to layer below |
|---|---|---|---|
| 0 | 1,000,000 | 1,000,000 | – |
| 1 | 62,478 | 62,500 | 16.0 |
| 2 | 3,957 | 3,906 | 15.8 |
| 3 | 227 | 244 | 17.4 |
| 4 | 11 | 15 | 20.6 |
| 5 | 1 | 1 | 11.0 |

Each layer is about 16× smaller than the one below, as predicted. The top
layers hold so few nodes that randomness shows in their ratios. A query starts
at the single node on layer 5 and needs about 6 layers of greedy hops before
the layer-0 search. On SIFT10K the counts are 10,000 → 590 → 43 → 1
([`results/layer_stats_siftsmall.csv`](results/layer_stats_siftsmall.csv)).

## Building

Needs CMake ≥ 3.20 and a C++17 compiler.

**Windows (MSVC).** Run this from a *Developer Command Prompt for VS 2022*, so
the compiler and Windows SDK are on the path:

```bat
cmake -S . -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_release
```

With the Visual Studio generator instead of Ninja, build with
`cmake --build build_release --config Release`.

**Linux / macOS:**

```sh
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release
cmake --build build_release -j
```

Always use a Release build for timings. `bench_sift` prints a warning if it was
built in Debug.

## Datasets

Datasets live in `data/`, which git ignores. Both use the
[TEXMEX SIFT](http://corpus-texmex.irisa.fr/) vectors and Euclidean (L2)
distance.

**SIFT10K** (`siftsmall`), which the tests need:

```sh
mkdir -p data && cd data
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz
tar xzf siftsmall.tar.gz        # -> data/siftsmall/siftsmall_*.fvecs / .ivecs
```

These files are used exactly as downloaded.

**SIFT1M**, taken from the ANN-Benchmarks HDF5 copy and converted to
`.fvecs` / `.ivecs` (values copied unchanged; needs `pip install h5py numpy`):

```sh
curl -o data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
python scripts/convert_sift_hdf5.py data/sift-128-euclidean.hdf5 data/sift
```

## Running

**Tests.** `test_sift` needs `data/siftsmall`:

```sh
cd build_release && ctest --output-on-failure
```

**Benchmark** (writes or appends to a CSV):

```sh
build_release/bench_sift data/siftsmall siftsmall --out results/results_siftsmall.csv
build_release/bench_sift data/sift sift --M 8,16,32 --efc 100,200 \
    --ef 10,20,50,100,200 --out results/results_sift1m.csv
```

The SIFT1M sweep above builds 6 indexes and takes about 1.5 hours on one
thread. Other flags: `--nq N` limits the number of queries, and `--exact_nq N`
sets how many queries time exact search.

**Plot** (`pip install pandas matplotlib`):

```sh
python plot_results.py results/results_sift1m.csv sift results/recall_vs_qps_sift1m.png
```

**Layer statistics:**

```sh
build_release/layer_stats data/siftsmall siftsmall 16 100
```

## Using the library

```cpp
#include "hnsw.h"

VectorStore store(128);                    // dimension
HNSW index(store, /*M=*/16, /*ef_construction=*/100);

for (const std::vector<float>& v : my_vectors)
    index.insert(store.add(v));            // ids are 0, 1, 2, ...

auto hits = index.search(query, /*k=*/10, /*ef=*/100);
for (const SearchResult& r : hits)
    std::cout << r.id << " " << r.distance << "\n";   // squared L2 distance
```

`exact_search(store, query, k)` gives the exact answer for comparison. The
`HNSW` object keeps a reference to the `VectorStore`, so the store must outlive
the index.

## Layout

```
include/, src/   engine: distance, vector_store, exact_search, hnsw, dataset_io
tests/           unit tests, SIFT recall test, bench_sift, layer_stats
scripts/         dataset conversion
plot_results.py  recall-vs-QPS plot
results/         benchmark CSVs, plots and logs
```

## License

MIT. See [LICENSE](LICENSE).
