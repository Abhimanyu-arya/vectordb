#include "exact_search.h"
#include <iostream>

int main() {
  VectorStore store(2);
  store.add({0, 0});
  store.add({3, 4});
  store.add({1, 1});

  auto r = exact_search(store, {0, 0}, 2);
  if (r.size() != 2) {
    std::cout << "wrong count\n";
    return 1;
  }
  if (r[0].id != 0 || r[0].distance != 0) {
    std::cout << "first failed\n";
    return 1;
  }
  if (r[1].id != 2 || r[1].distance != 2) {
    std::cout << "second failed\n";
    return 1;
  }
  if (exact_search(store, {0, 0}, 10).size() != 3) {
    std::cout << "large k failed\n";
    return 1;
  }

  std::cout << "all passed\n";
  return 0;
}