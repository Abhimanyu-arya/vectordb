#include "vector_store.h"
#include <iostream>
#include <stdexcept>

int main() {
  VectorStore store(3);
  if (store.add({1, 2, 3}) != 0) {
    std::cout << "first ID failed\n";
    return 1;
  }
  if (store.add({4, 5, 6}) != 1) {
    std::cout << "second ID failed\n";
    return 1;
  }
  if (store.size() != 2) {
    std::cout << "size failed\n";
    return 1;
  }
  if (store.get(1)[0] != 4 || store.get(1)[2] != 6) {
    std::cout << "get failed\n";
    return 1;
  }

  try {
    store.add({1, 2});
    std::cout << "wrong length accepted\n";
    return 1;
  } catch (const std::invalid_argument &) {
  }

  try {
    store.get(2);
    std::cout << "bad ID accepted\n";
    return 1;
  } catch (const std::out_of_range &) {
  }

  std::cout << "all passed\n";
  return 0;
}