#include "distance.h"
#include <iostream>

int main() {
  float a[] = {1, 1, 1};
  float b[] = {2, 3, 4};

  if (l2_squared(a, a, 3) != 0.0f) {
    std::cout << "same vector failed\n";
    return 1;
  }
  if (l2_squared(a, b, 3) != 14.0f) {
    std::cout << "known value failed\n";
    return 1;
  }

  std::cout << "all passed\n";
  return 0;
}