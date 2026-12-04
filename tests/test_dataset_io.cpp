#include "dataset_io.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void write_file(const char *path, const std::vector<char> &bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <typename T> static void append(std::vector<char> &bytes, T value) {
  const char *p = reinterpret_cast<const char *>(&value);
  bytes.insert(bytes.end(), p, p + sizeof(T));
}

int main() {
  const char *path = "test_io_tmp.fvecs";

  // two vectors of dimension 3
  std::vector<char> good;
  for (int v = 0; v < 2; ++v) {
    append<std::int32_t>(good, 3);
    for (int i = 0; i < 3; ++i)
      append<float>(good, static_cast<float>(v * 10 + i));
  }
  write_file(path, good);
  VecFile<float> f = read_fvecs(path);
  if (f.dim != 3 || f.count != 2) {
    std::cout << "shape failed\n";
    return 1;
  }
  if (f.row(1)[0] != 10.0f || f.row(1)[2] != 12.0f) {
    std::cout << "values failed\n";
    return 1;
  }

  // same bytes read as ints must work too
  VecFile<std::int32_t> iv = read_ivecs(path);
  if (iv.dim != 3 || iv.count != 2) {
    std::cout << "ivecs shape failed\n";
    return 1;
  }

  // cut-off file must be rejected
  std::vector<char> cut(good.begin(), good.end() - 2);
  write_file(path, cut);
  try {
    read_fvecs(path);
    std::cout << "truncated file accepted\n";
    std::remove(path);
    return 1;
  } catch (const std::runtime_error &) {
  }

  // inconsistent dimensions must be rejected
  std::vector<char> mixed;
  append<std::int32_t>(mixed, 2);
  append<float>(mixed, 1);
  append<float>(mixed, 2);
  append<std::int32_t>(mixed, 3);
  append<float>(mixed, 1);
  append<float>(mixed, 2);
  append<float>(mixed, 3);
  write_file(path, mixed);
  try {
    read_fvecs(path);
    std::cout << "mixed dims accepted\n";
    std::remove(path);
    return 1;
  } catch (const std::runtime_error &) {
  }

  std::remove(path);

  // missing file must be rejected
  try {
    read_fvecs("no_such_file.fvecs");
    std::cout << "missing file accepted\n";
    return 1;
  } catch (const std::runtime_error &) {
  }

  std::cout << "all passed\n";
  return 0;
}