#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Vectors stored back to back: vector i is data[i*dim] ... data[i*dim + dim -
// 1]
template <typename T> struct VecFile {
  std::size_t dim = 0;
  std::size_t count = 0;
  std::vector<T> data;

  const T *row(std::size_t i) const { return data.data() + i * dim; }
};

// .fvecs = float vectors, .ivecs = int vectors.
// File layout: for each vector, a 4-byte int `dim`, then `dim` 4-byte values.
// Throws std::runtime_error if the file is missing, cut off or inconsistent.
VecFile<float> read_fvecs(const std::string &path);
VecFile<std::int32_t> read_ivecs(const std::string &path);