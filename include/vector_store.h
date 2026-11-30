#pragma once
#include <cstddef>
#include <vector>

class VectorStore {
public:
  explicit VectorStore(std::size_t dim);

  std::size_t add(const std::vector<float> &v);
  const float *get(std::size_t id) const;
  std::size_t size() const;
  std::size_t dim() const;

private:
  std::size_t dim_;
  std::vector<float> data_;
};