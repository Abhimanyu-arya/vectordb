#include "vector_store.h"
#include <stdexcept>

VectorStore::VectorStore(std::size_t dim) : dim_(dim) {
  if (dim == 0) {
    throw std::invalid_argument("dimension must be greater than 0");
  }
}

std::size_t VectorStore::add(const std::vector<float> &v) {
  if (v.size() != dim_) {
    throw std::invalid_argument("vector has the wrong dimension");
  }
  std::size_t id = size();
  data_.insert(data_.end(), v.begin(), v.end());
  return id;
}

const float *VectorStore::get(std::size_t id) const {
  if (id >= size()) {
    throw std::out_of_range("vector ID does not exist");
  }
  return data_.data() + id * dim_;
}

std::size_t VectorStore::size() const { return data_.size() / dim_; }
std::size_t VectorStore::dim() const { return dim_; }
