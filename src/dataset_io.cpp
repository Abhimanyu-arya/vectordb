#include "dataset_io.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

template <typename T> VecFile<T> read_vecs(const std::string &path) {
  static_assert(sizeof(T) == 4, "values must be 4 bytes");

  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open file: " + path);

  VecFile<T> out;
  while (true) {
    std::int32_t dim = 0;
    in.read(reinterpret_cast<char *>(&dim), sizeof(dim));
    if (in.gcount() == 0)
      break; // clean end of file
    if (in.gcount() != static_cast<std::streamsize>(sizeof(dim))) {
      throw std::runtime_error("truncated file (partial dimension): " + path);
    }
    if (dim <= 0 || dim > 100000) {
      throw std::runtime_error("invalid dimension in file: " + path);
    }
    if (out.count == 0) {
      out.dim = static_cast<std::size_t>(dim);
    } else if (static_cast<std::size_t>(dim) != out.dim) {
      throw std::runtime_error("inconsistent dimensions in file: " + path);
    }

    std::size_t old_size = out.data.size();
    out.data.resize(old_size + out.dim);
    in.read(reinterpret_cast<char *>(out.data.data() + old_size),
            static_cast<std::streamsize>(out.dim * sizeof(T)));
    if (in.gcount() != static_cast<std::streamsize>(out.dim * sizeof(T))) {
      throw std::runtime_error("truncated file (partial vector): " + path);
    }
    ++out.count;
  }
  return out;
}

} // namespace

VecFile<float> read_fvecs(const std::string &path) {
  return read_vecs<float>(path);
}
VecFile<std::int32_t> read_ivecs(const std::string &path) {
  return read_vecs<std::int32_t>(path);
}