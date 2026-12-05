"""Convert the ANN-Benchmarks SIFT1M HDF5 file to .fvecs/.ivecs.

Source:  http://ann-benchmarks.com/sift-128-euclidean.hdf5
         (SIFT1M from the INRIA TEXMEX corpus, repackaged by ANN-Benchmarks)
Metric:  Euclidean (L2)
Output:  sift_base.fvecs         1,000,000 x 128 float32   (HDF5 "train")
         sift_query.fvecs           10,000 x 128 float32   (HDF5 "test")
         sift_groundtruth.ivecs     10,000 x 100 int32     (HDF5 "neighbors")
No other preprocessing: values are copied as-is.

Usage:   python scripts/convert_sift_hdf5.py <file.hdf5> <out_dir>
         e.g. python scripts/convert_sift_hdf5.py data/sift-128-euclidean.hdf5 data/sift
"""
import os
import sys

import h5py
import numpy as np


def write_vecs(path, data):
    """Each row is written as a 4-byte int dimension followed by its values."""
    n, d = data.shape
    header = np.full((n, 1), d, dtype=np.int32)
    np.hstack((header, data.view(np.int32))).tofile(path)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with h5py.File(src, "r") as f:
        write_vecs(os.path.join(out, "sift_base.fvecs"), f["train"][:].astype(np.float32))
        write_vecs(os.path.join(out, "sift_query.fvecs"), f["test"][:].astype(np.float32))
        write_vecs(os.path.join(out, "sift_groundtruth.ivecs"), f["neighbors"][:].astype(np.int32))
    print("wrote", out)


if __name__ == "__main__":
    main()
