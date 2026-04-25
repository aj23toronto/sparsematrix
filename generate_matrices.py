"""
generate_matrices.py
Generates the two synthetic sparse matrices used in the UCS645 project:
  - large.mtx   : 10,000 x 10,000, ~150,000 NNZ (uniform random + diagonal)
  - xlarge.mtx  : 50,000 x 50,000, ~1.4M NNZ    (variable row density 5-50)

Usage:
    python generate_matrices.py
"""

import random
import os

def write_mtx(filename, M, N, entries):
    """Write COO entries to Matrix Market format (general, real)."""
    # Deduplicate by (row, col) — keep last value
    seen = {}
    for r, c, v in entries:
        seen[(r, c)] = v
    unique = sorted(seen.items())  # sort for clean output

    with open(filename, "w") as f:
        f.write("%%MatrixMarket matrix coordinate real general\n")
        f.write(f"% Generated for UCS645 project\n")
        f.write(f"{M} {N} {len(unique)}\n")
        for (r, c), v in unique:
            f.write(f"{r} {c} {v:.6f}\n")

    print(f"Written: {filename}  ({M}x{N}, {len(unique)} NNZ)")


def generate_large(filename="large.mtx", M=10000, N=10000, target_nnz=150000):
    """
    Diagonal-dominant sparse matrix.
    Diagonal entries = 10.0, random off-diagonal entries ~1.0.
    """
    entries = []
    random.seed(42)

    # Diagonal entries (ensures non-singularity)
    for i in range(M):
        entries.append((i + 1, i + 1, 10.0))

    # Random off-diagonal entries
    off_diag = target_nnz - M
    for _ in range(off_diag):
        r = random.randint(1, M)
        c = random.randint(1, N)
        v = random.uniform(0.1, 2.0)
        entries.append((r, c, v))

    write_mtx(filename, M, N, entries)


def generate_xlarge(filename="xlarge.mtx", M=50000, N=50000,
                    min_nnz_per_row=5, max_nnz_per_row=50):
    """
    Variable row density matrix (irregular sparsity).
    Each row gets between min_nnz_per_row and max_nnz_per_row non-zeros.
    This simulates the irregular patterns that expose static vs dynamic
    scheduling differences.
    """
    entries = []
    random.seed(123)

    for r in range(1, M + 1):
        nnz_this_row = random.randint(min_nnz_per_row, max_nnz_per_row)
        cols = random.sample(range(1, N + 1), nnz_this_row)
        for c in cols:
            v = random.uniform(0.1, 5.0)
            entries.append((r, c, v))

    write_mtx(filename, M, N, entries)


if __name__ == "__main__":
    print("Generating synthetic sparse matrices...\n")
    generate_large()
    generate_xlarge()
    print("\nDone. Place these .mtx files in the same directory as the executables.")
    print("Download bcsstk17.mtx from: https://sparse.tamu.edu/HB/bcsstk17")
