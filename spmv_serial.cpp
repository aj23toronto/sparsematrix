// ============================================================
// spmv_serial.cpp
// Serial Sparse Matrix-Vector Multiplication (SpMV)
// Storage format: Compressed Sparse Row (CSR)
// Course: UCS645
// ============================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <string>
#include <sstream>
#include <stdexcept>
#include <numeric>
#include <cmath>

// -------------------------------------------------------
// CSR Matrix structure
// -------------------------------------------------------
struct CSRMatrix {
    int rows, cols;
    int nnz;
    std::vector<double> values;   // non-zero values       [nnz]
    std::vector<int>    col_idx;  // column indices        [nnz]
    std::vector<int>    row_ptr;  // row pointer array     [rows+1]
};

// -------------------------------------------------------
// Load a Matrix Market (.mtx) file into CSR format
// Handles both general and symmetric matrices
// -------------------------------------------------------
CSRMatrix load_mtx(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file: " + filename);

    std::string line;

    // Read header
    std::getline(file, line);
    bool is_symmetric = (line.find("symmetric") != std::string::npos);

    // Skip comments
    while (std::getline(file, line)) {
        if (line[0] != '%') break;
    }

    // Read dimensions
    int M, N, L;
    std::istringstream iss(line);
    iss >> M >> N >> L;

    // Read COO entries
    std::vector<int>    coo_row, coo_col;
    std::vector<double> coo_val;
    coo_row.reserve(L * (is_symmetric ? 2 : 1));
    coo_col.reserve(L * (is_symmetric ? 2 : 1));
    coo_val.reserve(L * (is_symmetric ? 2 : 1));

    for (int i = 0; i < L; i++) {
        int r, c; double v;
        file >> r >> c >> v;
        r--; c--;  // convert to 0-indexed
        coo_row.push_back(r);
        coo_col.push_back(c);
        coo_val.push_back(v);
        if (is_symmetric && r != c) {
            coo_row.push_back(c);
            coo_col.push_back(r);
            coo_val.push_back(v);
        }
    }

    int total_nnz = static_cast<int>(coo_val.size());

    // Convert COO -> CSR
    CSRMatrix mat;
    mat.rows = M;
    mat.cols = N;
    mat.nnz  = total_nnz;
    mat.values.resize(total_nnz);
    mat.col_idx.resize(total_nnz);
    mat.row_ptr.assign(M + 1, 0);

    // Count non-zeros per row
    for (int i = 0; i < total_nnz; i++)
        mat.row_ptr[coo_row[i] + 1]++;

    // Prefix sum
    for (int i = 0; i < M; i++)
        mat.row_ptr[i + 1] += mat.row_ptr[i];

    // Fill values and column indices
    std::vector<int> pos(mat.row_ptr.begin(), mat.row_ptr.end());
    for (int i = 0; i < total_nnz; i++) {
        int r = coo_row[i];
        int p = pos[r]++;
        mat.values[p]  = coo_val[i];
        mat.col_idx[p] = coo_col[i];
    }

    return mat;
}

// -------------------------------------------------------
// Serial CSR SpMV: y = A * x
// -------------------------------------------------------
void spmv_serial(const CSRMatrix& A,
                 const std::vector<double>& x,
                 std::vector<double>& y) {
    for (int i = 0; i < A.rows; i++) {
        double sum = 0.0;
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++) {
            sum += A.values[j] * x[A.col_idx[j]];
        }
        y[i] = sum;
    }
}

// -------------------------------------------------------
// Compute L2 norm of vector (for verification)
// -------------------------------------------------------
double l2_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <matrix.mtx>\n";
        return 1;
    }

    const std::string filename = argv[1];
    const int WARMUP_RUNS  = 5;
    const int TIMING_RUNS  = 200;

    std::cout << "Loading matrix: " << filename << "\n";
    CSRMatrix A = load_mtx(filename);
    std::cout << "Dimensions : " << A.rows << " x " << A.cols << "\n";
    std::cout << "Non-zeros  : " << A.nnz  << "\n";

    // Input vector x = [1, 1, 1, ..., 1]
    std::vector<double> x(A.cols, 1.0);
    std::vector<double> y(A.rows, 0.0);

    // Warm-up (bring data into cache)
    for (int r = 0; r < WARMUP_RUNS; r++)
        spmv_serial(A, x, y);

    // Timed runs
    double total_ms = 0.0;
    for (int r = 0; r < TIMING_RUNS; r++) {
        std::fill(y.begin(), y.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        spmv_serial(A, x, y);
        auto t1 = std::chrono::high_resolution_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double avg_ms = total_ms / TIMING_RUNS;
    double norm_y = l2_norm(y);

    std::cout << "\n=== Serial SpMV Results ===\n";
    std::cout << "Runs          : " << TIMING_RUNS   << "\n";
    std::cout << "Avg time (ms) : " << avg_ms        << "\n";
    std::cout << "||y||_2       : " << norm_y        << "\n";

    return 0;
}
