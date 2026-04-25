// ============================================================
// spmv_openmp.cpp
// Parallel Sparse Matrix-Vector Multiplication (SpMV)
// Storage format: Compressed Sparse Row (CSR)
// Parallelism: OpenMP — static and dynamic scheduling
// Course: UCS645
// Compile: g++ -O2 -fopenmp -std=c++20 -o spmv_openmp spmv_openmp.cpp
// ============================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <string>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <omp.h>

// -------------------------------------------------------
// CSR Matrix structure
// -------------------------------------------------------
struct CSRMatrix {
    int rows, cols, nnz;
    std::vector<double> values;
    std::vector<int>    col_idx;
    std::vector<int>    row_ptr;
};

// -------------------------------------------------------
// Load Matrix Market (.mtx) file into CSR
// -------------------------------------------------------
CSRMatrix load_mtx(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file: " + filename);

    std::string line;
    std::getline(file, line);
    bool is_symmetric = (line.find("symmetric") != std::string::npos);

    while (std::getline(file, line))
        if (line[0] != '%') break;

    int M, N, L;
    std::istringstream iss(line);
    iss >> M >> N >> L;

    std::vector<int>    coo_row, coo_col;
    std::vector<double> coo_val;
    coo_row.reserve(L * (is_symmetric ? 2 : 1));
    coo_col.reserve(L * (is_symmetric ? 2 : 1));
    coo_val.reserve(L * (is_symmetric ? 2 : 1));

    for (int i = 0; i < L; i++) {
        int r, c; double v;
        file >> r >> c >> v;
        r--; c--;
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

    CSRMatrix mat;
    mat.rows = M; mat.cols = N; mat.nnz = total_nnz;
    mat.values.resize(total_nnz);
    mat.col_idx.resize(total_nnz);
    mat.row_ptr.assign(M + 1, 0);

    for (int i = 0; i < total_nnz; i++)
        mat.row_ptr[coo_row[i] + 1]++;
    for (int i = 0; i < M; i++)
        mat.row_ptr[i + 1] += mat.row_ptr[i];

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
// Serial SpMV baseline (for speedup calculation)
// -------------------------------------------------------
void spmv_serial(const CSRMatrix& A,
                 const std::vector<double>& x,
                 std::vector<double>& y) {
    for (int i = 0; i < A.rows; i++) {
        double sum = 0.0;
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++)
            sum += A.values[j] * x[A.col_idx[j]];
        y[i] = sum;
    }
}

// -------------------------------------------------------
// Parallel SpMV — STATIC scheduling
// -------------------------------------------------------
void spmv_static(const CSRMatrix& A,
                 const std::vector<double>& x,
                 std::vector<double>& y,
                 int num_threads) {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < A.rows; i++) {
        double sum = 0.0;
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++)
            sum += A.values[j] * x[A.col_idx[j]];
        y[i] = sum;
    }
}

// -------------------------------------------------------
// Parallel SpMV — DYNAMIC scheduling (chunk size = 64)
// -------------------------------------------------------
void spmv_dynamic(const CSRMatrix& A,
                  const std::vector<double>& x,
                  std::vector<double>& y,
                  int num_threads) {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.rows; i++) {
        double sum = 0.0;
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++)
            sum += A.values[j] * x[A.col_idx[j]];
        y[i] = sum;
    }
}

// -------------------------------------------------------
// Time a function over RUNS repetitions (ms average)
// -------------------------------------------------------
template <typename Func>
double time_runs(Func fn, int warmup, int runs,
                 std::vector<double>& y) {
    // Warm-up
    for (int r = 0; r < warmup; r++) {
        std::fill(y.begin(), y.end(), 0.0);
        fn(y);
    }
    // Timed
    double total = 0.0;
    for (int r = 0; r < runs; r++) {
        std::fill(y.begin(), y.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        fn(y);
        auto t1 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return total / runs;
}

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

    const std::string filename  = argv[1];
    const int WARMUP_RUNS       = 5;
    const int TIMING_RUNS       = 200;
    const int thread_counts[]   = {1, 2, 4, 8, 16};
    const int NUM_CONFIGS       = 5;

    std::cout << "Loading matrix: " << filename << "\n";
    CSRMatrix A = load_mtx(filename);
    std::cout << "Dimensions : " << A.rows << " x " << A.cols << "\n";
    std::cout << "Non-zeros  : " << A.nnz  << "\n\n";

    std::vector<double> x(A.cols, 1.0);
    std::vector<double> y(A.rows, 0.0);

    // ---- Serial baseline ----
    double t_serial = time_runs(
        [&](std::vector<double>& yy) { spmv_serial(A, x, yy); },
        WARMUP_RUNS, TIMING_RUNS, y
    );
    std::cout << "Serial avg time  : " << t_serial << " ms\n";
    std::cout << "Serial ||y||_2   : " << l2_norm(y) << "\n\n";

    // ---- Results table header ----
    std::cout << "Threads | Static (ms) | Speedup (S) | Dynamic (ms) | Speedup (D)\n";
    std::cout << "--------|-------------|-------------|--------------|------------\n";

    for (int tc = 0; tc < NUM_CONFIGS; tc++) {
        int p = thread_counts[tc];

        double t_static = time_runs(
            [&](std::vector<double>& yy) { spmv_static(A, x, yy, p); },
            WARMUP_RUNS, TIMING_RUNS, y
        );

        double t_dynamic = time_runs(
            [&](std::vector<double>& yy) { spmv_dynamic(A, x, yy, p); },
            WARMUP_RUNS, TIMING_RUNS, y
        );

        double sp_static  = t_serial / t_static;
        double sp_dynamic = t_serial / t_dynamic;

        std::cout << "  " << p << "     | "
                  << t_static  << "       | " << sp_static  << "       | "
                  << t_dynamic << "        | " << sp_dynamic << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
