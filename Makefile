# ============================================================
# Makefile — UCS645 SpMV Project
# Compile: make
# Run serial:  ./spmv_serial large.mtx
# Run parallel: ./spmv_openmp large.mtx
# Clean:  make clean
# ============================================================

CXX      = g++
CXXFLAGS = -O2 -std=c++20 -Wall
OMPFLAGS = -fopenmp

all: spmv_serial spmv_openmp

spmv_serial: spmv_serial.cpp
	$(CXX) $(CXXFLAGS) -o spmv_serial spmv_serial.cpp

spmv_openmp: spmv_openmp.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o spmv_openmp spmv_openmp.cpp

clean:
	rm -f spmv_serial spmv_openmp

.PHONY: all clean
