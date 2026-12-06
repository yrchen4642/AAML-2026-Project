// Lab 2 baseline driver: SIMD MAC + AXI burst on the Lab 2 NPU (lab2_npu.cc).
#ifndef LAB2_NPU_H
#define LAB2_NPU_H

#include <stdint.h>

// How each output's dot product is issued:
//   0  RUN_AB per output: the NPU burst-reads both the input row and the
//      weight row for every output (Lab 2 Part 1 "SIMD MAC + AXI burst").
//   1  LOAD_A once per input row, then MAC per output: only the weight row
//      is read per output (A-slot reuse, a stronger Lab 2-style variant).
extern int lab2_mode;

// sum_k (x[k] + x_offset) * w[k] on the NPU, with x first loaded into the
// A slot (mode 0 path: CFG as needed + RUN_AB per 1024-byte chunk).
// x and w need not be aligned; their dirty lines must already be clean.
int32_t lab2_dot(const int8_t* x, const int8_t* w, int32_t x_offset, int K);

// Writes back the dirty D-cache lines of [p, p + bytes) for the NPU's reads.
void lab2_clean_range(const void* p, uint32_t bytes);

// Menu items.
void lab2_toggle_mode(void);
void lab2_bench(void);  // micro-benchmark (plan 3a)

#endif  // LAB2_NPU_H
