// =============================================================================
// fast_math.h  —  AAML 2026 Final Project: bit-exact fast fixed-point helpers
// =============================================================================
// TFLM is built without TFLITE_SINGLE_ROUNDING, so
//   MultiplyByQuantizedMultiplier(x, m, s)
//     = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x << left, m), right)
//   MultiplyByQuantizedMultiplierSmallerThanOneExp(x, m, s)   (s <= 0)
//     = the same with left = 0, right = -s
// with gemmlowp's double rounding. The versions here give the same int32 for
// every input, without branches on the sign:
//
// * SaturatingRoundingDoublingHighMul(a, b) == floor((a*b + 2^30) / 2^31)
//   unless a == b == INT32_MIN (its saturation case):
//     a*b >= 0: gemmlowp adds 2^30 and truncates, which floors;
//     a*b <  0: it adds 1 - 2^30 and truncates toward zero, i.e.
//               floor((v + 2^31 - 1) / 2^31) = floor((a*b + 2^30) / 2^31).
//   A multiplier m >= 0 rules the saturation case out.
// * RoundingDivideByPOT(x, e) with mask = 2^e - 1:
//     (x >> e) + ((x & mask) > (mask >> 1) + (x < 0))      (gemmlowp's own)
//
// fast_mbqm_init() accepts exactly the parameters this covers (m >= 0,
// -31 <= shift <= 31); callers use TFLM's functions for anything else.
// Tested against TFLM in project_tests/host_test.cc and fast_ops_test.cc.
// =============================================================================
#ifndef PROJECT_FAST_MATH_H_
#define PROJECT_FAST_MATH_H_

#include <stdint.h>

struct FastMbqm {
  int32_t mult;
  int left, right;
  int32_t mask, half;  // (1 << right) - 1, mask >> 1
};

// false: outside the proven range, use TFLM's function instead.
static inline bool fast_mbqm_init(FastMbqm* q, int32_t mult, int shift) {
  if (mult < 0 || shift < -31 || shift > 31) return false;
  q->mult = mult;
  q->left = shift > 0 ? shift : 0;
  q->right = shift > 0 ? 0 : -shift;
  q->mask = (int32_t)((1ll << q->right) - 1);
  q->half = q->mask >> 1;
  return true;
}

// gemmlowp::SaturatingRoundingDoublingHighMul(a, b), a == b == INT32_MIN excluded.
static inline int32_t fast_srdhm(int32_t a, int32_t b) {
  const int64_t ab = (int64_t)a * b;
  return (int32_t)((ab + (1ll << 30)) >> 31);
}

// gemmlowp::RoundingDivideByPOT(x, e), 0 <= e <= 31, mask / half precomputed.
static inline int32_t fast_rdbpot(int32_t x, int e, int32_t mask, int32_t half) {
  const int32_t rem = x & mask;
  const int32_t thr = half + (int32_t)((uint32_t)x >> 31);
  return (x >> e) + (rem > thr);
}

// MultiplyByQuantizedMultiplier(x, mult, shift). kLeft = false when shift <= 0
// saves the shift. x << left wraps like TFLM's x * (1 << left) does in practice.
template <bool kLeft>
static inline int32_t fast_mbqm(int32_t x, const FastMbqm& q) {
  if (kLeft) x = (int32_t)((uint32_t)x << q.left);
  return fast_rdbpot(fast_srdhm(x, q.mult), q.right, q.mask, q.half);
}

// clamp(v, lo, lo + range) with one unsigned compare on the common path.
static inline int32_t fast_clamp(int32_t v, int32_t lo, int32_t hi, uint32_t range) {
  if ((uint32_t)v - (uint32_t)lo > range) v = v < lo ? lo : hi;
  return v;
}

// a + b with int32 wrap-around and no undefined behavior.
static inline int32_t wrap_add(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a + (uint32_t)b);
}

#endif  // PROJECT_FAST_MATH_H_
