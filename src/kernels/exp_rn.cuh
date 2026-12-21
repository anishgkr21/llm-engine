// exp_rn: exp for the CUDA softmax, built only from correctly rounded fp32 operations
// (DESIGN.md D25 14c). Its result is fixed by this source, so tools/exp_fp32_model.py
// repeats it bit for bit, and its worst-case error is derived there: 1.4873 ULP of the
// exact e^x (derived_ulp_bound). CUDA's own expf is accurate to 2 ULP, but its algorithm
// is not published, so no model could predict its bits.
//
//   x = k ln2 + r, k = rint(x * log2 e), |r| <= ln2/2
//   r: two fmas with ln2 split in two floats (Cody-Waite); the first is exact
//   e^r: Taylor polynomial of degree 7 in Horner form, one fma per step
//   e^x = e^r * 2^k: an exact multiply, or one rounding when the result is subnormal
// Special cases: NaN -> NaN, x < -104 -> 0, x > 88.8 -> inf. Device code only.
#pragma once

namespace llm::cuda {

__device__ __forceinline__ float exp_rn(float x) {
  constexpr float kLog2e = 0x1.715476p+0f;    // log2(e) rounded to fp32
  constexpr float kLn2Hi = 0x1.62e43p-1f;     // ln2 rounded to fp32
  constexpr float kLn2Lo = -0x1.05c61p-29f;   // ln2 - kLn2Hi rounded to fp32
  if (x != x) return x;                       // NaN
  if (x < -104.0f) return 0.0f;               // e^-104 is below half the smallest subnormal
  if (x > 88.8f) return __int_as_float(0x7f800000);  // +inf
  const float k = rintf(__fmul_rn(x, kLog2e));  // round half to even, exact
  float r = __fmaf_rn(-k, kLn2Hi, x);
  r = __fmaf_rn(-k, kLn2Lo, r);
  float p = 0x1.a01a02p-13f;                  // 1/7!, then 1/6!, ..., rounded to fp32
  p = __fmaf_rn(p, r, 0x1.6c16c2p-10f);
  p = __fmaf_rn(p, r, 0x1.111112p-7f);
  p = __fmaf_rn(p, r, 0x1.555556p-5f);
  p = __fmaf_rn(p, r, 0x1.555556p-3f);
  p = __fmaf_rn(p, r, 0.5f);
  p = __fmaf_rn(p, r, 1.0f);
  p = __fmaf_rn(p, r, 1.0f);
  int ki = static_cast<int>(k);               // -150 .. 128
  if (ki < -126) {                            // 2^k is not a normal float: two exact steps
    p = __fmul_rn(p, 0x1p-100f);
    ki += 100;
  }
  if (ki == 128) {                            // 2^128 is not a float
    p = __fmul_rn(p, 2.0f);
    ki = 127;
  }
  return __fmul_rn(p, __int_as_float((ki + 127) << 23));
}

}  // namespace llm::cuda
