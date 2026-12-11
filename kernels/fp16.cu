#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

#include "fp16.h"
#include "opaque.h"

#define nr_outer 4096
#define nr_inner 1024

template <int nr_fp16> __device__ void fp16_8(half2 &a, half2 &b, half2 &c) {
// Perform nr_fp16 * 4 fma
#if defined(__HIP_PLATFORM_AMD__)
  b.x = opaque(b.x);
  b.y = opaque(b.y);
  c.x = opaque(c.x);
  c.y = opaque(c.y);
#pragma unroll 4
  for (int i = 0; i < nr_fp16; i++) {
    a.x = __hfma(b.x, c.x, a.x);
    a.x = __hfma(-b.y, c.y, a.x);
    a.y = __hfma(b.x, c.y, a.y);
    a.y = __hfma(b.y, c.x, a.y);
  }
#else
  short a_x = __half_as_short(a.x);
  short b_x = __half_as_short(b.x);
  short c_x = __half_as_short(c.x);
  short a_y = __half_as_short(a.y);
  short b_y = __half_as_short(b.y);
  short b_yn = __half_as_short(-b.y);
  short c_y = __half_as_short(c.y);

#pragma unroll nr_fp16
  for (int i = 0; i < nr_fp16; i++) {
    asm("fma.rn.f16 %0, %1, %2, %3;"
        : "=h"(a_x)
        : "h"(b_x), "h"(c_x), "h"(a_x));
    asm("fma.rn.f16 %0, %1, %2, %3;"
        : "=h"(a_x)
        : "h"(b_yn), "h"(c_y), "h"(a_x));
    asm("fma.rn.f16 %0, %1, %2, %3;"
        : "=h"(a_y)
        : "h"(b_x), "h"(c_y), "h"(a_y));
    asm("fma.rn.f16 %0, %1, %2, %3;"
        : "=h"(a_y)
        : "h"(b_y), "h"(c_x), "h"(a_y));
  }

  a.x = __short_as_half(a_x);
  a.y = __short_as_half(a_y);
#endif
}

template <int nr_fp16> __device__ void fp16x2_8(half2 &a, half2 &b, half2 &c) {
#if defined(__HIP_PLATFORM_AMD__)
  // Packed 16-bit fma: one instruction handles both halves. The driver counts
  // the two lanes as two operations, so the reported tops of this kernel is
  // comparable to the scalar kernel only if packed halves run at full rate.
  // Measured on a W7700 (gfx1101) the runtime is exactly 2x the scalar
  // kernel, i.e. the packed ops issue at half rate there, so the reported
  // rate halves.
  __half2 a_xy = __halves2half2(a.x, a.y);
  __half2 b_xx = __halves2half2(b.x, b.x);
  __half2 c_xy = __halves2half2(c.x, c.y);
  __half2 b_yny = __halves2half2(-b.y, b.y);
  __half2 c_yx = __halves2half2(c.y, c.x);
  b_xx.x = opaque(b_xx.x);
  b_xx.y = opaque(b_xx.y);
  b_yny.x = opaque(b_yny.x);
  b_yny.y = opaque(b_yny.y);
  c_xy.x = opaque(c_xy.x);
  c_xy.y = opaque(c_xy.y);
  c_yx.x = opaque(c_yx.x);
  c_yx.y = opaque(c_yx.y);
#pragma unroll 4
  for (int i = 0; i < nr_fp16; i++) {
    a_xy = __hfma2(b_xx, c_xy, a_xy);
    a_xy = __hfma2(b_yny, c_yx, a_xy);
    a_xy = __hfma2(b_xx, c_yx, a_xy);
    a_xy = __hfma2(b_yny, c_xy, a_xy);
  }
  a.x = __low2half(a_xy);
  a.y = __high2half(a_xy);
#else
  __half2 a_xy = __halves2half2(a.x, a.y);
  __half2 b_xx = __halves2half2(b.x, b.x);
  __half2 c_xy = __halves2half2(c.x, c.y);
  __half2 b_yny = __halves2half2(-b.y, b.y);
  __half2 c_yx = __halves2half2(c.y, c.x);

#pragma unroll nr_fp16
  for (int i = 0; i < nr_fp16; i++) {
    unsigned int a_xy_ui = *reinterpret_cast<unsigned int *>(&a_xy);
    unsigned int b_xx_ui = *reinterpret_cast<unsigned int *>(&b_xx);
    unsigned int c_xy_ui = *reinterpret_cast<unsigned int *>(&c_xy);
    unsigned int b_yny_ui = *reinterpret_cast<unsigned int *>(&b_yny);
    unsigned int c_yx_ui = *reinterpret_cast<unsigned int *>(&c_yx);

    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(a_xy_ui)
        : "r"(b_xx_ui), "r"(c_xy_ui), "r"(a_xy_ui));

    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(a_xy_ui)
        : "r"(b_yny_ui), "r"(c_yx_ui), "r"(a_xy_ui));

    a_xy = *reinterpret_cast<__half2 *>(&a_xy_ui);
  }

  a.x = __low2half(a_xy);
  a.y = __high2half(a_xy);
#endif
}

__global__ void fp16_kernel(half *ptr) {
  half2 a = make_half2(threadIdx.x, threadIdx.x + 1);
  half2 b = make_half2(1, 2);
  half2 c = make_half2(3, 4);

  for (int i = 0; i < nr_outer; i++) {
    fp16_8<nr_inner>(a, b, c);
  }

  ptr[blockIdx.x * blockDim.x + threadIdx.x] = a.x + a.y;
}

__global__ void fp16x2_kernel(half *ptr) {
  half2 a = make_half2(threadIdx.x, threadIdx.x + 1);
  half2 b = make_half2(1, 2);
  half2 c = make_half2(3, 4);

  for (int i = 0; i < nr_outer; i++) {
    fp16x2_8<nr_inner>(a, b, c);
  }

  ptr[blockIdx.x * blockDim.x + threadIdx.x] = a.x + a.y;
}
