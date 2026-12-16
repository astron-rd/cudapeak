#ifndef ARCH_MACROS_H
#define ARCH_MACROS_H

// Semantic names for the __CUDA_ARCH__ gate sets used by the NVIDIA mma
// kernels. The sets of architectures are written once here; the gates in
// mma_nvidia.cuh read as capability names instead of magic numbers.
//
// These are compile-time gates: device code cannot include the host-side
// Architecture.h, so the two cannot share one table. Keeping the sets in one
// header still means a new architecture is added in exactly one place.

// Datacenter Blackwell (sm_100, sm_101, sm_103) and Thor (sm_110) implement
// the tcgen05 tensor core instruction family. Consumer Blackwell (sm_120,
// sm_121) does not, but does have FP4/FP6/FP8 mma instructions.
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1010 || __CUDA_ARCH__ == 1030 || \
    __CUDA_ARCH__ == 1100
#define ARCH_TCGEN05
#endif
#if __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210
#define ARCH_HAS_FP4_FP6_MMA
#endif
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1100 ||   \
    __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210
#define ARCH_HAS_FP8_MMA
#endif
// The int1 (bmma), int4 and int8 mma shapes need at least compute capability
// 7.5 (Turing); tf32 and bf16 mma and the b1 16x8x256/8x8x128-and shapes need
// at least 8.0 (Ampere). The supported set is open-ended (every architecture
// from the threshold upwards), so these are thresholds, not exact sets.
#if __CUDA_ARCH__ >= 750
#define ARCH_HAS_INT1_MMA
#define ARCH_HAS_INT4_MMA
#define ARCH_HAS_S8_MMA
#endif
#if __CUDA_ARCH__ >= 800
#define ARCH_HAS_TF32_MMA
#define ARCH_HAS_BF16_MMA
#define ARCH_HAS_B1_MMA
#endif
#endif

#endif // ARCH_MACROS_H