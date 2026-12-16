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
#endif

#endif // ARCH_MACROS_H