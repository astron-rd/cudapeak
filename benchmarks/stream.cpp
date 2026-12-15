#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <vector>

#include "common/common.h"
#include "stream_size.h"

#include "kernels/stream.cu.o.h"

template <typename T> class Stream {
public:
  Stream(int argc, const char *argv[]) : benchmark_(argc, argv) {}

  void run() {

    if (benchmark_.verifyRequested()) {
      verify();
      return;
    }

    N_ = streamBufferSize(benchmark_.totalGlobalMem(), sizeof(T));
    allocate(N_ * sizeof(T));

    std::vector<const void *> args_{d_a_->parameter(), d_b_->parameter(),
                                    d_c_->parameter(), &scale_, &N_};

    const double gops = 0;
    const double gbytes[4] = {
        2 * sizeof(T) * (double)N_ / 1.e9, 2 * sizeof(T) * (double)N_ / 1.e9,
        3 * sizeof(T) * (double)N_ / 1.e9, 3 * sizeof(T) * (double)N_ / 1.e9};

    dim3 block(benchmark_.maxThreadsPerBlock());
    dim3 grid(N_ / block.x);

    std::string names[4] = {"copy", "scale", "add", "triad"};
    std::string kernel_names[4] = {"STREAM_Copy", "STREAM_Scale", "STREAM_Add",
                                   "STREAM_Triad"};

    std::string suffix;
    if constexpr (std::is_same_v<T, double>) {
      suffix = "_double";
    } else if constexpr (std::is_same_v<T, float>) {
      suffix = "_float";
    } else {
      throw std::runtime_error("Unsupported data type");
    }

    for (int i = 0; i < 4; i++) {
      names[i] = names[i] + suffix;
      kernel_names[i] = kernel_names[i] + suffix;
    }

    KernelFactory kernel_factory(stream_source);
    auto kernels = kernel_factory.compileKernels(
        benchmark_.getDevice(),
        std::vector<std::string>(kernel_names, std::end(kernel_names)));

    benchmark_.setArgs(args_);

    for (int i = 0; i < benchmark_.nrBenchmarks(); i++) {
      for (int j = 0; j < 4; j++) {
        benchmark_.run(kernels[j], grid, block, names[j], gops, gbytes[j]);
      }
    }
  }

private:
  // Verify on a small capped workload (issue #40): the point is to catch the
  // compiler optimizing instructions away, not to move a full-card buffer.
  // A couple of warps is enough; the elementwise kernels are size-invariant.
  static constexpr int VERIFY_THREADS = 512;

  void verify() {
    const size_t bytes = VERIFY_THREADS * sizeof(T);

    // Compile the four kernels here: the verify path returns before the
    // timing path compiles them, and must not depend on its allocations.
    std::string suffix;
    if constexpr (std::is_same_v<T, double>) {
      suffix = "_double";
    } else if constexpr (std::is_same_v<T, float>) {
      suffix = "_float";
    } else {
      throw std::runtime_error("Unsupported data type");
    }
    std::vector<std::string> kernel_names = {"STREAM_Copy", "STREAM_Scale",
                                             "STREAM_Add", "STREAM_Triad"};
    for (auto &name : kernel_names)
      name = name + suffix;
    KernelFactory kernel_factory(stream_source);
    std::vector<std::shared_ptr<cu::Function>> kernels =
        kernel_factory.compileKernels(benchmark_.getDevice(), kernel_names);

    // Deterministic, non-constant input pattern (an LCG), so a stride or
    // aliasing bug cannot hide behind a uniform fill.
    // Deterministic, non-constant input pattern (an LCG), so a stride or
    // aliasing bug cannot hide behind a uniform fill. All inputs are built
    // from the same pattern with different scales, so the reference values
    // stay exactly representable in the compute type.
    std::vector<T> h_a(VERIFY_THREADS), h_b(VERIFY_THREADS),
        h_c(VERIFY_THREADS);
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < VERIFY_THREADS; i++) {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      const T v = static_cast<T>((state >> 33) % 1000);
      h_a[i] = v;
      h_b[i] = T(0.5) * v;
      h_c[i] = T(0.25) * v;
    }

    cu::DeviceMemory d_a(bytes), d_b(bytes), d_c(bytes);
    cu::Stream &stream = benchmark_.getStream();
    stream.memcpyHtoDAsync(d_a, h_a.data(), bytes);
    stream.memcpyHtoDAsync(d_b, h_b.data(), bytes);
    stream.memcpyHtoDAsync(d_c, h_c.data(), bytes);
    stream.synchronize();

    size_t n = VERIFY_THREADS;
    std::vector<const void *> args{d_a.parameter(), d_b.parameter(),
                                   d_c.parameter(), &scale_, &n};
    dim3 block(256);
    dim3 grid(VERIFY_THREADS / 256);

    std::vector<T> h_out(VERIFY_THREADS);
    bool ok = true;

    auto check = [&](const char *kernel_name, const std::vector<T> &expected,
                     const std::vector<T> &got) {
      for (size_t i = 0; i < expected.size(); i++) {
        if (!(got[i] == expected[i] ||
              (std::isnan(expected[i]) && std::isnan(got[i])))) {
          std::cerr << "verify FAIL " << kernel_name << " at index " << i
                    << ": expected " << expected[i] << ", got " << got[i]
                    << std::endl;
          ok = false;
          return;
        }
      }
      std::cout << "verify: PASS " << kernel_name << std::endl;
    };

    // Each kernel writes a different output buffer; run it, copy that buffer
    // back and compare against the host reference.
    struct Case {
      const char *name;
      cu::DeviceMemory &out;
      std::vector<T> expected;
    };

    std::vector<T> exp_scale(VERIFY_THREADS), exp_add(VERIFY_THREADS),
        exp_triad(VERIFY_THREADS);
    const T s = T(scale_);
    for (size_t i = 0; i < VERIFY_THREADS; i++) {
      exp_scale[i] = s * h_a[i];
      exp_add[i] = h_a[i] + h_b[i];
      exp_triad[i] = h_a[i] + s * h_b[i];
    }

    Case cases[4] = {{"copy", d_b, h_a},
                     {"scale", d_b, exp_scale},
                     {"add", d_c, exp_add},
                     {"triad", d_c, exp_triad}};

    for (int j = 0; j < 4; j++) {
      // scale overwrites d_b; restore the original b before the kernels that
      // read it (add, triad).
      if (j >= 2)
        stream.memcpyHtoDAsync(d_b, h_b.data(), bytes);
      std::vector<const void *> kargs{d_a.parameter(), d_b.parameter(),
                                      d_c.parameter(), &scale_, &n};
      stream.launchKernel(*kernels[j], grid.x, 1, 1, block.x, 1, 1, 0, kargs);
      stream.synchronize();
      h_out.assign(VERIFY_THREADS, T{0});
      stream.memcpyDtoHAsync(h_out.data(), cases[j].out, bytes);
      stream.synchronize();
      check(cases[j].name, cases[j].expected, h_out);
    }

    if (!ok)
      exit(EXIT_FAILURE);
  }

private:
  void allocate(size_t bytes) {
    cu::HostMemory h_data(bytes);
    std::memset(h_data, 1, bytes);
    d_a_ = std::make_unique<cu::DeviceMemory>(bytes);
    d_b_ = std::make_unique<cu::DeviceMemory>(bytes);
    d_c_ = std::make_unique<cu::DeviceMemory>(bytes);
    cu::Stream stream;
    stream.memcpyHtoDAsync(*d_a_, h_data, bytes);
    stream.memcpyHtoDAsync(*d_b_, h_data, bytes);
    stream.memcpyHtoDAsync(*d_c_, h_data, bytes);
    stream.synchronize();
  }

  Benchmark benchmark_;

  const T scale_ = 2.0;
  size_t N_;

  std::unique_ptr<cu::DeviceMemory> d_a_;
  std::unique_ptr<cu::DeviceMemory> d_b_;
  std::unique_ptr<cu::DeviceMemory> d_c_;
};

int main(int argc, const char *argv[]) {
  Stream<float> stream(argc, argv);
  stream.run();
  return EXIT_SUCCESS;
}
