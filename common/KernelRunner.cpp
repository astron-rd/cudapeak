#if defined(HAVE_PMT)
#include <pmt.h>
#endif

#if defined(HAVE_FMT)
#include <fmt/fmt.h>
#endif

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

#include "KernelRunner.h"
#include "Measurement.h"

class KernelRunner::Impl {
public:
  Impl(cu::Device &device, cu::Context &context)
      : device_(device), context_(context) {}

#if defined(HAVE_PMT)
  void enable_power_measurement(unsigned int benchmark_duration) {
    // Sensors are created (and verified) only on request, so unsupported
    // hardware only matters when the user asks for the measurement.
    try {
#if defined(__HIP_PLATFORM_AMD__)
      pm_ = pmt::amdsmi::AMDSMI::Create(0);
#else
      pm_ = pmt::nvidia::NVIDIA::Create(device_);
#endif
      pm_->Read(); // fails here if the device reports no power
    } catch (const std::exception &e) {
      pm_.reset(); // stop the sensor thread before the caller exits
      throw std::runtime_error(
          std::string("Power sensor not available on this device: ") +
          e.what());
    }
    measure_power_ = true;
    benchmark_duration_ = benchmark_duration;
    use_duration_ = true;
  }
#endif

#if defined(HAVE_FMT)
  void enable_frequency_measurement(unsigned int benchmark_duration) {
    try {
#if defined(__HIP_PLATFORM_AMD__)
      fm_ = std::make_unique<fmt::amdsmi::AMDSMI>(0);
      // FMT reports 0 when the clock cannot be read
      if (fm_->get()[0] <= 0) {
        throw std::runtime_error("the clock reads 0 MHz");
      }
#else
      fm_ = std::make_unique<fmt::nvidia::NVIDIA>(device_);
#endif
    } catch (const std::exception &e) {
      fm_.reset(); // stop the sensor thread before the caller exits
      throw std::runtime_error(
          std::string("Frequency sensor not available on this device: ") +
          e.what());
    }
    measure_frequency_ = true;
    benchmark_duration_ = benchmark_duration;
    use_duration_ = true;
  }
#endif

  void set_duration(unsigned int benchmark_duration) {
    benchmark_duration_ = benchmark_duration;
    use_duration_ = true;
  }

  bool measure_continuous() {
    bool result = false;
#if defined(HAVE_PMT)
    result |= measure_power_;
#endif
#if defined(HAVE_FMT)
    result |= measure_frequency_;
#endif
    return result;
  }

  Measurement run(cu::Stream &stream, cu::Function function,
                  unsigned int nr_iterations, dim3 grid, dim3 block,
                  std::vector<const void *> &args);

private:
  cu::Device &device_;
  cu::Context &context_;

  bool measure_power_ = false;
  bool measure_frequency_ = false;
  bool use_duration_ = false;
  unsigned int benchmark_duration_ = 0;

#if defined(HAVE_PMT)
  std::shared_ptr<pmt::PMT> pm_;
  float measure_power();
#endif

#if defined(HAVE_FMT)
  std::shared_ptr<fmt::FMT> fm_;
  float measure_frequency();
#endif
};

KernelRunner::KernelRunner(cu::Device &device, cu::Context &context)
    : impl_(std::make_unique<Impl>(device, context)) {}

void KernelRunner::enable_power_measurement(unsigned int benchmark_duration) {
#if defined(HAVE_PMT)
  impl_->enable_power_measurement(benchmark_duration);
#endif
}

KernelRunner::~KernelRunner() = default;

void KernelRunner::enable_frequency_measurement(
    unsigned int benchmark_duration) {
#if defined(HAVE_FMT)
  impl_->enable_frequency_measurement(benchmark_duration);
#endif
}

void KernelRunner::set_duration(unsigned int benchmark_duration) {
  impl_->set_duration(benchmark_duration);
}

Measurement KernelRunner::run(cu::Stream &stream, cu::Function &function,
                              unsigned int nr_iterations, dim3 grid, dim3 block,
                              std::vector<const void *> &args) {
  return impl_->run(stream, function, nr_iterations, grid, block, args);
}

float run_function(cu::Stream &stream, cu::Function &function, dim3 grid,
                   dim3 block, int nr_iterations,
                   std::vector<const void *> &args) {
  cu::Event start;
  cu::Event end;
  stream.record(start);
  for (unsigned int i = 0; i < nr_iterations; i++) {
    stream.launchKernel(function, grid.x, grid.y, grid.z, block.x, block.y,
                        block.z, 0, args);
  }
  stream.record(end);
  end.synchronize();
  return end.elapsedTime(start);
}

#if defined(HAVE_PMT)
float KernelRunner::Impl::measure_power() {
  pmt::State state_start;

  if (measure_power_) {
    state_start = pm_->Read();
  }
  std::this_thread::sleep_for(
      std::chrono::milliseconds(int(0.2 * benchmark_duration_)));
  if (measure_power_) {
    pmt::State state_end = pm_->Read();
    return pmt::PMT::watts(state_start, state_end);
  } else {
    return 0;
  }
}
#endif

#if defined(HAVE_FMT)
float KernelRunner::Impl::measure_frequency() {
  if (measure_frequency_) {
    auto names = fm_->names();
    auto frequency = fm_->get();
#if defined(__HIP_PLATFORM_AMD__)
    assert(names[0].compare("sclk") == 0);
    return frequency[0];
#else
    assert(names[1].compare("sm") == 0);
    return frequency[1];
#endif
  } else {
    return 0;
  }
}
#endif

Measurement KernelRunner::Impl::run(cu::Stream &stream, cu::Function function,
                                    unsigned int nr_iterations, dim3 grid,
                                    dim3 block,
                                    std::vector<const void *> &args) {
  if (use_duration_) {
    Measurement m;
    float milliseconds = 0;
    unsigned nr_iterations = 0;

    std::thread thread([&] {
      context_.setCurrent();
      milliseconds = run_function(stream, function, grid, block, 1, args);
      // Floor at one iteration: a kernel slower than the requested duration
      // would otherwise scale down to zero iterations and report NaN.
      nr_iterations = std::max(
          1u, static_cast<unsigned>(benchmark_duration_ / milliseconds));
      milliseconds =
          run_function(stream, function, grid, block, nr_iterations, args);
      m.runtime = milliseconds / nr_iterations;
    });
    std::this_thread::sleep_for(
        std::chrono::milliseconds(int(0.5 * benchmark_duration_)));
#if defined(HAVE_PMT)
    m.power = measure_power_ ? measure_power() : 0;
#else
    m.power = 0;
#endif
#if defined(HAVE_FMT)
    m.frequency = measure_frequency_ ? measure_frequency() : 0;
#else
    m.frequency = 0;
#endif
    if (thread.joinable()) {
      thread.join();
    }

    return m;
  }

  // Benchmark (timing only)
  const float milliseconds =
      run_function(stream, function, grid, block, nr_iterations, args);
  Measurement m;
  m.runtime = milliseconds / nr_iterations;
  m.power = 0;
  m.frequency = 0;
  return m;
}
