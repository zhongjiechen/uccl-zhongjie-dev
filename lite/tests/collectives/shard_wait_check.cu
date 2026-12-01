#include "uccl_lite/collectives/shard_device.cuh"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using uccl_lite::collective::ShardCreditWord;
namespace device = uccl_lite::collective::shard_device;

namespace {
struct Control {
  ShardCreditWord ready{}, abort{}, started{}, finished{};
};
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
__global__ void waitForSignal(uint64_t* ready, Control* control) {
  if (threadIdx.x) return;
  device::release(&control->started.value, 1);
  device::await(ready, 1, &control->abort.value);
  device::release(&control->finished.value,
                  device::acquire(&control->abort.value) ? 1 : 2);
}
}  // namespace

int main() {
  try {
    int devices;
    check(cudaGetDeviceCount(&devices));
    if (!devices) throw std::runtime_error("no CUDA device");
    size_t cases = 0;
    for (int gpu = 0; gpu < devices; ++gpu) {
      check(cudaSetDevice(gpu));
      Control *host, *mapped;
      uint64_t* local;
      cudaStream_t consumer, producer;
      check(cudaHostAlloc(&host, sizeof(Control), cudaHostAllocMapped));
      check(cudaHostGetDevicePointer(&mapped, host, 0));
      check(cudaMalloc(&local, sizeof(uint64_t)));
      check(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
      check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
      for (bool hostReady : {false, true})
        for (int mode = 0; mode < 4; ++mode) {
          *host = {};
          uint64_t initial = mode == 3 ? 1 : 0;
          check(cudaMemcpyAsync(local, &initial, sizeof(initial),
                                cudaMemcpyHostToDevice, producer));
          check(cudaStreamSynchronize(producer));
          host->ready.value = initial;
          host->abort.value = mode == 0 ? 1 : 0;
          waitForSignal<<<1, 32, 0, consumer>>>(
              hostReady ? &mapped->ready.value : local, mapped);
          check(cudaGetLastError());
          auto start = std::chrono::steady_clock::now();
          while (!__atomic_load_n(&host->started.value, __ATOMIC_ACQUIRE)) {
            auto status = cudaStreamQuery(consumer);
            if (status != cudaErrorNotReady) check(status);
            if (std::chrono::steady_clock::now() - start >
                std::chrono::seconds(2))
              throw std::runtime_error("wait kernel did not start");
            std::this_thread::yield();
          }
          if (mode == 1 || mode == 2) {
            // Ensure the readiness loop is running before publishing a signal.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (mode == 1)
              __atomic_store_n(&host->abort.value, uint64_t(1),
                               __ATOMIC_RELEASE);
            else if (hostReady)
              __atomic_store_n(&host->ready.value, uint64_t(1),
                               __ATOMIC_RELEASE);
            else {
              uint64_t ready = 1;
              check(cudaMemcpyAsync(local, &ready, sizeof(ready),
                                    cudaMemcpyHostToDevice, producer));
              check(cudaStreamSynchronize(producer));
            }
          }
          auto signal = std::chrono::steady_clock::now();
          check(cudaStreamSynchronize(consumer));
          if (std::chrono::steady_clock::now() - signal >
              std::chrono::seconds(2))
            throw std::runtime_error("signal was not observed promptly");
          uint64_t expected = mode < 2 ? 1 : 2;
          if (__atomic_load_n(&host->finished.value, __ATOMIC_ACQUIRE) !=
              expected)
            throw std::runtime_error("wrong readiness/abort outcome");
          ++cases;
        }
      check(cudaStreamDestroy(consumer));
      check(cudaStreamDestroy(producer));
      check(cudaFree(local));
      check(cudaFreeHost(host));
    }
    std::cout << "PASS: " << cases << " waits on " << devices
              << " GPUs; device/mapped readiness, immediate/delayed abort, "
                 "delayed readiness and already-ready completion\n";
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
