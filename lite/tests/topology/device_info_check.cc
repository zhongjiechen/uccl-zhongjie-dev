#include "uccl_lite/cuda_device_info.hpp"
#include <cassert>
#include <cstring>
#include <iostream>

int main() {
  int devices = 0, before = -1, after = -1;
  assert(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0);
  assert(cudaGetDevice(&before) == cudaSuccess);
  for (int device = 0; device < devices; ++device) {
    cudaDeviceProp reference{};
    assert(cudaGetDeviceProperties(&reference, device) == cudaSuccess);
    auto info = uccl_lite::device_info::properties(device);
    auto uuid = uccl_lite::device_info::uuid(device);
    auto launch = uccl_lite::device_info::launchProperties(device);
    assert(!std::strcmp(info.name, reference.name));
    assert(!std::memcmp(info.uuid.bytes, reference.uuid.bytes, 16));
    assert(!std::memcmp(uuid.bytes, reference.uuid.bytes, 16));
    assert(info.canMapHostMemory == reference.canMapHostMemory);
    assert(launch.cooperativeLaunch == reference.cooperativeLaunch);
    assert(launch.multiProcessorCount == reference.multiProcessorCount);
  }
  assert(cudaGetDevice(&after) == cudaSuccess && before == after);
  std::cout << "PASS: field queries match full cudaDeviceProp on " << devices
            << " devices; UUID, name, mapped host, launch capacity and current "
               "device\n";
}
