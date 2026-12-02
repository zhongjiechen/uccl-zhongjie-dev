#pragma once
#include <stdexcept>
#include <string>
#include <cuda.h>
#include <cuda_runtime_api.h>

namespace uccl_lite::device_info {
namespace detail {
inline void check(CUresult status) {
  if (status != CUDA_SUCCESS)
    throw std::runtime_error("CUDA device metadata query failed: " +
                             std::to_string(int(status)));
}
template <class F>
F entry(char const* name) {
  void* function = nullptr;
  cudaDriverEntryPointQueryResult query = cudaDriverEntryPointSymbolNotFound;
  auto status =
      cudaGetDriverEntryPoint(name, &function, cudaEnableDefault, &query);
  if (status != cudaSuccess || query != cudaDriverEntryPointSuccess ||
      !function)
    throw std::runtime_error(std::string("CUDA metadata entry unavailable: ") +
                             name);
  return reinterpret_cast<F>(function);
}
struct Api {
  using Device = CUresult(CUDAAPI*)(CUdevice*, int);
  using Uuid = CUresult(CUDAAPI*)(CUuuid*, CUdevice);
  using Name = CUresult(CUDAAPI*)(char*, int, CUdevice);
  Device device = entry<Device>("cuDeviceGet");
  // The runtime resolves the newest compatible ABI. CUDA 11.4+ selects the
  // MIG-aware cuDeviceGetUuid_v2, matching cudaDeviceProp::uuid.
  Uuid uuid = entry<Uuid>("cuDeviceGetUuid");
  Name name = entry<Name>("cuDeviceGetName");
};
inline Api const& api() {
  static const Api instance;
  return instance;
}
inline CUdevice device(int ordinal) {
  CUdevice result;
  check(api().device(&result, ordinal));
  return result;
}
}  // namespace detail
inline cudaUUID_t uuid(int ordinal) {
  CUuuid result{};
  detail::check(detail::api().uuid(&result, detail::device(ordinal)));
  return result;
}
inline int attribute(int ordinal, cudaDeviceAttr kind) {
  int value = 0;
  auto status = cudaDeviceGetAttribute(&value, kind, ordinal);
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
  return value;
}
struct LaunchProperties {
  int cooperativeLaunch, multiProcessorCount;
};
inline LaunchProperties launchProperties(int ordinal) {
  return {attribute(ordinal, cudaDevAttrCooperativeLaunch),
          attribute(ordinal, cudaDevAttrMultiProcessorCount)};
}
struct Properties {
  char name[256]{};
  cudaUUID_t uuid{};
  int canMapHostMemory = 0;
};
// Passive discovery needs only these static fields, not every clock, limit
// and memory property in cudaDeviceProp. No context switch or allocation.
inline Properties properties(int ordinal) {
  auto device = detail::device(ordinal);
  auto const& api = detail::api();
  Properties result;
  detail::check(api.name(result.name, sizeof(result.name), device));
  detail::check(api.uuid(&result.uuid, device));
  result.canMapHostMemory = attribute(ordinal, cudaDevAttrCanMapHostMemory);
  return result;
}
}  // namespace uccl_lite::device_info
