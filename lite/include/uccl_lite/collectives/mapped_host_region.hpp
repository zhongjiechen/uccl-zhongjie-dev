#pragma once
#include "uccl_lite/collectives/placement.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

namespace uccl_lite::collective {
inline int gpuNumaNode(int device) {
  char pci[32]{};
  auto status = cudaDeviceGetPCIBusId(pci, sizeof(pci), device);
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
  std::string id(pci);
  std::transform(id.begin(), id.end(), id.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  if (id.size() > 12) id = id.substr(id.size() - 12);
  std::ifstream file("/sys/bus/pci/devices/" + id + "/numa_node");
  int node = -1;
  if (!(file >> node) || node < 0 || node >= 1024)
    throw std::runtime_error("mapped packet GPU NUMA placement unavailable");
  return node;
}

// Allocation/registration mechanism shared with the retained host-packet
// schedules, with an explicit owner instead of fixed rank/group arithmetic.
// The caller coordinates creation, import, unlink and final reader retirement.
// No worker, collective library or application callback is involved.
class MappedHostRegion {
 public:
  struct Descriptor {
    char name[96]{};
    size_t bytes = 0;
    int numa = -1;
  };

 private:
  Descriptor description{};
  int fd = -1, device = -1;
  char *host = nullptr, *mapped = nullptr;
  bool owner = false, registered = false;
  static void systemCheck(bool ok, char const* operation) {
    if (!ok)
      throw std::runtime_error(std::string(operation) + ": " +
                               std::strerror(errno));
  }
  static void check(cudaError_t error) {
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
  }
  void map() {
    void* address = mmap(nullptr, description.bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED, fd, 0);
    systemCheck(address != MAP_FAILED, "map host packet region");
    host = static_cast<char*>(address);
  }
  void verifyPlacement(size_t page) {
    // Query actual pages, not just the requested VMA policy. Do this before
    // registration: pinning must not mask an incorrect allocation placement.
    constexpr size_t batch = 1024;
    std::vector<void*> addresses(batch);
    std::vector<int> nodes(batch);
    for (size_t offset = 0; offset < description.bytes;) {
      size_t count = std::min(batch, (description.bytes - offset) / page);
      for (size_t i = 0; i < count; ++i)
        addresses[i] = host + offset + i * page;
      long status = syscall(SYS_move_pages, 0, count, addresses.data(), nullptr,
                            nodes.data(), 0);
      if (status < 0) {
        for (size_t i = 0; i < count; ++i)
          systemCheck(syscall(SYS_get_mempolicy, &nodes[i], nullptr, 0,
                              addresses[i], MPOL_F_NODE | MPOL_F_ADDR) == 0,
                      "query host packet page placement");
      }
      for (size_t i = 0; i < count; ++i)
        if (nodes[i] != description.numa)
          throw std::runtime_error(
              "host packet pages placed on a different NUMA node");
      offset += count * page;
    }
  }

 public:
  MappedHostRegion() = default;
  MappedHostRegion(MappedHostRegion const&) = delete;
  MappedHostRegion& operator=(MappedHostRegion const&) = delete;
  ~MappedHostRegion() {
    if (registered) {
      int previous = -1;
      cudaGetDevice(&previous);
      cudaSetDevice(device);
      cudaHostUnregister(host);
      if (previous >= 0 && previous != device) cudaSetDevice(previous);
    }
    if (host) munmap(host, description.bytes);
    if (fd >= 0) close(fd);
    if (owner && description.name[0]) shm_unlink(description.name);
  }
  void create(size_t bytes, int numa) {
    if (fd >= 0 || !bytes || bytes > (1UL << 31) || numa < 0 || numa >= 1024)
      throw std::invalid_argument(
          "invalid host packet region extent/placement");
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("host page size unavailable");
    description.bytes = (bytes + page - 1) / page * page;
    description.numa = numa;
    static std::atomic<unsigned long long> serial{0};
    do {
      std::snprintf(description.name, sizeof(description.name),
                    "/uccl_lite_shard_%d_%llu", getpid(), ++serial);
      fd = shm_open(description.name, O_RDWR | O_CREAT | O_EXCL, 0600);
    } while (fd < 0 && errno == EEXIST);
    systemCheck(fd >= 0, "create host packet region");
    owner = true;
    systemCheck(ftruncate(fd, description.bytes) == 0,
                "size host packet region");
    PlacementGuard placement;
    constexpr unsigned bits = 8 * sizeof(unsigned long);
    std::vector<unsigned long> mask(unsigned(numa) / bits + 1, 0);
    mask[numa / bits] = 1UL << (numa % bits);
    systemCheck(syscall(SYS_set_mempolicy, MPOL_BIND, mask.data(),
                        mask.size() * bits) == 0,
                "set host packet allocation policy");
    // Reserve physical tmpfs space before touching it, so a full /dev/shm is
    // a collective preparation failure rather than SIGBUS inside memset.
    int error = posix_fallocate(fd, 0, description.bytes);
    if (error)
      throw std::runtime_error(std::string("reserve host packet pages: ") +
                               std::strerror(error));
    map();
    systemCheck(syscall(SYS_mbind, host, description.bytes, MPOL_BIND,
                        mask.data(), mask.size() * bits, 0) == 0,
                "bind host packet mapping");
    std::memset(host, 0, description.bytes);
    verifyPlacement(size_t(page));
    placement.restore();
  }
  void open(Descriptor const& value) {
    if (fd >= 0 || !value.bytes || value.bytes > (1UL << 31) ||
        value.numa < 0 || !value.name[0] || value.name[95] ||
        std::strncmp(value.name, "/uccl_lite_shard_", 17) ||
        std::strchr(value.name + 1, '/'))
      throw std::invalid_argument("invalid shared host packet descriptor");
    description = value;
    fd = shm_open(description.name, O_RDWR, 0600);
    systemCheck(fd >= 0, "open host packet region");
    struct stat info {};
    systemCheck(fstat(fd, &info) == 0, "inspect host packet region");
    if (!S_ISREG(info.st_mode) || info.st_uid != geteuid() ||
        info.st_size != off_t(description.bytes))
      throw std::runtime_error("shared host packet ownership/size mismatch");
    map();
  }
  void registerGpu() {
    if (!host || registered)
      throw std::logic_error("host packet registration state");
    check(cudaGetDevice(&device));
    check(cudaHostRegister(host, description.bytes,
                           cudaHostRegisterPortable | cudaHostRegisterMapped));
    registered = true;
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("host page size unavailable");
    verifyPlacement(size_t(page));
  }
  void unlinkName() {
    if (owner && description.name[0]) {
      systemCheck(shm_unlink(description.name) == 0,
                  "unlink host packet region");
      description.name[0] = 0;
    }
  }
  Descriptor const& descriptor() const { return description; }
  char* deviceAddress() const { return mapped; }
  char* hostAddress() const { return host; }
};
}  // namespace uccl_lite::collective
