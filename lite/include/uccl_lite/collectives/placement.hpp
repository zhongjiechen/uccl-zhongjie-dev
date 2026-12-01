#pragma once
#include <linux/mempolicy.h>
#include <array>
#include <stdexcept>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace uccl_lite::collective {
// Transport constructors can bind their calling thread. Restore the caller's
// exact affinity and memory policy before returning from explicit preparation.
class PlacementGuard {
  cpu_set_t cpus{};
  int mode = 0;
  std::array<unsigned long, 16> nodes{};
  bool active = true;

 public:
  PlacementGuard() {
    if (sched_getaffinity(0, sizeof(cpus), &cpus) ||
        syscall(SYS_get_mempolicy, &mode, nodes.data(), sizeof(nodes) * 8,
                nullptr, 0))
      throw std::runtime_error("cannot capture transport placement");
  }
  void restore() {
    if (!active) return;
    int base = mode & ~MPOL_MODE_FLAGS;
    if (syscall(
            SYS_set_mempolicy, mode,
            base == MPOL_DEFAULT || base == MPOL_LOCAL ? nullptr : nodes.data(),
            sizeof(nodes) * 8) ||
        sched_setaffinity(0, sizeof(cpus), &cpus))
      throw std::runtime_error("cannot restore transport placement");
    active = false;
  }
  ~PlacementGuard() {
    try {
      restore();
    } catch (...) {
    }
  }
};
}  // namespace uccl_lite::collective
