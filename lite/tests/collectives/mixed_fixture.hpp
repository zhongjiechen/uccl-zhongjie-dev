#pragma once
#include "uccl_lite/collectives/mapped_host_region.hpp"
#include <cstring>
#include <vector>
#include <mpi.h>

// Test route restriction derived from live placement. It removes cross-NUMA
// local peer edges without changing native NCCL or the numerical oracle.
inline std::vector<bool> sameNumaPeerConstraint(int device, int ranks) {
  struct Placement {
    char host[MPI_MAX_PROCESSOR_NAME]{};
    int numa = -1;
  } own;
  int length;
  MPI_Get_processor_name(own.host, &length);
  own.numa = uccl_lite::collective::gpuNumaNode(device);
  std::vector<Placement> all(ranks);
  MPI_Allgather(&own, sizeof(own), MPI_BYTE, all.data(), sizeof(own), MPI_BYTE,
                MPI_COMM_WORLD);
  std::vector<bool> result(size_t(ranks) * ranks, true);
  for (int a = 0; a < ranks; ++a)
    for (int b = 0; b < ranks; ++b)
      if (!std::strcmp(all[a].host, all[b].host) && all[a].numa != all[b].numa)
        result[a * ranks + b] = false;
  return result;
}
