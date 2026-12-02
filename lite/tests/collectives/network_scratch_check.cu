#include "qualification.cuh"
#include "uccl_lite/runtime/collective_backend.hpp"
#include <iostream>
#include <mpi.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
using qualification::check;
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    if (ranks != 8 || localRanks != 4)
      throw std::invalid_argument("two four-GPU hosts required");
    int device = 3 - localRank;
    check(cudaSetDevice(device));
    for (size_t capacity : {32UL << 20, 64UL << 20}) {
      BackendContext c;
      c.rank = rank;
      c.ranks = ranks;
      c.device = device;
      c.localDevices = {0, 1, 2, 3};
      c.capacity = capacity;
      c.rail = 0;
      auto registration = networkHierarchyBackend();
      if (!rank) c.id = registration.uniqueId();
      MPI_Bcast(c.id.data(), c.id.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
      auto backend = registration.create(c);
      backend->prepare();
      for (size_t bytes :
           {512UL << 10, 768UL << 10, (1UL << 20) - 128, 1UL << 20, 8UL << 20,
            (8UL << 20) + 128, 32UL << 20, 64UL << 20}) {
        if (bytes > capacity) continue;
        for (int op = 1; op <= 3; ++op) {
          CollectiveRequest request{
              NetworkOperation(op), bytes / (op == 3 ? 4 : 32), {}};
          for (int r = 0; r < ranks; ++r)
            request.layouts.push_back({bool(r % 2), 4});
          qualification::Probe probe;
          probe.allocate(request, rank, ranks, ScalarType::Float32);
          for (int seed = 0; seed < 2; ++seed) {
            probe.initialize(seed);
            check(cudaStreamSynchronize(probe.stream));
            backend->enqueue(request.operation, probe.input(), probe.output(),
                             request.count, probe.stream);
            backend->synchronize();
            check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned),
                                  probe.stream));
            probe.verify(seed);
            unsigned wrong = 0, any;
            check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                                  cudaMemcpyDeviceToHost, probe.stream));
            check(cudaStreamSynchronize(probe.stream));
            MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX,
                          MPI_COMM_WORLD);
            if (any)
              throw std::runtime_error(
                  "network scratch full-buffer/alias/guard failure");
          }
        }
      }
    }
    MPI_Comm_free(&local);
    if (!rank)
      std::cout << "PASS: network transport scratch; AR/AG/RS, mixed aliases, "
                   "full guards; "
                   "512/768 KiB, hybrid threshold/tail, 8/32/64 MiB; two "
                   "capacities\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
