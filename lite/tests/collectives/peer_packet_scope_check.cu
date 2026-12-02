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
    if (ranks != 4) throw std::invalid_argument("four ranks required");
    check(cudaSetDevice(3 - rank));
    for (int op = 1; op <= 3; ++op) {
      BackendContext c;
      c.rank = rank;
      c.ranks = ranks;
      c.device = 3 - rank;
      c.localDevices = {3, 2, 1, 0};
      c.capacity = 1UL << 30;
      c.requests = {{NetworkOperation(op), 64,
                     std::vector<RankBufferLayout>(4, {false, 256})}};
      auto registration = peerPacketBackend();
      if (!rank) c.id = registration.uniqueId();
      MPI_Bcast(c.id.data(), c.id.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
      auto backend = registration.create(c);
      backend->prepare();
      for (size_t bytes :
           {1024UL, (32UL << 20) - 128, 32UL << 20, (32UL << 20) + 128,
            (128UL << 20) - 128, 128UL << 20, (128UL << 20) + 128, 1UL << 30}) {
        CollectiveRequest request{
            NetworkOperation(op), bytes / (op == 3 ? 4 : 16), {}};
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
          check(
              cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned), probe.stream));
          probe.verify(seed);
          unsigned wrong = 0, any;
          check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                                cudaMemcpyDeviceToHost, probe.stream));
          check(cudaStreamSynchronize(probe.stream));
          MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
          if (any) throw std::runtime_error("scoped packet full oracle failed");
        }
        bool rejected = false;
        try {
          backend->enqueue(NetworkOperation(op % 3 + 1), probe.input(),
                           probe.output(), 64, probe.stream);
        } catch (std::invalid_argument const&) {
          rejected = true;
        }
        if (!rejected)
          throw std::runtime_error("unprepared operation accepted");
      }
    }
    if (!rank)
      std::cout
          << "PASS: AR/AG/RS scoped resources, full guards and mixed aliases; "
             "32-MiB event and 128-MiB readiness boundaries, 1 GiB; "
             "unsupported-operation rejection\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
