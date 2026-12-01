#include "uccl_lite/runtime/prepared_local.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <mpi.h>
#include <nccl.h>
using namespace uccl_lite;
using namespace uccl_lite::runtime;
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void native(ncclResult_t e) {
  if (e != ncclSuccess) throw std::runtime_error(ncclGetErrorString(e));
}
class Reference : public CollectiveBackend {
  ncclComm_t comm;
  bool ready = false;

 public:
  explicit Reference(ncclComm_t c) : comm(c) {}
  void prepare() override { ready = true; }
  void enqueue(NetworkOperation op, void const* in, void* out, size_t count,
               cudaStream_t stream) override {
    if (op != NetworkOperation::AllReduce)
      throw std::invalid_argument("AR fixture");
    native(ncclAllReduce(in, out, count, ncclFloat32, ncclSum, comm, stream));
    std::this_thread::sleep_for(std::chrono::milliseconds(
        3));  // Explicit branch fixture, no speed claim.
  }
  void synchronize() override { check(cudaDeviceSynchronize()); }
  bool initialized() const override { return ready; }
  bool idle() const override { return true; }
};
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    check(cudaSetDevice(rank));
    ncclUniqueId id;
    if (!rank) native(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    native(ncclCommInitRank(&comm, ranks, id, rank));
    float *input, *output;
    check(cudaMalloc(&input, 257 * sizeof(float)));
    check(cudaMalloc(&output, 257 * sizeof(float)));
    std::vector<float> data(257, rank + 1), result(257);
    check(cudaMemcpy(input, data.data(), data.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceSynchronize());
    {
      BackendContext context;
      context.rank = context.device = rank;
      context.ranks = ranks;
      context.capacity = 4096;
      context.localDevices.resize(ranks);
      std::iota(context.localDevices.begin(), context.localDevices.end(), 0);
      if (!rank) {
        std::ifstream random("/dev/urandom", std::ios::binary);
        if (!random.read(reinterpret_cast<char*>(context.id.data()),
                         context.id.size()))
          throw std::runtime_error("bootstrap entropy unavailable");
      }
      MPI_Bcast(context.id.data(), context.id.size(), MPI_BYTE, 0,
                MPI_COMM_WORLD);
      LocalPreparationOptions options;
      options.dtype = ScalarType::Float32;
      options.probeResources = false;
      options.allowHost = options.allowPeerPacket = false;
      options.allowPeerDirect = options.allowPeerTree = false;
      options.fallback = {std::make_shared<Reference>(comm),
                          ScalarType::Float32, "legacy-api-test-only-3ms-delay",
                          ""};
      // This file is compiled against the historical headers. The new library
      // may use a new peer implementation, while this client knows only the
      // original enum values, fixed arrays, constructor and enqueue contract.
      PreparedLocalRuntime runtime(context, options);
      LocalRequest request{NetworkOperation::AllReduce, 257,
                           std::vector<RankBufferLayout>(ranks, {false, 256})};
      auto plan = runtime.prepare(request);
      auto const& selection = runtime.selection(plan);
      auto index = size_t(selection.backend);
      if (index >= selection.samples.size() ||
          selection.backend != LocalBackend::Peer ||
          selection.samples[index].size() < 3 ||
          selection.samples[size_t(LocalBackend::Fallback)].size() < 3 ||
          !selection.candidateCorrect[0] || !runtime.peerInitialized() ||
          runtime.hostInitialized())
        throw std::runtime_error(
            "legacy selection/index/lifetime contract changed");
      if (qualifiedLocalBackend(selection.fallbackSamples[0],
                                selection.samples[index],
                                true) != LocalBackend::Host)
        throw std::runtime_error("legacy chosen-slot evidence mismatch");
      if (runtime.prepare(request) != plan)
        throw std::runtime_error("legacy cache contract changed");
      runtime.enqueue(plan, input, output, stream);
      runtime.synchronize();
      check(cudaMemcpy(result.data(), output, result.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
      for (float value : result)
        if (value != ranks * (ranks + 1) / 2)
          throw std::runtime_error("legacy output mismatch");
    }
    check(cudaStreamDestroy(stream));
    check(cudaFree(input));
    check(cudaFree(output));
    native(ncclCommDestroy(comm));
    if (!rank)
      std::cout << "PASS: historical C++ headers with current library; fixed "
                   "selection arrays, new peer execution, cache and teardown\n";
  } catch (std::exception const& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
