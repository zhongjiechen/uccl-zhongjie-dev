#include "native_fallback.hpp"
#include "qualification.cuh"
#include "uccl_lite/runtime/prepared.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <mpi.h>
#include <nccl.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
using qualification::check;
namespace {
void native(ncclResult_t r) {
  if (r != ncclSuccess) throw std::runtime_error(ncclGetErrorString(r));
}
// Test-only admission fixture. The oracle and collective are unchanged; these
// artificial baseline timings are never performance evidence for production.
class Delayed : public CollectiveBackend {
  std::shared_ptr<CollectiveBackend> base;
  static void delay() {
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }

 public:
  explicit Delayed(std::shared_ptr<CollectiveBackend> b) : base(std::move(b)) {}
  void prepare() override { base->prepare(); }
  void enqueue(NetworkOperation op, void const* a, void* b, size_t count,
               cudaStream_t stream) override {
    base->enqueue(op, a, b, count, stream);
    delay();
  }
  void synchronize() override { base->synchronize(); }
  bool initialized() const override { return base->initialized(); }
  bool idle() const override { return base->idle(); }
  bool supportsGraphs() const override { return base->supportsGraphs(); }
  size_t prepareGraph(NetworkOperation op, void const* a, void* b,
                      size_t count) override {
    return base->prepareGraph(op, a, b, count);
  }
  void launchGraph(size_t graph, cudaStream_t stream) override {
    base->launchGraph(graph, stream);
    delay();
  }
  void releaseGraph(size_t graph) override { base->releaseGraph(graph); }
};
void sessionId(RuntimeContext& c) {
  if (!c.rank) c.id = PreparedRuntime::createControlId();
  MPI_Bcast(c.id.data(), c.id.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (argc != 3)
      throw std::invalid_argument("NATIVE_LIBRARY EVIDENCE_DIRECTORY");
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    int device = localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    ncclUniqueId id;
    if (!rank) native(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    native(ncclCommInitRank(&comm, ranks, id, rank));
    int cases = localRanks == ranks ? (ranks == 4 ? 5 : 4) : 2;
    for (int scenario = 0; scenario < cases; ++scenario) {
      bool packetPool = scenario == 4;
      auto type = scenario % 2 ? ScalarType::BFloat16 : ScalarType::Float32;
      bool graph = scenario == 2 || scenario == 3;
      RuntimeContext c;
      c.rank = rank;
      c.ranks = ranks;
      c.device = device;
      c.capacity = packetPool ? (1UL << 20) : 4096;
      PreparationOptions options;
      options.dtype = type;
      options.probeResources = false;
      options.allowHost = options.allowPeerPacket = options.allowPeerDirect =
          options.allowPeerTree = false;
      options.allowPeerPacket = packetPool;
      options.fallback = integration::makeNativeNcclFallback(
          c, comm, argv[1], "test-only-preparation-cache;artificial-3ms-delay",
          type);
      options.fallback.backend =
          std::make_shared<Delayed>(options.fallback.backend);
      options.fallback.identity += ";artificial-3ms-delay";
      ShardPreparationOptions shards;
      shards.enabled = !packetPool;
      shards.maxCandidates = 1;
      shards.maxChannels = 4;
      shards.localProtocols = {Protocol::LoadStore};
      shards.localStoragePolicies = {ShardLocalStorage::Device};
      CollectiveRequest request{
          NetworkOperation::AllReduce, packetPool ? 256UL : 257UL, {}};
      for (int r = 0; r < ranks; ++r)
        request.layouts.push_back({bool(r % 2), unsigned(scalarBytes(type))});
      qualification::Probe probe;
      probe.allocate(request, rank, ranks, type);
      for (auto mode : {PreparationMode::Calibrate, PreparationMode::Online}) {
        sessionId(c);
        PreparedRuntime runtime(c, options, shards, {mode, argv[2]});
        auto handle =
            graph ? runtime.prepareGraph(request, probe.input(), probe.output())
                  : runtime.prepare(request);
        auto const& selection =
            graph ? runtime.graphSelection(handle) : runtime.selection(handle);
        if (selection.backend == RuntimeBackend::Caller ||
            (mode == PreparationMode::Online && !selection.fromCache))
          throw std::runtime_error(
              "test delay did not admit/reuse acceleration");
        auto exercise = [&](size_t current, qualification::Probe& data) {
          for (int seed = 0; seed < 4; ++seed) {
            data.initialize(seed);
            check(cudaStreamSynchronize(data.stream));
            if (graph)
              runtime.launchGraph(current, data.stream);
            else
              runtime.enqueue(current, data.input(), data.output(),
                              data.stream);
            runtime.synchronize();
            check(
                cudaMemsetAsync(data.wrong, 0, sizeof(unsigned), data.stream));
            data.verify(seed);
            unsigned wrong = 0, any;
            check(cudaMemcpyAsync(&wrong, data.wrong, sizeof(wrong),
                                  cudaMemcpyDeviceToHost, data.stream));
            check(cudaStreamSynchronize(data.stream));
            MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX,
                          MPI_COMM_WORLD);
            if (any)
              throw std::runtime_error(
                  "restored plan full-buffer/alias/guard failure");
          }
        };
        exercise(handle, probe);
        if (packetPool) {
          auto gather = request;
          gather.operation = NetworkOperation::AllGather;
          gather.count = 64;
          qualification::Probe gathered;
          gathered.allocate(gather, rank, ranks, type);
          auto second = runtime.prepare(gather);
          auto const& next = runtime.selection(second);
          if (next.backend != RuntimeBackend::PeerPacket ||
              (mode == PreparationMode::Online && !next.fromCache))
            throw std::runtime_error("packet operation growth lost admission");
          exercise(second, gathered);
          exercise(handle, probe);
        }
        if (graph) runtime.releaseGraph(handle);
        if (!graph && mode == PreparationMode::Online) {
          auto changed = request;
          ++changed.count;
          auto miss = runtime.prepare(changed);
          if (runtime.selection(miss).backend != RuntimeBackend::Caller)
            throw std::runtime_error("different exact size reused admission");
        }
      }
      sessionId(c);
      options.fallback.identity += ";changed-baseline-identity";
      PreparedRuntime stale(c, options, shards,
                            {PreparationMode::Online, argv[2]});
      auto miss = stale.prepare(request);
      if (stale.selection(miss).backend != RuntimeBackend::Caller ||
          stale.acceleratedResourcesInitialized())
        throw std::runtime_error("stale baseline initialized acceleration");
    }
    native(ncclCommDestroy(comm));
    MPI_Comm_free(&local);
    if (!rank)
      std::cout
          << "PASS: offline evidence restores actual FP32/BF16 acceleration; "
             "257-element tails, mixed aliases, full guards, new sessions, "
             "exact-size and baseline-identity misses; local owned graphs and "
             "packet operation growth\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
