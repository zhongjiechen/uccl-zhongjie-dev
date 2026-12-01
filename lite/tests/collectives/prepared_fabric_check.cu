#include "mixed_fixture.hpp"
#include "native_fallback.hpp"
#include "scalar_oracle.cuh"
#include "uccl_lite/runtime/prepared_network.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <mpi.h>
using namespace uccl_lite;
using namespace uccl_lite::runtime;
using scalar_test::check;
void native(ncclResult_t e) {
  if (e != ncclSuccess) throw std::runtime_error(ncclGetErrorString(e));
}
class Reference : public CollectiveBackend {
  std::shared_ptr<CollectiveBackend> base;
  bool delay, graphDelay;

 public:
  size_t eagerCalls = 0, graphCalls = 0;
  Reference(std::shared_ptr<CollectiveBackend> p, bool delay, bool graphDelay)
      : base(std::move(p)), delay(delay), graphDelay(graphDelay) {}
  void prepare() override { base->prepare(); }
  void enqueue(NetworkOperation op, void const* input, void* output,
               size_t count, cudaStream_t stream) override {
    ++eagerCalls;
    base->enqueue(op, input, output, count, stream);
    if (delay) std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }
  void synchronize() override { base->synchronize(); }
  bool initialized() const override { return base->initialized(); }
  bool idle() const override { return base->idle(); }
  bool supportsGraphs() const override { return base->supportsGraphs(); }
  size_t prepareGraph(NetworkOperation op, void const* input, void* output,
                      size_t count) override {
    return base->prepareGraph(op, input, output, count);
  }
  void launchGraph(size_t graph, cudaStream_t stream) override {
    ++graphCalls;
    base->launchGraph(graph, stream);
    if (graphDelay) std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }
  void releaseGraph(size_t graph) override { base->releaseGraph(graph); }
};
template <class F>
void rejects(F action) {
  bool rejected = false;
  try {
    action();
  } catch (std::exception const&) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("expected graph validation failure");
}
class GraphFixture {
  PreparedNetworkRuntime& runtime;
  int rank, ranks;
  std::array<cudaStream_t, 2> streams;
  static constexpr size_t count = 64, guard = 64, extent = count + 2 * guard;
  float *a = nullptr, *b = nullptr, *c = nullptr;
  size_t ab, bc, eager, caller;

 public:
  GraphFixture(PreparedNetworkRuntime& runtime, Reference& baseline, int rank,
               int ranks, std::array<cudaStream_t, 2> streams, bool forced)
      : runtime(runtime), rank(rank), ranks(ranks), streams(streams) {
    check(cudaMalloc(&a, extent * 4));
    check(cudaMalloc(&b, extent * 4));
    check(cudaMalloc(&c, extent * 4));
    std::vector<float> original(extent, float(rank + 1)), actual(extent);
    for (auto buffer : {a, b, c})
      check(cudaMemcpy(buffer, original.data(), extent * 4,
                       cudaMemcpyHostToDevice));
    CollectiveRequest request{
        NetworkOperation::AllReduce, count,
        std::vector<RankBufferLayout>(ranks, {false, 256})};
    size_t before = baseline.eagerCalls, graphBefore = baseline.graphCalls;
    ab = runtime.prepareGraph(request, a + guard, b + guard);
    if (baseline.eagerCalls != before || baseline.graphCalls == graphBefore)
      throw std::runtime_error(
          "graph admission did not use an independent graph baseline");
    bc = runtime.prepareGraph(request, b + guard, c + guard);
    for (auto buffer : {a, b, c}) {
      check(cudaMemcpy(actual.data(), buffer, extent * 4,
                       cudaMemcpyDeviceToHost));
      if (actual != original)
        throw std::runtime_error("graph preparation modified bound buffers");
    }
    if (forced &&
        (runtime.graphSelection(ab).backend != NetworkBackend::Shards ||
         runtime.graphSelection(bc).backend != NetworkBackend::Shards))
      throw std::runtime_error(
          "graph delay did not qualify distributed graphs");
    eager = runtime.prepare(request);
    if (!rank)
      std::cout << "independent admission graph="
                << int(runtime.graphSelection(ab).backend)
                << " eager=" << int(runtime.selection(eager).backend)
                << " graph_baseline_calls=" << baseline.graphCalls
                << " eager_baseline_calls=" << baseline.eagerCalls << std::endl;
    if (&runtime.selection(eager) == &runtime.graphSelection(ab))
      throw std::runtime_error("eager and graph cache domains overlap");
    auto fallback = request;
    fallback.fallbackOnly = true;
    caller = runtime.prepare(fallback);
    if (ranks > 1) {
      rejects([&] {
        if (rank == ranks - 1)
          runtime.prepare(request);
        else
          runtime.prepareGraph(request, a + guard, b + guard);
      });
      rejects([&] { runtime.launchGraph(ab, streams[0]); });
    }
    rejects([&] {
      runtime.prepareGraph(request, rank == ranks - 1 ? nullptr : a + guard,
                           b + guard);
    });
    runtime.prepare(request);
    cudaGraph_t external;
    check(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeGlobal));
    rejects([&] { runtime.launchGraph(ab, streams[0]); });
    check(cudaStreamEndCapture(streams[0], &external));
    check(cudaGraphDestroy(external));
  }
  void exercise() {
    for (int mode = 0; mode < 4; ++mode) {
      std::vector<float> ha(extent, -99), hb(extent, -99), hc(extent, -99),
          actual(extent);
      for (size_t i = 0; i < count; ++i) ha[guard + i] = float(rank + mode + 1);
      check(cudaMemcpy(a, ha.data(), extent * 4, cudaMemcpyHostToDevice));
      check(cudaMemcpy(b, hb.data(), extent * 4, cudaMemcpyHostToDevice));
      check(cudaMemcpy(c, hc.data(), extent * 4, cudaMemcpyHostToDevice));
      check(cudaDeviceSynchronize());
      if (mode == 0 || mode == 2)
        runtime.launchGraph(ab, streams[0]);
      else
        runtime.enqueue(mode == 1 ? caller : eager, a + guard, b + guard,
                        streams[0]);
      if (mode == 1 || mode == 3)
        runtime.launchGraph(bc, streams[1]);
      else
        runtime.enqueue(mode == 0 ? caller : eager, b + guard, c + guard,
                        streams[1]);
      runtime.synchronize();
      float sum = float(ranks * (ranks + 1) / 2 + ranks * mode);
      for (size_t i = 0; i < count; ++i) {
        hb[guard + i] = sum;
        hc[guard + i] = ranks * sum;
      }
      for (auto item : {std::make_pair(a, &ha), std::make_pair(b, &hb),
                        std::make_pair(c, &hc)}) {
        check(cudaMemcpy(actual.data(), item.first, extent * 4,
                         cudaMemcpyDeviceToHost));
        if (actual != *item.second)
          throw std::runtime_error(
              "graph/eager chain input/output/guard mismatch");
      }
    }
  }
  void close() {
    runtime.synchronize();
    if (ranks > 1)
      rejects([&] { runtime.releaseGraph(rank == ranks - 1 ? bc : ab); });
    runtime.releaseGraph(ab);
    rejects([&] { runtime.launchGraph(ab, streams[0]); });
    runtime.releaseGraph(bc);
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
    a = b = c = nullptr;
  }
  ~GraphFixture() {
    if (a) cudaFree(a);
    if (b) cudaFree(b);
    if (c) cudaFree(c);
  }
};
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                      &local);
  int localRank, localRanks;
  MPI_Comm_rank(local, &localRank);
  MPI_Comm_size(local, &localRanks);
  try {
    if (argc != 3)
      throw std::invalid_argument(
          "NATIVE_LIBRARY forced|native|eager-only|graph-only");
    std::string mode = argv[2];
    if (mode != "forced" && mode != "native" && mode != "eager-only" &&
        mode != "graph-only")
      throw std::invalid_argument("invalid fabric check mode");
    bool forced = mode == "forced" || mode == "eager-only";
    bool graphForced = mode == "forced" || mode == "graph-only";
    int visible;
    check(cudaGetDeviceCount(&visible));
    int device = visible == 1 ? 0 : localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    ncclUniqueId id;
    if (!rank) native(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    native(ncclCommInitRank(&comm, ranks, id, rank));
    std::array<cudaStream_t, 2> streams;
    for (auto& s : streams)
      check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int lifetime = 0; lifetime < 2; ++lifetime) {
      RuntimeContext context;
      context.rank = rank;
      context.ranks = ranks;
      context.device = device;
      context.capacity = 4096 * ranks * 4;
      if (!rank) context.id = PreparedNetworkRuntime::createUniqueId();
      MPI_Bcast(context.id.data(), context.id.size(), MPI_BYTE, 0,
                MPI_COMM_WORLD);
      auto fallback = integration::makeNativeNcclFallback(
          context, comm, argv[1],
          forced ? "fabric-check-test-only-3ms-delay" : "fabric-check-native",
          ScalarType::Float32);
      auto reference =
          std::make_shared<Reference>(fallback.backend, forced, graphForced);
      fallback.backend = reference;
      fallback.identity += ";graph-test-delay=" + std::to_string(graphForced);
      NetworkPreparationOptions options;
      options.dtype = ScalarType::Float32;
      options.fallback = fallback;
      options.probeResources = false;
      options.allowDirect = options.allowHierarchy = false;
      ShardPreparationOptions policy;
      policy.reductionOrder = ReductionOrder::Reassociate;
      policy.maxCandidates = 8;
      if (std::getenv("UCCL_LITE_TEST_HOST_BRIDGES")) {
        policy.localStoragePolicies = {ShardLocalStorage::Hybrid};
        policy.peerMask = sameNumaPeerConstraint(device, ranks);
      }
      auto c = context.backendContext();
      c.localDevices = {device};
      PreparedNetworkRuntime runtime(c, options, policy);
      GraphFixture graph(runtime, *reference, rank, ranks, streams,
                         graphForced);
      graph.exercise();
      std::vector<size_t> saved;
      for (size_t count : {64UL, 257UL})
        for (int op = 1; op <= 3; ++op) {
          CollectiveRequest r{NetworkOperation(op), count,
                              std::vector<RankBufferLayout>(ranks, {false, 4})};
          auto plan = runtime.prepare(r);
          if (runtime.prepare(r) != plan)
            throw std::runtime_error("fabric plan cache changed handle");
          auto const& selection = runtime.selection(plan);
          auto const& shards = runtime.shardSelection(plan);
          if (forced && selection.backend != NetworkBackend::Shards)
            throw std::runtime_error("test delay did not qualify fabric");
          if (selection.backend == NetworkBackend::Shards && !shards.selected)
            throw std::runtime_error("missing compiled fabric winner");
          if (forced && std::getenv("UCCL_LITE_TEST_HOST_BRIDGES") &&
              std::none_of(shards.selected->plan.routes.begin(),
                           shards.selected->plan.routes.end(),
                           [](auto const& route) {
                             return route.transport == Transport::Host;
                           }))
            throw std::runtime_error(
                "mixed fabric did not select host bridges");
          scalar_test::exercise<uint32_t>(
              op, count, false, 4, rank, ranks, streams,
              [&](int, void const* in, void* out, size_t, cudaStream_t stream) {
                runtime.enqueue(plan, in, out, stream);
              });
          runtime.synchronize();
          saved.push_back(plan);
          if (!rank)
            std::cout << "selection op=" << op << " count=" << count
                      << " backend=" << int(selection.backend)
                      << " trials=" << shards.trials.size() << std::endl;
        }
      for (auto plan : saved) {
        auto const& r = runtime.selection(plan).request;
        scalar_test::exercise<uint32_t>(
            int(r.operation), r.count, false, 4, rank, ranks, streams,
            [&](int, void const* in, void* out, size_t, cudaStream_t stream) {
              runtime.enqueue(plan, in, out, stream);
            });
        runtime.synchronize();
      }
      graph.exercise();
      for (int op : {1, 2})
        for (bool alias : {false, true}) {
          CollectiveRequest r{NetworkOperation(op), 257,
                              std::vector<RankBufferLayout>(ranks, {alias, 4})};
          size_t handle = size_t(-1);
          int calls = 0;
          scalar_test::exercise<uint32_t>(
              op, r.count, alias, 4, rank, ranks, streams,
              [&](int, void const* input, void* output, size_t,
                  cudaStream_t stream) {
                if (handle == size_t(-1)) {
                  check(cudaStreamSynchronize(stream));
                  handle = runtime.prepareGraph(r, input, output);
                  if (graphForced && runtime.graphSelection(handle).backend !=
                                         NetworkBackend::Shards)
                    throw std::runtime_error(
                        "graph delay did not qualify AG/RS graph");
                }
                runtime.launchGraph(handle, stream);
                if (++calls == 3) {
                  runtime.synchronize();
                  runtime.releaseGraph(handle);
                }
              });
        }
      graph.close();
    }
    for (auto s : streams) check(cudaStreamDestroy(s));
    native(ncclCommDestroy(comm));
    if (!rank)
      std::cout << "PASS prepared fabric: "
                << "eager_delay_ms=" << (forced ? 3 : 0)
                << " graph_delay_ms=" << (graphForced ? 3 : 0)
                << "; all outputs/guards, independent graph admission, cached "
                   "old handles, graph/eager chains, two lifetimes\n";
  } catch (std::exception const& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Comm_free(&local);
  MPI_Finalize();
}
