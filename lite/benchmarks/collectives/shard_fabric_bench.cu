#include "native_fallback.hpp"
#include "qualification.cuh"
#include "uccl_lite/collectives/planned_distributed.hpp"
#include "uccl_lite/runtime/shard_selection.hpp"
#include <mscclpp/core.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <mpi.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
using qualification::check;

namespace {
void native(ncclResult_t result) {
  if (result != ncclSuccess)
    throw std::runtime_error(ncclGetErrorString(result));
}
size_t number(char const* text, size_t maximum) {
  size_t end = 0, value = std::stoull(text, &end, 0);
  if (end != std::string(text).size() || !value || value > maximum)
    throw std::invalid_argument("invalid positive benchmark parameter");
  return value;
}
std::string jsonString(std::string const& value) {
  std::string result = "\"";
  char const* digits = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c < 32) {
      result += "\\u00";
      result += digits[c >> 4];
      result += digits[c & 15];
    } else {
      if (c == '"' || c == '\\') result += '\\';
      result += c;
    }
  }
  return result + '"';
}
// Match the prepared selector's ABBA blocks and complete-buffer oracle. MPI
// carries only the untimed rendezvous and max-rank/error reductions here.
void block(CollectiveBackend& backend, qualification::Probe& probe,
           CollectiveRequest const& request, bool graph, int& seed,
           std::vector<double>& samples) {
  size_t handle = graph ? backend.prepareGraph(request.operation, probe.input(),
                                               probe.output(), request.count)
                        : size_t(-1);
  for (int iteration = 0; iteration < 5; ++iteration, ++seed) {
    probe.initialize(seed);
    check(cudaStreamSynchronize(probe.stream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::steady_clock::now();
    if (graph)
      backend.launchGraph(handle, probe.stream);
    else
      backend.enqueue(request.operation, probe.input(), probe.output(),
                      request.count, probe.stream);
    backend.synchronize();
    double local = std::chrono::duration<double, std::micro>(
                       std::chrono::steady_clock::now() - start)
                       .count(),
           maximum;
    MPI_Allreduce(&local, &maximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (iteration >= 2) samples.push_back(maximum);
    check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned), probe.stream));
    probe.verify(seed);
    unsigned wrong, any;
    check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                          cudaMemcpyDeviceToHost, probe.stream));
    check(cudaStreamSynchronize(probe.stream));
    MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
    if (any) throw std::runtime_error("full-buffer/guard oracle failed");
  }
  if (graph) backend.releaseGraph(handle);
}
void samples(char const* name, std::vector<double> const& values) {
  std::cout << ",\"" << name << "\":[";
  for (size_t i = 0; i < values.size(); ++i)
    std::cout << (i ? "," : "") << values[i];
  std::cout << ']';
}
}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (argc != 11 && argc != 12)
      throw std::invalid_argument(
          "NATIVE_LIBRARY fp32|bf16 strict|partial ar|ag|rs BYTES "
          "ring|tree|hierarchy|network-first CHANNELS THREADS CHUNK RAILS "
          "[eager|graph]");
    std::string type = argv[2], order = argv[3], op = argv[4],
                algorithm = argv[6], mode = argc == 12 ? argv[11] : "eager";
    if ((type != "fp32" && type != "bf16") ||
        (order != "strict" && order != "partial") ||
        (op != "ar" && op != "ag" && op != "rs") ||
        (algorithm != "ring" && algorithm != "tree" &&
         algorithm != "hierarchy" && algorithm != "network-first") ||
        (mode != "eager" && mode != "graph") || ranks < 2 || ranks > 32)
      throw std::invalid_argument("invalid benchmark shape or mode");
    size_t bytes = number(argv[5], 1UL << 30);
    ScalarType dtype =
        type == "fp32" ? ScalarType::Float32 : ScalarType::BFloat16;
    Collective collective = op == "ar"   ? Collective::AllReduce
                            : op == "ag" ? Collective::AllGather
                                         : Collective::ReduceScatter;
    size_t scale = scalarBytes(dtype) * (op == "ar" ? 1 : ranks);
    if (bytes % scale)
      throw std::invalid_argument("indivisible complete extent");
    ShardPlanOptions option;
    option.algorithm = algorithm == "ring"   ? Algorithm::Ring
                       : algorithm == "tree" ? Algorithm::Tree
                                             : Algorithm::Hierarchical;
    option.hierarchyOrder = algorithm == "network-first"
                                ? ShardHierarchyOrder::NetworkFirst
                                : ShardHierarchyOrder::LocalFirst;
    option.reductionOrder = order == "strict" ? ReductionOrder::SourceOrder
                                              : ReductionOrder::Reassociate;
    option.channels = number(argv[7], 32);
    option.threads = number(argv[8], 1024);
    option.chunkBytes = number(argv[9], 16UL << 20);
    option.networkRails = number(argv[10], 8);
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks, visible;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    MPI_Comm_free(&local);
    check(cudaGetDeviceCount(&visible));
    if (visible != 1 && visible < localRanks)
      throw std::invalid_argument("insufficient distinct visible GPUs");
    int device = visible == 1 ? 0 : localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    ncclUniqueId id;
    if (!rank) native(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    native(ncclCommInitRank(&comm, ranks, id, rank));
    {
      BackendContext context;
      context.rank = rank;
      context.ranks = ranks;
      context.device = device;
      context.capacity = bytes;
      context.localDevices = {device};
      if (!rank) context.id = PlannedDistributedCollectives::createUniqueId();
      MPI_Bcast(context.id.data(), context.id.size(), MPI_BYTE, 0,
                MPI_COMM_WORLD);
      auto control = std::make_shared<mscclpp::TcpBootstrap>(rank, ranks);
      control->initialize(context.id, 120);
      auto baseline = integration::makeNativeNcclFallback(
          context, comm, argv[1], "fixed-fabric-benchmark;unmodified-native",
          dtype);
      baseline.backend->prepare();
      CollectiveRequest request{
          op == "ar"   ? NetworkOperation::AllReduce
          : op == "ag" ? NetworkOperation::AllGather
                       : NetworkOperation::ReduceScatter,
          bytes / scale, std::vector<RankBufferLayout>(ranks, {false, 256})};
      qualification::Probe probe;
      probe.allocate(request, rank, ranks, dtype);
      Workload work{collective, dtype, bytes, false, 256};
      std::vector<double> a, b;
      std::string identity;
      int seed = 0;
      for (int round = 0; round < 3; ++round) {
        block(*baseline.backend, probe, request, mode == "graph", seed, a);
        auto candidate =
            plannedDistributedBackend(work, option, control).create(context);
        candidate->prepare();
        auto current = candidate->configurationIdentity();
        if (!identity.empty() && identity != current)
          throw std::runtime_error(
              "candidate identity changed across ABBA rounds");
        identity = std::move(current);
        for (int repeat = 0; repeat < 2; ++repeat)
          block(*candidate, probe, request, mode == "graph", seed, b);
        candidate.reset();
        MPI_Barrier(MPI_COMM_WORLD);
        block(*baseline.backend, probe, request, mode == "graph", seed, a);
      }
      if (!rank) {
        std::cout << std::setprecision(10)
                  << "{\"benchmark\":\"fixed-fabric-ABBA\",\"correct\":true"
#ifdef FLASHINFER_ENABLE_PROFILER
                  << ",\"instrumented\":true"
#else
                  << ",\"instrumented\":false"
#endif
                  << ",\"timing\":\"max-rank-host-completion-us\",\"rounds\":3"
                  << ",\"warmups_per_block\":2,\"timed_per_block\":3"
                  << ",\"control\":\"MPI-outside-timing\",\"dtype\":"
                  << jsonString(type) << ",\"order\":" << jsonString(order)
                  << ",\"operation\":" << jsonString(op)
                  << ",\"mode\":" << jsonString(mode) << ",\"bytes\":" << bytes
                  << ",\"ranks\":" << ranks
                  << ",\"algorithm\":" << jsonString(algorithm)
                  << ",\"channels\":" << option.channels
                  << ",\"threads\":" << option.threads
                  << ",\"chunk\":" << option.chunkBytes
                  << ",\"rails\":" << option.networkRails
                  << ",\"candidate_identity\":" << jsonString(identity)
                  << ",\"baseline_identity\":" << jsonString(baseline.identity);
        samples("candidate_us", b);
        samples("native_us", a);
        std::cout << "}\n";
      }
    }
    native(ncclCommDestroy(comm));
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
