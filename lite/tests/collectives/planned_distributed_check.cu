#include "uccl_lite/collectives/mapped_host_region.hpp"
#include "uccl_lite/collectives/planned_distributed.hpp"
#include <mscclpp/core.hpp>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mpi.h>
using namespace uccl_lite;
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class Bits>
Bits encode(float f) {
  if constexpr (sizeof(Bits) == 4) {
    Bits b;
    std::memcpy(&b, &f, 4);
    return b;
  } else
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
template <class Bits>
float decode(Bits b) {
  if constexpr (sizeof(Bits) == 4) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  } else
    return __bfloat162float(__ushort_as_bfloat16(b));
}
template <class Bits>
Bits value(int rank, size_t i, int generation, bool gather, bool strict) {
  if (gather)
    return Bits(uint32_t(i) * 2246822519u + rank * 7919u + generation);
  if (strict && i % 11 == 0 && rank < 4) {
    float cancellation[] = {16777216.0f, float(1 + generation), -16777216.0f,
                            3.0f};
    return encode<Bits>(cancellation[rank]);
  }
  return encode<Bits>(float((int(i % 17) - 8) * (rank + 1) + generation) / 8);
}
__global__ void delay() {
  auto start = clock64();
  while (clock64() - start < 2000000) {
  }
}
template <class Bits, class Runtime>
void exercise(Runtime& runtime, int rank, int ranks, size_t count,
              Collective op, bool alias, bool strict,
              std::array<cudaStream_t, 2> streams) {
  size_t in = count * (op == Collective::ReduceScatter ? ranks : 1);
  size_t out = count * (op == Collective::AllGather ? ranks : 1);
  size_t extent = std::max(in, out) + 128;
  bool inputB = alias && op == Collective::AllGather,
       outputA = alias && op != Collective::AllGather;
  size_t ao = 1 + (inputB ? size_t(rank) * count : 0),
         bo = 1 + (alias && op == Collective::ReduceScatter
                       ? size_t(rank) * count
                       : 0);
  Bits *a = nullptr, *b = nullptr;
  check(cudaMalloc(&a, extent * sizeof(Bits)));
  check(cudaMalloc(&b, extent * sizeof(Bits)));
  auto* input = (inputB ? b : a) + ao;
  auto* output = (outputA ? a : b) + bo;
  auto graph = runtime.prepareGraph(input, output);
  for (int generation = 0; generation < 6; ++generation) {
    std::vector<Bits> ha(extent, Bits(0x5a5a)), hb = ha, actual(extent);
    for (size_t i = 0; i < in; ++i)
      (inputB ? hb : ha)[ao + i] =
          value<Bits>(rank, i, generation, op == Collective::AllGather, strict);
    check(cudaMemcpy(a, ha.data(), extent * sizeof(Bits),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(b, hb.data(), extent * sizeof(Bits),
                     cudaMemcpyHostToDevice));
    // Pageable H2D cudaMemcpy can return after staging, before DMA finishes.
    // Establish input and guard initialization before a nonblocking stream.
    check(cudaDeviceSynchronize());
    auto stream = streams[generation % 2];
    if (rank == ranks - 1 && !std::getenv("UCCL_LITE_TEST_NO_SKEW"))
      delay<<<1, 32, 0, stream>>>();
    if (generation % 3 == 1)
      runtime.launchGraph(graph, stream);
    else
      runtime.enqueue(input, output, stream);
    runtime.synchronize();
    for (size_t i = 0; i < out; ++i) {
      Bits expected;
      if (op == Collective::AllGather)
        expected =
            value<Bits>(int(i / count), i % count, generation, true, strict);
      else {
        float sum = 0;
        for (int source = 0; source < ranks; ++source)
          sum += decode(value<Bits>(
              source,
              op == Collective::ReduceScatter ? size_t(rank) * count + i : i,
              generation, false, strict));
        expected = encode<Bits>(sum);
      }
      (outputA ? ha : hb)[bo + i] = expected;
    }
    for (auto item : {std::make_pair(a, &ha), std::make_pair(b, &hb)}) {
      check(cudaMemcpy(actual.data(), item.first, extent * sizeof(Bits),
                       cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < extent; ++i)
        if (actual[i] != (*item.second)[i]) {
          std::cerr << "rank=" << rank << " op=" << int(op)
                    << " count=" << count << " alias=" << alias
                    << " generation=" << generation << " index=" << i
                    << " actual=" << uint64_t(actual[i])
                    << " expected=" << uint64_t((*item.second)[i]) << '\n';
          throw std::runtime_error("full-buffer/guard/input oracle mismatch");
        }
    }
  }
  // Queue repeated out-of-place calls without host completion to exercise
  // event chaining and reused credit counters across stream/graph boundaries.
  if (!alias) {
    runtime.enqueue(input, output, streams[0]);
    runtime.launchGraph(graph, streams[1]);
    runtime.enqueue(input, output, streams[0]);
    runtime.synchronize();
  }
  runtime.releaseGraph(graph);
  bool rejected = false;
  try {
    runtime.launchGraph(graph, streams[0]);
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("released graph accepted");
  check(cudaFree(a));
  check(cudaFree(b));
}

template <class Bits>
void run(int rank, int ranks, int device,
         std::shared_ptr<mscclpp::TcpBootstrap> control,
         ShardPlanOptions options, size_t capacity) {
  std::array<cudaStream_t, 2> streams;
  for (auto& stream : streams)
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int lifetime = 0; lifetime < 2; ++lifetime)
    for (size_t count :
         {size_t(1), size_t(257), capacity / (ranks * sizeof(Bits)) - 1})
      for (auto op : {Collective::AllReduce, Collective::AllGather,
                      Collective::ReduceScatter}) {
        Workload w{
            op, sizeof(Bits) == 4 ? ScalarType::Float32 : ScalarType::BFloat16,
            count * sizeof(Bits) * (op == Collective::AllReduce ? 1 : ranks),
            false, unsigned(sizeof(Bits))};
        PlannedDistributedCollectives runtime({}, rank, ranks, device, w,
                                              options);
        runtime.prepare(control);
        size_t network = 0, peers = 0, host = 0;
        std::set<int> nic;
        for (auto const& route : runtime.plan().plan.routes) {
          peers += route.transport == Transport::Peer;
          host += route.transport == Transport::Host;
          if (route.transport == Transport::Network) {
            ++network;
            nic.insert(route.sourceRail);
          }
        }
        if (auto requirement =
                std::getenv("UCCL_LITE_TEST_REQUIRED_TRANSPORTS")) {
          std::string required(requirement);
          if ((required.find("peer") != std::string::npos && !peers) ||
              (required.find("host") != std::string::npos && !host) ||
              (required.find("network") != std::string::npos && !network))
            throw std::runtime_error(
                "required mixed transport absent from executed plan");
        }
        if (!rank) {
          std::cout << "case lifetime=" << lifetime << " op=" << int(op)
                    << " count=" << count << " network_routes=" << network
                    << " peer_routes=" << peers << " host_routes=" << host
                    << " distinct_local_rails=" << nic.size() << std::endl;
        }
        for (bool alias : {false, true})
          exercise<Bits>(runtime, rank, ranks, count, op, alias,
                         options.reductionOrder == ReductionOrder::SourceOrder,
                         streams);
      }
  for (auto stream : streams) check(cudaStreamDestroy(stream));
}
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
    if (argc != 6)
      throw std::invalid_argument(
          "fp32|bf16 ring|tree|hierarchy strict|partial MAX_BYTES RAILS");
    std::string type = argv[1], algorithm = argv[2], order = argv[3];
    if ((type != "fp32" && type != "bf16") ||
        (algorithm != "ring" && algorithm != "tree" &&
         algorithm != "hierarchy" && algorithm != "network-first") ||
        (order != "strict" && order != "partial"))
      throw std::invalid_argument("invalid options");
    int visible;
    check(cudaGetDeviceCount(&visible));
    int device = visible == 1 ? 0 : localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    NetworkId id;
    if (!rank) id = PlannedDistributedCollectives::createUniqueId();
    MPI_Bcast(id.data(), id.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    auto control = std::make_shared<mscclpp::TcpBootstrap>(rank, ranks);
    control->initialize(id, 120);
    ShardPlanOptions options;
    options.algorithm = algorithm == "ring"   ? Algorithm::Ring
                        : algorithm == "tree" ? Algorithm::Tree
                                              : Algorithm::Hierarchical;
    options.reductionOrder = order == "strict" ? ReductionOrder::SourceOrder
                                               : ReductionOrder::Reassociate;
    options.chunkBytes = 4096;
    options.channels = 4;
    auto knob = [](char const* name, size_t fallback, size_t maximum) {
      auto text = std::getenv(name);
      if (!text) return fallback;
      size_t end = 0, value = std::stoull(text, &end, 0);
      if (end != std::strlen(text) || !value || value > maximum)
        throw std::invalid_argument("invalid distributed test launch quota");
      return value;
    };
    options.chunkBytes =
        knob("UCCL_LITE_TEST_CHUNK", options.chunkBytes, 1UL << 20);
    options.channels = knob("UCCL_LITE_TEST_CHANNELS", options.channels, 32);
    options.threads = knob("UCCL_LITE_TEST_THREADS", options.threads, 1024);
    options.networkRails = std::stoul(argv[5]);
    if (std::getenv("UCCL_LITE_TEST_HOST_BRIDGES")) {
      options.localStorage = ShardLocalStorage::Hybrid;
      struct Placement {
        char host[MPI_MAX_PROCESSOR_NAME]{};
        int numa = -1;
      } own;
      int length;
      MPI_Get_processor_name(own.host, &length);
      own.numa = collective::gpuNumaNode(device);
      std::vector<Placement> all(ranks);
      MPI_Allgather(&own, sizeof(own), MPI_BYTE, all.data(), sizeof(own),
                    MPI_BYTE, MPI_COMM_WORLD);
      options.peerMask.assign(size_t(ranks) * ranks, true);
      for (int a = 0; a < ranks; ++a)
        for (int b = 0; b < ranks; ++b)
          if (!std::strcmp(all[a].host, all[b].host) &&
              all[a].numa != all[b].numa)
            options.peerMask[a * ranks + b] = false;
    }
    if (algorithm == "network-first")
      options.hierarchyOrder = ShardHierarchyOrder::NetworkFirst;
    auto capacity = std::stoull(argv[4]);
    if (capacity < size_t(ranks) * 4096 || capacity > (1UL << 26))
      throw std::invalid_argument("invalid capacity");
    if (type == "fp32")
      run<uint32_t>(rank, ranks, device, control, options, capacity);
    else
      run<uint16_t>(rank, ranks, device, control, options, capacity);
    if (!rank)
      std::cout << "PASS: distributed shard " << type << ' ' << algorithm << ' '
                << order << " ranks=" << ranks
                << " rails=" << options.networkRails
                << "; full buffers/guards, aliases, tails, graph/eager, stream "
                   "chaining, two lifetimes\n";
  } catch (std::exception const& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Comm_free(&local);
  MPI_Finalize();
}
