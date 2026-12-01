#include "uccl_lite/bootstrap/control.hpp"
#include "uccl_lite/collectives/mapped_host_region.hpp"
#include "uccl_lite/collectives/planned_peer.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>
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
template <class Bits>
void exercise(PlannedPeerCollectives& runtime, int rank, int ranks,
              size_t count, Collective op, bool alias, bool strict,
              std::array<cudaStream_t, 2> streams) {
  size_t in = count * (op == Collective::ReduceScatter ? ranks : 1);
  size_t out = count * (op == Collective::AllGather ? ranks : 1);
  size_t extent = std::max(in, out) + 128;
  bool inputB = alias && op == Collective::AllGather,
       outputA = alias && op != Collective::AllGather;
  size_t guard = std::getenv("UCCL_LITE_TEST_VECTOR_ALIGN") ? 16 : 1;
  size_t ao = guard + (inputB ? size_t(rank) * count : 0),
         bo = guard + (alias && op == Collective::ReduceScatter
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
// A hand-derived cancellation case distinguishes an actual partial tree
// from a renamed source-ordered forwarder, including BF16 partial precision.
template <class Bits>
void numericalPolicies(int rank, std::vector<int> const& devices,
                       bootstrap::HostControl& control, NetworkId id,
                       std::array<cudaStream_t, 2> streams) {
  if (devices.size() != 4) return;
  Topology t;
  t.devices = devices;
  t.identity = "numerical-policy-path-fixture";
  if (std::getenv("UCCL_LITE_TEST_HOST_SHARDS") ||
      std::getenv("UCCL_LITE_TEST_HYBRID_SHARDS")) {
    t.mappedHost.assign(devices.size(), true);
    for (int device : devices)
      t.numaNodes.push_back(collective::gpuNumaNode(device));
  }
  t.peerAccess.assign(16, false);
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < 4; ++q)
      if (abs(r - q) == 1) {
        int access = 0;
        check(cudaDeviceCanAccessPeer(&access, devices[r], devices[q]));
        if (!access && !std::getenv("UCCL_LITE_TEST_HOST_SHARDS") &&
            !std::getenv("UCCL_LITE_TEST_HYBRID_SHARDS"))
          return;
        t.peerAccess[r * 4 + q] = true;
      }
  Bits *a, *b;
  check(cudaMalloc(&a, 3 * sizeof(Bits)));
  check(cudaMalloc(&b, 3 * sizeof(Bits)));
  for (auto order :
       {ReductionOrder::SourceOrder, ReductionOrder::Reassociate}) {
    ShardPlanOptions option;
    option.algorithm = Algorithm::Tree;
    if (std::getenv("UCCL_LITE_TEST_PEER_LL16"))
      option.protocol = Protocol::Packet;
    if (std::getenv("UCCL_LITE_TEST_HOST_SHARDS")) {
      option.protocol = Protocol::Packet;
      option.localStorage = ShardLocalStorage::MappedHost;
      // Preserve the original path-tree parenthesization over host links.
      option.algorithm = Algorithm::Hierarchical;
      option.levels = {{{0}, {1}, {2, 3}}, {{0}, {1, 2, 3}}, {{0, 1, 2, 3}}};
    }
    if (std::getenv("UCCL_LITE_TEST_HYBRID_SHARDS")) {
      option.localStorage = ShardLocalStorage::Hybrid;
      option.algorithm = Algorithm::Hierarchical;
      option.levels = {{{0}, {1}, {2, 3}}, {{0}, {1, 2, 3}}, {{0, 1, 2, 3}}};
    }
    if (std::getenv("UCCL_LITE_TEST_HOST_BULK"))
      option.protocol = Protocol::LoadStore;
    if (std::getenv("UCCL_LITE_TEST_COPY_ENGINE"))
      option.protocol = Protocol::BulkCopy;
    option.reductionOrder = order;
    option.channels = 1;
    Workload w{Collective::AllReduce,
               sizeof(Bits) == 4 ? ScalarType::Float32 : ScalarType::BFloat16,
               sizeof(Bits), false, unsigned(sizeof(Bits))};
    PlannedPeerCollectives peer(id, rank, devices,
                                compilePeerShardPlan(t, w, option));
    peer.prepare(control);
    auto graph = peer.prepareGraph(a + 1, b + 1);
    for (int replay = 0; replay < 2; ++replay) {
      float inputs[4] = {16777216.0f, 1.0f, -16777216.0f,
                         float(3 + 2 * replay)};
      std::array<Bits, 3> input{Bits(0x5a5a), encode<Bits>(inputs[rank]),
                                Bits(0x5a5a)};
      std::array<Bits, 3> output{Bits(0x5a5a), Bits(0x5a5a), Bits(0x5a5a)},
          actual;
      check(cudaMemcpy(a, input.data(), sizeof(input), cudaMemcpyHostToDevice));
      check(
          cudaMemcpy(b, output.data(), sizeof(output), cudaMemcpyHostToDevice));
      check(cudaDeviceSynchronize());
      if (replay)
        peer.launchGraph(graph, streams[1]);
      else
        peer.enqueue(a + 1, b + 1, streams[0]);
      peer.synchronize();
      output[1] = encode<Bits>(
          float((order == ReductionOrder::SourceOrder ? 3 : 4) + 2 * replay));
      check(
          cudaMemcpy(actual.data(), b, sizeof(actual), cudaMemcpyDeviceToHost));
      if (actual != output)
        throw std::runtime_error("explicit reduction-policy result mismatch");
      check(
          cudaMemcpy(actual.data(), a, sizeof(actual), cudaMemcpyDeviceToHost));
      if (actual != input)
        throw std::runtime_error("reduction-policy input/guard mutation");
    }
    peer.releaseGraph(graph);
  }
  check(cudaFree(a));
  check(cudaFree(b));
  if (!rank)
    std::cout << "PASS: explicit source-order 3/5 versus partial-tree 4/6; one "
                 "final dtype conversion, eager/graph\n";
}
template <class Bits>
void run(int rank, std::vector<int> devices, std::vector<NetworkId> const& ids,
         ShardPlanOptions options, std::string edges, size_t capacity) {
  int ranks = int(devices.size());
  check(cudaSetDevice(devices[rank]));
  Topology topology;
  topology.devices = devices;
  topology.identity = "planned-peer-device-check";
  if (options.localStorage != ShardLocalStorage::Device || edges == "numa") {
    for (int device : devices) {
      cudaDeviceProp prop{};
      check(cudaGetDeviceProperties(&prop, device));
      topology.mappedHost.push_back(prop.canMapHostMemory);
      topology.numaNodes.push_back(collective::gpuNumaNode(device));
    }
  }
  topology.peerAccess.resize(ranks * ranks);
  for (int r = 0; r < ranks; ++r)
    for (int q = 0; q < ranks; ++q) {
      int access = r == q;
      if (r != q)
        check(cudaDeviceCanAccessPeer(&access, devices[r], devices[q]));
      if (edges == "path" && abs(r - q) > 1) access = 0;
      if (edges == "star" && r && q && r != q) access = 0;
      if (edges == "none") access = r == q;
      if (edges == "numa" && topology.numaNodes[r] != topology.numaNodes[q])
        access = 0;
      topology.peerAccess[r * ranks + q] = access;
    }
  std::array<cudaStream_t, 2> streams;
  for (auto& stream : streams)
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  bootstrap::HostControl control("127.0.0.1", ids.front().data(),
                                 ids.front().size(), rank, ranks, 120000);
  for (int lifetime = 0; lifetime < 2; ++lifetime)
    for (size_t count : {size_t(1), size_t(257), size_t(4096),
                         capacity / (ranks * sizeof(Bits)) - 1})
      for (auto op : {Collective::AllReduce, Collective::AllGather,
                      Collective::ReduceScatter}) {
        Workload w{
            op, sizeof(Bits) == 4 ? ScalarType::Float32 : ScalarType::BFloat16,
            count * sizeof(Bits) * (op == Collective::AllReduce ? 1 : ranks),
            false, unsigned(sizeof(Bits))};
        if (!rank)
          std::cout << "case lifetime=" << lifetime << " op=" << int(op)
                    << " count=" << count << std::endl;
        auto candidate = compilePeerShardPlan(topology, w, options);
        if (auto requirement =
                std::getenv("UCCL_LITE_TEST_REQUIRED_TRANSPORTS")) {
          size_t peers = 0, hosted = 0;
          for (auto const& route : candidate.plan.routes) {
            peers += route.transport == Transport::Peer;
            hosted += route.transport == Transport::Host;
          }
          std::string required(requirement);
          if ((required.find("peer") != std::string::npos && !peers) ||
              (required.find("host") != std::string::npos && !hosted))
            throw std::runtime_error(
                "required mixed transport absent from executed plan");
          if (!rank)
            std::cout << "routes peer=" << peers << " host=" << hosted
                      << std::endl;
        }
        PlannedPeerCollectives runtime(ids.front(), rank, devices,
                                       std::move(candidate));
        cpu_set_t cpusBefore{}, cpusAfter{};
        std::array<unsigned long, 16> nodesBefore{}, nodesAfter{};
        int modeBefore = 0, modeAfter = 0;
        bool host = options.localStorage != ShardLocalStorage::Device;
        auto placement = [&](cpu_set_t& cpus, int& mode, auto& nodes) {
          if (sched_getaffinity(0, sizeof(cpus), &cpus) ||
              syscall(SYS_get_mempolicy, &mode, nodes.data(), sizeof(nodes) * 8,
                      nullptr, 0))
            throw std::runtime_error("cannot inspect caller placement");
        };
        if (host) placement(cpusBefore, modeBefore, nodesBefore);
        runtime.prepare(control);
        if (host) {
          placement(cpusAfter, modeAfter, nodesAfter);
          if (modeBefore != modeAfter || nodesBefore != nodesAfter ||
              std::memcmp(&cpusBefore, &cpusAfter, sizeof(cpusBefore)))
            throw std::runtime_error(
                "mapped preparation changed caller placement");
        }
        for (bool alias : {false, true})
          exercise<Bits>(runtime, rank, ranks, count, op, alias,
                         options.reductionOrder == ReductionOrder::SourceOrder,
                         streams);
      }
  numericalPolicies<Bits>(rank, devices, control, ids.front(), streams);
  for (auto stream : streams) check(cudaStreamDestroy(stream));
}
int main(int argc, char** argv) {
  try {
    bool worker = argc == 11 && std::string(argv[8]) == "--worker";
    if (argc != 8 && !worker)
      throw std::invalid_argument(
          "RANKS fp32|bf16 ring|tree|hierarchy strict|partial "
          "full|path|star|none|numa "
          "MAX_BYTES natural|permuted|devices=0,2,...");
    int ranks = std::stoi(argv[1]);
    std::string dtype = argv[2], algorithm = argv[3], reduction = argv[4],
                edges = argv[5], order = argv[7];
    size_t capacity = std::stoull(argv[6]);
    if (ranks < 1 || ranks > 32 || capacity < size_t(65536 * ranks) ||
        (dtype != "fp32" && dtype != "bf16") ||
        (reduction != "strict" && reduction != "partial") ||
        (algorithm != "ring" && algorithm != "tree" &&
         algorithm != "hierarchy") ||
        (edges != "full" && edges != "path" && edges != "star" &&
         edges != "none" && edges != "numa") ||
        (order != "natural" && order != "permuted" &&
         order.rfind("devices=", 0) != 0))
      throw std::invalid_argument("invalid checker arguments");
    std::vector<int> devices(ranks);
    std::iota(devices.begin(), devices.end(), 0);
    if (order == "permuted") std::reverse(devices.begin(), devices.end());
    if (order.rfind("devices=", 0) == 0) {
      devices.clear();
      std::istringstream mapping(order.substr(8));
      std::string item;
      while (std::getline(mapping, item, ','))
        devices.push_back(std::stoi(item));
      if (devices.size() != size_t(ranks))
        throw std::invalid_argument("device mapping size mismatch");
    }
    ShardPlanOptions options;
    options.algorithm = algorithm == "ring"   ? Algorithm::Ring
                        : algorithm == "tree" ? Algorithm::Tree
                                              : Algorithm::Hierarchical;
    options.reductionOrder = reduction == "strict"
                                 ? ReductionOrder::SourceOrder
                                 : ReductionOrder::Reassociate;
    if (std::getenv("UCCL_LITE_TEST_PEER_PULL"))
      options.transfer = PeerTransfer::Pull;
    if (std::getenv("UCCL_LITE_TEST_PEER_LL16"))
      options.protocol = Protocol::Packet;
    if (std::getenv("UCCL_LITE_TEST_HOST_SHARDS")) {
      options.protocol = Protocol::Packet;
      options.localStorage = ShardLocalStorage::MappedHost;
    }
    if (std::getenv("UCCL_LITE_TEST_HYBRID_SHARDS"))
      options.localStorage = ShardLocalStorage::Hybrid;
    if (std::getenv("UCCL_LITE_TEST_HOST_ACROSS_NUMA"))
      options.preferHostAcrossNuma = true;
    if (std::getenv("UCCL_LITE_TEST_HOST_BULK"))
      options.protocol = Protocol::LoadStore;
    if (std::getenv("UCCL_LITE_TEST_COPY_ENGINE"))
      options.protocol = Protocol::BulkCopy;
    options.chunkBytes = 1024;
    options.channels = 4;
    if (auto value = std::getenv("UCCL_LITE_TEST_CHUNK"))
      options.chunkBytes = std::stoull(value);
    if (auto value = std::getenv("UCCL_LITE_TEST_CHANNELS"))
      options.channels = std::stoul(value);
    if (auto value = std::getenv("UCCL_LITE_TEST_THREADS"))
      options.threads = std::stoul(value);
    options.rankOrder.resize(ranks);
    std::iota(options.rankOrder.begin(), options.rankOrder.end(), 0);
    if (order == "permuted")
      std::reverse(options.rankOrder.begin(), options.rankOrder.end());
    if (ranks == 4) options.groups = {{3, 1, 0}, {2}};
    std::vector<NetworkId> ids(1);
    if (worker) {
      int rank = std::stoi(argv[9]), descriptor = std::stoi(argv[10]);
      if (rank < 0 || rank >= ranks || descriptor < 0)
        throw std::invalid_argument("invalid worker arguments");
      size_t bytes = ids.size() * sizeof(NetworkId), offset = 0;
      while (offset < bytes) {
        auto received =
            read(descriptor, reinterpret_cast<char*>(ids.data()) + offset,
                 bytes - offset);
        if (received <= 0)
          throw std::runtime_error("worker bootstrap pipe closed");
        offset += size_t(received);
      }
      close(descriptor);
      if (dtype == "fp32")
        run<uint32_t>(rank, devices, ids, options, edges, capacity);
      else
        run<uint16_t>(rank, devices, ids, options, edges, capacity);
      return 0;
    }
    std::ifstream random("/dev/urandom", std::ios::binary);
    if (!random.read(reinterpret_cast<char*>(ids.data()),
                     ids.size() * sizeof(NetworkId)))
      throw std::runtime_error("control session entropy unavailable");
    std::vector<pid_t> children;
    for (int rank = 0; rank < ranks; ++rank) {
      int descriptors[2];
      if (pipe(descriptors)) throw std::runtime_error("worker pipe failed");
      size_t bytes = ids.size() * sizeof(NetworkId);
      if (write(descriptors[1], ids.data(), bytes) != ssize_t(bytes))
        throw std::runtime_error("worker bootstrap write failed");
      close(descriptors[1]);
      pid_t pid = fork();
      if (pid < 0) throw std::runtime_error("fork failed");
      if (!pid) {
        // Re-exec lets Compute Sanitizer attach independently to every CUDA
        // process. A parent-only zero-error summary does not validate children.
        auto index = std::to_string(rank), fd = std::to_string(descriptors[0]);
        execl(argv[0], argv[0], argv[1], argv[2], argv[3], argv[4], argv[5],
              argv[6], argv[7], "--worker", index.c_str(), fd.c_str(), nullptr);
        _exit(1);
      }
      close(descriptors[0]);
      children.push_back(pid);
    }
    int failed = 0;
    for (size_t i = 0; i < children.size(); ++i) {
      int status;
      if (wait(&status) < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
        failed = 1;
        for (auto child : children) kill(child, SIGTERM);
      }
    }
    if (failed) return 1;
    std::cout << "PASS planned peer: ranks=" << ranks << ' ' << dtype << ' '
              << algorithm << ' ' << reduction << ' ' << edges << ' ' << order
              << " capacity=" << capacity << " chunk=" << options.chunkBytes
              << " channels=" << options.channels
              << " threads=" << options.threads
              << " transfer=" << int(options.transfer)
              << " protocol=" << int(options.protocol)
              << " storage=" << int(options.localStorage)
              << "; full-buffer oracle, guards, input preservation, aliases, "
                 "tail chunks, eager/graph, stream chaining, two lifetimes\n";
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
