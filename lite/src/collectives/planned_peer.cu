#include "uccl_lite/bootstrap/control.hpp"
#include "uccl_lite/collectives/device_primitives.cuh"
#include "uccl_lite/collectives/mapped_host_region.hpp"
#include "uccl_lite/collectives/planned_peer.hpp"
#include "uccl_lite/collectives/shard_copy.cuh"
#include "uccl_lite/collectives/shard_device.cuh"
#include "uccl_lite/collectives/shard_host_buffers.hpp"
#include "uccl_lite/collectives/shard_packet.cuh"
#include <mscclpp/core.hpp>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <unistd.h>
namespace uccl_lite {
namespace {
using collective::shard_device::execute;
using collective::shard_device::executePackets;
using collective::shard_device::Program;
#ifdef FLASHINFER_ENABLE_PROFILER
unsigned profileDumpSequence = 0;
#endif
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
std::string signature(ShardPlanCandidate const& c,
                      std::vector<int> const& devices) {
  std::ostringstream out;
  auto const& p = c.plan;
  out << p.id << ':' << int(c.workload.collective) << ':'
      << int(c.workload.dtype) << ':' << c.workload.bytes << ':' << p.channels
      << ':' << p.chunkBytes << ':' << p.threads << ':' << int(p.reductionOrder)
      << ':' << int(p.transfer) << ':' << int(p.protocol) << ':'
      << int(p.localStorage);
  for (int node : p.hostNumaNodes) out << ':' << node;
  for (int host : p.hosts) out << ':' << host;
  for (int d : devices) out << ':' << d;
  for (auto const& s : p.instructions) {
    out << ';' << int(s.opcode) << ',' << s.rank << ',' << s.peer << ','
        << s.owner << ',' << s.channel << ',' << s.offset << ',' << s.count
        << ',' << s.sources << ',' << s.sequence << ',' << s.messages << ','
        << s.buffer << ',' << s.peerBuffer << ',' << s.creditBuffer << ','
        << s.readyBuffer << ',' << s.stagingBuffer;
  }
  for (auto const& b : p.buffers)
    out << ";b" << int(b.kind) << ',' << b.rank << ',' << b.peer << ','
        << b.channel << ',' << b.bytes << ',' << int(b.storage);
  return out.str();
}
}  // namespace
class PlannedPeerCollectives::Impl {
 public:
  NetworkId id;
  int rank, device, ranks;
  std::vector<int> devices;
  ShardPlanCandidate candidate;
  Program program{};
  char* arena = nullptr;
  char** remote = nullptr;
  uint64_t *sent = nullptr, *received = nullptr;
  uint64_t* packetSent = nullptr;
  void** packetBuffers = nullptr;
  std::unique_ptr<collective::ShardHostBuffers> hostBuffers;
  collective::ShardNetworkFlow* localFlows = nullptr;
  bool deviceArena = true;
  char* copyScratch = nullptr;
  std::unique_ptr<collective::shard_copy::Graph> copies;
  ShardInstruction* instructions = nullptr;
  size_t* starts = nullptr;
  std::vector<void*> imports;
  std::vector<cudaGraphExec_t> graphs;
  std::shared_ptr<mscclpp::TcpBootstrap> control;
  bootstrap::HostControl* sharedControl = nullptr;
  cudaEvent_t done = nullptr;
  cudaStream_t last = nullptr;
  bool ready = false, recorded = false;
#ifdef FLASHINFER_ENABLE_PROFILER
  uint64_t* profiler = nullptr;
  size_t profilerEntries = 0;
  bool profileWritten = false;
#endif
  Impl(NetworkId id, int rank, std::vector<int> devices,
       ShardPlanCandidate candidate)
      : id(id),
        rank(rank),
        device(-1),
        ranks(int(devices.size())),
        devices(std::move(devices)),
        candidate(std::move(candidate)) {
    validateShardPlan(this->candidate);
    if (this->candidate.plan.transport == Transport::Network)
      throw std::invalid_argument(
          "local executor cannot execute network routes");
    if (rank < 0 || rank >= ranks ||
        size_t(ranks) != this->candidate.plan.rankOrder.size() ||
        std::set<int>(this->devices.begin(), this->devices.end()).size() !=
            size_t(ranks))
      throw std::invalid_argument("invalid planned peer participants");
    device = this->devices[rank];
    deviceArena =
        this->candidate.plan.localStorage != ShardLocalStorage::MappedHost ||
        this->candidate.plan.protocol == Protocol::LoadStore;
  }
  ~Impl() {
    if (!arena && !done) return;
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (recorded) cudaEventSynchronize(done);
    if (ready) {
      try {
        barrier();
      } catch (...) {
      }
    }
    for (auto g : graphs)
      if (g) cudaGraphExecDestroy(g);
    copies.reset();
    for (void* p : imports) cudaIpcCloseMemHandle(p);
    if (instructions) cudaFree(instructions);
    if (starts) cudaFree(starts);
    if (remote) cudaFree(remote);
    if (sent) cudaFree(sent);
    if (received) cudaFree(received);
    if (packetSent) cudaFree(packetSent);
    if (packetBuffers) cudaFree(packetBuffers);
    if (localFlows) cudaFree(localFlows);
    if (copyScratch) cudaFree(copyScratch);
#ifdef FLASHINFER_ENABLE_PROFILER
    if (profiler) cudaFree(profiler);
#endif
    if (arena && deviceArena) cudaFree(arena);
    if (done) cudaEventDestroy(done);
    if (previous >= 0 && previous != device) cudaSetDevice(previous);
  }
  void exchange(void const* own, void* output, size_t bytes) {
    if (!sharedControl) {
      std::memmove(static_cast<char*>(output) + rank * bytes, own, bytes);
      control->allGather(output, int(bytes));
      return;
    }
    // HostControl bounds each frame; large immutable program signatures use
    // several frames without opening another communicator.
    size_t width = std::min(bytes, (1UL << 20) / size_t(ranks));
    std::vector<char> block(width * ranks);
    for (size_t offset = 0; offset < bytes; offset += width) {
      size_t count = std::min(width, bytes - offset);
      sharedControl->allGather(static_cast<char const*>(own) + offset,
                               block.data(), count);
      for (int r = 0; r < ranks; ++r)
        std::memcpy(static_cast<char*>(output) + r * bytes + offset,
                    block.data() + r * count, count);
    }
  }
  template <class T>
  std::vector<T> gather(T own) {
    std::vector<T> values(ranks);
    exchange(&own, values.data(), sizeof(T));
    return values;
  }
  void barrier() {
    if (sharedControl)
      (void)gather(1);
    else
      control->barrier();
  }
  template <class F>
  void agreed(F f) {
    int success = 1;
    try {
      f();
    } catch (std::exception const& e) {
      std::fprintf(stderr, "planned peer rank %d: %s\n", rank, e.what());
      success = 0;
    }
    auto votes = gather(success);
    if (std::find(votes.begin(), votes.end(), 0) != votes.end())
      throw std::runtime_error("planned peer preparation failed collectively");
  }
  void validate(void const* input, void* output) const {
    if (!ready) throw std::logic_error("planned peer not prepared");
    int current;
    check(cudaGetDevice(&current));
    size_t scalar = scalarBytes(candidate.workload.dtype),
           full = candidate.workload.bytes;
    auto op = candidate.workload.collective;
    size_t in = op == Collective::AllGather ? full / ranks : full;
    size_t out = op == Collective::ReduceScatter ? full / ranks : full;
    uintptr_t a = reinterpret_cast<uintptr_t>(input),
              b = reinterpret_cast<uintptr_t>(output);
    if (current != device || !a || !b || a % scalar || b % scalar)
      throw std::invalid_argument("planned peer device/pointer mismatch");
    bool overlap = a <= b ? b - a < in : a - b < out;
    bool legal = op == Collective::AllGather       ? a == b + size_t(rank) * in
                 : op == Collective::ReduceScatter ? b == a + size_t(rank) * out
                                                   : a == b;
    if (overlap && !legal)
      throw std::invalid_argument("planned peer partial alias");
  }
  void chain(cudaStream_t stream) {
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::invalid_argument("use planned peer owned graph preparation");
    if (recorded && stream != last) check(cudaStreamWaitEvent(stream, done, 0));
  }
  void submit(void const* input, void* output, cudaStream_t stream) {
    auto const& p = candidate.plan;
    if (p.protocol == Protocol::BulkCopy) {
      copies->enqueue(input, output, stream);
      return;
    }
    if (p.protocol == Protocol::Packet) {
      if (candidate.workload.dtype == ScalarType::Float32)
        executePackets<float, uint32_t><<<p.channels, p.threads, 0, stream>>>(
            program, static_cast<float const*>(input),
            static_cast<float*>(output));
      else
        executePackets<__nv_bfloat16, uint16_t>
            <<<p.channels, p.threads, 0, stream>>>(
                program, static_cast<__nv_bfloat16 const*>(input),
                static_cast<__nv_bfloat16*>(output));
    } else {
      if (candidate.workload.dtype == ScalarType::Float32)
        execute<float, uint32_t><<<p.channels, p.threads, 0, stream>>>(
            program, static_cast<float const*>(input),
            static_cast<float*>(output));
      else
        execute<__nv_bfloat16, uint16_t><<<p.channels, p.threads, 0, stream>>>(
            program, static_cast<__nv_bfloat16 const*>(input),
            static_cast<__nv_bfloat16*>(output));
    }
    check(cudaGetLastError());
  }
  void record(cudaStream_t stream) {
    check(cudaEventRecord(done, stream));
    recorded = true;
    last = stream;
  }
};
NetworkId PlannedPeerCollectives::createUniqueId() {
  auto unique = mscclpp::TcpBootstrap::createUniqueId();
  NetworkId id;
  std::memcpy(id.data(), &unique, id.size());
  return id;
}
PlannedPeerCollectives::PlannedPeerCollectives(NetworkId id, int rank,
                                               std::vector<int> devices,
                                               ShardPlanCandidate candidate)
    : impl_(std::make_unique<Impl>(id, rank, std::move(devices),
                                   std::move(candidate))) {}
PlannedPeerCollectives::~PlannedPeerCollectives() = default;
void PlannedPeerCollectives::prepare() { prepareWithControl(nullptr); }
void PlannedPeerCollectives::prepare(bootstrap::HostControl& control) {
  prepareWithControl(&control);
}
void PlannedPeerCollectives::prepareWithControl(
    bootstrap::HostControl* control) {
  auto& s = *impl_;
  if (s.control || s.sharedControl)
    throw std::logic_error("planned peer prepare is single-use");
  if (control && (control->rank() != s.rank || control->ranks() != s.ranks))
    throw std::invalid_argument("planned peer control participant mismatch");
  s.sharedControl = control;
  if (!control) {
    s.control = std::make_shared<mscclpp::TcpBootstrap>(s.rank, s.ranks);
    s.control->initialize(s.id, 120);
  }
  struct Metadata {
    char boot[64]{};
    cudaUUID_t uuid{};
    int ok = 1;
  } own;
  std::unique_ptr<collective::PlacementGuard> placement;
  s.agreed([&] {
    bool host = std::any_of(
        s.candidate.plan.routes.begin(), s.candidate.plan.routes.end(),
        [&](auto const& route) {
          return route.transport == Transport::Host &&
                 (route.source == s.rank || route.destination == s.rank);
        });
    if (host) placement = std::make_unique<collective::PlacementGuard>();
    check(cudaSetDevice(s.device));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, s.device));
    own.uuid = prop.uuid;
    if (host && (!prop.canMapHostMemory ||
                 collective::gpuNumaNode(s.device) !=
                     s.candidate.plan.hostNumaNodes.at(s.rank)))
      throw std::invalid_argument(
          "mapped shard capability/NUMA placement changed");
    cudaFuncAttributes attributes{};
    if (s.candidate.plan.protocol == Protocol::BulkCopy) {
      if (s.candidate.workload.dtype == ScalarType::Float32)
        check(cudaFuncGetAttributes(
            &attributes, collective::shard_copy::step<float, uint32_t>));
      else
        check(cudaFuncGetAttributes(
            &attributes,
            collective::shard_copy::step<__nv_bfloat16, uint16_t>));
    } else if (s.candidate.workload.dtype == ScalarType::Float32)
      check(cudaFuncGetAttributes(&attributes,
                                  s.candidate.plan.protocol == Protocol::Packet
                                      ? executePackets<float, uint32_t>
                                      : execute<float, uint32_t>));
    else
      check(cudaFuncGetAttributes(&attributes,
                                  s.candidate.plan.protocol == Protocol::Packet
                                      ? executePackets<__nv_bfloat16, uint16_t>
                                      : execute<__nv_bfloat16, uint16_t>));
    if (s.candidate.plan.threads > unsigned(attributes.maxThreadsPerBlock))
      throw std::invalid_argument(
          "planned peer worker quota exceeds kernel capacity");
    if (s.candidate.plan.channels > unsigned(prop.multiProcessorCount))
      throw std::invalid_argument("persistent channels exceed GPU SM capacity");
    std::string boot;
    std::ifstream("/proc/sys/kernel/random/boot_id") >> boot;
    if (boot.empty() || boot.size() >= sizeof(own.boot))
      throw std::runtime_error("missing host identity");
    std::memcpy(own.boot, boot.c_str(), boot.size() + 1);
  });
  auto metadata = s.gather(own);
  std::set<int> neighbors;
  s.agreed([&] {
    for (int r = 0; r < s.ranks; ++r) {
      cudaDeviceProp prop{};
      check(cudaGetDeviceProperties(&prop, s.devices[r]));
      if (std::strcmp(own.boot, metadata[r].boot) ||
          std::memcmp(prop.uuid.bytes, metadata[r].uuid.bytes,
                      sizeof(prop.uuid.bytes)))
        throw std::invalid_argument(
            "planned peer host/CUDA visibility mismatch");
    }
    for (auto edge : s.candidate.plan.peerEdges)
      if (edge.first == s.rank) {
        int access;
        check(
            cudaDeviceCanAccessPeer(&access, s.device, s.devices[edge.second]));
        if (!access)
          throw std::invalid_argument("required planned peer edge unavailable");
        neighbors.insert(edge.second);
      }
  });
  auto key = signature(s.candidate, s.devices);
  for (auto size : s.gather(key.size()))
    if (size != key.size())
      throw std::invalid_argument("planned peer program size mismatch");
  if (key.size() > (1UL << 26))
    throw std::invalid_argument("planned peer program metadata too large");
  std::vector<char> keys(key.size() * s.ranks);
  std::memcpy(keys.data() + key.size() * s.rank, key.data(), key.size());
  s.exchange(key.data(), keys.data(), key.size());
  for (int r = 0; r < s.ranks; ++r)
    if (std::memcmp(keys.data() + r * key.size(), key.data(), key.size()))
      throw std::invalid_argument("planned peer program mismatch");
  auto const& p = s.candidate.plan;
  size_t pitch = (p.chunkBytes + 255) / 256 * 256;
  size_t stride = p.protocol == Protocol::Packet
                      ? shardPacketStorage(p.chunkBytes)
                      : pitch + 256;
  size_t arenaBytes =
      p.channels * pitch + size_t(s.ranks) * p.channels * stride;
  s.agreed([&] {
    check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    if (s.deviceArena) {
      check(cudaMalloc(&s.arena, arenaBytes));
      check(cudaMemset(s.arena, 0, arenaBytes));
    }
    if (p.protocol == Protocol::BulkCopy)
      check(cudaMalloc(&s.copyScratch,
                       p.channels * pitch * (s.deviceArena ? 1 : 2)));
    check(cudaMalloc(&s.sent, size_t(s.ranks) * p.channels * sizeof(uint64_t)));
    check(cudaMalloc(&s.received,
                     size_t(s.ranks) * p.channels * sizeof(uint64_t)));
    check(
        cudaMemset(s.sent, 0, size_t(s.ranks) * p.channels * sizeof(uint64_t)));
    check(cudaMemset(s.received, 0,
                     size_t(s.ranks) * p.channels * sizeof(uint64_t)));
    if (p.protocol == Protocol::Packet) {
      size_t bytes = size_t(s.ranks) * p.channels *
                     shardPacketCreditCount(p.chunkBytes) * sizeof(uint64_t);
      check(cudaMalloc(&s.packetSent, bytes));
      check(cudaMemset(s.packetSent, 0, bytes));
    }
  });
  cudaIpcMemHandle_t handle{};
  s.agreed([&] {
    if (!neighbors.empty()) check(cudaIpcGetMemHandle(&handle, s.arena));
  });
  auto handles = s.gather(handle);
  std::vector<void*> addresses(p.buffers.size(), nullptr),
      hostAddresses(p.buffers.size(), nullptr);
  if (p.localStorage != ShardLocalStorage::Device) {
    s.hostBuffers = std::make_unique<collective::ShardHostBuffers>();
    s.hostBuffers->prepare(
        p, s.rank, [&](auto own) { return s.gather(own); },
        [&](auto action) { s.agreed(action); }, [&] { s.barrier(); });
    s.hostBuffers->addresses(p, addresses, &hostAddresses);
    if (!s.deviceArena) s.arena = s.hostBuffers->ownAddress(s.rank);
  }
  s.agreed([&] {
    std::vector<char*> remote(s.ranks, nullptr);
    for (int peer : neighbors) {
      void* pointer;
      check(cudaIpcOpenMemHandle(&pointer, handles[peer],
                                 cudaIpcMemLazyEnablePeerAccess));
      s.imports.push_back(pointer);
      remote[peer] = static_cast<char*>(pointer);
    }
    if (p.protocol == Protocol::BulkCopy ||
        (p.protocol == Protocol::Packet && s.hostBuffers)) {
      for (size_t i = 0; i < p.buffers.size(); ++i) {
        auto const& b = p.buffers[i];
        if (p.protocol == Protocol::BulkCopy &&
            b.kind == PlanBuffer::Kind::Accumulator && b.rank == s.rank) {
          addresses[i] =
              (s.deviceArena ? s.arena : s.copyScratch) + b.channel * pitch;
        } else if (p.protocol == Protocol::BulkCopy &&
                   b.kind == PlanBuffer::Kind::ReceiveTemp &&
                   b.rank == s.rank) {
          addresses[i] = s.copyScratch + b.channel * pitch +
                         (s.deviceArena ? 0 : p.channels * pitch);
        } else if (b.storage == Transport::Peer &&
                   b.kind != PlanBuffer::Kind::Accumulator &&
                   b.kind != PlanBuffer::Kind::ReceiveTemp) {
          char* base = b.rank == s.rank ? s.arena : remote[b.rank];
          if (!base) continue;
          char* slot = base + p.channels * pitch +
                       (size_t(b.peer) * p.channels + b.channel) * stride;
          addresses[i] =
              b.kind == PlanBuffer::Kind::Ready ? slot + pitch
              : b.kind == PlanBuffer::Kind::Credit
                  ? slot + (p.protocol == Protocol::Packet
                                ? shardPacketDataStorage(p.chunkBytes)
                                : pitch + 128)
                  : slot;
        }
      }
    }
    if (p.protocol == Protocol::BulkCopy || s.hostBuffers) {
      check(cudaMalloc(&s.packetBuffers, addresses.size() * sizeof(void*)));
      check(cudaMemcpy(s.packetBuffers, addresses.data(),
                       addresses.size() * sizeof(void*),
                       cudaMemcpyHostToDevice));
    }
    check(cudaMalloc(&s.remote, remote.size() * sizeof(char*)));
    check(cudaMemcpy(s.remote, remote.data(), remote.size() * sizeof(char*),
                     cudaMemcpyHostToDevice));
    std::vector<size_t> starts;
    std::vector<ShardInstruction> instructions;
    for (unsigned lane = 0; lane < p.channels; ++lane) {
      starts.push_back(instructions.size());
      for (auto const& instruction : p.instructions)
        if (instruction.rank == s.rank && instruction.channel == lane)
          instructions.push_back(instruction);
    }
    starts.push_back(instructions.size());
    check(cudaMalloc(&s.instructions, std::max(size_t(1), instructions.size()) *
                                          sizeof(ShardInstruction)));
    if (!instructions.empty())
      check(cudaMemcpy(s.instructions, instructions.data(),
                       instructions.size() * sizeof(ShardInstruction),
                       cudaMemcpyHostToDevice));
    check(cudaMalloc(&s.starts, starts.size() * sizeof(size_t)));
    check(cudaMemcpy(s.starts, starts.data(), starts.size() * sizeof(size_t),
                     cudaMemcpyHostToDevice));
    s.program = {s.instructions,
                 s.starts,
                 s.arena,
                 s.remote,
                 s.sent,
                 s.received,
                 p.chunkBytes,
                 stride,
                 s.candidate.workload.bytes /
                     scalarBytes(s.candidate.workload.dtype) / s.ranks,
                 s.rank,
                 s.ranks,
                 p.channels,
                 s.candidate.workload.collective,
                 p.reductionOrder,
                 p.transfer};
    s.program.packetSent = s.packetSent;
    s.program.packetBuffers = s.packetBuffers;
    if (p.protocol == Protocol::LoadStore && s.hostBuffers) {
      std::vector<collective::ShardNetworkFlow> flows(size_t(s.ranks) *
                                                      p.channels);
      for (auto const& instruction : p.instructions) {
        if (instruction.rank != s.rank || instruction.peer < 0 ||
            p.routes[instruction.route].transport != Transport::Host)
          continue;
        auto& flow =
            flows[size_t(instruction.peer) * p.channels + instruction.channel];
        char* payload = static_cast<char*>(addresses[instruction.peerBuffer]);
        if (instruction.opcode == ShardOpcode::Send ||
            instruction.opcode == ShardOpcode::Drain)
          flow.outbox = payload;
        else
          flow.inbox = payload;
      }
      check(cudaMalloc(&s.localFlows,
                       flows.size() * sizeof(collective::ShardNetworkFlow)));
      check(cudaMemcpy(s.localFlows, flows.data(),
                       flows.size() * sizeof(collective::ShardNetworkFlow),
                       cudaMemcpyHostToDevice));
      s.program.network = s.localFlows;
    }
    if (p.protocol == Protocol::BulkCopy) {
      collective::shard_copy::initialize<<<32, 128>>>(
          s.instructions, instructions.size(), s.packetBuffers);
      check(cudaGetLastError());
      check(cudaDeviceSynchronize());
      s.copies = std::make_unique<collective::shard_copy::Graph>();
      s.copies->prepare(s.candidate, s.rank, addresses, hostAddresses);
    }
#ifdef FLASHINFER_ENABLE_PROFILER
    size_t maximum = 0;
    for (size_t i = 1; i < starts.size(); ++i)
      maximum = std::max(maximum, starts[i] - starts[i - 1]);
    size_t iterations =
        p.protocol == Protocol::Packet
            ? (shardPacketCount(p.chunkBytes) + p.threads - 1) / p.threads
            : 1;
    s.profilerEntries = 1 + p.channels * (maximum * 6 + 4) * iterations;
    check(cudaMalloc(&s.profiler, s.profilerEntries * sizeof(uint64_t)));
    check(cudaMemset(s.profiler, 0, s.profilerEntries * sizeof(uint64_t)));
    s.program.profiler_buffer = s.profiler;
#endif
    check(cudaDeviceSynchronize());
  });
  s.agreed([&] {
    if (placement) placement->restore();
  });
  s.barrier();
  s.ready = true;
}
void PlannedPeerCollectives::enqueue(void const* input, void* output,
                                     cudaStream_t stream) {
  auto& s = *impl_;
  s.validate(input, output);
  s.chain(stream);
  s.submit(input, output, stream);
  s.record(stream);
}
size_t PlannedPeerCollectives::prepareGraph(void const* input, void* output) {
  auto& s = *impl_;
  if (!s.ready) throw std::logic_error("planned peer not prepared");
  s.agreed([&] {
    s.validate(input, output);
    if (!idle()) throw std::logic_error("active planned peer graph prepare");
  });
  for (auto index : s.gather(s.graphs.size()))
    if (index != s.graphs.size())
      throw std::invalid_argument("planned peer graph handle mismatch");
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  try {
    s.agreed([&] {
      if (s.copies)
        graph = s.copies->bound(input, output);
      else {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        s.submit(input, output, stream);
        check(cudaStreamEndCapture(stream, &graph));
      }
      check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
      check(cudaGraphUpload(executable, nullptr));
      check(cudaDeviceSynchronize());
    });
    s.graphs.push_back(executable);
  } catch (...) {
    if (stream) {
      cudaStreamCaptureStatus state;
      if (cudaStreamIsCapturing(stream, &state) == cudaSuccess &&
          state != cudaStreamCaptureStatusNone)
        cudaStreamEndCapture(stream, &graph);
    }
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
    throw;
  }
  check(cudaGraphDestroy(graph));
  if (stream) check(cudaStreamDestroy(stream));
  return s.graphs.size() - 1;
}
void PlannedPeerCollectives::launchGraph(size_t handle, cudaStream_t stream) {
  auto& s = *impl_;
  if (!s.ready || handle >= s.graphs.size() || !s.graphs[handle])
    throw std::invalid_argument("invalid planned peer graph");
  int current;
  check(cudaGetDevice(&current));
  if (current != s.device)
    throw std::invalid_argument("planned peer graph device mismatch");
  s.chain(stream);
  check(cudaGraphLaunch(s.graphs[handle], stream));
  s.record(stream);
}
void PlannedPeerCollectives::releaseGraph(size_t handle) {
  auto& s = *impl_;
  if (!s.ready) throw std::logic_error("planned peer not prepared");
  for (auto index : s.gather(handle))
    if (index != handle) throw std::invalid_argument("graph release mismatch");
  s.agreed([&] {
    if (handle >= s.graphs.size() || !s.graphs[handle] || !idle())
      throw std::invalid_argument("invalid/active planned graph release");
  });
  check(cudaGraphExecDestroy(s.graphs[handle]));
  s.graphs[handle] = nullptr;
}
void PlannedPeerCollectives::synchronize() {
  auto& s = *impl_;
  if (s.recorded) check(cudaEventSynchronize(s.done));
#ifdef FLASHINFER_ENABLE_PROFILER
  if (s.recorded && !s.profileWritten &&
      s.candidate.workload.bytes > (1UL << 18)) {
    std::vector<uint64_t> data(s.profilerEntries);
    check(cudaMemcpy(data.data(), s.profiler, data.size() * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost));
    auto const& p = s.candidate.plan;
    auto const& w = s.candidate.workload;
    std::string path =
        "build/planned-peer-validation/timeline-" +
        std::to_string(int(p.transfer)) + "-" + std::to_string(int(w.dtype)) +
        "-" + std::to_string(int(w.collective)) + "-" +
        std::to_string(w.bytes) + "-" + std::to_string(s.rank) + "-" +
        std::to_string(getpid()) + "-" + std::to_string(profileDumpSequence++) +
        "-p" + std::to_string(int(p.protocol)) + ".bin";
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<char const*>(data.data()),
               data.size() * sizeof(uint64_t));
    if (!file) throw std::runtime_error("cannot write shard timeline");
    s.profileWritten = true;
  }
#endif
}
bool PlannedPeerCollectives::idle() const {
  auto& s = *impl_;
  if (!s.recorded) return true;
  auto result = cudaEventQuery(s.done);
  if (result == cudaErrorNotReady) return false;
  check(result);
  return true;
}
ShardPlanCandidate const& PlannedPeerCollectives::plan() const {
  return impl_->candidate;
}
}  // namespace uccl_lite
