#include "uccl_lite/collectives/placement.hpp"
#include "uccl_lite/collectives/planned_distributed.hpp"
#include "uccl_lite/collectives/shard_device.cuh"
#include "uccl_lite/collectives/shard_host_buffers.hpp"
#include "uccl_lite/network_plan.hpp"
#include "uccl_lite/runtime/build_identity.hpp"
#include <mscclpp/core.hpp>
#include <mscclpp/env.hpp>
#include <mscclpp/utils.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <cuda_runtime.h>
#include <unistd.h>

namespace uccl_lite {
namespace {
using collective::ShardCreditWord;
using collective::ShardMailbox;
using collective::ShardNetworkFlow;
using collective::shard_device::execute;
using collective::shard_device::Program;
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
mscclpp::Transport ib(int rail) {
  if (rail < 0 || rail >= 8)
    throw std::invalid_argument("invalid shard RDMA rail");
  return mscclpp::Transport(int(mscclpp::Transport::IB0) + rail);
}
std::string uuid(cudaUUID_t const& value) {
  std::ostringstream out;
  for (unsigned char c : value.bytes)
    out << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
  return out.str();
}
uint64_t load(uint64_t const* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
void publish(uint64_t* p, uint64_t value) {
  __atomic_store_n(p, value, __ATOMIC_RELEASE);
}
struct alignas(128) Notification {
  ShardCreditWord ready, acknowledged, sendReady, sendAck;
};
struct Rail {
  int index = -1, port = -1;
  std::string name;
  std::map<std::string, double> transmit, receive;
};
struct Participant {
  int rank = -1, device = -1, pid = -1, numa = -1, sms = 0;
  int rdma = 0, ordering = 0, flush = 0, mapped = 0;
  uint32_t peers = 0;
  char host[64]{}, gpu[33]{};
};
std::string encodeHardware(Topology const& t) {
  std::ostringstream out;
  out << std::setprecision(17) << t.gpuNodes.at(0) << ' ' << t.hardware.size();
  for (auto const& n : t.hardware)
    out << ' ' << std::quoted(n.id) << ' ' << int(n.kind) << ' ' << n.numa
        << ' ' << n.memory.bandwidthGBs << ' ' << n.memory.latencyUs << ' '
        << int(n.memory.evidence);
  out << ' ' << t.links.size();
  for (auto const& e : t.links)
    out << ' ' << e.source << ' ' << e.destination << ' '
        << std::quoted(e.resource) << ' ' << e.performance.bandwidthGBs << ' '
        << e.performance.latencyUs << ' ' << int(e.performance.evidence) << ' '
        << e.numaDistance;
  return out.str();
}
void mergeHardware(Topology& target, std::vector<std::string> const& fragments,
                   std::vector<Participant> const& participants,
                   std::vector<int> const& hosts,
                   std::map<std::pair<int, int>, int>& groups) {
  std::map<std::string, size_t> nodes;
  std::set<std::tuple<size_t, size_t, std::string>> edges;
  for (size_t rank = 0; rank < fragments.size(); ++rank) {
    std::istringstream in(fragments[rank]);
    size_t gpu, count;
    if (!(in >> gpu >> count) || !count || count > 4096 || gpu >= count)
      throw std::invalid_argument("invalid hardware fragment");
    std::vector<size_t> indices(count);
    std::string prefix = std::string(participants[rank].host) + '/';
    for (size_t i = 0; i < count; ++i) {
      HardwareNode node;
      int kind, evidence;
      if (!(in >> std::quoted(node.id) >> kind >> node.numa >>
            node.memory.bandwidthGBs >> node.memory.latencyUs >> evidence))
        throw std::invalid_argument("invalid hardware node");
      node.id = prefix + node.id;
      node.kind = HardwareKind(kind);
      node.memory.evidence = Evidence(evidence);
      node.device = i == gpu ? int(rank) : -1;
      if (node.numa >= 0) {
        auto [g, inserted] = groups.emplace(
            std::make_pair(hosts[rank], node.numa), int(groups.size()));
        node.numa = g->second;
      }
      auto [it, inserted] = nodes.emplace(node.id, target.hardware.size());
      if (inserted) target.hardware.push_back(node);
      indices[i] = it->second;
    }
    target.gpuNodes.push_back(indices[gpu]);
    if (!(in >> count) || count > 16384)
      throw std::invalid_argument("invalid hardware edge count");
    for (size_t i = 0; i < count; ++i) {
      HardwareLink edge;
      int evidence;
      if (!(in >> edge.source >> edge.destination >>
            std::quoted(edge.resource) >> edge.performance.bandwidthGBs >>
            edge.performance.latencyUs >> evidence >> edge.numaDistance) ||
          edge.source >= indices.size() || edge.destination >= indices.size())
        throw std::invalid_argument("invalid hardware edge");
      edge.source = indices[edge.source];
      edge.destination = indices[edge.destination];
      edge.resource = prefix + edge.resource;
      edge.performance.evidence = Evidence(evidence);
      if (edges.emplace(edge.source, edge.destination, edge.resource).second)
        target.links.push_back(std::move(edge));
    }
  }
}
std::string encodeRails(std::vector<Rail> const& rails) {
  std::ostringstream out;
  out << std::setprecision(17) << rails.size();
  for (auto const& r : rails) {
    out << ' ' << r.index << ' ' << r.port << ' ' << std::quoted(r.name);
    for (auto const& resources : {r.transmit, r.receive}) {
      out << ' ' << resources.size();
      for (auto const& [name, rate] : resources)
        out << ' ' << std::quoted(name) << ' ' << rate;
    }
  }
  return out.str();
}
std::vector<Rail> decodeRails(std::string const& data) {
  std::istringstream in(data);
  size_t count;
  if (!(in >> count) || count > 8)
    throw std::invalid_argument("invalid rail metadata");
  std::vector<Rail> rails(count);
  for (auto& r : rails) {
    if (!(in >> r.index >> r.port >> std::quoted(r.name)))
      throw std::invalid_argument("invalid rail");
    for (auto* resources : {&r.transmit, &r.receive}) {
      size_t n;
      if (!(in >> n) || n > 256)
        throw std::invalid_argument("invalid rail resources");
      for (size_t j = 0; j < n; ++j) {
        std::string name;
        double rate;
        if (!(in >> std::quoted(name) >> rate) || !(rate > 0))
          throw std::invalid_argument("invalid rail bound");
        (*resources)[name] = rate;
      }
    }
  }
  return rails;
}
}  // namespace

class PlannedDistributedCollectives::Impl {
 public:
  NetworkId id;
  int rank, ranks, device;
  Workload workload;
  ShardPlanOptions options;
  ShardFabric fabric;
  ShardPlanCandidate candidate;
  std::shared_ptr<mscclpp::TcpBootstrap> control;
  std::unique_ptr<mscclpp::Communicator> comm;
  std::vector<Participant> participants;
  std::vector<std::vector<Rail>> rails;
  std::vector<int> peerDevices;
  char* arena = nullptr;
  char** remoteDevice = nullptr;
  std::vector<void*> imports;
  std::unique_ptr<collective::ShardHostBuffers> hostBuffers;
  size_t pitch = 0, stride = 0, arenaBytes = 0;
  ShardInstruction* instructions = nullptr;
  size_t* starts = nullptr;
  uint64_t *sent = nullptr, *received = nullptr;
  ShardMailbox *mailboxes = nullptr, *deviceMailboxes = nullptr;
  ShardCreditWord *abortWord = nullptr, *deviceAbort = nullptr;
  Notification* notifications = nullptr;
  ShardNetworkFlow* deviceFlows = nullptr;
  Program program{};
#ifdef FLASHINFER_ENABLE_PROFILER
  uint64_t* profiler = nullptr;
  size_t profilerEntries = 0, profileCalls = 0;
  bool profileWritten = false;
#endif
  cudaEvent_t done = nullptr;
  cudaStream_t last = nullptr;
  bool prepared = false, recorded = false;
  std::vector<cudaGraphExec_t> graphs;
  std::atomic<bool> stop{false}, failed{false}, workerReady{false};
  std::string error;
  std::thread worker;
  std::mutex wakeMutex;
  std::condition_variable wake;
  std::atomic<uint64_t> submitted{0}, completed{0};
  struct Registration {
    mscclpp::RegisteredMemory gpu, cpu;
  };
  std::map<int, Registration> registered;
  struct Link {
    int peer, localRail, remoteRail;
    mscclpp::Connection connection;
    mscclpp::RegisteredMemory gpu, cpu;
  };
  std::vector<Link> connections;
  using LinkKey = std::tuple<int, int, int>;
  std::map<LinkKey, size_t> connectionIds;
  struct Flow {
    int peer;
    unsigned channel;
    size_t connection;
    std::vector<size_t> bytes;
    uint64_t posted = 0, visible = 0, retired = 0, credited = 0;
  };
  std::vector<Flow> outgoing, incoming;

  Impl(NetworkId id, int rank, int ranks, int device, Workload w,
       ShardPlanOptions o)
      : id(id),
        rank(rank),
        ranks(ranks),
        device(device),
        workload(w),
        options(std::move(o)) {
    if (options.protocol != Protocol::LoadStore)
      throw std::invalid_argument(
          "distributed executor requires bulk protocol");
    if (rank < 0 || rank >= ranks || ranks < 1 || ranks > 32 || device < 0 ||
        !w.bytes || w.bytes > (1UL << 30) ||
        (w.dtype != ScalarType::Float32 && w.dtype != ScalarType::BFloat16))
      throw std::invalid_argument("invalid distributed shard context");
  }
  ~Impl() {
    if (!arena) return;
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (recorded) cudaEventSynchronize(done);
    if (prepared) {
      try {
        control->barrier();
      } catch (...) {
      }
    }
    stop.store(true);
    wake.notify_all();
    if (worker.joinable()) worker.join();
    for (auto g : graphs)
      if (g) cudaGraphExecDestroy(g);
    for (auto p : imports) cudaIpcCloseMemHandle(p);
    connections.clear();
    registered.clear();
    comm.reset();
    if (notifications) std::free(notifications);
    if (mailboxes) cudaFreeHost(mailboxes);
    if (abortWord) cudaFreeHost(abortWord);
    if (deviceFlows) cudaFree(deviceFlows);
    if (remoteDevice) cudaFree(remoteDevice);
    if (instructions) cudaFree(instructions);
    if (starts) cudaFree(starts);
    if (sent) cudaFree(sent);
    if (received) cudaFree(received);
#ifdef FLASHINFER_ENABLE_PROFILER
    if (profiler) cudaFree(profiler);
#endif
    cudaFree(arena);
    if (done) cudaEventDestroy(done);
    if (previous >= 0 && previous != device) cudaSetDevice(previous);
  }
  template <class T>
  std::vector<T> gather(T own) {
    std::vector<T> all(ranks);
    all[rank] = own;
    control->allGather(all.data(), sizeof(T));
    return all;
  }
  template <class F>
  void agreed(F action) {
    struct Status {
      char message[512]{};
    } own;
    try {
      action();
    } catch (std::exception const& e) {
      std::snprintf(own.message, sizeof(own.message), "%s", e.what());
    }
    for (auto const& r : gather(own))
      if (*r.message) throw std::runtime_error(r.message);
  }
  std::vector<std::string> strings(std::string const& own) {
    auto sizes = gather(own.size());
    size_t width = *std::max_element(sizes.begin(), sizes.end());
    if (!width || width > (1UL << 26))
      throw std::invalid_argument("invalid shard metadata extent");
    std::vector<char> data(width * ranks);
    std::memcpy(data.data() + rank * width, own.data(), own.size());
    control->allGather(data.data(), int(width));
    std::vector<std::string> result;
    for (int r = 0; r < ranks; ++r)
      result.emplace_back(data.data() + r * width, sizes[r]);
    return result;
  }
  size_t slot(int peer, unsigned channel) const {
    return size_t(peer) * options.channels + channel;
  }
  size_t inbox(int peer, unsigned channel) const {
    return options.channels * pitch + slot(peer, channel) * stride;
  }
  size_t outbox(int peer, unsigned channel) const {
    return options.channels * pitch +
           (size_t(ranks) * options.channels + slot(peer, channel)) * stride;
  }
  bool local(int peer) const {
    return !std::strcmp(participants[rank].host, participants[peer].host);
  }
  void discover() {
    Participant own;
    std::map<std::string, int> visible;
    Topology topology;
    agreed([&] {
      check(cudaSetDevice(device));
      cudaDeviceProp prop{};
      check(cudaGetDeviceProperties(&prop, device));
      own.rank = rank;
      own.device = device;
      own.pid = getpid();
      own.sms = prop.multiProcessorCount;
      own.mapped = prop.canMapHostMemory;
      std::string boot;
      std::ifstream("/proc/sys/kernel/random/boot_id") >> boot;
      if (boot.empty() || boot.size() >= sizeof(own.host))
        throw std::runtime_error("missing host identity");
      std::snprintf(own.host, sizeof(own.host), "%s", boot.c_str());
      std::snprintf(own.gpu, sizeof(own.gpu), "%s", uuid(prop.uuid).c_str());
      int count;
      check(cudaGetDeviceCount(&count));
      for (int d = 0; d < count; ++d) {
        check(cudaGetDeviceProperties(&prop, d));
        visible[uuid(prop.uuid)] = d;
      }
      topology = inspectTopology({device});
      own.numa = topology.numaNodes.at(0);
      check(cudaDeviceGetAttribute(&own.rdma, cudaDevAttrGPUDirectRDMASupported,
                                   device));
      check(cudaDeviceGetAttribute(
          &own.ordering, cudaDevAttrGPUDirectRDMAWritesOrdering, device));
      check(cudaDeviceGetAttribute(
          &own.flush, cudaDevAttrGPUDirectRDMAFlushWritesOptions, device));
      if (options.channels > unsigned(own.sms))
        throw std::invalid_argument("shard channel quota exceeds SM capacity");
      cudaFuncAttributes attributes{};
      if (workload.dtype == ScalarType::Float32)
        check(cudaFuncGetAttributes(&attributes, execute<float, uint32_t>));
      else
        check(cudaFuncGetAttributes(&attributes,
                                    execute<__nv_bfloat16, uint16_t>));
    });
    participants = gather(own);
    peerDevices.assign(ranks, -1);
    agreed([&] {
      for (int r = 0; r < ranks; ++r) {
        if (participants[r].rank != r)
          throw std::invalid_argument("participant rank mismatch");
        for (int q = 0; q < r; ++q)
          if (!std::strcmp(participants[r].host, participants[q].host) &&
              (!std::strcmp(participants[r].gpu, participants[q].gpu) ||
               participants[r].pid == participants[q].pid))
            throw std::invalid_argument("nonunique process/GPU ownership");
        if (!local(r)) continue;
        auto it = visible.find(participants[r].gpu);
        if (it == visible.end()) continue;
        peerDevices[r] = it->second;
        int access = 0;
        if (r != rank)
          check(cudaDeviceCanAccessPeer(&access, device, it->second));
        if (access) own.peers |= uint32_t(1) << r;
      }
    });
    participants = gather(own);
    std::vector<Rail> available;
    bool needsNetwork = false;
    for (int r = 0; r < ranks; ++r)
      if (r != rank && (!local(r) || !(own.peers & (uint32_t(1) << r)) ||
                        !(participants[r].peers & (uint32_t(1) << rank))))
        needsNetwork = true;
    agreed([&] {
      if (!needsNetwork) return;
      if (!own.rdma || (own.ordering < cudaGPUDirectRDMAWritesOrderingOwner &&
                        !(own.flush & cudaFlushGPUDirectRDMAWritesOptionHost)))
        return;
      auto configured = mscclpp::env()->hcaDevices;
      int count =
          configured.empty()
              ? mscclpp::getIBDeviceCount()
              : int(std::count(configured.begin(), configured.end(), ',')) + 1;
      std::vector<RailDevice> devices;
      for (int i = 0; i < std::min(8, count); ++i) {
        auto name = mscclpp::getIBDeviceName(ib(i));
        if (!name.empty()) devices.push_back({name, i});
      }
      auto candidates = networkRailCandidates(topology, devices, true).at(0);
      for (auto const& c : candidates)
        available.push_back({c.assignment.transportIndex, c.assignment.port,
                             c.assignment.nic, c.transmit, c.receive});
    });
    for (auto const& text : strings(encodeRails(available)))
      rails.push_back(decodeRails(text));
    auto identities = strings(topology.identity);
    auto hardware = strings(encodeHardware(topology));
    auto& t = fabric.topology;
    t.devices.resize(ranks);
    std::iota(t.devices.begin(), t.devices.end(), 0);
    t.peerAccess.assign(ranks * ranks, false);
    t.numaNodes.resize(ranks);
    t.mappedHost.resize(ranks);
    if (!options.peerMask.empty() &&
        options.peerMask.size() != size_t(ranks * ranks))
      throw std::invalid_argument("invalid fabric peer constraint");
    std::map<std::string, int> hosts;
    std::map<std::pair<int, int>, int> groups;
    std::ostringstream identity;
    identity << "shard-fabric-v1";
    for (int r = 0; r < ranks; ++r) {
      auto [h, inserted] =
          hosts.emplace(participants[r].host, int(hosts.size()));
      fabric.hosts.push_back(h->second);
      auto [g, unused] = groups.emplace(
          std::make_pair(h->second, participants[r].numa), int(groups.size()));
      t.numaNodes[r] = g->second;
      t.mappedHost[r] = participants[r].mapped;
      fabric.hostNumaNodes.push_back(participants[r].numa);
      identity << ';' << identities[r];
      for (int q = 0; q < ranks; ++q)
        t.peerAccess[r * ranks + q] =
            r == q ||
            (!std::strcmp(participants[r].host, participants[q].host) &&
             (participants[r].peers & (uint32_t(1) << q)) &&
             (participants[q].peers & (uint32_t(1) << r)) &&
             (options.peerMask.empty() || (options.peerMask[r * ranks + q] &&
                                           options.peerMask[q * ranks + r])));
    }
    mergeHardware(t, hardware, participants, fabric.hosts, groups);
    std::map<std::string, size_t> resources;
    auto bounds = [&](int rank, std::map<std::string, double> const& rates) {
      std::vector<std::string> names;
      for (auto const& [resource, rate] : rates) {
        auto physical = std::string(participants[rank].host) + '/' + resource;
        auto edge =
            std::find_if(t.links.begin(), t.links.end(),
                         [&](auto const& e) { return e.resource == physical; });
        if (edge != t.links.end()) {
          names.push_back(physical);
          continue;
        }
        std::string id =
            std::string(participants[rank].host) + "/bound/" + resource;
        if (!resources.count(id)) {
          resources[id] = t.hardware.size();
          t.hardware.push_back({id,
                                HardwareKind::PciBridge,
                                -1,
                                -1,
                                {rate, 0, Evidence::Advertised}});
        } else
          t.hardware[resources[id]].memory.bandwidthGBs =
              std::min(t.hardware[resources[id]].memory.bandwidthGBs, rate);
        names.push_back("memory:" + id);
      }
      return names;
    };
    for (int a = 0; a < ranks; ++a)
      for (int b = 0; b < ranks; ++b)
        if (a != b && !t.peerAccess[a * ranks + b]) {
          size_t n = std::min(
              {rails[a].size(), rails[b].size(), size_t(options.networkRails)});
          if (!n) continue;
          for (size_t i = 0; i < n; ++i) {
            auto const& from = rails[a][i];
            auto const& to = rails[b][i];
            auto cuts = bounds(a, from.transmit);
            auto rx = bounds(b, to.receive);
            cuts.insert(cuts.end(), rx.begin(), rx.end());
            std::string path = "network-path:" + std::to_string(a) + ":" +
                               std::to_string(from.index) + ">" +
                               std::to_string(b) + ":" +
                               std::to_string(to.index);
            t.paths.push_back(
                {t.gpuNodes[a], t.gpuNodes[b], PathKind::PeerWrite, path, {}});
            fabric.links.push_back({a, b, Transport::Network, from.index,
                                    to.index, std::move(cuts), path});
          }
        }
    t.identity = identity.str();
    agreed([&] { candidate = compileShardPlan(fabric, workload, options); });
    // Exact agreement includes every compiled instruction and selected rail.
    std::ostringstream signature;
    signature << candidate.plan.id << ':' << int(workload.dtype) << ':'
              << int(workload.collective) << ':' << workload.bytes;
    for (auto const& r : candidate.plan.routes)
      signature << '/' << r.source << ',' << r.destination << ',' << r.channel
                << ',' << int(r.transport) << ',' << r.sourceRail << ','
                << r.destinationRail;
    for (auto const& s : candidate.plan.instructions)
      signature << ';' << int(s.opcode) << ',' << s.rank << ',' << s.peer << ','
                << s.owner << ',' << s.channel << ',' << s.offset << ','
                << s.count << ',' << s.sources << ',' << s.buffer << ','
                << s.peerBuffer << ',' << s.stagingBuffer << ','
                << s.readyBuffer << ',' << s.creditBuffer << ',' << s.sequence
                << ',' << s.messages;
    for (auto const& b : candidate.plan.buffers)
      signature << ";b" << int(b.kind) << ',' << b.rank << ',' << b.peer << ','
                << b.channel << ',' << b.bytes << ',' << int(b.storage);
    for (auto const& peer : strings(signature.str()))
      if (peer != signature.str())
        throw std::invalid_argument("distributed shard program mismatch");
  }
  void workerLoop() {
    try {
      check(cudaSetDevice(device));
      std::vector<bool> pending(connections.size());
      std::vector<uint64_t> snapshots(incoming.size());
      workerReady.store(true, std::memory_order_release);
      while (!stop.load(std::memory_order_acquire) &&
             !load(&abortWord->value)) {
        {
          std::unique_lock<std::mutex> lock(wakeMutex);
          wake.wait(lock, [&] {
            return stop.load(std::memory_order_acquire) ||
                   submitted.load(std::memory_order_acquire) >
                       completed.load(std::memory_order_acquire);
          });
        }
        if (stop.load(std::memory_order_acquire)) break;
        auto epoch = submitted.load(std::memory_order_acquire);
        bool progress = false;
        std::fill(pending.begin(), pending.end(), false);
        for (auto& f : outgoing) {
          size_t at = slot(f.peer, f.channel);
          auto sequence = load(&mailboxes[at].request.value);
          if (sequence > f.posted) {
            if (sequence != f.posted + 1)
              throw std::runtime_error("RDMA send credit sequence jumped");
            auto& link = connections[f.connection];
            auto const& own = registered.at(link.localRail);
            link.connection.write(link.gpu, inbox(rank, f.channel), own.gpu,
                                  outbox(f.peer, f.channel),
                                  f.bytes[(sequence - 1) % f.bytes.size()]);
            publish(&notifications[at].sendReady.value, sequence);
            link.connection.write(
                link.cpu,
                slot(rank, f.channel) * sizeof(Notification) +
                    offsetof(Notification, ready),
                own.cpu,
                at * sizeof(Notification) + offsetof(Notification, sendReady),
                sizeof(uint64_t));
            f.posted = sequence;
            pending[f.connection] = true;
            progress = true;
          }
        }
        for (auto& f : incoming) {
          size_t at = slot(f.peer, f.channel);
          auto sequence = load(&mailboxes[at].retired.value);
          if (sequence > f.retired) {
            if (sequence != f.retired + 1)
              throw std::runtime_error("RDMA retirement sequence jumped");
            auto& link = connections[f.connection];
            auto const& own = registered.at(link.localRail);
            publish(&notifications[at].sendAck.value, sequence);
            link.connection.write(
                link.cpu,
                slot(rank, f.channel) * sizeof(Notification) +
                    offsetof(Notification, acknowledged),
                own.cpu,
                at * sizeof(Notification) + offsetof(Notification, sendAck),
                sizeof(uint64_t));
            f.retired = sequence;
            pending[f.connection] = true;
            progress = true;
          }
        }
        // Batch all channels posted on a connection; no rank-global rendezvous.
        for (size_t i = 0; i < pending.size(); ++i)
          if (pending[i]) connections[i].connection.flush(30000000);
        bool needFlush = false;
        for (size_t i = 0; i < incoming.size(); ++i) {
          auto const& f = incoming[i];
          snapshots[i] =
              load(&notifications[slot(f.peer, f.channel)].ready.value);
          needFlush |= snapshots[i] > f.visible;
        }
        if (needFlush &&
            participants[rank].ordering < cudaGPUDirectRDMAWritesOrderingOwner)
          check(cudaDeviceFlushGPUDirectRDMAWrites(
              cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
              cudaFlushGPUDirectRDMAWritesToOwner));
        for (size_t i = 0; i < incoming.size(); ++i) {
          auto& f = incoming[i];
          size_t at = slot(f.peer, f.channel);
          auto sequence = snapshots[i];
          if (sequence > f.visible) {
            if (sequence != f.visible + 1)
              throw std::runtime_error("RDMA receive sequence jumped");
            publish(&mailboxes[at].visible.value, sequence);
            f.visible = sequence;
            progress = true;
          }
        }
        for (auto& f : outgoing) {
          size_t at = slot(f.peer, f.channel);
          auto sequence = load(&notifications[at].acknowledged.value);
          if (sequence > f.credited) {
            if (sequence != f.credited + 1 || sequence > f.posted)
              throw std::runtime_error("RDMA returned credit invalid");
            publish(&mailboxes[at].credit.value, sequence);
            f.credited = sequence;
            progress = true;
          }
        }
        auto status = cudaEventQuery(done);
        if (status == cudaSuccess) {
          // Sample retirement after completion: the GPU's final ack can be
          // published between an earlier mailbox load and the event query.
          bool retired = true;
          for (auto const& f : outgoing)
            retired &=
                load(&mailboxes[slot(f.peer, f.channel)].request.value) ==
                f.credited;
          for (auto const& f : incoming)
            retired &=
                load(&mailboxes[slot(f.peer, f.channel)].retired.value) ==
                f.retired;
          if (retired) completed.store(epoch, std::memory_order_release);
        } else if (status != cudaErrorNotReady)
          check(status);
        if (!progress) std::this_thread::yield();
      }
    } catch (std::exception const& e) {
      error = e.what();
      failed.store(true, std::memory_order_release);
      publish(&abortWord->value, 1);
    }
  }
  void prepareTransport() {
    std::unique_ptr<collective::PlacementGuard> placement;
    agreed([&] { placement = std::make_unique<collective::PlacementGuard>(); });
    auto const& p = candidate.plan;
    pitch = (p.chunkBytes + 255) / 256 * 256;
    stride = pitch + 256;
    arenaBytes = options.channels * pitch +
                 size_t(2 * ranks) * options.channels * stride;
    std::set<int> ipcPeers;
    for (auto edge : p.peerEdges)
      if (edge.first == rank) ipcPeers.insert(edge.second);
    for (auto const& route : p.routes)
      if (route.transport == Transport::Network &&
          (route.source == rank || route.destination == rank)) {
        int peer = route.source == rank ? route.destination : route.source;
        int localRail =
            route.source == rank ? route.sourceRail : route.destinationRail;
        int remoteRail =
            route.source == rank ? route.destinationRail : route.sourceRail;
        LinkKey key{peer, localRail, remoteRail};
        if (!connectionIds.count(key)) {
          connectionIds[key] = connections.size();
          connections.push_back({peer, localRail, remoteRail, {}, {}, {}});
        }
      }
    agreed([&] {
      check(cudaMalloc(&arena, arenaBytes));
      check(cudaMemset(arena, 0, arenaBytes));
      check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
      check(cudaMalloc(&sent,
                       size_t(ranks) * options.channels * sizeof(uint64_t)));
      check(cudaMalloc(&received,
                       size_t(ranks) * options.channels * sizeof(uint64_t)));
      check(cudaMemset(sent, 0,
                       size_t(ranks) * options.channels * sizeof(uint64_t)));
      check(cudaMemset(received, 0,
                       size_t(ranks) * options.channels * sizeof(uint64_t)));
      if (!connections.empty()) {
        check(cudaHostAlloc(
            &mailboxes, size_t(ranks) * options.channels * sizeof(ShardMailbox),
            cudaHostAllocMapped));
        std::memset(mailboxes, 0,
                    size_t(ranks) * options.channels * sizeof(ShardMailbox));
        check(cudaHostGetDevicePointer(&deviceMailboxes, mailboxes, 0));
        void* host = nullptr;
        if (posix_memalign(
                &host, 4096,
                size_t(ranks) * options.channels * sizeof(Notification)))
          throw std::bad_alloc();
        notifications = static_cast<Notification*>(host);
        std::memset(notifications, 0,
                    size_t(ranks) * options.channels * sizeof(Notification));
      }
      if (std::any_of(p.routes.begin(), p.routes.end(), [](auto const& r) {
            return r.transport == Transport::Network;
          })) {
        check(cudaHostAlloc(&abortWord, sizeof(ShardCreditWord),
                            cudaHostAllocMapped));
        std::memset(abortWord, 0, sizeof(ShardCreditWord));
        check(cudaHostGetDevicePointer(&deviceAbort, abortWord, 0));
      }
    });
    cudaIpcMemHandle_t own{};
    agreed([&] {
      if (!ipcPeers.empty()) check(cudaIpcGetMemHandle(&own, arena));
    });
    auto handles = gather(own);
    std::vector<void*> hostAddresses(p.buffers.size(), nullptr);
    agreed([&] {
      std::vector<char*> addresses(ranks, nullptr);
      for (int peer : ipcPeers) {
        if (!local(peer) || peerDevices[peer] < 0)
          throw std::invalid_argument("invalid IPC route");
        void* pointer;
        check(cudaIpcOpenMemHandle(&pointer, handles[peer],
                                   cudaIpcMemLazyEnablePeerAccess));
        imports.push_back(pointer);
        addresses[peer] = static_cast<char*>(pointer);
      }
      check(cudaMalloc(&remoteDevice, addresses.size() * sizeof(char*)));
      check(cudaMemcpy(remoteDevice, addresses.data(),
                       addresses.size() * sizeof(char*),
                       cudaMemcpyHostToDevice));
      comm = std::make_unique<mscclpp::Communicator>(control);
      for (auto const& link : connections)
        if (!registered.count(link.localRail)) {
          auto& own = registered[link.localRail];
          own.gpu = comm->registerMemory(arena, arenaBytes, ib(link.localRail));
          own.cpu = comm->registerMemory(
              notifications,
              size_t(ranks) * options.channels * sizeof(Notification),
              ib(link.localRail));
        }
    });
    if (p.localStorage != ShardLocalStorage::Device) {
      hostBuffers = std::make_unique<collective::ShardHostBuffers>();
      hostBuffers->prepare(
          p, rank, [&](auto own) { return gather(own); },
          [&](auto action) { agreed(action); }, [&] { control->barrier(); });
      hostBuffers->addresses(p, hostAddresses);
    }
    agreed([&] {
      std::vector<std::shared_future<mscclpp::Connection>> pending;
      std::vector<std::shared_future<mscclpp::RegisteredMemory>> gpu, cpu;
      for (auto const& link : connections) {
        int railPair = rank < link.peer ? link.localRail * 8 + link.remoteRail
                                        : link.remoteRail * 8 + link.localRail;
        // No RDMA atomics or semaphore forwarding: only write() is used. CPU
        // notifications and explicit GPU visibility flushing are owned here.
        mscclpp::EndpointConfig config(
            ib(link.localRail),
            mscclpp::Device(mscclpp::DeviceType::GPU, device));
        config.ib.mode = mscclpp::EndpointConfig::Ib::Mode::Host;
        pending.push_back(comm->connect(config, link.peer, 2200 + railPair));
        comm->sendMemory(registered.at(link.localRail).gpu, link.peer,
                         2300 + railPair);
        comm->sendMemory(registered.at(link.localRail).cpu, link.peer,
                         2400 + railPair);
        gpu.push_back(comm->recvMemory(link.peer, 2300 + railPair));
        cpu.push_back(comm->recvMemory(link.peer, 2400 + railPair));
      }
      for (size_t i = 0; i < connections.size(); ++i) {
        connections[i].connection = pending[i].get();
        connections[i].gpu = gpu[i].get();
        connections[i].cpu = cpu[i].get();
      }
      auto status = cudaGetLastError();
      if (status != cudaSuccess && status != cudaErrorInvalidResourceHandle &&
          status != cudaErrorPeerAccessAlreadyEnabled)
        check(status);
    });
    agreed([&] {
      std::vector<ShardNetworkFlow> flows(size_t(ranks) * options.channels);
      for (auto const& route : p.routes)
        if (route.transport == Transport::Network) {
          bool sending = route.source == rank,
               receiving = route.destination == rank;
          if (!sending && !receiving) continue;
          int peer = sending ? route.destination : route.source;
          size_t index = connectionIds.at(
              {peer, sending ? route.sourceRail : route.destinationRail,
               sending ? route.destinationRail : route.sourceRail});
          Flow flow{peer, route.channel, index, {}};
          if (sending) {
            for (auto const& instruction : p.instructions)
              if (instruction.opcode == ShardOpcode::NetworkWrite &&
                  instruction.rank == rank && instruction.peer == peer &&
                  instruction.channel == route.channel)
                flow.bytes.push_back(instruction.count * sizeof(float));
            if (flow.bytes.empty())
              throw std::invalid_argument("network route without worker tasks");
            outgoing.push_back(std::move(flow));
          } else
            incoming.push_back(std::move(flow));
          auto at = slot(peer, route.channel);
          flows[at] = {deviceMailboxes + at, arena + inbox(peer, route.channel),
                       arena + outbox(peer, route.channel)};
        }
      for (auto const& s : p.instructions) {
        if (s.rank != rank || s.peer < 0 ||
            p.routes[s.route].transport != Transport::Host)
          continue;
        auto& flow = flows[slot(s.peer, s.channel)];
        auto* payload = static_cast<char*>(hostAddresses[s.peerBuffer]);
        if (s.opcode == ShardOpcode::Send || s.opcode == ShardOpcode::Drain)
          flow.outbox = payload;
        else
          flow.inbox = payload;
      }
      check(cudaMalloc(&deviceFlows, flows.size() * sizeof(ShardNetworkFlow)));
      check(cudaMemcpy(deviceFlows, flows.data(),
                       flows.size() * sizeof(ShardNetworkFlow),
                       cudaMemcpyHostToDevice));
      std::vector<size_t> begin;
      std::vector<ShardInstruction> commands;
      for (unsigned channel = 0; channel < options.channels; ++channel) {
        begin.push_back(commands.size());
        for (auto const& s : p.instructions)
          if (s.rank == rank && s.channel == channel &&
              s.opcode != ShardOpcode::NetworkWrite)
            commands.push_back(s);
      }
      begin.push_back(commands.size());
      check(cudaMalloc(&instructions, std::max(size_t(1), commands.size()) *
                                          sizeof(ShardInstruction)));
      if (!commands.empty())
        check(cudaMemcpy(instructions, commands.data(),
                         commands.size() * sizeof(ShardInstruction),
                         cudaMemcpyHostToDevice));
      check(cudaMalloc(&starts, begin.size() * sizeof(size_t)));
      check(cudaMemcpy(starts, begin.data(), begin.size() * sizeof(size_t),
                       cudaMemcpyHostToDevice));
      program = {instructions,
                 starts,
                 arena,
                 remoteDevice,
                 sent,
                 received,
                 p.chunkBytes,
                 stride,
                 workload.bytes / scalarBytes(workload.dtype) / ranks,
                 rank,
                 ranks,
                 p.channels,
                 workload.collective,
                 p.reductionOrder,
                 p.transfer};
      program.network = deviceFlows;
      program.abort = deviceAbort ? &deviceAbort->value : nullptr;
#ifdef FLASHINFER_ENABLE_PROFILER
      size_t maximum = 0;
      for (size_t i = 1; i < begin.size(); ++i)
        maximum = std::max(maximum, begin[i] - begin[i - 1]);
      profilerEntries = 1 + p.channels * (maximum * 6 + 4);
      check(cudaMalloc(&profiler, profilerEntries * sizeof(uint64_t)));
      check(cudaMemset(profiler, 0, profilerEntries * sizeof(uint64_t)));
      program.profiler_buffer = profiler;
#endif
      check(cudaDeviceSynchronize());
      placement->restore();
      if (!connections.empty()) worker = std::thread([this] { workerLoop(); });
    });
    agreed([&] {
      if (!connections.empty()) {
        while (!workerReady.load(std::memory_order_acquire) &&
               !failed.load(std::memory_order_acquire))
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        if (failed.load(std::memory_order_acquire))
          throw std::runtime_error(error);
      }
    });
    control->barrier();
    prepared = true;
  }
  void validate(void const* input, void* output) const {
    if (!prepared)
      throw std::logic_error("distributed shard executor not prepared");
    if (abortWord && load(&abortWord->value))
      throw std::runtime_error("distributed shard transport aborted");
    int current;
    check(cudaGetDevice(&current));
    size_t scalar = scalarBytes(workload.dtype), full = workload.bytes;
    size_t in =
        workload.collective == Collective::AllGather ? full / ranks : full;
    size_t out =
        workload.collective == Collective::ReduceScatter ? full / ranks : full;
    auto a = reinterpret_cast<uintptr_t>(input),
         b = reinterpret_cast<uintptr_t>(output);
    if (current != device || !a || !b || a % scalar || b % scalar)
      throw std::invalid_argument("distributed shard pointer/device mismatch");
    bool overlap = a <= b ? b - a < in : a - b < out;
    bool legal = workload.collective == Collective::AllGather
                     ? a == b + size_t(rank) * in
                 : workload.collective == Collective::ReduceScatter
                     ? b == a + size_t(rank) * out
                     : a == b;
    if (overlap && !legal)
      throw std::invalid_argument("distributed shard partial alias");
  }
  void chain(cudaStream_t stream) {
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::invalid_argument(
          "use owned distributed shard graph preparation");
    if (recorded && stream != last) check(cudaStreamWaitEvent(stream, done, 0));
  }
  void submit(void const* input, void* output, cudaStream_t stream) {
    if (workload.dtype == ScalarType::Float32)
      execute<float, uint32_t>
          <<<options.channels, options.threads, 0, stream>>>(
              program, static_cast<float const*>(input),
              static_cast<float*>(output));
    else
      execute<__nv_bfloat16, uint16_t>
          <<<options.channels, options.threads, 0, stream>>>(
              program, static_cast<__nv_bfloat16 const*>(input),
              static_cast<__nv_bfloat16*>(output));
    check(cudaGetLastError());
  }
  void record(cudaStream_t stream) {
    check(cudaEventRecord(done, stream));
    recorded = true;
    last = stream;
#ifdef FLASHINFER_ENABLE_PROFILER
    ++profileCalls;
#endif
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> lock(wakeMutex);
        submitted.fetch_add(1, std::memory_order_release);
      }
      wake.notify_one();
    }
  }
};
NetworkId PlannedDistributedCollectives::createUniqueId() {
  auto unique = mscclpp::TcpBootstrap::createUniqueId();
  NetworkId result;
  std::memcpy(result.data(), &unique, result.size());
  return result;
}
PlannedDistributedCollectives::PlannedDistributedCollectives(
    NetworkId id, int rank, int ranks, int device, Workload w,
    ShardPlanOptions o)
    : impl_(std::make_unique<Impl>(id, rank, ranks, device, w, std::move(o))) {}
PlannedDistributedCollectives::~PlannedDistributedCollectives() = default;
void PlannedDistributedCollectives::prepare() {
  auto& s = *impl_;
  auto control = std::make_shared<mscclpp::TcpBootstrap>(s.rank, s.ranks);
  control->initialize(s.id, 120);
  prepare(std::move(control));
}
void PlannedDistributedCollectives::inspect(
    std::shared_ptr<mscclpp::TcpBootstrap> control) {
  auto& s = *impl_;
  if (s.control || !control)
    throw std::logic_error("distributed shard prepare is single-use");
  if (control->getRank() != s.rank || control->getNranks() != s.ranks)
    throw std::invalid_argument(
        "distributed shard control participant mismatch");
  s.control = std::move(control);
  std::ostringstream parameters;
  parameters << int(s.workload.collective) << ':' << int(s.workload.dtype)
             << ':' << s.workload.bytes << ':' << int(s.options.algorithm)
             << ':' << int(s.options.reductionOrder) << ':'
             << s.options.chunkBytes << ':' << s.options.channels << ':'
             << s.options.threads << ':' << int(s.options.transfer) << ':'
             << s.options.networkRails << ':' << int(s.options.hierarchyOrder);
  for (int rank : s.options.rankOrder) parameters << '/' << rank;
  for (auto const& group : s.options.groups) {
    parameters << "/g";
    for (int rank : group) parameters << ':' << rank;
  }
  for (auto const& level : s.options.levels) {
    parameters << "/level";
    for (auto const& group : level) {
      parameters << ":g";
      for (int rank : group) parameters << ':' << rank;
    }
  }
  for (auto const& peer : s.strings(parameters.str()))
    if (peer != parameters.str())
      throw std::invalid_argument("distributed shard configuration mismatch");
  s.discover();
}
void PlannedDistributedCollectives::prepare(
    std::shared_ptr<mscclpp::TcpBootstrap> control) {
  auto& s = *impl_;
  if (!s.control) inspect(control);
  if (s.control != control || s.prepared ||
      s.candidate.plan.instructions.empty())
    throw std::logic_error("invalid distributed shard preparation state");
  s.prepareTransport();
}
void PlannedDistributedCollectives::enqueue(void const* input, void* output,
                                            cudaStream_t stream) {
  auto& s = *impl_;
  s.validate(input, output);
  s.chain(stream);
  s.submit(input, output, stream);
  s.record(stream);
}
void PlannedDistributedCollectives::synchronize() {
  auto& s = *impl_;
  if (!s.recorded) return;
  check(cudaEventSynchronize(s.done));
  while (s.worker.joinable() &&
         s.completed.load(std::memory_order_acquire) <
             s.submitted.load(std::memory_order_acquire) &&
         !s.failed.load(std::memory_order_acquire) &&
         !load(&s.abortWord->value))
    std::this_thread::yield();
  if (s.failed.load(std::memory_order_acquire))
    throw std::runtime_error(s.error);
  if (s.abortWord && load(&s.abortWord->value))
    throw std::runtime_error("distributed shard neighbor timed out");
#ifdef FLASHINFER_ENABLE_PROFILER
  // The fixed-variant benchmark has two warmups: record the first timed launch.
  // File I/O is diagnostic overhead; instrumented timings cannot admit a plan.
  if (!s.profileWritten && s.profileCalls == 3) {
    static size_t sequence = 0;
    std::vector<uint64_t> data(s.profilerEntries);
    check(cudaMemcpy(data.data(), s.profiler, data.size() * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost));
    auto const& p = s.candidate.plan;
    auto const& w = s.workload;
    std::string path = "build/planned-peer-validation/timeline-" +
                       std::to_string(int(p.transfer)) + "-" +
                       std::to_string(int(w.dtype)) + "-" +
                       std::to_string(int(w.collective)) + "-" +
                       std::to_string(w.bytes) + "-" + std::to_string(s.rank) +
                       "-" + std::to_string(getpid()) + "-" +
                       std::to_string(sequence++) + "-fabric.bin";
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<char const*>(data.data()),
               data.size() * sizeof(uint64_t));
    if (!file)
      throw std::runtime_error("cannot write distributed shard timeline");
    s.profileWritten = true;
  }
#endif
}
bool PlannedDistributedCollectives::idle() const {
  auto& s = *impl_;
  if (!s.recorded) return true;
  auto status = cudaEventQuery(s.done);
  if (status == cudaErrorNotReady) return false;
  check(status);
  return true;
}
size_t PlannedDistributedCollectives::prepareGraph(void const* input,
                                                   void* output) {
  auto& s = *impl_;
  if (!s.prepared) throw std::logic_error("distributed shard not prepared");
  s.agreed([&] {
    s.validate(input, output);
    if (!idle())
      throw std::invalid_argument("active distributed graph prepare");
  });
  for (auto index : s.gather(s.graphs.size()))
    if (index != s.graphs.size())
      throw std::invalid_argument("distributed graph index mismatch");
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  try {
    s.agreed([&] {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      s.submit(input, output, stream);
      check(cudaStreamEndCapture(stream, &graph));
      check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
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
  check(cudaStreamDestroy(stream));
  return s.graphs.size() - 1;
}
void PlannedDistributedCollectives::launchGraph(size_t graph,
                                                cudaStream_t stream) {
  auto& s = *impl_;
  if (graph >= s.graphs.size() || !s.graphs[graph])
    throw std::invalid_argument("invalid distributed graph");
  int current;
  check(cudaGetDevice(&current));
  if (current != s.device)
    throw std::invalid_argument("distributed graph device mismatch");
  if (s.abortWord && load(&s.abortWord->value))
    throw std::runtime_error("distributed transport aborted");
  s.chain(stream);
  check(cudaGraphLaunch(s.graphs[graph], stream));
  s.record(stream);
}
void PlannedDistributedCollectives::releaseGraph(size_t graph) {
  auto& s = *impl_;
  if (!s.prepared) throw std::logic_error("distributed graph not prepared");
  for (auto index : s.gather(graph))
    if (index != graph)
      throw std::invalid_argument("distributed graph release mismatch");
  s.agreed([&] {
    if (graph >= s.graphs.size() || !s.graphs[graph] || !idle())
      throw std::invalid_argument("invalid/active distributed graph");
  });
  check(cudaGraphExecDestroy(s.graphs[graph]));
  s.graphs[graph] = nullptr;
}
ShardFabric const& PlannedDistributedCollectives::fabric() const {
  return impl_->fabric;
}
ShardPlanCandidate const& PlannedDistributedCollectives::plan() const {
  return impl_->candidate;
}
}  // namespace uccl_lite
