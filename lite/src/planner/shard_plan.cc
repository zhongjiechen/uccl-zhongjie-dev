#include "uccl_lite/shard_plan.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace uccl_lite {
namespace {
constexpr size_t absent = size_t(-1);
using Key = std::tuple<int, int, unsigned>;
size_t bufferBytes(ShardExecutionPlan const& p, PlanBuffer::Kind kind) {
  if (p.protocol != Protocol::Packet &&
      (kind == PlanBuffer::Kind::Credit || kind == PlanBuffer::Kind::Ready))
    return 128;
  if (p.protocol != Protocol::Packet || kind == PlanBuffer::Kind::Accumulator)
    return p.chunkBytes;
  return kind == PlanBuffer::Kind::Credit
             ? shardPacketCreditStorage(p.chunkBytes)
             : shardPacketDataStorage(p.chunkBytes);
}
std::vector<ResourceDemand> mappedHostDemands(Topology const& t, int gpu,
                                              int numa, size_t bytes,
                                              bool write,
                                              bool copyEngine = false) {
  std::vector<ResourceDemand> demands;
  size_t host = t.hardware.size();
  for (size_t i = 0; i < t.hardware.size(); ++i)
    if (t.hardware[i].kind == HardwareKind::Numa && t.hardware[i].numa == numa)
      host = i;
  std::string hostName =
      host < t.hardware.size() ? t.hardware[host].id : "missing:numa-memory";
  demands.push_back({"memory:" + hostName, bytes});
  // CUDA copy-engine/CPU memcpy samples do not calibrate SM mapped accesses.
  // Keep the operational rate unknown while retaining all shared cuts.
  demands.push_back({std::string(copyEngine ? "missing:copy-engine-host-"
                                            : "missing:mapped-host-") +
                         (write ? "write:" : "read:") + std::to_string(gpu) +
                         ":" + hostName,
                     bytes});
  if (t.gpuNodes.size() != t.devices.size() || host == t.hardware.size())
    return demands;
  size_t device = t.gpuNodes[gpu];
  if (device >= t.hardware.size()) return demands;
  size_t start = write ? device : host, end = write ? host : device;
  std::vector<size_t> previous(t.hardware.size(), t.links.size());
  std::vector<bool> seen(t.hardware.size());
  std::queue<size_t> queue;
  queue.push(start);
  seen[start] = true;
  while (!queue.empty() && !seen[end]) {
    size_t node = queue.front();
    queue.pop();
    for (size_t i = 0; i < t.links.size(); ++i) {
      auto const& link = t.links[i];
      if (link.source != node || link.destination >= seen.size() ||
          seen[link.destination])
        continue;
      auto kind = t.hardware[link.destination].kind;
      if (link.destination != end &&
          (kind == HardwareKind::Gpu || kind == HardwareKind::Nic))
        continue;
      previous[link.destination] = i;
      seen[link.destination] = true;
      queue.push(link.destination);
    }
  }
  if (seen[end])
    for (size_t node = end; node != start;) {
      auto const& link = t.links[previous[node]];
      demands.push_back({link.resource, bytes, true});
      node = link.source;
    }
  return demands;
}
class Compiler {
 public:
  Topology const& topology;
  Workload const& workload;
  ShardPlanOptions options;
  ShardPlanCandidate result;
  ShardExecutionPlan& plan;
  int ranks;
  std::vector<std::vector<int>> adjacency;
  std::map<std::tuple<int, int, unsigned, PlanBuffer::Kind, Transport>, size_t>
      buffers;
  std::map<Key, size_t> previous, consumed, routeIds;
  std::vector<ShardLink> const* links = nullptr;
  std::vector<uint64_t> masks;
  std::vector<int> localEdges;
  unsigned channel = 0;
  int owner = 0;
  size_t offset = 0, count = 0;

  Compiler(Topology const& t, Workload const& w, ShardPlanOptions const& o,
           std::vector<ShardLink> const* fabricLinks = nullptr,
           std::vector<int> const* hosts = nullptr,
           std::vector<int> const* hostNuma = nullptr)
      : topology(t),
        workload(w),
        options(o),
        plan(result.plan),
        ranks(int(t.devices.size())),
        adjacency(ranks),
        masks(ranks),
        localEdges(size_t(ranks) * ranks, -1) {
    links = fabricLinks;
    if (ranks < 1 || ranks > 32 ||
        t.peerAccess.size() != size_t(ranks * ranks) ||
        (w.dtype != ScalarType::Float32 && w.dtype != ScalarType::BFloat16) ||
        !w.bytes || w.bytes > (1UL << 30) || w.bytes % scalarBytes(w.dtype) ||
        (w.collective != Collective::AllReduce &&
         (w.bytes / scalarBytes(w.dtype)) % ranks) ||
        !o.channels || o.channels > 32 || !o.chunkBytes ||
        o.chunkBytes > (1UL << 20) || o.chunkBytes % sizeof(float) ||
        (o.threads != 128 && o.threads != 256 && o.threads != 512) ||
        (o.algorithm != Algorithm::Ring && o.algorithm != Algorithm::Tree &&
         o.algorithm != Algorithm::Hierarchical))
      throw std::invalid_argument("invalid peer shard configuration");
    if (o.localStorage != ShardLocalStorage::Device &&
        o.localStorage != ShardLocalStorage::MappedHost &&
        o.localStorage != ShardLocalStorage::Hybrid)
      throw std::invalid_argument("invalid local shard storage");
    if (!o.peerMask.empty() && o.peerMask.size() != size_t(ranks * ranks))
      throw std::invalid_argument("invalid shard peer constraint");
    plan.localStorage = o.localStorage;
    if (links && o.localStorage != ShardLocalStorage::Device &&
        (!hosts || hosts->size() != size_t(ranks)))
      throw std::invalid_argument("mapped fabric requires host identities");
    plan.hosts = hosts && !hosts->empty() ? *hosts : std::vector<int>(ranks, 0);
    if (plan.hosts.size() != size_t(ranks))
      throw std::invalid_argument("invalid shard host partition");
    plan.hostNumaNodes =
        hostNuma && hostNuma->size() == size_t(ranks) ? *hostNuma : t.numaNodes;
    if (plan.hostNumaNodes.size() != size_t(ranks))
      plan.hostNumaNodes.assign(ranks, -1);
    result.workload = w;
    result.topologyIdentity = t.identity;
    result.capability.collectives = {Collective::AllReduce,
                                     Collective::AllGather,
                                     Collective::ReduceScatter};
    result.capability.dtypes = {ScalarType::Float32, ScalarType::BFloat16};
    result.capability.minRanks = 1;
    result.capability.maxRanks = 32;
    result.capability.maxBytes = 1UL << 30;
    result.capability.alignment = scalarBytes(w.dtype);
    result.capability.inPlace = result.capability.capture = true;
    plan.algorithm = o.algorithm;
    plan.transport = Transport::Peer;
    if (o.protocol != Protocol::LoadStore && o.protocol != Protocol::Packet &&
        o.protocol != Protocol::BulkCopy)
      throw std::invalid_argument("unsupported shard protocol");
    if (o.protocol == Protocol::Packet && links &&
        std::any_of(links->begin(), links->end(), [](auto const& link) {
          return link.transport == Transport::Network;
        }))
      throw std::invalid_argument(
          "packet shader currently requires CUDA peer paths");
    plan.protocol = o.protocol;
    plan.reductionOrder = o.reductionOrder;
    plan.channels = o.channels;
    plan.threads = o.threads;
    plan.transfer = o.transfer;
    plan.chunkBytes = o.chunkBytes;
    plan.rankOrder = o.rankOrder;
    if (plan.rankOrder.empty()) {
      plan.rankOrder.resize(ranks);
      std::iota(plan.rankOrder.begin(), plan.rankOrder.end(), 0);
      if (t.numaNodes.size() == size_t(ranks))
        std::stable_sort(
            plan.rankOrder.begin(), plan.rankOrder.end(),
            [&](int a, int b) { return t.numaNodes[a] < t.numaNodes[b]; });
    }
    auto sorted = plan.rankOrder;
    std::sort(sorted.begin(), sorted.end());
    for (int r = 0; r < ranks; ++r)
      if (sorted.size() != size_t(ranks) || sorted[r] != r)
        throw std::invalid_argument("shard rank order is not a permutation");
    plan.groups = o.groups;
    plan.levels = o.levels;
    if (plan.groups.empty()) {
      std::map<int, std::vector<int>> groups;
      for (int r : plan.rankOrder)
        groups[t.numaNodes.size() == size_t(ranks) ? t.numaNodes[r] : 0]
            .push_back(r);
      for (auto const& entry : groups) plan.groups.push_back(entry.second);
    }
    sorted.clear();
    for (auto const& group : plan.groups) {
      if (group.empty()) throw std::invalid_argument("empty shard group");
      sorted.insert(sorted.end(), group.begin(), group.end());
    }
    std::sort(sorted.begin(), sorted.end());
    for (int r = 0; r < ranks; ++r)
      if (sorted.size() != size_t(ranks) || sorted[r] != r)
        throw std::invalid_argument("shard groups are not a partition");
    for (int r = 0; r < ranks; ++r)
      for (int q : plan.rankOrder) {
        if (r == q || plan.hosts[r] != plan.hosts[q]) continue;
        bool peer = t.peerAccess[r * ranks + q] &&
                    t.peerAccess[q * ranks + r] &&
                    (o.peerMask.empty() ||
                     (o.peerMask[r * ranks + q] && o.peerMask[q * ranks + r]));
        bool mapped = o.localStorage != ShardLocalStorage::Device &&
                      t.mappedHost.size() == size_t(ranks) && t.mappedHost[r] &&
                      t.mappedHost[q] && plan.hostNumaNodes[r] >= 0 &&
                      plan.hostNumaNodes[q] >= 0;
        bool prefer = o.localStorage == ShardLocalStorage::MappedHost ||
                      (o.preferHostAcrossNuma &&
                       plan.hostNumaNodes[r] != plan.hostNumaNodes[q]);
        int transport =
            mapped && (prefer || !peer) ? int(Transport::Host)
            : peer && o.localStorage != ShardLocalStorage::MappedHost
                ? int(Transport::Peer)
                : -1;
        if (transport >= 0) {
          localEdges[r * ranks + q] = transport;
          adjacency[r].push_back(q);
        }
      }
    if (links)
      for (auto const& link : *links) {
        if (link.source < 0 || link.destination < 0 || link.source >= ranks ||
            link.destination >= ranks || link.source == link.destination)
          throw std::invalid_argument("invalid fabric link");
        if (link.transport == Transport::Host &&
            (o.localStorage == ShardLocalStorage::Device ||
             plan.hosts[link.source] != plan.hosts[link.destination] ||
             t.mappedHost.size() != size_t(ranks) ||
             !t.mappedHost[link.source] || !t.mappedHost[link.destination]))
          throw std::invalid_argument("unavailable host fabric link");
        auto& adjacent = adjacency[link.source];
        if (std::find(adjacent.begin(), adjacent.end(), link.destination) ==
            adjacent.end())
          adjacent.push_back(link.destination);
      }
    for (int r = 1; r < ranks; ++r) {
      route(0, r);
      route(r, 0);
    }
    if (!o.networkRails || o.networkRails > 8)
      throw std::invalid_argument("invalid rail stripe count");
    plan.id = "peer-shards-v3/" + std::to_string(int(o.algorithm)) + "/" +
              std::to_string(int(o.reductionOrder)) + "/" +
              std::to_string(o.chunkBytes) + "/" + std::to_string(o.channels) +
              "/" + std::to_string(o.threads);
    if (links) {
      plan.id = "fabric-" + plan.id;
      plan.transport = Transport::Network;
      plan.id += "/rails" + std::to_string(o.networkRails);
    }
    plan.id += o.protocol == Protocol::Packet     ? "/ll16-warp-credit"
               : o.protocol == Protocol::BulkCopy ? "/copy-engine"
                                                  : "/bulk";
    plan.id += o.transfer == PeerTransfer::Pull ? "/pull" : "/push";
    for (auto const& group : plan.groups) {
      plan.id += "/g";
      for (int r : group) plan.id += ":" + std::to_string(r);
    }
    for (int r : plan.rankOrder) plan.id += "/r" + std::to_string(r);
    for (auto const& level : plan.levels) {
      std::vector<int> members;
      plan.id += "/level";
      for (auto const& group : level) {
        if (group.empty()) throw std::invalid_argument("empty hierarchy group");
        plan.id += ":g";
        for (int r : group) {
          members.push_back(r);
          plan.id += ":" + std::to_string(r);
        }
      }
      std::sort(members.begin(), members.end());
      if (members.size() != size_t(ranks))
        throw std::invalid_argument("incomplete hierarchy partition");
      for (int r = 0; r < ranks; ++r)
        if (members[r] != r)
          throw std::invalid_argument("invalid hierarchy partition");
    }
  }
  std::vector<int> route(int source, int destination) const {
    std::vector<int> parent(ranks, -1);
    std::queue<int> queue;
    queue.push(source);
    parent[source] = source;
    while (!queue.empty() && parent[destination] == -1) {
      int r = queue.front();
      queue.pop();
      for (int q : adjacency[r])
        if (parent[q] == -1) {
          parent[q] = r;
          queue.push(q);
        }
    }
    if (parent[destination] == -1)
      throw std::invalid_argument("disconnected peer shard topology");
    std::vector<int> path{destination};
    while (path.back() != source) path.push_back(parent[path.back()]);
    std::reverse(path.begin(), path.end());
    return path;
  }
  size_t buffer(int rank, int peer, PlanBuffer::Kind kind,
                Transport storage = Transport::Peer) {
    auto key = std::make_tuple(rank, peer, channel, kind, storage);
    auto it = buffers.find(key);
    if (it != buffers.end()) return it->second;
    size_t id = plan.buffers.size();
    plan.buffers.push_back({kind, rank, peer, channel, bufferBytes(plan, kind),
                            absent, 0, storage});
    buffers[key] = id;
    return id;
  }
  int modelNuma(int rank) const {
    return topology.numaNodes.size() == size_t(ranks)
               ? topology.numaNodes[rank]
               : plan.hostNumaNodes[rank];
  }
  size_t emit(ShardOpcode opcode, int rank, int peer = -1,
              std::vector<size_t> dependencies = {}) {
    size_t id = plan.tasks.size();
    auto key = Key{rank, -1, channel};
    auto it = previous.find(key);
    if (it != previous.end()) dependencies.push_back(it->second);
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(std::unique(dependencies.begin(), dependencies.end()),
                       dependencies.end());
    PlanTask task;
    task.id = "shard:" + std::to_string(id);
    task.dependencies = std::move(dependencies);
    task.overheadUs =
        0;  // Device instruction work; launch is measured separately.
    ShardInstruction instruction = {
        opcode, rank,        peer,
        owner,  channel,     offset,
        count,  masks[rank], buffer(rank, -1, PlanBuffer::Kind::Accumulator),
        0};
    bool network = false, hostMemory = false;
    if (peer >= 0) {
      bool sending = opcode == ShardOpcode::Send ||
                     opcode == ShardOpcode::Drain ||
                     opcode == ShardOpcode::NetworkWrite;
      int source = sending ? rank : peer, destination = sending ? peer : rank;
      Key linkKey{source, destination, channel};
      if (!routeIds.count(linkKey)) {
        std::vector<ShardLink> paths;
        if (links && localEdges[source * ranks + destination] < 0)
          for (auto const& link : *links)
            if (link.source == source && link.destination == destination)
              paths.push_back(link);
        ShardRoute route;
        route.source = source;
        route.destination = destination;
        route.channel = channel;
        if (localEdges[source * ranks + destination] >= 0)
          route.transport = Transport(localEdges[source * ranks + destination]);
        if (!paths.empty()) {
          auto const& selected =
              paths[channel %
                    std::min<size_t>(paths.size(), options.networkRails)];
          route.transport = selected.transport;
          route.sourceRail = selected.sourceRail;
          route.destinationRail = selected.destinationRail;
          route.bounds = selected.bounds;
          route.operationResource = selected.operationResource;
        }
        routeIds[linkKey] = plan.routes.size();
        plan.routes.push_back(std::move(route));
      }
      instruction.route = routeIds[linkKey];
      auto const& route = plan.routes[instruction.route];
      network = route.transport == Transport::Network;
      hostMemory = route.transport == Transport::Host;
      auto storage = hostMemory ? Transport::Host : Transport::Peer;
      bool pull = !network && plan.transfer == PeerTransfer::Pull;
      auto kind = pull ? PlanBuffer::Kind::Outbox : PlanBuffer::Kind::Inbox;
      bool local = sending == pull;
      instruction.peerBuffer = local ? buffer(rank, peer, kind, storage)
                                     : buffer(peer, rank, kind, storage);
      if (!network) {
        int dataOwner = pull ? source : destination;
        int other = pull ? destination : source;
        instruction.creditBuffer =
            plan.protocol == Protocol::LoadStore
                ? buffer(dataOwner, other, PlanBuffer::Kind::Credit, storage)
                : buffer(source, destination, PlanBuffer::Kind::Credit,
                         storage);
        if (plan.protocol != Protocol::Packet)
          instruction.readyBuffer =
              buffer(dataOwner, other, PlanBuffer::Kind::Ready, storage);
      }
      if (plan.protocol == Protocol::BulkCopy) {
        if (opcode == ShardOpcode::ReceiveAdd ||
            opcode == ShardOpcode::ReceiveReduce)
          instruction.stagingBuffer =
              buffer(rank, -1, PlanBuffer::Kind::ReceiveTemp);
      }
      if (network && sending)
        instruction.stagingBuffer =
            buffer(rank, peer, PlanBuffer::Kind::Outbox);
      if (route.transport == Transport::Peer) {
        auto edge = std::make_pair(rank, peer);
        if (std::find(plan.peerEdges.begin(), plan.peerEdges.end(), edge) ==
            plan.peerEdges.end())
          plan.peerEdges.push_back(edge);
      }
    }
    for (size_t b : {instruction.buffer,
                     peer < 0 ? instruction.buffer : instruction.peerBuffer}) {
      plan.buffers[b].firstUse = std::min(plan.buffers[b].firstUse, id);
      plan.buffers[b].lastUse = id;
    }
    if (instruction.stagingBuffer != absent) {
      auto& b = plan.buffers[instruction.stagingBuffer];
      b.firstUse = std::min(b.firstUse, id);
      b.lastUse = id;
    }
    if (instruction.creditBuffer != absent) {
      auto& b = plan.buffers[instruction.creditBuffer];
      b.firstUse = std::min(b.firstUse, id);
      b.lastUse = id;
    }
    if (instruction.readyBuffer != absent) {
      auto& b = plan.buffers[instruction.readyBuffer];
      b.firstUse = std::min(b.firstUse, id);
      b.lastUse = id;
    }
    auto memoryAt = [&](int rank, size_t bytes) {
      std::string resource = "missing:gpu-memory";
      if (topology.gpuNodes.size() == size_t(ranks) &&
          topology.gpuNodes[rank] < topology.hardware.size())
        resource = "memory:" + topology.hardware[topology.gpuNodes[rank]].id;
      task.demands.push_back({resource, bytes});
    };
    auto memory = [&](size_t bytes) { memoryAt(rank, bytes); };
    bool receive = opcode == ShardOpcode::Receive ||
                   opcode == ShardOpcode::ReceiveReduce ||
                   opcode == ShardOpcode::ReceiveAdd;
    if (plan.protocol == Protocol::BulkCopy) {
      bool host = hostMemory;
      auto hostAccess = [&](int gpu, int owner, size_t bytes, bool write,
                            bool ce) {
        auto demands = mappedHostDemands(topology, gpu, modelNuma(owner), bytes,
                                         write, ce);
        task.demands.insert(task.demands.end(), demands.begin(), demands.end());
      };
      auto flag = [&](int owner, bool write) {
        if (host)
          hostAccess(rank, owner, 4, write, false);
        else {
          if (owner != rank) {
            auto demands = write ? peerWireDemands(topology, rank, owner, 4,
                                                   PathKind::PeerWrite)
                                 : peerWireDemands(topology, owner, rank, 4,
                                                   PathKind::PeerRead);
            task.demands.insert(task.demands.end(), demands.begin(),
                                demands.end());
          }
          memoryAt(owner, 4);
        }
      };
      size_t bytes = count * 4;
      if (opcode == ShardOpcode::Send || receive) {
        bool sending = opcode == ShardOpcode::Send;
        int dataOwner = plan.transfer == PeerTransfer::Push
                            ? (sending ? peer : rank)
                            : (sending ? rank : peer);
        if (host) {
          memory(bytes);
          hostAccess(rank, dataOwner, bytes, sending, true);
        } else if (dataOwner == rank)
          memory(bytes * 2);
        else
          task.demands = peerTransferDemands(
              topology, sending ? rank : dataOwner, sending ? dataOwner : rank,
              bytes, PathKind::PeerCopy);
        if (sending) {
          flag(rank, false);
          flag(rank, true);
          flag(dataOwner, true);
        } else {
          flag(dataOwner, false);
          flag(dataOwner, true);
          flag(peer, true);
          if (opcode == ShardOpcode::ReceiveReduce) memory(count * 12);
          if (opcode == ShardOpcode::ReceiveAdd)
            memory(count * (8 + scalarBytes(workload.dtype)));
        }
      } else if (opcode == ShardOpcode::Drain)
        flag(rank, false);
      else if (opcode == ShardOpcode::AddInput)
        memory(count * (8 + scalarBytes(workload.dtype)));
      else
        memory(count * (4 + scalarBytes(workload.dtype)));
    } else if (plan.protocol == Protocol::Packet) {
      size_t packets = (count + 1) / 2, wire = packets * 16,
             creditGroups = (packets + 31) / 32;
      if (hostMemory) {
        auto access = [&](int gpu, int owner, size_t bytes, bool write) {
          auto demands =
              mappedHostDemands(topology, gpu, modelNuma(owner), bytes, write);
          task.demands.insert(task.demands.end(), demands.begin(),
                              demands.end());
        };
        if (opcode == ShardOpcode::Load || opcode == ShardOpcode::AddInput ||
            opcode == ShardOpcode::Store || opcode == ShardOpcode::ReceiveAdd)
          memory(count * scalarBytes(workload.dtype));
        if (opcode == ShardOpcode::Send) {
          memory(creditGroups * 16);
          access(rank, plan.transfer == PeerTransfer::Push ? peer : rank, wire,
                 true);
          access(rank, rank, creditGroups * 4, false);
        } else if (receive) {
          access(rank, plan.transfer == PeerTransfer::Push ? rank : peer, wire,
                 false);
          access(rank, peer, creditGroups * 4, true);
        }
      } else if (opcode == ShardOpcode::Load ||
                 opcode == ShardOpcode::AddInput ||
                 opcode == ShardOpcode::Store)
        memory(count * scalarBytes(workload.dtype));
      else if (opcode == ShardOpcode::Send) {
        memory(creditGroups * 16);  // previous-token load and update, per warp
        if (plan.transfer == PeerTransfer::Push) {
          task.demands =
              peerWireDemands(topology, rank, peer, wire, PathKind::PeerWrite);
          memory(creditGroups * 16);
          memoryAt(peer, wire);
        } else
          memory(wire);
      } else if (receive) {
        if (plan.transfer == PeerTransfer::Pull) {
          task.demands =
              peerWireDemands(topology, peer, rank, wire, PathKind::PeerRead);
          memoryAt(peer, wire);
        } else
          memory(wire);
        auto credits = peerWireDemands(topology, rank, peer, creditGroups * 4,
                                       PathKind::PeerWrite);
        task.demands.insert(task.demands.end(), credits.begin(), credits.end());
        memoryAt(peer, creditGroups * 4);
        if (opcode == ShardOpcode::ReceiveAdd)
          memory(count * scalarBytes(workload.dtype));
      }
      if (opcode == ShardOpcode::Send && !hostMemory)
        memory(creditGroups *
               4);  // minimum local credit read, excluding polling
    } else if (hostMemory) {
      int dataOwner = plan.buffers[instruction.peerBuffer].rank;
      auto access = [&](size_t bytes, bool write) {
        auto demands = mappedHostDemands(topology, rank, modelNuma(dataOwner),
                                         bytes, write);
        task.demands.insert(task.demands.end(), demands.begin(), demands.end());
      };
      if (opcode == ShardOpcode::Send) {
        memory(count * 4);
        access(count * 4 + 8, true);
        access(8, false);
      } else if (receive) {
        access(count * 4 + 8, false);
        access(8, true);
        memory(count * (opcode == ShardOpcode::ReceiveReduce ? 12 : 4));
        if (opcode == ShardOpcode::ReceiveAdd)
          memory(count * scalarBytes(workload.dtype));
      } else if (opcode == ShardOpcode::Drain)
        access(8, false);
    } else if (opcode == ShardOpcode::NetworkWrite) {
      auto const& path = plan.routes[instruction.route];
      memory(count * sizeof(float));
      auto destination = topology.gpuNodes.at(peer);
      task.demands.push_back({"memory:" + topology.hardware.at(destination).id,
                              count * sizeof(float)});
      for (auto const& bound : path.bounds)
        task.demands.push_back({bound, count * sizeof(float), true});
      task.demands.push_back({path.operationResource.empty()
                                  ? "missing:network-path"
                                  : path.operationResource,
                              count * sizeof(float)});
    } else if (network && opcode == ShardOpcode::Send)
      memory(count * 8);
    else if (opcode == ShardOpcode::Send && plan.transfer == PeerTransfer::Push)
      task.demands =
          peerTransferDemands(topology, rank, peer, count * sizeof(float));
    else if (receive && !network && plan.transfer == PeerTransfer::Pull) {
      task.demands = peerTransferDemands(
          topology, peer, rank, count * sizeof(float), PathKind::PeerRead);
      if (opcode == ShardOpcode::ReceiveReduce) memory(count * 8);
      if (opcode == ShardOpcode::ReceiveAdd)
        memory(count * scalarBytes(workload.dtype));
    } else if (opcode != ShardOpcode::Drain) {
      size_t bytes = opcode == ShardOpcode::ReceiveReduce ? 12 : 8;
      if (opcode == ShardOpcode::Load || opcode == ShardOpcode::Store)
        bytes = scalarBytes(workload.dtype) + 4;
      if (opcode == ShardOpcode::AddInput || opcode == ShardOpcode::ReceiveAdd)
        bytes = scalarBytes(workload.dtype) + 8;
      memory(count * bytes);
    }
    plan.tasks.push_back(std::move(task));
    plan.instructions.push_back(instruction);
    if (opcode != ShardOpcode::NetworkWrite) previous[key] = id;
    return id;
  }
  void load(int rank) {
    masks[rank] = uint64_t(1) << rank;
    emit(ShardOpcode::Load, rank);
  }
  void move(int source, int destination, bool reduce,
            bool addOriginal = false) {
    Key key{source, destination, channel};
    std::vector<size_t> deps;
    auto prev = consumed.find(key);
    if (prev != consumed.end()) deps.push_back(prev->second);
    auto send = emit(ShardOpcode::Send, source, destination, deps);
    auto route = plan.instructions[send].route;
    auto sequence = ++plan.routes[route].messages;
    plan.instructions[send].sequence = sequence;
    if (plan.routes[route].transport == Transport::Network) {
      send = emit(ShardOpcode::NetworkWrite, source, destination, {send});
      plan.instructions[send].sequence = sequence;
    }
    if (reduce)
      masks[destination] |= masks[source];
    else
      masks[destination] = masks[source];
    if (addOriginal) masks[destination] |= uint64_t(1) << destination;
    consumed[key] = emit(addOriginal ? ShardOpcode::ReceiveAdd
                         : reduce    ? ShardOpcode::ReceiveReduce
                                     : ShardOpcode::Receive,
                         destination, source, {send});
    plan.instructions[consumed[key]].sequence = sequence;
  }
  void forward(int source, int destination, bool addOriginal = false) {
    auto path = route(source, destination);
    for (size_t i = 1; i < path.size(); ++i)
      move(path[i - 1], path[i], false, addOriginal && i + 1 == path.size());
  }
  std::vector<int> tree(int root) const {
    if (plan.algorithm == Algorithm::Hierarchical && !plan.levels.empty()) {
      std::vector<int> component(ranks);
      std::iota(component.begin(), component.end(), 0);
      auto representative = [&](int r) {
        while (component[r] != r) r = component[r];
        return r;
      };
      std::vector<std::vector<int>> edges(ranks);
      auto levels = plan.levels;
      levels.push_back({plan.rankOrder});
      for (auto const& level : levels)
        for (auto const& group : level) {
          std::set<int> members(group.begin(), group.end());
          for (;;) {
            std::pair<int, int> choice{ranks, ranks};
            for (int a : group)
              for (int b : adjacency[a])
                if (members.count(b) &&
                    representative(a) != representative(b) &&
                    std::find(adjacency[b].begin(), adjacency[b].end(), a) !=
                        adjacency[b].end())
                  choice = std::min(choice, std::make_pair(a, b));
            if (choice.first == ranks) break;
            auto [a, b] = choice;
            component[representative(b)] = representative(a);
            edges[a].push_back(b);
            edges[b].push_back(a);
          }
        }
      std::vector<int> parent(ranks, -1);
      parent[root] = root;
      std::queue<int> visit;
      visit.push(root);
      while (!visit.empty()) {
        int a = visit.front();
        visit.pop();
        for (int b : edges[a])
          if (parent[b] < 0) {
            parent[b] = a;
            visit.push(b);
          }
      }
      if (std::find(parent.begin(), parent.end(), -1) != parent.end())
        throw std::invalid_argument("disconnected hierarchical forest");
      return parent;
    }
    // Prim traversal prefers intra-group edges before joining domains. No
    // group leader is tied to a physical device or logical rank number.
    std::vector<int> parent(ranks, -1), group(ranks);
    for (size_t g = 0; g < plan.groups.size(); ++g)
      for (int r : plan.groups[g]) group[r] = int(g);
    parent[root] = root;
    for (int step = 1; step < ranks; ++step) {
      std::tuple<int, int, int> best{3, ranks, ranks};
      for (int a : plan.rankOrder)
        if (parent[a] >= 0)
          for (int b : adjacency[a])
            if (parent[b] < 0) {
              int penalty = plan.algorithm == Algorithm::Hierarchical &&
                            group[a] != group[b];
              best = std::min(best, std::make_tuple(penalty, a, b));
            }
      auto [penalty, a, b] = best;
      if (a == ranks) throw std::invalid_argument("unreachable shard tree");
      parent[b] = a;
    }
    return parent;
  }
  void broadcastTree(std::vector<int> const& parent, int root, bool store) {
    if (store) emit(ShardOpcode::Store, root);
    for (int r : plan.rankOrder)
      if (r != root && parent[r] == root) {
        move(root, r, false);
        broadcastTree(parent, r, store);
      }
  }
  void reduceTree(std::vector<int> const& parent, int root) {
    load(root);
    for (int r : plan.rankOrder)
      if (r != root && parent[r] == root) {
        reduceTree(parent, r);
        move(r, root, true);
      }
  }
  void shard() {
    bool gather = workload.collective == Collective::AllGather;
    auto parent = tree(owner);
    if (gather) {
      load(owner);
    } else if (plan.reductionOrder == ReductionOrder::SourceOrder ||
               plan.algorithm == Algorithm::Ring) {
      std::vector<int> order = plan.rankOrder;
      if (plan.reductionOrder == ReductionOrder::SourceOrder)
        std::iota(order.begin(), order.end(), 0);
      else {
        auto end = std::find(order.begin(), order.end(), owner);
        std::rotate(order.begin(), end + 1, order.end());
      }
      load(order.front());
      for (size_t i = 1; i < order.size(); ++i) {
        forward(order[i - 1], order[i], true);
      }
      forward(order.back(), owner);
    } else {
      reduceTree(parent, owner);
    }
    if (workload.collective == Collective::ReduceScatter) {
      emit(ShardOpcode::Store, owner);
    } else if (plan.algorithm == Algorithm::Ring) {
      auto order = plan.rankOrder;
      auto start = std::find(order.begin(), order.end(), owner);
      std::rotate(order.begin(), start, order.end());
      emit(ShardOpcode::Store, owner);
      for (size_t i = 1; i < order.size(); ++i) {
        forward(order[i - 1], order[i]);
        emit(ShardOpcode::Store, order[i]);
      }
    } else {
      broadcastTree(parent, owner, true);
    }
  }
  ShardPlanCandidate compile() {
    size_t elements = workload.bytes / scalarBytes(workload.dtype);
    size_t chunks = 0;
    // Round-robin owners keep independent shards in flight on different
    // channels. Ceil partitions support scalar AR tails and empty owners.
    size_t extent = workload.collective == Collective::AllReduce
                        ? (elements + ranks - 1) / ranks
                        : elements / ranks;
    size_t width = plan.chunkBytes / sizeof(float);
    for (size_t begin = 0; begin < extent; begin += width)
      for (int r : plan.rankOrder) {
        owner = r;
        offset = size_t(r) * extent + begin;
        if (offset >= elements) continue;
        count = std::min({width, extent - begin, elements - offset});
        channel = unsigned(chunks++ % plan.channels);
        shard();
      }
    for (auto const& entry : consumed) {
      auto [source, destination, lane] = entry.first;
      channel = lane;
      owner = 0;
      offset = 0;
      count = 0;
      emit(ShardOpcode::Drain, source, destination, {entry.second});
    }
    bool host = false, device = false, network = false;
    for (auto const& route : plan.routes) {
      host |= route.transport == Transport::Host;
      device |= route.transport == Transport::Peer;
      network |= route.transport == Transport::Network;
    }
    plan.transport = network ? Transport::Network
                     : host  ? Transport::Host
                             : Transport::Peer;
    plan.localStorage = !host               ? ShardLocalStorage::Device
                        : device || network ? ShardLocalStorage::Hybrid
                                            : ShardLocalStorage::MappedHost;
    result.capability.mappedHost =
        plan.localStorage == ShardLocalStorage::MappedHost;
    if (host) {
      plan.id += plan.localStorage == ShardLocalStorage::Hybrid
                     ? "/mixed-host"
                     : "/mapped-host";
      for (int node : plan.hostNumaNodes) plan.id += ":" + std::to_string(node);
      for (auto const& route : plan.routes)
        if (route.transport == Transport::Host)
          plan.id += "/h" + std::to_string(route.source) + ":" +
                     std::to_string(route.destination) + ":" +
                     std::to_string(route.channel);
    } else
      plan.hostNumaNodes.clear();
    if (!options.peerMask.empty())
      for (auto const& edge : plan.peerEdges)
        plan.id += "/p" + std::to_string(edge.first) + ":" +
                   std::to_string(edge.second);
    for (auto& instruction : plan.instructions)
      if (instruction.route != absent) {
        instruction.messages = plan.routes[instruction.route].messages;
        if (instruction.opcode == ShardOpcode::Drain)
          instruction.sequence = instruction.messages;
      }
    validateShardPlan(result);
    return std::move(result);
  }
};
}  // namespace

PlanChoice chooseShardPlan(Topology const& t, Workload const& w, bool capture,
                           std::vector<ShardPlanCandidate> const& candidates,
                           bool allowAdvertised) {
  PlanChoice result;
  for (auto const& c : candidates) {
    PlanEstimate estimate;
    try {
      validateShardPlan(c);
      for (auto const& route : c.plan.routes)
        if (route.transport == Transport::Host &&
            (t.mappedHost.size() != t.devices.size() ||
             !t.mappedHost.at(route.source) ||
             !t.mappedHost.at(route.destination)))
          throw std::invalid_argument("mapped route capability unavailable");
      auto model = c.model();
      if (c.plan.protocol == Protocol::Packet) {
        // An aggregate payload-service lower bound from this exact instruction
        // graph. Packet dependencies, finite warp issue and credit polling are
        // explicitly unmodeled; this is not an execution-time prediction.
        PlanStage service;
        service.overheadUs = 0;
        for (auto const& task : model.plan.tasks)
          service.demands.insert(service.demands.end(), task.demands.begin(),
                                 task.demands.end());
        model.plan.tasks.clear();
        model.plan.stages = {std::move(service)};
      }
      estimate = choosePlan(t, w, capture, {model}, allowAdvertised)
                     .candidates.front();
      if (c.plan.protocol == Protocol::Packet && estimate.estimated)
        estimate.reason =
            "packet payload-service bound; dependencies, issue and polling "
            "require measurement";
    } catch (std::invalid_argument const& e) {
      estimate.reason = e.what();
    }
    if (estimate.eligible && estimate.estimated &&
        (!result.index ||
         estimate.microseconds < result.candidates[*result.index].microseconds))
      result.index = result.candidates.size();
    result.candidates.push_back(std::move(estimate));
  }
  return result;
}

ShardPlanCandidate compileShardPlan(ShardFabric const& fabric,
                                    Workload const& w,
                                    ShardPlanOptions const& o) {
  auto options = o;
  size_t ranks = fabric.topology.devices.size();
  if (options.algorithm == Algorithm::Hierarchical && options.levels.empty() &&
      fabric.hosts.size() == ranks) {
    auto partition = [&](std::vector<int> const& labels) {
      std::map<int, std::vector<int>> groups;
      for (size_t r = 0; r < ranks; ++r) groups[labels[r]].push_back(int(r));
      std::vector<std::vector<int>> result;
      for (auto const& g : groups) result.push_back(g.second);
      return result;
    };
    if (options.hierarchyOrder == ShardHierarchyOrder::NetworkFirst) {
      std::map<int, int> position;
      std::vector<int> lanes(ranks);
      for (size_t r = 0; r < ranks; ++r) lanes[r] = position[fabric.hosts[r]]++;
      options.levels.push_back(partition(lanes));
    }
    if (fabric.topology.numaNodes.size() == ranks)
      options.levels.push_back(partition(fabric.topology.numaNodes));
    options.levels.push_back(partition(fabric.hosts));
  }
  return Compiler(fabric.topology, w, options, &fabric.links, &fabric.hosts,
                  &fabric.hostNumaNodes)
      .compile();
}

ShardPlanCandidate compilePeerShardPlan(Topology const& t, Workload const& w,
                                        ShardPlanOptions const& o) {
  return Compiler(t, w, o).compile();
}
size_t shardChunkCount(Workload const& w, size_t ranks, size_t chunkBytes) {
  if (!ranks || chunkBytes < sizeof(float)) return 0;
  size_t elements = w.bytes / scalarBytes(w.dtype);
  size_t extent = w.collective == Collective::AllReduce
                      ? (elements + ranks - 1) / ranks
                      : elements / ranks;
  size_t width = chunkBytes / sizeof(float), count = 0;
  for (size_t r = 0; r < ranks; ++r)
    if (r * extent < elements)
      count += (std::min(extent, elements - r * extent) + width - 1) / width;
  return count;
}
size_t copyShardChunkLimit(Workload const& w, size_t ranks) {
  if (!ranks) return 256;
  size_t elements = w.bytes / scalarBytes(w.dtype);
  size_t extent = (elements + ranks - 1) / ranks;
  return std::min<size_t>(
      1UL << 20, std::max<size_t>(256, (extent * 4 + 255) / 256 * 256));
}

void validateShardPlan(ShardPlanCandidate const& candidate) {
  auto const& p = candidate.plan;
  auto const& w = candidate.workload;
  if ((w.dtype != ScalarType::Float32 && w.dtype != ScalarType::BFloat16) ||
      (w.collective != Collective::AllReduce &&
       w.collective != Collective::AllGather &&
       w.collective != Collective::ReduceScatter) ||
      (p.reductionOrder != ReductionOrder::SourceOrder &&
       p.reductionOrder != ReductionOrder::Reassociate) ||
      (p.protocol != Protocol::LoadStore && p.protocol != Protocol::Packet &&
       p.protocol != Protocol::BulkCopy) ||
      (p.transfer != PeerTransfer::Push && p.transfer != PeerTransfer::Pull) ||
      (p.threads != 128 && p.threads != 256 && p.threads != 512) ||
      !p.chunkBytes || p.chunkBytes > (1UL << 20) || p.chunkBytes % 4 ||
      !w.bytes || w.bytes > (1UL << 30) || w.bytes % scalarBytes(w.dtype))
    throw std::invalid_argument("invalid executable shard contract");
  size_t ranks = p.rankOrder.size(),
         elements =
             candidate.workload.bytes / scalarBytes(candidate.workload.dtype);
  if (!ranks || ranks > 32 || !p.channels || p.channels > 32 ||
      p.tasks.empty() || p.buffers.empty() ||
      p.instructions.size() != p.tasks.size())
    throw std::invalid_argument("empty executable shard plan");
  bool host = false, device = false, networkPlan = false;
  for (auto const& route : p.routes) {
    host |= route.transport == Transport::Host;
    device |= route.transport == Transport::Peer;
    networkPlan |= route.transport == Transport::Network;
  }
  auto storage = !host                   ? ShardLocalStorage::Device
                 : device || networkPlan ? ShardLocalStorage::Hybrid
                                         : ShardLocalStorage::MappedHost;
  if (p.localStorage != storage ||
      (host && (p.hostNumaNodes.size() != ranks || p.hosts.size() != ranks)) ||
      (!host && !p.hostNumaNodes.empty()) ||
      (!p.hosts.empty() && p.hosts.size() != ranks))
    throw std::invalid_argument("invalid shard host storage placement");
  if (w.collective != Collective::AllReduce && elements % ranks)
    throw std::invalid_argument("invalid shard extent");
  auto permutation = p.rankOrder;
  std::sort(permutation.begin(), permutation.end());
  for (size_t r = 0; r < ranks; ++r)
    if (permutation[r] != int(r))
      throw std::invalid_argument("invalid shard rank permutation");
  for (auto const& level : p.levels) {
    std::vector<int> members;
    for (auto const& group : level) {
      if (group.empty()) throw std::invalid_argument("empty hierarchy group");
      members.insert(members.end(), group.begin(), group.end());
    }
    std::sort(members.begin(), members.end());
    if (members != permutation)
      throw std::invalid_argument("invalid hierarchy partition");
  }
  std::set<std::tuple<int, int, unsigned, PlanBuffer::Kind, Transport>>
      bufferKeys;
  for (auto const& b : p.buffers) {
    if (b.rank < 0 || size_t(b.rank) >= ranks || b.channel >= p.channels ||
        b.bytes != bufferBytes(p, b.kind) || b.firstUse > b.lastUse ||
        b.lastUse >= p.tasks.size() ||
        (b.kind != PlanBuffer::Kind::Accumulator &&
         b.kind != PlanBuffer::Kind::Inbox &&
         b.kind != PlanBuffer::Kind::Outbox &&
         b.kind != PlanBuffer::Kind::Credit &&
         b.kind != PlanBuffer::Kind::Ready &&
         b.kind != PlanBuffer::Kind::ReceiveTemp) ||
        (b.storage != Transport::Peer && b.storage != Transport::Host) ||
        (b.storage == Transport::Host &&
         (!host || p.hostNumaNodes[b.rank] < 0 ||
          b.kind == PlanBuffer::Kind::Accumulator ||
          b.kind == PlanBuffer::Kind::ReceiveTemp)) ||
        (b.kind == PlanBuffer::Kind::Ready && p.protocol == Protocol::Packet) ||
        (b.kind == PlanBuffer::Kind::ReceiveTemp &&
         p.protocol != Protocol::BulkCopy) ||
        (b.kind == PlanBuffer::Kind::Accumulator ||
                 b.kind == PlanBuffer::Kind::ReceiveTemp
             ? b.peer != -1
             : b.peer < 0 || size_t(b.peer) >= ranks || b.peer == b.rank) ||
        !bufferKeys.emplace(b.rank, b.peer, b.channel, b.kind, b.storage)
             .second)
      throw std::invalid_argument("invalid shard buffer declaration");
  }
  for (auto const& route : p.routes)
    if (!route.messages || route.messages >= (1u << 31) ||
        (p.protocol == Protocol::Packet &&
         route.transport == Transport::Network) ||
        route.source < 0 || route.destination < 0 ||
        size_t(route.source) >= ranks || size_t(route.destination) >= ranks ||
        route.source == route.destination || route.channel >= p.channels ||
        (route.transport != Transport::Peer &&
         route.transport != Transport::Network &&
         route.transport != Transport::Host) ||
        (route.transport == Transport::Host &&
         (!host || p.hosts[route.source] != p.hosts[route.destination] ||
          p.hostNumaNodes[route.source] < 0 ||
          p.hostNumaNodes[route.destination] < 0)) ||
        (route.transport == Transport::Peer && !p.hosts.empty() &&
         p.hosts[route.source] != p.hosts[route.destination]) ||
        (p.protocol == Protocol::BulkCopy &&
         route.transport == Transport::Network) ||
        (route.transport == Transport::Network &&
         (route.sourceRail < 0 || route.sourceRail >= 8 ||
          route.destinationRail < 0 || route.destinationRail >= 8)))
      throw std::invalid_argument("invalid shard route");
  std::map<Key, ShardInstruction> values, messages;
  std::map<Key, size_t> laneLast, messageLast, receiveLast, drained;
  std::set<Key> packetDraining;
  std::map<int, std::vector<std::pair<size_t, size_t>>> outputs;
  std::vector<size_t> first(p.buffers.size(), absent), last(p.buffers.size());
  uint64_t all = (uint64_t(1) << ranks) - 1;
  bool gather = candidate.workload.collective == Collective::AllGather;
  size_t taskIndex = 0;
  auto fail = [&] {
    throw std::invalid_argument(
        "invalid shard operation/dependency/lifetime at task " +
        std::to_string(taskIndex));
  };
  for (size_t i = 0; i < p.tasks.size(); ++i) {
    taskIndex = i;
    auto const& t = p.tasks[i];
    auto const& s = p.instructions[i];
    if (int(s.opcode) <= int(ShardOpcode::None) ||
        int(s.opcode) > int(ShardOpcode::NetworkWrite) || s.rank < 0 ||
        size_t(s.rank) >= ranks || s.channel >= p.channels || s.owner < 0 ||
        size_t(s.owner) >= ranks || s.offset > elements ||
        s.count > elements - s.offset ||
        (s.opcode != ShardOpcode::Drain &&
         (!s.count || s.count > p.chunkBytes / 4)))
      fail();
    if (w.collective != Collective::AllReduce &&
        s.opcode != ShardOpcode::Drain &&
        (s.offset / (elements / ranks) != size_t(s.owner) ||
         s.count > elements / ranks - s.offset % (elements / ranks)))
      fail();
    for (size_t dep : t.dependencies)
      if (dep >= i) fail();
    auto depends = [&](size_t id) {
      if (std::find(t.dependencies.begin(), t.dependencies.end(), id) ==
          t.dependencies.end())
        fail();
    };
    Key lane{s.rank, -1, s.channel};
    if (p.protocol == Protocol::Packet) {
      if (packetDraining.count(lane) && s.opcode != ShardOpcode::Drain) fail();
      if (s.opcode == ShardOpcode::Drain) packetDraining.insert(lane);
    }
    if (laneLast.count(lane)) depends(laneLast[lane]);
    if (s.opcode != ShardOpcode::NetworkWrite) laneLast[lane] = i;
    if (s.buffer >= p.buffers.size()) fail();
    auto const& b = p.buffers[s.buffer];
    if (b.kind != PlanBuffer::Kind::Accumulator || b.rank != s.rank ||
        b.channel != s.channel || b.bytes != p.chunkBytes ||
        b.storage != Transport::Peer)
      fail();
    auto touch = [&](size_t id) {
      first[id] = std::min(first[id], i);
      last[id] = i;
    };
    touch(s.buffer);
    bool edge =
        s.opcode == ShardOpcode::Send || s.opcode == ShardOpcode::Receive ||
        s.opcode == ShardOpcode::ReceiveReduce ||
        s.opcode == ShardOpcode::ReceiveAdd || s.opcode == ShardOpcode::Drain ||
        s.opcode == ShardOpcode::NetworkWrite;
    Key link;
    if (edge) {
      if (s.peer < 0 || size_t(s.peer) >= ranks || s.peer == s.rank ||
          s.peerBuffer >= p.buffers.size())
        fail();
      bool sending = s.opcode == ShardOpcode::Send ||
                     s.opcode == ShardOpcode::Drain ||
                     s.opcode == ShardOpcode::NetworkWrite;
      link = sending ? Key{s.rank, s.peer, s.channel}
                     : Key{s.peer, s.rank, s.channel};
      if (s.route >= p.routes.size()) fail();
      auto const& route = p.routes[s.route];
      if (route.source != std::get<0>(link) ||
          route.destination != std::get<1>(link) || route.channel != s.channel)
        fail();
      bool network = route.transport == Transport::Network;
      auto storage = route.transport == Transport::Host ? Transport::Host
                                                        : Transport::Peer;
      bool pull = !network && p.transfer == PeerTransfer::Pull;
      auto const& inbox = p.buffers[s.peerBuffer];
      bool local = sending == pull;
      auto kind = pull ? PlanBuffer::Kind::Outbox : PlanBuffer::Kind::Inbox;
      if (inbox.kind != kind || inbox.rank != (local ? s.rank : s.peer) ||
          inbox.peer != (local ? s.peer : s.rank) ||
          inbox.channel != s.channel || inbox.bytes != bufferBytes(p, kind) ||
          inbox.storage != storage)
        fail();
      if (route.transport == Transport::Peer &&
          std::find(p.peerEdges.begin(), p.peerEdges.end(),
                    std::make_pair(s.rank, s.peer)) == p.peerEdges.end())
        fail();
      touch(s.peerBuffer);
      if (!network) {
        if (s.creditBuffer >= p.buffers.size()) fail();
        auto const& credit = p.buffers[s.creditBuffer];
        if (credit.kind != PlanBuffer::Kind::Credit ||
            credit.rank != (p.protocol == Protocol::LoadStore ? inbox.rank
                                                              : route.source) ||
            credit.peer != (p.protocol == Protocol::LoadStore
                                ? inbox.peer
                                : route.destination) ||
            credit.channel != s.channel || credit.storage != storage)
          fail();
        touch(s.creditBuffer);
      } else if (s.creditBuffer != absent)
        fail();
      if (p.protocol != Protocol::Packet && !network) {
        if (s.readyBuffer >= p.buffers.size()) fail();
        auto const& ready = p.buffers[s.readyBuffer];
        if (ready.kind != PlanBuffer::Kind::Ready || ready.rank != inbox.rank ||
            ready.peer != inbox.peer || ready.channel != s.channel ||
            ready.storage != storage)
          fail();
        touch(s.readyBuffer);
        if (p.protocol == Protocol::BulkCopy &&
            (s.opcode == ShardOpcode::ReceiveAdd ||
             s.opcode == ShardOpcode::ReceiveReduce)) {
          if (s.stagingBuffer >= p.buffers.size()) fail();
          auto const& temp = p.buffers[s.stagingBuffer];
          if (temp.kind != PlanBuffer::Kind::ReceiveTemp ||
              temp.rank != s.rank || temp.channel != s.channel ||
              temp.peer != -1 || temp.storage != Transport::Peer)
            fail();
          touch(s.stagingBuffer);
        }
      } else if (s.readyBuffer != absent)
        fail();
      if (network && sending) {
        if (s.stagingBuffer >= p.buffers.size()) fail();
        auto const& staging = p.buffers[s.stagingBuffer];
        if (staging.kind != PlanBuffer::Kind::Outbox ||
            staging.rank != s.rank || staging.peer != s.peer ||
            staging.channel != s.channel || staging.bytes != p.chunkBytes ||
            staging.storage != Transport::Peer)
          fail();
        touch(s.stagingBuffer);
      }
      if (s.opcode == ShardOpcode::NetworkWrite && !network) fail();
    } else if (s.creditBuffer != absent || s.readyBuffer != absent ||
               s.stagingBuffer != absent)
      fail();
    auto sameShard = [&](ShardInstruction const& x) {
      if (x.offset != s.offset || x.count != s.count || x.owner != s.owner)
        fail();
    };
    if (edge && (s.messages != p.routes[s.route].messages || !s.sequence ||
                 s.sequence > s.messages))
      fail();
    if (s.opcode == ShardOpcode::Load) {
      if (s.sources != (uint64_t(1) << s.rank) ||
          (!gather && p.reductionOrder == ReductionOrder::SourceOrder &&
           s.rank != 0) ||
          (gather && s.rank != s.owner))
        fail();
    } else if (s.opcode == ShardOpcode::Receive ||
               s.opcode == ShardOpcode::ReceiveReduce ||
               s.opcode == ShardOpcode::ReceiveAdd) {
      if (!messages.count(link)) fail();
      depends(messageLast[link]);
      if (p.routes[s.route].transport == Transport::Network &&
          p.instructions[messageLast[link]].opcode != ShardOpcode::NetworkWrite)
        fail();
      auto incoming = messages[link];
      sameShard(incoming);
      if (incoming.sequence != s.sequence) fail();
      uint64_t expected = incoming.sources;
      if (s.opcode == ShardOpcode::ReceiveReduce) {
        if (gather || p.reductionOrder == ReductionOrder::SourceOrder ||
            !values.count(lane))
          fail();
        sameShard(values[lane]);
        if (expected & values[lane].sources) fail();
        expected |= values[lane].sources;
      }
      if (s.opcode == ShardOpcode::ReceiveAdd) {
        if (gather || (expected & (uint64_t(1) << s.rank)) ||
            (p.reductionOrder == ReductionOrder::SourceOrder &&
             expected != (uint64_t(1) << s.rank) - 1))
          fail();
        expected |= uint64_t(1) << s.rank;
      }
      if (s.sources != expected) fail();
      messages.erase(link);
      receiveLast[link] = i;
    } else if (s.opcode == ShardOpcode::NetworkWrite) {
      if (!messages.count(link)) fail();
      depends(messageLast[link]);
      if (p.instructions[messageLast[link]].opcode != ShardOpcode::Send) fail();
      sameShard(messages[link]);
      if (s.sources != messages[link].sources ||
          s.sequence != messages[link].sequence)
        fail();
      messageLast[link] = i;
    } else if (s.opcode == ShardOpcode::Drain) {
      if (messages.count(link) || !receiveLast.count(link)) fail();
      depends(receiveLast[link]);
      if (s.sequence != s.messages ||
          p.instructions[receiveLast[link]].sequence != s.messages)
        fail();
      drained[link] = receiveLast[link];
    } else {
      if (!values.count(lane)) fail();
      sameShard(values[lane]);
      uint64_t expected = values[lane].sources;
      if (s.opcode == ShardOpcode::AddInput) {
        if (gather || (expected & (uint64_t(1) << s.rank)) ||
            (p.reductionOrder == ReductionOrder::SourceOrder &&
             expected != (uint64_t(1) << s.rank) - 1))
          fail();
        expected |= uint64_t(1) << s.rank;
      }
      if (s.sources != expected) fail();
      if (s.opcode == ShardOpcode::Send) {
        uint32_t previousSequence =
            receiveLast.count(link) ? p.instructions[receiveLast[link]].sequence
                                    : 0;
        if (s.sequence != previousSequence + 1) fail();
        if (messages.count(link)) fail();
        if (receiveLast.count(link)) depends(receiveLast[link]);
        messages[link] = s;
        messageLast[link] = i;
      }
      if (s.opcode == ShardOpcode::Store) {
        if (s.sources != (gather ? uint64_t(1) << s.owner : all) ||
            (candidate.workload.collective == Collective::ReduceScatter &&
             s.rank != s.owner))
          fail();
        outputs[s.rank].push_back({s.offset, s.offset + s.count});
      }
    }
    if (s.opcode != ShardOpcode::Drain && s.opcode != ShardOpcode::NetworkWrite)
      values[lane] = s;
  }
  if (!messages.empty()) fail();
  if (drained != receiveLast) fail();
  for (size_t b = 0; b < p.buffers.size(); ++b)
    if (first[b] != p.buffers[b].firstUse || last[b] != p.buffers[b].lastUse)
      fail();
  for (size_t r = 0; r < ranks; ++r) {
    auto ranges = outputs[int(r)];
    std::sort(ranges.begin(), ranges.end());
    size_t begin = candidate.workload.collective == Collective::ReduceScatter
                       ? r * elements / ranks
                       : 0;
    size_t end = candidate.workload.collective == Collective::ReduceScatter
                     ? (r + 1) * elements / ranks
                     : elements;
    for (auto range : ranges) {
      if (range.first != begin) fail();
      begin = range.second;
    }
    if (begin != end) fail();
  }
}
}  // namespace uccl_lite
