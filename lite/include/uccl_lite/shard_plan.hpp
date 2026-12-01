#pragma once
#include "uccl_lite/planner.hpp"
#include <cstdint>

namespace uccl_lite {
// Existing entry points retain their numerical contract. Partial-sum plans
// require an explicit policy; a physical rank permutation never grants it.
enum class ReductionOrder { SourceOrder, Reassociate };
enum class PeerTransfer { Push, Pull };
enum class ShardLocalStorage { Device, MappedHost, Hybrid };
enum class ShardHierarchyOrder { LocalFirst, NetworkFirst };
enum class ShardOpcode {
  None,
  Load,
  AddInput,
  Send,
  Receive,
  ReceiveReduce,
  Store,
  Drain,
  ReceiveAdd,
  NetworkWrite
};
struct ShardInstruction {
  ShardOpcode opcode = ShardOpcode::None;
  int rank = -1, peer = -1, owner = -1;
  unsigned channel = 0;
  // Element offsets in the complete logical tensor (source shard for AG).
  size_t offset = 0, count = 0;
  // Logical contributors after this instruction. AG uses the source bit.
  uint64_t sources = 0;
  size_t buffer = 0, peerBuffer = 0;
  size_t route = size_t(-1), stagingBuffer = size_t(-1);
  uint32_t sequence = 0, messages = 0;
  size_t creditBuffer = size_t(-1);
  size_t readyBuffer = size_t(-1);
};

struct ShardRoute {
  int source = -1, destination = -1;
  unsigned channel = 0;
  Transport transport = Transport::Peer;
  int sourceRail = -1, destinationRail = -1;
  // Every listed resource carries the entire payload. Bounds describe shared
  // physical cuts; the optional operational path resource is not a bound.
  std::vector<std::string> bounds;
  std::string operationResource;
  uint32_t messages = 0;
};
struct ShardLink {
  int source = -1, destination = -1;
  Transport transport = Transport::Peer;
  int sourceRail = -1, destinationRail = -1;
  std::vector<std::string> bounds;
  std::string operationResource;
};
struct ShardFabric {
  // devices are unique logical IDs in distributed plans; gpuNodes/resource
  // names map them to the discovered physical host/GPU identities.
  Topology topology;
  std::vector<int> hosts;
  std::vector<ShardLink> links;
  // Physical host NUMA IDs; topology.numaNodes may instead be global group IDs.
  std::vector<int> hostNumaNodes;
};
struct PlanBuffer {
  enum class Kind { Accumulator, Inbox, Outbox, Credit, Ready, ReceiveTemp };
  Kind kind = Kind::Accumulator;
  int rank = -1, peer = -1;
  unsigned channel = 0;
  size_t bytes = 0;
  // Inclusive task indices. Inbox reuse additionally depends on consumption
  // of the preceding message; Drain retires the final outstanding message.
  size_t firstUse = 0, lastUse = 0;
  // Host payload/control buffers are local to their owner's host. Network
  // staging and GPU accumulator/temporary buffers remain device memory.
  Transport storage = Transport::Peer;
};

// Additive extension: the stable ExecutionPlan/PlanTask layouts are untouched.
// instructions[i] is the executable payload of tasks[i], with exactly those
// dependencies and resource demands. No separate analytical schedule exists.
struct ShardExecutionPlan : ExecutionPlan {
  std::vector<ShardInstruction> instructions;
  std::vector<PlanBuffer> buffers;
  ReductionOrder reductionOrder = ReductionOrder::SourceOrder;
  unsigned threads = 256;
  PeerTransfer transfer = PeerTransfer::Push;
  std::vector<ShardRoute> routes;
  // Successive complete partitions. At each level, connect distinct existing
  // components inside a group; singleton/already-connected groups add no work.
  std::vector<std::vector<std::vector<int>>> levels;
  ShardLocalStorage localStorage = ShardLocalStorage::Device;
  // NUMA home of each rank's mapped packet buffers. Logical accumulators stay
  // in registers; only payload and credit buffers use these host regions.
  std::vector<int> hostNumaNodes;
  std::vector<int> hosts;
  // Packet protocol: dependencies apply to each independent pair of elements.
  // A GPU thread runs that pair through the complete shard program in
  // registers; per-warp credits protect reuse after up to 32 pairs have been
  // consumed. Bulk protocols retain
  // whole-range gates.
};
struct ShardPlanCandidate {
  Workload workload;
  std::string topologyIdentity;
  Capability capability;
  ShardExecutionPlan plan;
  PlanCandidate model() const {
    return {workload, topologyIdentity, capability, plan};
  }
};
PlanChoice chooseShardPlan(Topology const&, Workload const&, bool capture,
                           std::vector<ShardPlanCandidate> const&,
                           bool allowAdvertised = false);

struct ShardPlanOptions {
  Algorithm algorithm = Algorithm::Ring;
  ReductionOrder reductionOrder = ReductionOrder::SourceOrder;
  std::vector<int> rankOrder;
  // Hierarchical tree: complete partition, arbitrary group populations.
  // Empty uses discovered NUMA groups, never GPU product names.
  std::vector<std::vector<int>> groups;
  size_t chunkBytes = 16 * 1024;
  unsigned channels = 4, threads = 256;
  PeerTransfer transfer = PeerTransfer::Push;
  // Stripe only over the admitted live GPU/NIC pairs, in their ordered prior.
  unsigned networkRails = 1;
  ShardHierarchyOrder hierarchyOrder = ShardHierarchyOrder::LocalFirst;
  std::vector<std::vector<std::vector<int>>> levels;
  Protocol protocol = Protocol::LoadStore;
  ShardLocalStorage localStorage = ShardLocalStorage::Device;
  // Hybrid admits mapped-host edges only when the endpoints support them.
  bool preferHostAcrossNuma = false;
  // Optional route constraint, never permission to enable an unavailable edge.
  std::vector<bool> peerMask;
};
// Compile a connected reciprocal peer graph into executable, credit-ordered
// shard operations. AR is partitioned RS + dissemination; RS transfers only
// destination shards. BF16 partials stay FP32 until their final store.
ShardPlanCandidate compilePeerShardPlan(Topology const&, Workload const&,
                                        ShardPlanOptions const& = {});
ShardPlanCandidate compileShardPlan(ShardFabric const&, Workload const&,
                                    ShardPlanOptions const& = {});
// Reject malformed operations, dependencies, buffer lifetimes and credit
// pairing before uploading a plan. Throws invalid_argument on failure.
void validateShardPlan(ShardPlanCandidate const&);
// Exact shard geometry shared by catalogue sizing and execution compilation.
size_t shardChunkCount(Workload const&, size_t ranks, size_t chunkBytes);
size_t copyShardChunkLimit(Workload const&, size_t ranks);
// Shared with retained models: measured path plus physical shared cuts and
// endpoint memory traffic. Unknown resources remain unknown.
std::vector<ResourceDemand> peerTransferDemands(
    Topology const&, int source, int destination, size_t bytes,
    PathKind kind = PathKind::PeerWrite);
std::vector<ResourceDemand> peerWireDemands(Topology const&, int source,
                                            int destination, size_t bytes,
                                            PathKind);
constexpr size_t shardPacketCount(size_t chunkBytes) {
  return (chunkBytes / sizeof(float) + 1) / 2;
}
constexpr size_t shardPacketCreditCount(size_t chunkBytes) {
  return (shardPacketCount(chunkBytes) + 31) / 32;
}
constexpr size_t shardPacketStorage(size_t chunkBytes) {
  return ((shardPacketCount(chunkBytes) * 16 + 255) / 256) * 256 +
         ((shardPacketCreditCount(chunkBytes) * sizeof(uint32_t) + 255) / 256) *
             256;
}
constexpr size_t shardPacketDataStorage(size_t chunkBytes) {
  return ((shardPacketCount(chunkBytes) * 16 + 255) / 256) * 256;
}
constexpr size_t shardPacketCreditStorage(size_t chunkBytes) {
  return shardPacketStorage(chunkBytes) - shardPacketDataStorage(chunkBytes);
}
}  // namespace uccl_lite
