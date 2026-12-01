#include "uccl_lite/collectives/planned_peer.hpp"
#include "uccl_lite/runtime/shard_selection.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace uccl_lite::runtime {
namespace {
class Adapter : public CollectiveBackend {
  PlannedPeerCollectives executor;
  Workload workload;
  int ranks;
  bool ready = false;
  bootstrap::HostControl* control;
  void validate(NetworkOperation op, size_t count) const {
    auto kind =
        op == NetworkOperation::AllGather       ? Collective::AllGather
        : op == NetworkOperation::ReduceScatter ? Collective::ReduceScatter
        : op == NetworkOperation::AllReduce
            ? Collective::AllReduce
            : throw std::invalid_argument("invalid planned peer operation");
    size_t scale = scalarBytes(workload.dtype) *
                   (kind == Collective::AllReduce ? 1 : ranks);
    if (kind != workload.collective || count != workload.bytes / scale)
      throw std::invalid_argument("planned peer exact request mismatch");
  }

 public:
  Adapter(BackendContext const& c, ShardPlanCandidate plan,
          bootstrap::HostControl* shared)
      : executor(c.id, c.rank, c.localDevices, std::move(plan)),
        workload(executor.plan().workload),
        ranks(c.ranks),
        control(shared) {}
  void prepare() override {
    if (control)
      executor.prepare(*control);
    else
      executor.prepare();
    ready = true;
  }
  void enqueue(NetworkOperation op, void const* input, void* output,
               size_t count, cudaStream_t stream) override {
    validate(op, count);
    executor.enqueue(input, output, stream);
  }
  void synchronize() override { executor.synchronize(); }
  bool initialized() const override { return ready; }
  bool idle() const override { return executor.idle(); }
  bool supportsGraphs() const override { return true; }
  size_t prepareGraph(NetworkOperation op, void const* input, void* output,
                      size_t count) override {
    validate(op, count);
    return executor.prepareGraph(input, output);
  }
  void launchGraph(size_t id, cudaStream_t stream) override {
    executor.launchGraph(id, stream);
  }
  void releaseGraph(size_t id) override { executor.releaseGraph(id); }
  std::string configurationIdentity() const override {
    return executor.plan().plan.id;
  }
};
}  // namespace
BackendRegistration plannedPeerBackend(ShardPlanCandidate plan,
                                       bootstrap::HostControl* control) {
  auto dtype = plan.workload.dtype;
  bool host = plan.plan.localStorage == ShardLocalStorage::MappedHost;
  return {
      {host                                                  ? "host-shards"
       : plan.plan.localStorage == ShardLocalStorage::Hybrid ? "mixed-shards"
                                                             : "peer-shards",
       "",
       {},
       dtype,
       false,
       false,
       1,
       32},
      [control] {
        return control ? NetworkId{} : PlannedPeerCollectives::createUniqueId();
      },
      [plan = std::move(plan), control](BackendContext const& c) {
        return std::make_unique<Adapter>(c, plan, control);
      }};
}
std::vector<ShardPlanOptions> peerShardCatalogue(
    Topology const& t, Workload const& w, ShardPreparationOptions const& policy,
    unsigned multiprocessors, bool allowPeer, bool allowHost) {
  std::vector<ShardPlanOptions> result;
  if (!policy.enabled || !multiprocessors) return result;
  if (!policy.maxChannels || policy.maxChannels > 32 || !policy.maxCandidates ||
      policy.maxCandidates > 32 ||
      (policy.reductionOrder != ReductionOrder::SourceOrder &&
       policy.reductionOrder != ReductionOrder::Reassociate))
    throw std::invalid_argument("invalid shard preparation policy");
  for (auto protocol : policy.localProtocols)
    if (protocol != Protocol::LoadStore && protocol != Protocol::Packet &&
        protocol != Protocol::BulkCopy)
      throw std::invalid_argument("invalid local shard protocol policy");
  if (t.devices.empty()) return result;
  unsigned limit = std::min(policy.maxChannels, multiprocessors);
  // Bound compilation size with larger tensors, rather than dropping an
  // algorithm because of GPU model or participant count.
  size_t small = 4096;
  while (small < (1UL << 20) && w.bytes / small > 1024) small *= 2;
  for (auto algorithm :
       {Algorithm::Ring, Algorithm::Tree, Algorithm::Hierarchical})
    for (auto protocol :
         {Protocol::LoadStore, Protocol::Packet, Protocol::BulkCopy}) {
      if (!policy.localProtocols.empty() &&
          std::find(policy.localProtocols.begin(), policy.localProtocols.end(),
                    protocol) == policy.localProtocols.end())
        continue;
      size_t copyLimit = copyShardChunkLimit(w, t.devices.size());
      std::vector<size_t> chunks =
          protocol == Protocol::BulkCopy
              ? std::vector<size_t>{std::min<size_t>(65536, copyLimit),
                                    std::min<size_t>(262144, copyLimit),
                                    copyLimit}
              : std::vector<size_t>{small,
                                    std::min<size_t>(small * 16, 1UL << 20)};
      for (auto storage :
           {ShardLocalStorage::Device, ShardLocalStorage::MappedHost,
            ShardLocalStorage::Hybrid})
        for (bool preferHost : {false, true})
          for (auto transfer : {PeerTransfer::Pull, PeerTransfer::Push})
            for (size_t chunk : chunks)
              for (unsigned channels :
                   {1u, std::min(4u, limit),
                    unsigned(std::min<size_t>(
                        limit, shardChunkCount(w, t.devices.size(), chunk))),
                    limit})
                for (unsigned threads : {128u, 512u}) {
                  if ((storage == ShardLocalStorage::Device && !allowPeer) ||
                      (storage == ShardLocalStorage::MappedHost &&
                       !allowHost) ||
                      (storage == ShardLocalStorage::Hybrid &&
                       (!allowPeer || !allowHost)) ||
                      (preferHost && storage != ShardLocalStorage::Hybrid) ||
                      (!policy.localStoragePolicies.empty() &&
                       std::find(policy.localStoragePolicies.begin(),
                                 policy.localStoragePolicies.end(),
                                 storage) == policy.localStoragePolicies.end()))
                    continue;
                  ShardPlanOptions o;
                  o.algorithm = algorithm;
                  o.reductionOrder = policy.reductionOrder;
                  o.transfer = transfer;
                  o.protocol = protocol;
                  o.localStorage = storage;
                  o.preferHostAcrossNuma = preferHost;
                  o.peerMask = policy.peerMask;
                  o.chunkBytes = chunk;
                  o.channels = channels;
                  o.threads = threads;
                  // Avoid redundant configurations on small communication
                  // domains.
                  bool duplicate = std::any_of(
                      result.begin(), result.end(), [&](auto const& previous) {
                        return previous.algorithm == o.algorithm &&
                               previous.protocol == o.protocol &&
                               previous.localStorage == o.localStorage &&
                               previous.preferHostAcrossNuma ==
                                   o.preferHostAcrossNuma &&
                               previous.transfer == o.transfer &&
                               previous.chunkBytes == o.chunkBytes &&
                               previous.channels == o.channels &&
                               previous.threads == o.threads;
                      });
                  if (!duplicate) result.push_back(o);
                }
    }
  return result;
}
}  // namespace uccl_lite::runtime
