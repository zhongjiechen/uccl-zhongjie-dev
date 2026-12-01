#pragma once
#include "uccl_lite/runtime/collective_backend.hpp"
#include "uccl_lite/shard_plan.hpp"

namespace uccl_lite::bootstrap {
class HostControl;
}
namespace mscclpp {
class TcpBootstrap;
}

namespace uccl_lite::runtime {
// Additive constructor policy; old public option/selection layouts are stable.
struct ShardPreparationOptions {
  bool enabled = true;
  ReductionOrder reductionOrder = ReductionOrder::SourceOrder;
  unsigned maxChannels = 32, maxCandidates = 24;
  // Empty admits all local protocols to qualification; network policy is
  // independent. A restriction does not bypass capability or timing checks.
  std::vector<Protocol> localProtocols;
  std::vector<ShardLocalStorage> localStoragePolicies;
  // Rank-ordered path restriction, intersected with discovered peer access.
  std::vector<bool> peerMask;
};
struct ShardTrialEvidence {
  ShardPlanOptions options;
  std::string identity;
  PlanEstimate model;
  bool correct = false, qualified = false;
  std::vector<double> samples, baselineSamples;
};
struct LocalSelection;
struct LocalShardSelection {
  // Preserve all original trials when the legacy Peer slot reports a shard
  // winner.
  std::shared_ptr<LocalSelection const> legacy;
  std::vector<ShardTrialEvidence> trials;
  std::shared_ptr<ShardPlanCandidate const> selected;
};
struct DistributedShardSelection {
  std::vector<ShardTrialEvidence> trials;
  std::shared_ptr<ShardPlanCandidate const> selected;
  ShardPlanOptions selectedOptions;
  std::string fabricIdentity;
};
BackendRegistration plannedDistributedBackend(
    Workload, ShardPlanOptions,
    std::shared_ptr<mscclpp::TcpBootstrap> control = {});
BackendRegistration plannedPeerBackend(ShardPlanCandidate,
                                       bootstrap::HostControl* = nullptr);
// Deterministic catalogue; no resource creation or timing. Exact measured
// admission happens later in prepare. The SM limit comes from live capability.
std::vector<ShardPlanOptions> peerShardCatalogue(
    Topology const&, Workload const&, ShardPreparationOptions const&,
    unsigned multiprocessors, bool allowPeer = true, bool allowHost = false);
}  // namespace uccl_lite::runtime
