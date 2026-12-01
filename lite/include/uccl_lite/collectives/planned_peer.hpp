#pragma once
#include "uccl_lite/collectives.h"
#include "uccl_lite/shard_plan.hpp"

namespace uccl_lite {
namespace bootstrap {
class HostControl;
}
// One process/GPU, connected reciprocal CUDA IPC graph. Immutable exact plan;
// no compilation, allocation, probes or host rendezvous during enqueue.
// Calls on one object are host serialized; different streams are event chained.
// This experimental executor requires caller qualification for admission.
class PlannedPeerCollectives {
 public:
  static NetworkId createUniqueId();
  PlannedPeerCollectives(NetworkId, int rank, std::vector<int> devices,
                         ShardPlanCandidate);
  ~PlannedPeerCollectives();
  PlannedPeerCollectives(PlannedPeerCollectives const&) = delete;
  PlannedPeerCollectives& operator=(PlannedPeerCollectives const&) = delete;
  void prepare();
  // Borrowed collective control for repeated qualification/retention. It must
  // outlive this executor; data movement never runs on the control channel.
  void prepare(bootstrap::HostControl&);
  void enqueue(void const* input, void* output, cudaStream_t);
  size_t prepareGraph(void const* input, void* output);
  void launchGraph(size_t, cudaStream_t);
  void releaseGraph(size_t);
  void synchronize();
  bool idle() const;
  ShardPlanCandidate const& plan() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
  void prepareWithControl(bootstrap::HostControl*);
};
}  // namespace uccl_lite
