#pragma once
#include "uccl_lite/collectives.h"
#include "uccl_lite/shard_plan.hpp"

namespace mscclpp {
class TcpBootstrap;
}
namespace uccl_lite {
// One GPU per process; actual host/UUID/P2P/NIC discovery, arbitrary host
// populations, exact cached plan. MPI/NCCL are not linked into the executor.
class PlannedDistributedCollectives {
 public:
  static NetworkId createUniqueId();
  PlannedDistributedCollectives(NetworkId, int rank, int ranks, int device,
                                Workload, ShardPlanOptions = {});
  ~PlannedDistributedCollectives();
  PlannedDistributedCollectives(PlannedDistributedCollectives const&) = delete;
  PlannedDistributedCollectives& operator=(
      PlannedDistributedCollectives const&) = delete;
  void prepare();
  void prepare(std::shared_ptr<mscclpp::TcpBootstrap>);
  // Collective passive discovery/compilation, before buffer registrations or
  // workers. A later prepare on this same control constructs its resources.
  void inspect(std::shared_ptr<mscclpp::TcpBootstrap>);
  void enqueue(void const*, void*, cudaStream_t);
  void synchronize();
  bool idle() const;
  size_t prepareGraph(void const*, void*);
  void launchGraph(size_t, cudaStream_t);
  void releaseGraph(size_t);
  ShardFabric const& fabric() const;
  ShardPlanCandidate const& plan() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace uccl_lite
