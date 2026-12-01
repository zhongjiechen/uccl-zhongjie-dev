#include "uccl_lite/collectives/planned_distributed.hpp"
#include "uccl_lite/runtime/shard_selection.hpp"
#include <stdexcept>

namespace uccl_lite::runtime {
namespace {
class Adapter : public CollectiveBackend {
  PlannedDistributedCollectives executor;
  Workload workload;
  int ranks;
  bool ready = false;
  std::shared_ptr<mscclpp::TcpBootstrap> control;
  void validate(NetworkOperation op, size_t count) const {
    auto expected = workload.collective == Collective::AllReduce
                        ? NetworkOperation::AllReduce
                    : workload.collective == Collective::AllGather
                        ? NetworkOperation::AllGather
                        : NetworkOperation::ReduceScatter;
    if (op != expected ||
        count != workload.bytes /
                     (scalarBytes(workload.dtype) *
                      (expected == NetworkOperation::AllReduce ? 1 : ranks)))
      throw std::invalid_argument("distributed shard request mismatch");
  }

 public:
  Adapter(BackendContext const& c, Workload w, ShardPlanOptions o,
          std::shared_ptr<mscclpp::TcpBootstrap> control)
      : executor(c.id, c.rank, c.ranks, c.device, w, std::move(o)),
        workload(w),
        ranks(c.ranks),
        control(std::move(control)) {}
  void prepare() override {
    if (control)
      executor.prepare(control);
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
  std::string configurationIdentity() const override {
    return executor.plan().plan.id + ";" + executor.fabric().topology.identity;
  }
  bool supportsGraphs() const override { return true; }
  size_t prepareGraph(NetworkOperation op, void const* input, void* output,
                      size_t count) override {
    validate(op, count);
    return executor.prepareGraph(input, output);
  }
  void launchGraph(size_t graph, cudaStream_t stream) override {
    executor.launchGraph(graph, stream);
  }
  void releaseGraph(size_t graph) override { executor.releaseGraph(graph); }
};
}  // namespace
BackendRegistration plannedDistributedBackend(
    Workload w, ShardPlanOptions o,
    std::shared_ptr<mscclpp::TcpBootstrap> control) {
  return {{"shard-fabric", "", {}, w.dtype, false, false, 1, 32},
          [control] {
            return control ? NetworkId{}
                           : PlannedDistributedCollectives::createUniqueId();
          },
          [w, o = std::move(o),
           control = std::move(control)](BackendContext const& c) {
            return std::make_unique<Adapter>(c, w, o, control);
          }};
}

}  // namespace uccl_lite::runtime
