#pragma once
#include "uccl_lite/runtime/collective_backend.hpp"
#include "uccl_lite/shard_plan.hpp"
#include <optional>

namespace uccl_lite::runtime {
enum class PreparationMode { Online, Calibrate };
// Calibration is an explicit, potentially expensive operation. Online prepare
// only consumes exact-context evidence; a miss retains the caller backend.
// Additive policy keeps the existing preparation option layouts ABI-stable.
struct PreparationPolicy {
  PreparationMode mode = PreparationMode::Online;
  std::string evidenceDirectory;
};
struct PreparationRecord {
  std::string identity;
  int backend = 0;
  bool accelerated = false, sharded = false;
  ShardPlanOptions shard;
  std::string planIdentity, networkProfile;
  std::vector<int> parents, order, rails;
  std::vector<std::string> configurations;
  std::vector<double> samples, baselineSamples;
};
// GPU identity/topology are fixed for a communicator lifetime. These mutable
// process settings are rechecked before reusing its discovery snapshot.
std::string preparationProcessIdentity();
std::string preparationSoftwareIdentity();
std::string preparationRequestKey(CollectiveRequest const&, ScalarType,
                                  size_t capacity, bool graph, ReductionOrder);
std::string encodePreparationRecord(PreparationRecord const&);
PreparationRecord decodePreparationRecord(std::string const&);
std::optional<PreparationRecord> loadPreparationRecord(
    std::string const& directory, std::string const& identity);
void savePreparationRecord(std::string const& directory,
                           PreparationRecord const&);
}  // namespace uccl_lite::runtime
