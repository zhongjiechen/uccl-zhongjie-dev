#include "uccl_lite/runtime/preparation_policy.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
#include <limits>
#include <unistd.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
template <class F>
void rejects(F f) {
  bool rejected = false;
  try {
    f();
  } catch (std::exception const&) {
    rejected = true;
  }
  assert(rejected);
}
int main() {
  PreparationRecord r;
  r.identity = "exact hardware, software, request and pool fixture";
  r.accelerated = true;
  r.samples.assign(18, 100);
  r.baselineSamples.assign(18, 200);
  auto encoded = encodePreparationRecord(r);
  auto restored = decodePreparationRecord(encoded);
  assert(restored.identity == r.identity && restored.samples == r.samples);
  rejects([&] { decodePreparationRecord(encoded + "extra"); });
  rejects(
      [&] { decodePreparationRecord(encoded.substr(0, encoded.size() / 2)); });
  auto bad = r;
  bad.samples.resize(17);
  rejects([&] { encodePreparationRecord(bad); });
  bad = r;
  bad.samples[0] = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { encodePreparationRecord(bad); });
  bad = r;
  bad.samples[0] = 201;
  rejects([&] { encodePreparationRecord(bad); });
  bad = r;
  bad.sharded = true;
  rejects([&] { encodePreparationRecord(bad); });
  CollectiveRequest request{NetworkOperation::AllReduce, 1024,
                            std::vector<RankBufferLayout>(4, {false, 256})};
  auto key = [&](CollectiveRequest const& q,
                 ScalarType type = ScalarType::Float32, size_t capacity = 4096,
                 bool graph = false,
                 ReductionOrder order = ReductionOrder::SourceOrder) {
    return preparationRequestKey(q, type, capacity, graph, order);
  };
  auto original = key(request);
  auto changed = request;
  changed.count /= 2;
  assert(key(changed) != original);
  changed = request;
  changed.operation = NetworkOperation::AllGather;
  assert(key(changed) != original);
  changed = request;
  changed.layouts[1].inPlace = true;
  assert(key(changed) != original);
  changed = request;
  changed.layouts[2].alignment = 128;
  assert(key(changed) != original);
  assert(key(request, ScalarType::BFloat16) != original);
  assert(key(request, ScalarType::Float32, 8192) != original);
  assert(key(request, ScalarType::Float32, 4096, true) != original);
  assert(key(request, ScalarType::Float32, 4096, false,
             ReductionOrder::Reassociate) != original);
  auto directory = "build/preparation-record-check-" + std::to_string(getpid());
  assert(!loadPreparationRecord(directory, r.identity));
  savePreparationRecord(directory, r);
  assert(loadPreparationRecord(directory, r.identity)->samples == r.samples);
  assert(!loadPreparationRecord(directory, r.identity + ";new-build"));
  auto negative = r;
  negative.accelerated = false;
  negative.backend = 2;
  negative.samples.clear();
  negative.baselineSamples.clear();
  savePreparationRecord(directory, negative);
  assert(!loadPreparationRecord(directory, r.identity)->accelerated);
  std::filesystem::remove_all(directory);
  std::cout << "PASS: exact request keys, malformed/insufficient evidence, "
               "contradictory timing, stale identity and atomic replacement\n";
}
