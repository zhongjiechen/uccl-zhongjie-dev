#include "peer_fixture.hpp"
#include "uccl_lite/shard_plan.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
using namespace uccl_lite;
Topology topology(int n, int sparse) {
  Topology t;
  t.identity = "shard-fixture";
  t.devices.resize(n);
  std::iota(t.devices.begin(), t.devices.end(), 0);
  t.numaNodes.resize(n);
  t.mappedHost.assign(n, true);
  t.peerAccess.resize(n * n);
  for (int r = 0; r < n; ++r) {
    t.numaNodes[r] = r < (n + 1) / 2 ? 0 : 1;
    for (int q = 0; q < n; ++q)
      t.peerAccess[r * n + q] =
          r == q || !sparse ||
          (sparse == 1 ? abs(r - q) == 1 : r == 0 || q == 0);
  }
  syntheticPeerModel(t);
  return t;
}
float input(int r, size_t i) { return float((r + 1) * (int(i % 17) - 8)); }
void execute(ShardPlanCandidate const& c) {
  using Key = std::tuple<int, int, unsigned>;
  auto const& p = c.plan;
  size_t n = p.rankOrder.size(),
         elements = c.workload.bytes / scalarBytes(c.workload.dtype);
  bool ag = c.workload.collective == Collective::AllGather;
  std::map<Key, std::vector<float>> scratch, messages;
  std::vector<std::vector<float>> output(n, std::vector<float>(elements, -999));
  for (auto const& s : p.instructions) {
    auto& data = scratch[{s.rank, -1, s.channel}];
    if (s.opcode == ShardOpcode::Load) {
      data.resize(s.count);
      for (size_t i = 0; i < s.count; ++i)
        data[i] =
            input(s.rank, ag ? (s.offset + i) % (elements / n) : s.offset + i);
    } else if (s.opcode == ShardOpcode::AddInput) {
      for (size_t i = 0; i < s.count; ++i)
        data[i] += input(s.rank, s.offset + i);
    } else if (s.opcode == ShardOpcode::Send) {
      messages[{s.rank, s.peer, s.channel}] = data;
    } else if (s.opcode == ShardOpcode::Receive ||
               s.opcode == ShardOpcode::ReceiveReduce ||
               s.opcode == ShardOpcode::ReceiveAdd) {
      auto const& msg = messages.at({s.peer, s.rank, s.channel});
      if (s.opcode == ShardOpcode::Receive ||
          s.opcode == ShardOpcode::ReceiveAdd)
        data = msg;
      else
        for (size_t i = 0; i < s.count; ++i) data[i] += msg[i];
      if (s.opcode == ShardOpcode::ReceiveAdd)
        for (size_t i = 0; i < s.count; ++i)
          data[i] += input(s.rank, s.offset + i);
    } else if (s.opcode == ShardOpcode::Store) {
      std::copy(data.begin(), data.end(), output[s.rank].begin() + s.offset);
    }
  }
  for (size_t r = 0; r < n; ++r)
    for (size_t i = 0; i < elements; ++i) {
      if (c.workload.collective == Collective::ReduceScatter &&
          i / (elements / n) != r)
        continue;
      float expected =
          ag ? input(int(i / (elements / n)), i % (elements / n)) : 0;
      if (!ag)
        for (size_t source = 0; source < n; ++source)
          expected += input(int(source), i);
      assert(output[r][i] == expected);
    }
}
void rejected(ShardPlanCandidate const& c) {
  bool reject = false;
  try {
    validateShardPlan(c);
  } catch (std::invalid_argument const&) {
    reject = true;
  }
  assert(reject);
}
int main() {
  size_t cases = 0;
  for (int mode : {0, 1, 2, 3, 4, 5, 6, 7, 8})
    for (auto transfer : {PeerTransfer::Push, PeerTransfer::Pull})
      for (size_t count : {size_t(1), size_t(37)})
        for (int n : {1, 2, 3, 4, 8, 9, 32})
          for (int sparse : {0, 1, 2})
            for (auto algorithm :
                 {Algorithm::Ring, Algorithm::Tree, Algorithm::Hierarchical})
              for (auto reduction :
                   {ReductionOrder::SourceOrder, ReductionOrder::Reassociate})
                for (auto op : {Collective::AllReduce, Collective::AllGather,
                                Collective::ReduceScatter}) {
                  bool host = mode == 2 || mode == 4 || mode == 5;
                  bool hybrid = mode >= 6;
                  if ((host || hybrid) && sparse != 0) continue;
                  auto t = topology(n, sparse);
                  if (host)
                    std::fill(t.peerAccess.begin(), t.peerAccess.end(), false);
                  if (hybrid)
                    for (int a = 0; a < n; ++a)
                      for (int b = 0; b < n; ++b)
                        t.peerAccess[a * n + b] =
                            t.numaNodes[a] == t.numaNodes[b];
                  ShardPlanOptions o;
                  o.algorithm = algorithm;
                  o.protocol = mode >= 3 ? Protocol::BulkCopy
                               : mode    ? Protocol::Packet
                                         : Protocol::LoadStore;
                  o.localStorage = hybrid ? ShardLocalStorage::Hybrid
                                   : host ? ShardLocalStorage::MappedHost
                                          : ShardLocalStorage::Device;
                  o.transfer = transfer;
                  o.reductionOrder = reduction;
                  o.chunkBytes = 64;
                  o.channels = 3;
                  o.rankOrder = t.devices;
                  if (count > 1)
                    std::reverse(o.rankOrder.begin(), o.rankOrder.end());
                  if (n == 4) o.groups = {{3, 1, 0}, {2}};
                  Workload w{
                      op, ScalarType::Float32,
                      (op == Collective::AllReduce ? count : count * n) * 4,
                      false, 4};
                  auto c = compilePeerShardPlan(t, w, o);
                  if (host) {
                    assert(c.plan.peerEdges.empty());
                    assert(c.plan.localStorage ==
                           (n == 1 ? ShardLocalStorage::Device
                                   : ShardLocalStorage::MappedHost));
                  }
                  assert(
                      chooseShardPlan(t, w, true, {c}).candidates[0].eligible);
                  execute(c);
                  auto bad = c;
                  bad.plan.instructions[0].sources ^= 1;
                  rejected(bad);
                  assert(!chooseShardPlan(t, w, true, {bad})
                              .candidates[0]
                              .eligible);
                  bad = c;
                  bad.plan.buffers[0].lastUse++;
                  rejected(bad);
                  if (!c.plan.routes.empty()) {
                    bad = c;
                    ++bad.plan.routes[0].messages;
                    rejected(bad);
                    for (size_t i = 0; i < c.plan.instructions.size(); ++i)
                      if (c.plan.instructions[i].opcode == ShardOpcode::Send) {
                        bad = c;
                        ++bad.plan.instructions[i].sequence;
                        rejected(bad);
                        break;
                      }
                  }
                  for (size_t i = 0; i < c.plan.tasks.size(); ++i)
                    if (c.plan.instructions[i].opcode == ShardOpcode::Receive) {
                      bad = c;
                      bad.plan.tasks[i].dependencies.clear();
                      rejected(bad);
                      break;
                    }
                  if (n == 1) assert(c.plan.peerEdges.empty());
                  ++cases;
                }
  for (auto groups : {std::vector<std::vector<int>>{{0}, {1}},
                      {{0, 2}, {1, 3}},
                      {{2, 0, 3}, {1}},
                      {{0, 1, 2, 3}, {4, 5, 6, 7}}}) {
    int n = 0;
    for (auto const& group : groups) n += group.size();
    ShardFabric fabric;
    fabric.topology = topology(n, 0);
    fabric.hosts.resize(n);
    fabric.hostNumaNodes.resize(n);
    for (size_t h = 0; h < groups.size(); ++h)
      for (size_t i = 0; i < groups[h].size(); ++i) {
        int r = groups[h][i];
        fabric.hosts[r] = h;
        fabric.hostNumaNodes[r] = i % 2;
        fabric.topology.numaNodes[r] = i % 2;
      }
    for (int r = 0; r < n; ++r)
      fabric.topology.numaNodes[r] += 100 * fabric.hosts[r];
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b)
        if (fabric.hosts[a] != fabric.hosts[b]) {
          fabric.topology.peerAccess[a * n + b] = false;
          for (int rail = 0; rail < 2; ++rail) {
            auto id = "network:" + std::to_string(a) + ":" + std::to_string(b) +
                      ":" + std::to_string(rail);
            fabric.topology.paths.push_back({size_t(a),
                                             size_t(b),
                                             PathKind::PeerWrite,
                                             id,
                                             {10, 1, Evidence::Measured}});
            fabric.links.push_back(
                {a, b, Transport::Network, rail, rail, {}, id});
          }
        }
    for (auto op : {Collective::AllReduce, Collective::AllGather,
                    Collective::ReduceScatter})
      for (auto algorithm :
           {Algorithm::Ring, Algorithm::Tree, Algorithm::Hierarchical})
        for (auto order :
             {ReductionOrder::SourceOrder, ReductionOrder::Reassociate})
          for (auto storage :
               {ShardLocalStorage::Device, ShardLocalStorage::Hybrid})
            for (auto transfer : {PeerTransfer::Push, PeerTransfer::Pull})
              for (auto levels : {ShardHierarchyOrder::LocalFirst,
                                  ShardHierarchyOrder::NetworkFirst}) {
                if (algorithm != Algorithm::Hierarchical &&
                    levels == ShardHierarchyOrder::NetworkFirst)
                  continue;
                ShardPlanOptions option;
                option.algorithm = algorithm;
                option.reductionOrder = order;
                option.groups = groups;
                option.channels = 4;
                option.chunkBytes = 64;
                option.networkRails = 2;
                option.localStorage = storage;
                option.transfer = transfer;
                option.hierarchyOrder = levels;
                if (storage == ShardLocalStorage::Hybrid) {
                  option.peerMask.assign(n * n, true);
                  for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b)
                      if (fabric.hosts[a] == fabric.hosts[b] &&
                          fabric.hostNumaNodes[a] != fabric.hostNumaNodes[b])
                        option.peerMask[a * n + b] = false;
                }
                Workload w{
                    op, ScalarType::Float32,
                    size_t(op == Collective::AllReduce ? 129 : 129 * n) * 4,
                    false, 4};
                auto plan = compileShardPlan(fabric, w, option);
                execute(plan);
                assert(chooseShardPlan(fabric.topology, w, false, {plan})
                           .candidates[0]
                           .eligible);
                size_t transfers = 0;
                std::set<int> rails;
                for (size_t i = 0; i < plan.plan.instructions.size(); ++i) {
                  auto const& instruction = plan.plan.instructions[i];
                  if (instruction.opcode != ShardOpcode::NetworkWrite) continue;
                  ++transfers;
                  rails.insert(plan.plan.routes[instruction.route].sourceRail);
                  auto bad = plan;
                  bad.plan.tasks[i].dependencies.clear();
                  rejected(bad);
                  break;
                }
                assert(transfers);
                for (size_t i = 0; i < plan.plan.buffers.size(); ++i)
                  if (plan.plan.buffers[i].storage == Transport::Host) {
                    auto bad = plan;
                    bad.plan.buffers[i].storage = Transport::Peer;
                    rejected(bad);
                    break;
                  }
                ++cases;
              }
  }
  {
    ShardFabric f;
    f.topology = topology(8, 0);
    f.hosts = {0, 0, 0, 0, 1, 1, 1, 1};
    f.topology.numaNodes = {0, 0, 1, 1, 2, 2, 3, 3};
    for (int a = 0; a < 8; ++a)
      for (int b = 0; b < 8; ++b)
        if (f.hosts[a] != f.hosts[b]) {
          f.topology.peerAccess[a * 8 + b] = false;
          f.links.push_back({a, b, Transport::Network, 0, 0, {}, "network"});
        }
    Workload w{Collective::AllReduce, ScalarType::Float32, 512, false, 4};
    ShardPlanOptions o;
    o.algorithm = Algorithm::Hierarchical;
    o.reductionOrder = ReductionOrder::Reassociate;
    auto local = compileShardPlan(f, w, o);
    o.hierarchyOrder = ShardHierarchyOrder::NetworkFirst;
    auto cross = compileShardPlan(f, w, o);
    execute(local);
    execute(cross);
    auto transfers = [](auto const& p) {
      return std::count_if(
          p.plan.instructions.begin(), p.plan.instructions.end(),
          [](auto s) { return s.opcode == ShardOpcode::NetworkWrite; });
    };
    assert(local.plan.levels.size() == 2 && cross.plan.levels.size() == 3);
    assert(transfers(cross) > transfers(local));
  }
  auto t = topology(4, true);
  t.peerAccess[1] = false;
  bool reject = false;
  try {
    compilePeerShardPlan(
        t, {Collective::AllReduce, ScalarType::Float32, 4, false, 4});
  } catch (std::invalid_argument const&) {
    reject = true;
  }
  assert(reject);
  std::cout << "PASS: " << cases
            << " executable shard graphs; scalar tails, rank permutations, "
               "sparse paths, uneven groups, strict/partial reduction, credit "
               "and lifetime rejection\n";
}
