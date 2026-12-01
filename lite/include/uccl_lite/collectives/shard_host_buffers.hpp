#pragma once
#include "uccl_lite/collectives/mapped_host_region.hpp"
#include "uccl_lite/shard_plan.hpp"
#include <memory>
#include <set>

namespace uccl_lite::collective {
// Per-buffer placement shared by local and distributed executors. Every rank
// participates in descriptor agreement, but only same-host users import pages.
class ShardHostBuffers {
  std::vector<std::unique_ptr<MappedHostRegion>> regions;
  std::vector<size_t> offsets, bytes;
  std::set<int> required;

 public:
  template <class Gather, class Agree, class Barrier>
  void prepare(ShardExecutionPlan const& p, int rank, Gather gather,
               Agree agreed, Barrier barrier) {
    size_t ranks = p.rankOrder.size();
    offsets.resize(p.buffers.size());
    bytes.resize(ranks);
    regions.resize(ranks);
    for (size_t i = 0; i < p.buffers.size(); ++i) {
      auto const& b = p.buffers[i];
      if (b.storage != Transport::Host) continue;
      bool control = b.kind == PlanBuffer::Kind::Ready ||
                     b.kind == PlanBuffer::Kind::Credit;
      if (p.protocol == Protocol::LoadStore && control) continue;
      offsets[i] = bytes[b.rank];
      bytes[b.rank] += (b.bytes + 255) / 256 * 256;
      if (p.protocol == Protocol::LoadStore) bytes[b.rank] += 256;
    }
    if (p.protocol == Protocol::LoadStore)
      for (size_t i = 0; i < p.buffers.size(); ++i) {
        auto const& b = p.buffers[i];
        if (b.storage != Transport::Host ||
            (b.kind != PlanBuffer::Kind::Ready &&
             b.kind != PlanBuffer::Kind::Credit))
          continue;
        auto kind = p.transfer == PeerTransfer::Push ? PlanBuffer::Kind::Inbox
                                                     : PlanBuffer::Kind::Outbox;
        size_t payload = 0;
        for (; payload < p.buffers.size(); ++payload) {
          auto const& data = p.buffers[payload];
          if (data.storage == Transport::Host && data.kind == kind &&
              data.rank == b.rank && data.peer == b.peer &&
              data.channel == b.channel)
            break;
        }
        if (payload == p.buffers.size())
          throw std::invalid_argument("host control without payload");
        offsets[i] = offsets[payload] + (p.chunkBytes + 255) / 256 * 256 +
                     (b.kind == PlanBuffer::Kind::Credit ? 128 : 0);
      }
    for (auto const& s : p.instructions)
      if (s.rank == rank && s.peer >= 0)
        for (size_t id : {s.peerBuffer, s.creditBuffer, s.readyBuffer})
          if (id < p.buffers.size() && p.buffers[id].storage == Transport::Host)
            required.insert(p.buffers[id].rank);
    MappedHostRegion::Descriptor own{};
    agreed([&] {
      if (bytes[rank]) {
        regions[rank] = std::make_unique<MappedHostRegion>();
        regions[rank]->create(bytes[rank], p.hostNumaNodes.at(rank));
        own = regions[rank]->descriptor();
      }
    });
    auto descriptions = gather(own);
    agreed([&] {
      long page = sysconf(_SC_PAGESIZE);
      if (page <= 0) throw std::runtime_error("host page size unavailable");
      for (int owner : required) {
        auto const& d = descriptions.at(owner);
        if (p.hosts.at(owner) != p.hosts.at(rank) ||
            d.bytes != (bytes[owner] + page - 1) / page * page ||
            d.numa != p.hostNumaNodes.at(owner))
          throw std::invalid_argument(
              "host buffer domain/layout/placement mismatch");
        if (!regions[owner]) {
          regions[owner] = std::make_unique<MappedHostRegion>();
          regions[owner]->open(d);
        }
        regions[owner]->registerGpu();
      }
    });
    barrier();
    agreed([&] {
      if (regions[rank]) regions[rank]->unlinkName();
    });
  }
  void addresses(ShardExecutionPlan const& p, std::vector<void*>& gpu,
                 std::vector<void*>* cpu = nullptr) const {
    for (size_t i = 0; i < p.buffers.size(); ++i) {
      auto const& b = p.buffers[i];
      if (b.storage == Transport::Host && required.count(b.rank)) {
        gpu.at(i) = regions[b.rank]->deviceAddress() + offsets[i];
        if (cpu) cpu->at(i) = regions[b.rank]->hostAddress() + offsets[i];
      }
    }
  }
  char* ownAddress(int rank) const {
    return regions.at(rank) ? regions[rank]->deviceAddress() : nullptr;
  }
};
}  // namespace uccl_lite::collective
