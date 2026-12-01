#pragma once
#include <cstddef>
#include <cstdint>

namespace uccl_lite::collective {
// GPU/CPU mailboxes, separate cache lines and one writer per word. GPU release
// publishes a staged payload; CPU release publishes only flushed RDMA data.
struct alignas(128) ShardCreditWord {
  uint64_t value = 0;
};
struct ShardMailbox {
  ShardCreditWord request, visible, retired, credit;
};
struct ShardNetworkFlow {
  // Payload overrides also serve mapped-host local edges; only RDMA edges
  // have a CPU mailbox. Local ready/consumed words follow the payload slot.
  ShardMailbox* mailbox = nullptr;
  char* inbox = nullptr;
  char* outbox = nullptr;
};
}  // namespace uccl_lite::collective
