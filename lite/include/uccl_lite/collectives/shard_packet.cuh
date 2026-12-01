#pragma once
#include "uccl_lite/collectives/shard_device.cuh"
#include <mscclpp/packet_device.hpp>

namespace uccl_lite::collective::shard_device {
static __device__ __forceinline__ void awaitPacketCredit(uint32_t const* p,
                                                         uint32_t sequence) {
  uint32_t value;
  do {
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(value)
                 : "l"(p)
                 : "memory");
    if (value != sequence) __nanosleep(64);
  } while (value != sequence);
}
static __device__ __forceinline__ void retirePackets(uint32_t* p,
                                                     uint32_t sequence) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(sequence)
               : "memory");
}
// Each thread runs an independent pair through the entire shard DAG. Packets
// carry their own readiness; one credit retires up to 32 packets after a warp
// join. No whole-chunk join precedes forwarding. Per-warp last-sent sequences
// handle tails that leave some groups untouched. Credits live at the sender:
// push writers and readers poll
// local memory, with directed peer stores returning ownership. Packet pull
// remains a distinct measured alternative and polls remote payload flags.
template <class T, class Bits>
static __global__ void executePackets(Program program, T const* input,
                                      T* output) {
#ifdef FLASHINFER_ENABLE_PROFILER
  using namespace flashinfer;
#endif
  [[maybe_unused]] TraceClosure trace;
  PROFILER_INIT(program, unused, trace, 0, 1, threadIdx.x == 0);
  __shared__ uint64_t epoch;
  unsigned channel = blockIdx.x;
  if (!threadIdx.x) epoch = program.sent[channel]++;
  __syncthreads();
  size_t capacity = (program.chunk / sizeof(float) + 1) / 2;
  size_t creditGroups = (capacity + 31) / 32;
  unsigned lane = threadIdx.x % 32;
  size_t pitch = (program.chunk + 255) / 256 * 256;
  size_t packetBytes =
      (capacity * sizeof(mscclpp::LL16Packet) + 255) / 256 * 256;
  auto storage = [&](char* base, int peer) {
    return base + program.channels * pitch +
           (size_t(peer) * program.channels + channel) * program.stride;
  };
  auto tokens = [&](int peer) {
    return program.packetSent +
           (size_t(peer) * program.channels + channel) * creditGroups;
  };
  size_t drainStart = program.starts[channel + 1];
  for (size_t begin = program.starts[channel];
       begin < program.starts[channel + 1];) {
    auto shard = program.instructions[begin];
    if (shard.opcode == ShardOpcode::Drain) {
      drainStart = begin;
      break;
    }
    size_t end = begin + 1;
    while (end < program.starts[channel + 1]) {
      auto next = program.instructions[end];
      if (next.count != shard.count || next.offset != shard.offset ||
          next.owner != shard.owner)
        break;
      ++end;
    }
    bool gather = program.collective == Collective::AllGather;
    size_t inputOffset =
        gather ? shard.offset - size_t(shard.owner) * program.shardElements
               : shard.offset;
    size_t outputOffset =
        program.collective == Collective::ReduceScatter
            ? shard.offset - size_t(program.rank) * program.shardElements
            : shard.offset;
    for (size_t base = threadIdx.x / 32 * 32; base < (shard.count + 1) / 2;
         base += blockDim.x) {
      size_t packet = base + lane, group = base / 32;
      unsigned active =
          __ballot_sync(0xffffffff, packet < (shard.count + 1) / 2);
      if (packet >= (shard.count + 1) / 2) continue;
      size_t element = packet * 2;
      uint2 value = make_uint2(0, 0);
      for (size_t index = begin; index < end; ++index) {
        auto s = program.instructions[index];
        if (s.opcode == ShardOpcode::Load ||
            s.opcode == ShardOpcode::AddInput) {
          [[maybe_unused]] unsigned event =
              s.opcode == ShardOpcode::Load ? 0 : 1;
          PROFILER_EVENT_START(trace, event);
          uint32_t a, b = 0;
          if (gather) {
            a = reinterpret_cast<Bits const*>(input)[inputOffset + element];
            if (element + 1 < shard.count)
              b = reinterpret_cast<Bits const*>(
                  input)[inputOffset + element + 1];
          } else {
            a = __float_as_uint(
                FloatAccumulator<T>::load(input[inputOffset + element]));
            if (element + 1 < shard.count)
              b = __float_as_uint(
                  FloatAccumulator<T>::load(input[inputOffset + element + 1]));
            float seedA = s.opcode == ShardOpcode::AddInput
                              ? __uint_as_float(value.x)
                              : 0.0f;
            float seedB = s.opcode == ShardOpcode::AddInput
                              ? __uint_as_float(value.y)
                              : 0.0f;
            a = __float_as_uint(__fadd_rn(seedA, __uint_as_float(a)));
            b = __float_as_uint(__fadd_rn(seedB, __uint_as_float(b)));
          }
          value = make_uint2(a, b);
          PROFILER_EVENT_END(trace, event);
        } else if (s.opcode == ShardOpcode::Send) {
          auto* slot =
              program.packetBuffers
                  ? static_cast<char*>(program.packetBuffers[s.peerBuffer])
              : program.transfer == PeerTransfer::Push
                  ? storage(program.remote[s.peer], program.rank)
                  : storage(program.local, s.peer);
          auto* credit =
              (program.packetBuffers
                   ? static_cast<uint32_t*>(
                         program.packetBuffers[s.creditBuffer])
                   : reinterpret_cast<uint32_t*>(
                         storage(program.local, s.peer) + packetBytes)) +
              group;
          uint64_t sequence = epoch * s.messages + s.sequence;
          PROFILER_EVENT_START(trace, 3);
          if (!lane) {
            uint64_t previous = tokens(s.peer)[group];
            if (previous) awaitPacketCredit(credit, uint32_t(previous));
            tokens(s.peer)[group] = sequence;
          }
          __syncwarp(active);
          PROFILER_EVENT_END(trace, 3);
          PROFILER_EVENT_START(trace, 4);
          reinterpret_cast<mscclpp::LL16Packet*>(slot)[packet].write(
              value, uint32_t(sequence));
          PROFILER_EVENT_END(trace, 4);
        } else if (s.opcode == ShardOpcode::Receive ||
                   s.opcode == ShardOpcode::ReceiveReduce ||
                   s.opcode == ShardOpcode::ReceiveAdd) {
          auto* slot =
              program.packetBuffers
                  ? static_cast<char*>(program.packetBuffers[s.peerBuffer])
              : program.transfer == PeerTransfer::Push
                  ? storage(program.local, s.peer)
                  : storage(program.remote[s.peer], program.rank);
          uint32_t sequence = uint32_t(epoch * s.messages + s.sequence);
          PROFILER_EVENT_START(trace, 6);
          uint2 incoming =
              reinterpret_cast<mscclpp::LL16Packet const*>(slot)[packet].read(
                  sequence, -1);
          PROFILER_EVENT_END(trace, 6);
          // Every participating lane holds its payload in registers before the
          // leader returns credit. A short final group names only live lanes.
          PROFILER_EVENT_START(trace, 8);
          __syncwarp(active);
          auto* credit =
              (program.packetBuffers
                   ? static_cast<uint32_t*>(
                         program.packetBuffers[s.creditBuffer])
                   : reinterpret_cast<uint32_t*>(
                         storage(program.remote[s.peer], program.rank) +
                         packetBytes)) +
              group;
          if (!lane) retirePackets(credit, sequence);
          PROFILER_EVENT_END(trace, 8);
          PROFILER_EVENT_START(trace, 7);
          if (s.opcode == ShardOpcode::ReceiveReduce) {
            value.x = __float_as_uint(__fadd_rn(__uint_as_float(value.x),
                                                __uint_as_float(incoming.x)));
            value.y = __float_as_uint(__fadd_rn(__uint_as_float(value.y),
                                                __uint_as_float(incoming.y)));
          } else {
            value = incoming;
            if (s.opcode == ShardOpcode::ReceiveAdd) {
              value.x = __float_as_uint(__fadd_rn(
                  __uint_as_float(value.x),
                  FloatAccumulator<T>::load(input[inputOffset + element])));
              if (element + 1 < shard.count)
                value.y = __float_as_uint(
                    __fadd_rn(__uint_as_float(value.y),
                              FloatAccumulator<T>::load(
                                  input[inputOffset + element + 1])));
            }
          }
          PROFILER_EVENT_END(trace, 7);
        } else if (s.opcode == ShardOpcode::Store) {
          PROFILER_EVENT_START(trace, 2);
          if (gather) {
            reinterpret_cast<Bits*>(output)[outputOffset + element] =
                Bits(value.x);
            if (element + 1 < shard.count)
              reinterpret_cast<Bits*>(output)[outputOffset + element + 1] =
                  Bits(value.y);
          } else {
            output[outputOffset + element] =
                FloatAccumulator<T>::store(__uint_as_float(value.x));
            if (element + 1 < shard.count)
              output[outputOffset + element + 1] =
                  FloatAccumulator<T>::store(__uint_as_float(value.y));
          }
          PROFILER_EVENT_END(trace, 2);
        }
      }
    }
    begin = end;
  }
  // Each warp leader retires every group it produced, including tails from
  // prior ranges. An unused last-sent value is distinct from wire-tag wrap.
  for (size_t index = drainStart; index < program.starts[channel + 1];
       ++index) {
    auto s = program.instructions[index];
    int peer = s.peer;
    auto* credits =
        program.packetBuffers
            ? static_cast<uint32_t*>(program.packetBuffers[s.creditBuffer])
            : reinterpret_cast<uint32_t*>(storage(program.local, peer) +
                                          packetBytes);
    if (!lane)
      for (size_t group = threadIdx.x / 32; group < creditGroups;
           group += blockDim.x / 32) {
        uint64_t sequence = tokens(peer)[group];
        PROFILER_EVENT_START(trace, 3);
        if (sequence) awaitPacketCredit(credits + group, uint32_t(sequence));
        PROFILER_EVENT_END(trace, 3);
      }
  }
}
}  // namespace uccl_lite::collective::shard_device
