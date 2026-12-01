#pragma once
#include "uccl_lite/collectives/device_primitives.cuh"
#include "uccl_lite/collectives/shard_transport.hpp"
#include "uccl_lite/shard_plan.hpp"
#ifdef FLASHINFER_ENABLE_PROFILER
#include <flashinfer/profiler.cuh>
#else
#define PROFILER_CLOSURE_PARAMS_DECL
#define PROFILER_PARAMS_DECL
#define PROFILER_INIT(...)
#define PROFILER_EVENT_START(...)
#define PROFILER_EVENT_END(...)
#endif

namespace uccl_lite::collective::shard_device {
// Each directed neighbor/channel has one slot. Only the sender writes ready;
// only the receiver writes consumed. No PCIe remote atomics are required.
static __device__ __forceinline__ uint64_t acquire(uint64_t const* p) {
  uint64_t value;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(value)
               : "l"(p)
               : "memory");
  return value;
}
static __device__ __forceinline__ void release(uint64_t* p, uint64_t value) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(value)
               : "memory");
}
static __device__ __forceinline__ uint64_t timer() {
  uint64_t value;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(value));
  return value;
}
static __device__ __forceinline__ void await(uint64_t const* p,
                                             uint64_t sequence,
                                             uint64_t* abort = nullptr) {
  uint64_t start = abort ? timer() : 0;
  uint64_t lastAbortCheck = start;
  bool first = true;
  while (acquire(p) < sequence) {
    if (abort) {
      uint64_t now = timer();
      // The abort word is host-mapped even for local GPU neighbor waits.
      // Avoid a PCIe host read on every readiness poll. Check immediately on
      // entry, then once per 100 us of polling; readiness and credits stay
      // unthrottled.
      if (first || now - lastAbortCheck >= 100000) {
        first = false;
        lastAbortCheck = now;
        if (acquire(abort) || now - start > 30000000000ULL) {
          release(abort, 1);
          return;
        }
      }
    }
    __nanosleep(64);
  }
}
struct Program {
  ShardInstruction const* instructions;
  size_t const* starts;
  char* local;
  char* const* remote;
  uint64_t* sent;
  uint64_t* received;
  size_t chunk, stride, shardElements;
  int rank, ranks;
  unsigned channels;
  Collective collective;
  ReductionOrder reductionOrder;
  PeerTransfer transfer;
  ShardNetworkFlow const* network = nullptr;
  uint64_t* abort = nullptr;
  uint64_t* packetSent = nullptr;
  // Optional addresses indexed by the executable PlanBuffer IDs. Mapped-host
  // packet plans use sparse per-owner regions; device plans keep their layout.
  void* const* packetBuffers = nullptr;
  PROFILER_PARAMS_DECL
};
#ifdef FLASHINFER_ENABLE_PROFILER
using flashinfer::ProfilerEntry;
#endif
struct TraceClosure {
  PROFILER_CLOSURE_PARAMS_DECL
};
template <class T, class Bits>
static __global__ void execute(Program program, T const* input, T* output) {
#ifdef FLASHINFER_ENABLE_PROFILER
  using namespace flashinfer;
#endif
  [[maybe_unused]] TraceClosure trace;
  PROFILER_INIT(program, unused, trace, 0, 1, threadIdx.x == 0);
  __shared__ int stopped;
  unsigned lane = blockIdx.x;
  auto* accumulator = reinterpret_cast<uint32_t*>(
      program.local + lane * (program.stride - 256));
  auto inbox = [&](char* base, int sender) {
    return base + program.channels * (program.stride - 256) +
           (size_t(sender) * program.channels + lane) * program.stride;
  };
  for (size_t task = program.starts[lane]; task < program.starts[lane + 1];
       ++task) {
    auto s = program.instructions[task];
    size_t counter = size_t(s.peer < 0 ? 0 : s.peer) * program.channels + lane;
    ShardNetworkFlow flow{};
    if (program.network && s.peer >= 0) flow = program.network[counter];
    bool gather = program.collective == Collective::AllGather;
    size_t inputOffset =
        gather ? s.offset - size_t(s.owner) * program.shardElements : s.offset;
    if (s.opcode == ShardOpcode::Send || s.opcode == ShardOpcode::Drain) {
      char* slot = flow.outbox ? flow.outbox
                   : program.transfer == PeerTransfer::Pull
                       ? inbox(program.local, s.peer)
                       : inbox(program.remote[s.peer], program.rank);
      auto* ready = reinterpret_cast<uint64_t*>(slot + program.stride - 256);
      auto* consumed = flow.mailbox ? &flow.mailbox->credit.value : ready + 16;
      PROFILER_EVENT_START(trace, (flow.mailbox ? 9 : 3));
      if (threadIdx.x == 0) {
        await(consumed, program.sent[counter], program.abort);
        stopped = program.abort && acquire(program.abort);
      }
      PROFILER_EVENT_END(trace, (flow.mailbox ? 9 : 3));
      __syncthreads();
      if (stopped) return;
      if (s.opcode == ShardOpcode::Drain) continue;
      PROFILER_EVENT_START(trace, (flow.mailbox ? 11 : 4));
      auto* destination = reinterpret_cast<uint32_t*>(slot);
      for (size_t i = threadIdx.x; i < s.count / 4; i += blockDim.x)
        collective::storePeerVector(
            destination + 4 * i,
            reinterpret_cast<uint4 const*>(accumulator)[i]);
      for (size_t i = (s.count / 4) * 4 + threadIdx.x; i < s.count;
           i += blockDim.x)
        static_cast<uint32_t volatile*>(destination)[i] = accumulator[i];
      PROFILER_EVENT_END(trace, (flow.mailbox ? 11 : 4));
      PROFILER_EVENT_START(trace, (flow.mailbox ? 13 : 5));
      // Every producing thread publishes its payload before thread zero can
      // release readiness. A fence by thread zero alone is insufficient.
      __threadfence_system();
      PROFILER_EVENT_END(trace, (flow.mailbox ? 13 : 5));
      __syncthreads();
      if (threadIdx.x == 0)
        release(flow.mailbox ? &flow.mailbox->request.value : ready,
                ++program.sent[counter]);
    } else if (s.opcode == ShardOpcode::Receive ||
               s.opcode == ShardOpcode::ReceiveReduce ||
               s.opcode == ShardOpcode::ReceiveAdd) {
      char* slot = flow.inbox ? flow.inbox
                   : program.transfer == PeerTransfer::Pull
                       ? inbox(program.remote[s.peer], program.rank)
                       : inbox(program.local, s.peer);
      auto* ready = reinterpret_cast<uint64_t*>(slot + program.stride - 256);
      PROFILER_EVENT_START(trace, (flow.mailbox ? 10 : 6));
      if (threadIdx.x == 0) {
        await(flow.mailbox ? &flow.mailbox->visible.value : ready,
              program.received[counter] + 1, program.abort);
        stopped = program.abort && acquire(program.abort);
      }
      PROFILER_EVENT_END(trace, (flow.mailbox ? 10 : 6));
      __syncthreads();
      if (stopped) return;
      PROFILER_EVENT_START(trace, (flow.mailbox ? 12 : 7));
      auto* source = reinterpret_cast<uint32_t const*>(slot);
      for (size_t i = threadIdx.x; i < s.count / 4; i += blockDim.x) {
        uint4 value = collective::loadPeerVector(source + 4 * i);
        if (s.opcode == ShardOpcode::ReceiveReduce)
          value = collective::addFloatVector(
              reinterpret_cast<uint4 const*>(accumulator)[i], value);
        if (s.opcode == ShardOpcode::ReceiveAdd) {
          auto* local = input + inputOffset + i * 4;
          uint4 contribution;
          if (reinterpret_cast<uintptr_t>(local) % (4 * sizeof(T)) == 0)
            contribution = collective::loadFour(local, false);
          else
            contribution = make_uint4(
                __float_as_uint(
                    collective::FloatAccumulator<T>::load(local[0])),
                __float_as_uint(
                    collective::FloatAccumulator<T>::load(local[1])),
                __float_as_uint(
                    collective::FloatAccumulator<T>::load(local[2])),
                __float_as_uint(
                    collective::FloatAccumulator<T>::load(local[3])));
          value = collective::addFloatVector(value, contribution);
        }
        reinterpret_cast<uint4*>(accumulator)[i] = value;
      }
      for (size_t i = (s.count / 4) * 4 + threadIdx.x; i < s.count;
           i += blockDim.x) {
        uint32_t bits = static_cast<uint32_t const volatile*>(source)[i];
        if (s.opcode == ShardOpcode::ReceiveAdd)
          bits = __float_as_uint(__fadd_rn(
              __uint_as_float(bits),
              collective::FloatAccumulator<T>::load(input[inputOffset + i])));
        accumulator[i] =
            s.opcode == ShardOpcode::ReceiveReduce
                ? __float_as_uint(__fadd_rn(__uint_as_float(accumulator[i]),
                                            __uint_as_float(bits)))
                : bits;
      }
      PROFILER_EVENT_END(trace, (flow.mailbox ? 12 : 7));
      __syncthreads();
      PROFILER_EVENT_START(trace, (flow.mailbox ? 14 : 8));
      if (threadIdx.x == 0)
        release(flow.mailbox ? &flow.mailbox->retired.value : ready + 16,
                ++program.received[counter]);
      PROFILER_EVENT_END(trace, (flow.mailbox ? 14 : 8));
    } else if (s.opcode == ShardOpcode::Load ||
               s.opcode == ShardOpcode::AddInput) {
      [[maybe_unused]] unsigned loadEvent =
          s.opcode == ShardOpcode::AddInput ? 1 : 0;
      PROFILER_EVENT_START(trace, loadEvent);
      size_t vectors =
          reinterpret_cast<uintptr_t>(input + inputOffset) % (4 * sizeof(T))
              ? 0
              : s.count / 4;
      for (size_t i = threadIdx.x; i < vectors; i += blockDim.x) {
        uint4 value = collective::loadFour(input + inputOffset + 4 * i, gather);
        if (!gather) {
          uint4 seed = s.opcode == ShardOpcode::AddInput
                           ? reinterpret_cast<uint4 const*>(accumulator)[i]
                           : make_uint4(0, 0, 0, 0);
          value = collective::addFloatVector(seed, value);
        }
        reinterpret_cast<uint4*>(accumulator)[i] = value;
      }
      for (size_t i = vectors * 4 + threadIdx.x; i < s.count; i += blockDim.x) {
        if (gather)
          accumulator[i] =
              reinterpret_cast<Bits const*>(input)[inputOffset + i];
        else {
          float value =
              collective::FloatAccumulator<T>::load(input[inputOffset + i]);
          float seed = s.opcode == ShardOpcode::AddInput
                           ? __uint_as_float(accumulator[i])
                           : 0.0f;
          // SourceOrder matches retained executors: +0, rank 0, rank 1, ... .
          accumulator[i] = __float_as_uint(__fadd_rn(seed, value));
        }
      }
      PROFILER_EVENT_END(trace, loadEvent);
    } else if (s.opcode == ShardOpcode::Store) {
      PROFILER_EVENT_START(trace, 2);
      size_t outputOffset =
          program.collective == Collective::ReduceScatter
              ? s.offset - size_t(program.rank) * program.shardElements
              : s.offset;
      size_t vectors =
          reinterpret_cast<uintptr_t>(output + outputOffset) % (4 * sizeof(T))
              ? 0
              : s.count / 4;
      for (size_t i = threadIdx.x; i < vectors; i += blockDim.x)
        collective::storeFour(output + outputOffset + 4 * i,
                              reinterpret_cast<uint4 const*>(accumulator)[i],
                              gather);
      for (size_t i = vectors * 4 + threadIdx.x; i < s.count; i += blockDim.x) {
        if (gather)
          reinterpret_cast<Bits*>(output)[outputOffset + i] =
              Bits(accumulator[i]);
        else
          output[outputOffset + i] = collective::FloatAccumulator<T>::store(
              __uint_as_float(accumulator[i]));
      }
      PROFILER_EVENT_END(trace, 2);
    }
    __syncthreads();
  }
}

}  // namespace uccl_lite::collective::shard_device
