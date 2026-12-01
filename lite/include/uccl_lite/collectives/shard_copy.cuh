#pragma once
#include "uccl_lite/collectives/device_primitives.cuh"
#include "uccl_lite/shard_plan.hpp"
#include <stdexcept>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace uccl_lite::collective::shard_copy {
struct Arguments {
  void const* input;
  void* output;
};
static __global__ void bind(Arguments* args, void const* input, void* output) {
  args->input = input;
  args->output = output;
}
static __device__ __forceinline__ uint32_t acquire(uint32_t const* p) {
  uint32_t value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(value)
               : "l"(p)
               : "memory");
  return value;
}
static __device__ __forceinline__ void release(uint32_t* p, uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(value)
               : "memory");
}
static __device__ __forceinline__ uint64_t timer() {
  uint64_t value;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(value));
  return value;
}
// Wait kernels occupy one small CTA per active lane. Unlike a blocked copy
// engine, they leave the copy queues available to the producer of that flag.
static __global__ void wait(uint32_t* flag, bool claim) {
  uint64_t start = timer();
  while (acquire(flag) != 1) {
    if (timer() - start > 30000000000ULL) asm volatile("trap;");
    __nanosleep(64);
  }
  if (claim) release(flag, 0);
}
static __global__ void signal(uint32_t* ready, uint32_t* credit,
                              bool consumed) {
  if (consumed) {
    // Readiness is cleared before permission to overwrite is returned. This
    // two-state handshake repeats without patching graph nodes on each call.
    release(ready, 0);
    release(credit, 1);
  } else {
    release(ready, 1);
  }
}
template <class T, class Bits>
static __global__ void step(Arguments const* args, uint32_t* accumulator,
                            uint32_t const* received, ShardInstruction s,
                            Collective operation, int rank,
                            size_t shardElements) {
  bool gather = operation == Collective::AllGather;
  size_t inputOffset =
      gather ? s.offset - size_t(s.owner) * shardElements : s.offset;
  size_t outputOffset = operation == Collective::ReduceScatter
                            ? s.offset - size_t(rank) * shardElements
                            : s.offset;
  auto* input = static_cast<T const*>(args->input);
  auto* output = static_cast<T*>(args->output);
  bool readsInput = s.opcode == ShardOpcode::Load ||
                    s.opcode == ShardOpcode::AddInput ||
                    s.opcode == ShardOpcode::ReceiveAdd;
  bool vector =
      (!readsInput ||
       reinterpret_cast<uintptr_t>(input + inputOffset) % (4 * sizeof(T)) ==
           0) &&
      (s.opcode != ShardOpcode::Store ||
       reinterpret_cast<uintptr_t>(output + outputOffset) % (4 * sizeof(T)) ==
           0);
  size_t scalarStart = threadIdx.x;
  if (vector) {
    auto* accumulator4 = reinterpret_cast<uint4*>(accumulator);
    auto* received4 = reinterpret_cast<uint4 const*>(received);
    for (size_t i = threadIdx.x; i < s.count / 4; i += blockDim.x) {
      if (s.opcode == ShardOpcode::Load) {
        uint4 value = loadFour(input + inputOffset + 4 * i, gather);
        accumulator4[i] =
            gather ? value : addFloatVector(make_uint4(0, 0, 0, 0), value);
      } else if (s.opcode == ShardOpcode::Store) {
        storeFour(output + outputOffset + 4 * i, accumulator4[i], gather);
      } else if (s.opcode == ShardOpcode::AddInput) {
        accumulator4[i] = addFloatVector(
            accumulator4[i], loadFour(input + inputOffset + 4 * i, false));
      } else if (s.opcode == ShardOpcode::ReceiveReduce) {
        accumulator4[i] = addFloatVector(accumulator4[i], received4[i]);
      } else if (s.opcode == ShardOpcode::ReceiveAdd) {
        accumulator4[i] = addFloatVector(
            received4[i], loadFour(input + inputOffset + 4 * i, false));
      }
    }
    scalarStart += (s.count / 4) * 4;
  }
  for (size_t i = scalarStart; i < s.count; i += blockDim.x) {
    if (s.opcode == ShardOpcode::Load) {
      accumulator[i] =
          gather
              ? reinterpret_cast<Bits const*>(input)[inputOffset + i]
              : __float_as_uint(__fadd_rn(
                    0.0f, FloatAccumulator<T>::load(input[inputOffset + i])));
    } else if (s.opcode == ShardOpcode::Store) {
      if (gather)
        reinterpret_cast<Bits*>(output)[outputOffset + i] =
            Bits(accumulator[i]);
      else
        output[outputOffset + i] =
            FloatAccumulator<T>::store(__uint_as_float(accumulator[i]));
    } else if (s.opcode == ShardOpcode::AddInput) {
      accumulator[i] = __float_as_uint(
          __fadd_rn(__uint_as_float(accumulator[i]),
                    FloatAccumulator<T>::load(input[inputOffset + i])));
    } else if (s.opcode == ShardOpcode::ReceiveReduce) {
      accumulator[i] = __float_as_uint(__fadd_rn(
          __uint_as_float(accumulator[i]), __uint_as_float(received[i])));
    } else if (s.opcode == ShardOpcode::ReceiveAdd) {
      accumulator[i] = __float_as_uint(
          __fadd_rn(__uint_as_float(received[i]),
                    FloatAccumulator<T>::load(input[inputOffset + i])));
    }
  }
}
static __global__ void initialize(ShardInstruction const* instructions,
                                  size_t count, void* const* buffers) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    if (instructions[i].opcode == ShardOpcode::Drain)
      release(static_cast<uint32_t*>(buffers[instructions[i].creditBuffer]), 1);
}

// Lower the exact local task graph into cached CUDA copy/kernel nodes. Copy
// addresses always refer to prepared scratch; the small bind kernel supplies
// caller addresses without modifying graph structure or allocating at enqueue.
class Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  Arguments* arguments = nullptr;
  int device = -1;
  static void check(cudaError_t status) {
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
  cudaGraphNode_t kernel(void* function, void** arguments, unsigned threads,
                         std::vector<cudaGraphNode_t> const& dependencies) {
    cudaKernelNodeParams params{};
    params.func = function;
    params.gridDim = dim3(1);
    params.blockDim = dim3(threads);
    params.kernelParams = arguments;
    cudaGraphNode_t node;
    check(cudaGraphAddKernelNode(&node, graph, dependencies.data(),
                                 dependencies.size(), &params));
    return node;
  }
  cudaGraphNode_t copy(void* destination, void const* source, size_t bytes,
                       cudaMemcpyKind kind, cudaGraphNode_t dependency) {
    cudaMemcpy3DParms params{};
    params.srcPtr =
        make_cudaPitchedPtr(const_cast<void*>(source), bytes, bytes, 1);
    params.dstPtr = make_cudaPitchedPtr(destination, bytes, bytes, 1);
    params.extent = make_cudaExtent(bytes, 1, 1);
    params.kind = kind;
    cudaGraphNode_t node;
    check(cudaGraphAddMemcpyNode(&node, graph, &dependency, 1, &params));
    return node;
  }
  cudaGraphNode_t gate(uint32_t* flag, bool claim,
                       std::vector<cudaGraphNode_t> const& dependencies) {
    void* params[] = {&flag, &claim};
    return kernel(reinterpret_cast<void*>(wait), params, 1, dependencies);
  }
  cudaGraphNode_t publish(uint32_t* ready, uint32_t* credit, bool consumed,
                          cudaGraphNode_t dependency) {
    void* params[] = {&ready, &credit, &consumed};
    return kernel(reinterpret_cast<void*>(signal), params, 1, {dependency});
  }
  template <class T, class Bits>
  void build(ShardPlanCandidate const& candidate, int rank,
             std::vector<void*> const& pointers,
             std::vector<void*> const& hostPointers) {
    auto const& p = candidate.plan;
    auto operation = candidate.workload.collective;
    size_t shardElements = candidate.workload.bytes /
                           scalarBytes(candidate.workload.dtype) /
                           p.rankOrder.size();
    std::vector<cudaGraphNode_t> nodes(p.tasks.size(), nullptr);
    auto local = [&](ShardInstruction instruction,
                     std::vector<cudaGraphNode_t> const& dependencies) {
      auto* accumulator =
          static_cast<uint32_t*>(pointers.at(instruction.buffer));
      auto* received =
          instruction.stagingBuffer == size_t(-1)
              ? nullptr
              : static_cast<uint32_t*>(pointers.at(instruction.stagingBuffer));
      void* params[] = {&arguments, &accumulator, &received,     &instruction,
                        &operation, &rank,        &shardElements};
      return kernel(reinterpret_cast<void*>(step<T, Bits>), params, p.threads,
                    dependencies);
    };
    for (size_t i = 0; i < p.tasks.size(); ++i) {
      auto const& s = p.instructions[i];
      if (s.rank != rank) continue;
      std::vector<cudaGraphNode_t> dependencies;
      for (size_t id : p.tasks[i].dependencies)
        if (nodes[id]) dependencies.push_back(nodes[id]);
      if (s.opcode == ShardOpcode::Load || s.opcode == ShardOpcode::Store ||
          s.opcode == ShardOpcode::AddInput) {
        nodes[i] = local(s, dependencies);
        continue;
      }
      auto* credit = static_cast<uint32_t*>(pointers.at(s.creditBuffer));
      if (s.opcode == ShardOpcode::Drain) {
        nodes[i] = gate(credit, false, dependencies);
        continue;
      }
      auto* ready = static_cast<uint32_t*>(pointers.at(s.readyBuffer));
      auto* accumulator = pointers.at(s.buffer);
      bool host = p.buffers.at(s.peerBuffer).storage == Transport::Host;
      void* payload =
          host ? hostPointers.at(s.peerBuffer) : pointers.at(s.peerBuffer);
      if (s.opcode == ShardOpcode::Send) {
        auto node = gate(credit, true, dependencies);
        node = copy(payload, accumulator, s.count * 4,
                    host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice,
                    node);
        nodes[i] = publish(ready, credit, false, node);
      } else if (s.opcode == ShardOpcode::Receive ||
                 s.opcode == ShardOpcode::ReceiveAdd ||
                 s.opcode == ShardOpcode::ReceiveReduce) {
        auto node = gate(ready, false, dependencies);
        void* target = s.opcode == ShardOpcode::Receive
                           ? accumulator
                           : pointers.at(s.stagingBuffer);
        node = copy(target, payload, s.count * 4,
                    host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice,
                    node);
        if (s.opcode != ShardOpcode::Receive) node = local(s, {node});
        nodes[i] = publish(ready, credit, true, node);
      } else {
        throw std::invalid_argument("unsupported copy-engine instruction");
      }
    }
  }

 public:
  Graph() = default;
  Graph(Graph const&) = delete;
  Graph& operator=(Graph const&) = delete;
  ~Graph() {
    int previous = -1;
    cudaGetDevice(&previous);
    if (device >= 0) cudaSetDevice(device);
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (arguments) cudaFree(arguments);
    if (previous >= 0 && previous != device) cudaSetDevice(previous);
  }
  void prepare(ShardPlanCandidate const& candidate, int rank,
               std::vector<void*> const& pointers,
               std::vector<void*> const& hostPointers) {
    check(cudaGetDevice(&device));
    check(cudaMalloc(&arguments, sizeof(Arguments)));
    check(cudaGraphCreate(&graph, 0));
    if (candidate.workload.dtype == ScalarType::Float32)
      build<float, uint32_t>(candidate, rank, pointers, hostPointers);
    else
      build<__nv_bfloat16, uint16_t>(candidate, rank, pointers, hostPointers);
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    check(cudaGraphUpload(executable, nullptr));
    check(cudaDeviceSynchronize());
  }
  void enqueue(void const* input, void* output, cudaStream_t stream) {
    bind<<<1, 1, 0, stream>>>(arguments, input, output);
    check(cudaGetLastError());
    check(cudaGraphLaunch(executable, stream));
  }
  cudaGraph_t bound(void const* input, void* output) {
    cudaGraph_t result = nullptr;
    try {
      check(cudaGraphCreate(&result, 0));
      cudaKernelNodeParams params{};
      params.func = reinterpret_cast<void*>(bind);
      params.gridDim = params.blockDim = dim3(1);
      void* values[] = {&arguments, &input, &output};
      params.kernelParams = values;
      cudaGraphNode_t binding, child;
      check(cudaGraphAddKernelNode(&binding, result, nullptr, 0, &params));
      check(cudaGraphAddChildGraphNode(&child, result, &binding, 1, graph));
      return result;
    } catch (...) {
      if (result) cudaGraphDestroy(result);
      throw;
    }
  }
};
}  // namespace uccl_lite::collective::shard_copy
