#include "network_preflight.hpp"
#include "network_probe.hpp"
#include "qualification.cuh"
#include "uccl_lite/bootstrap/string_exchange.hpp"
#include "uccl_lite/collectives/direct_exchange.hpp"
#include "uccl_lite/collectives/planned_distributed.hpp"
#include "uccl_lite/cuda_device_info.hpp"
#include "uccl_lite/local_plan.hpp"
#include "uccl_lite/network_cache.hpp"
#include "uccl_lite/network_calibration.hpp"
#include "uccl_lite/runtime/build_identity.hpp"
#include "uccl_lite/runtime/network_identity.hpp"
#include "uccl_lite/runtime/prepared_network.hpp"
#include <mscclpp/core.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unistd.h>

extern char** environ;
namespace uccl_lite::runtime {
namespace {
using qualification::alignment;
using qualification::check;
uint64_t hash(std::string const& text) {
  uint64_t value = 14695981039346656037ULL;
  for (unsigned char c : text) value = (value ^ c) * 1099511628211ULL;
  return value;
}
std::string key(CollectiveRequest const& r) {
  std::ostringstream s;
  s << int(r.operation) << ':' << r.count << ':' << r.fallbackOnly;
  for (auto const& l : r.layouts) s << ';' << l.inPlace << ':' << l.alignment;
  return s.str();
}
}  // namespace
class PreparedNetworkRuntime::Impl {
 public:
  BackendContext context;
  NetworkPreparationOptions options;
  ShardPreparationOptions shardOptions;
  PreparationPolicy preparationPolicy;
  std::map<size_t, DistributedShardSelection> shardResults;
  std::map<size_t, std::unique_ptr<CollectiveBackend>> shardExecutors;
  std::shared_ptr<mscclpp::TcpBootstrap> control;
  std::unique_ptr<CollectiveBackend> network, direct;
  std::vector<std::string> directIdentities;
  std::shared_ptr<DirectModelCalibration const> directModel;
  bool directCapability = false;
  std::shared_ptr<NetworkProfile const> calibration;
  std::vector<int> onlineHierarchyOrder, onlineHierarchyRails;
  NetworkPlanCache cache;
  bool cacheLoaded = false;
  size_t qualifiedPoolMembers = 0;
  std::string cacheNotice;
  std::vector<NetworkSelection> plans;
  std::vector<bool> graphPlans;
  static constexpr size_t absent = size_t(-1);
  struct GraphBinding {
    size_t plan, executable = absent;
    void const* input = nullptr;
    void* output = nullptr;
    CollectiveBackend* owner = nullptr;
    bool active = true;
  };
  std::vector<GraphBinding> graphs;
  uint64_t sequence = 0;
  std::vector<int> hostCounts;
  std::string identity, baselineIdentity, artifact;
  Topology discoverySnapshot;
  std::string processIdentity;
  std::string transportSnapshot;
  bool discovered = false;
  bool valid = false, recorded = false, capability = false;
  cudaEvent_t done = nullptr;
  cudaStream_t last = nullptr;
  Impl(BackendContext c, NetworkPreparationOptions o,
       ShardPreparationOptions shards, PreparationPolicy policy)
      : context(std::move(c)),
        options(std::move(o)),
        shardOptions(shards),
        preparationPolicy(std::move(policy)) {
    auto& storage = shardOptions.localStoragePolicies;
    for (auto value : storage)
      if (value != ShardLocalStorage::Device &&
          value != ShardLocalStorage::MappedHost &&
          value != ShardLocalStorage::Hybrid)
        throw std::invalid_argument("invalid shard local storage policy");
    std::sort(storage.begin(), storage.end());
    storage.erase(std::unique(storage.begin(), storage.end()), storage.end());
    if (!shardOptions.peerMask.empty() &&
        shardOptions.peerMask.size() != size_t(context.ranks * context.ranks))
      throw std::invalid_argument("invalid shard peer constraint");
    if (options.planCache.empty())
      if (auto path = std::getenv("UCCL_LITE_NETWORK_PLAN_CACHE"))
        options.planCache = path;
    if (context.ranks < 1 || context.ranks > 32 || context.rank < 0 ||
        context.rank >= context.ranks || context.device < 0 ||
        !context.capacity || context.capacity > (1UL << 30))
      throw std::invalid_argument("invalid distributed preparation context");
  }
  ~Impl() {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(context.device);
    if (recorded) cudaEventSynchronize(done);
    try {
      suspendGraphs();
    } catch (...) {
    }
    if (direct) {
      try {
        direct->synchronize();
      } catch (...) {
      }
      direct.reset();
    }
    if (network) {
      try {
        network->synchronize();
      } catch (...) {
      }
      network.reset();
    }
    shardExecutors.clear();
    if (done) cudaEventDestroy(done);
    if (previous >= 0 && previous != context.device) cudaSetDevice(previous);
  }
  template <class T>
  std::vector<T> gather(T const& local) {
    std::vector<T> result(context.ranks);
    result[context.rank] = local;
    control->allGather(result.data(), sizeof(T));
    return result;
  }
  void barrier() { (void)gather(1); }
  bool bindings(CollectiveRequest const& request, void const* input,
                void* output) const {
    size_t scalar = scalarBytes(options.dtype);
    int op = int(request.operation);
    if (!scalar || op < 1 || op > 3 || !request.count ||
        request.layouts.size() != size_t(context.ranks) ||
        request.count >
            context.capacity / (scalar * (op == 3 ? 1 : context.ranks)))
      return false;
    auto l = request.layouts[context.rank];
    auto a = reinterpret_cast<uintptr_t>(input),
         b = reinterpret_cast<uintptr_t>(output);
    size_t in = request.count * scalar * (op == 2 ? context.ranks : 1),
           out = request.count * scalar * (op == 1 ? context.ranks : 1);
    if (!a || !b || a > UINTPTR_MAX - in || b > UINTPTR_MAX - out) return false;
    bool overlap = a < b + out && b < a + in;
    bool legal =
        op == 1   ? a == b + size_t(context.rank) * request.count * scalar
        : op == 2 ? b == a + size_t(context.rank) * request.count * scalar
                  : a == b;
    return alignment(input, output) == l.alignment && overlap == l.inPlace &&
           (!overlap || legal);
  }
  CollectiveBackend& forPlan(size_t plan) {
    return plans.at(plan).backend == NetworkBackend::Caller
               ? *options.fallback.backend
               : executor(plans[plan].backend, plan);
  }
  size_t makeGraph(CollectiveBackend& backend, CollectiveRequest const& request,
                   void const* input, void* output) {
    for (auto support : gather(int(backend.supportsGraphs())))
      if (!support)
        throw std::invalid_argument(
            "distributed backend has no owned graph implementation");
    size_t handle = absent;
    int ready = 1;
    try {
      handle =
          backend.prepareGraph(request.operation, input, output, request.count);
    } catch (std::exception const& error) {
      std::fprintf(stderr, "distributed graph rank=%d: %s\n", context.rank,
                   error.what());
      ready = 0;
    }
    auto votes = gather(ready);
    if (std::find(votes.begin(), votes.end(), 0) != votes.end()) {
      if (handle != absent) backend.releaseGraph(handle);
      throw std::runtime_error(
          "distributed graph construction failed collectively");
    }
    return handle;
  }
  void suspendGraphs() {
    for (auto& graph : graphs) {
      if (!graph.active || graph.executable == absent) continue;
      int released = 1;
      try {
        graph.owner->synchronize();
        graph.owner->releaseGraph(graph.executable);
        graph.executable = absent;
        graph.owner = nullptr;
      } catch (...) {
        released = 0;
      }
      for (int vote : gather(released))
        if (!vote)
          throw std::runtime_error(
              "distributed graph suspension failed collectively");
    }
  }
  void restoreGraphs(size_t probePlan = absent) {
    bool replaced = false;
    for (auto& graph : graphs)
      if (graph.active && graph.executable == absent) {
        // The private probe graph replaces one bound graph of this plan, so
        // pool validation retains the actual number of executable graphs.
        if (!replaced && graph.plan == probePlan) {
          replaced = true;
          continue;
        }
        auto& backend = forPlan(graph.plan);
        graph.executable = makeGraph(backend, plans[graph.plan].request,
                                     graph.input, graph.output);
        graph.owner = &backend;
      }
  }
  size_t append(NetworkSelection selection, bool graph) {
    int ready = 1;
    try {
      plans.reserve(plans.size() + 1);
      graphPlans.reserve(graphPlans.size() + 1);
    } catch (...) {
      ready = 0;
    }
    for (int vote : gather(ready))
      if (!vote)
        throw std::runtime_error(
            "distributed plan recording failed collectively");
    plans.push_back(std::move(selection));
    graphPlans.push_back(graph);
    return plans.size() - 1;
  }
  void chain(cudaStream_t stream) {
    if (!valid)
      throw std::logic_error(
          "distributed execution requires successful collective preparation");
    int device;
    check(cudaGetDevice(&device));
    if (device != context.device)
      throw std::invalid_argument("distributed current device mismatch");
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::invalid_argument("use distributed owned graph preparation");
    if (recorded && stream != last) check(cudaStreamWaitEvent(stream, done, 0));
  }
  void record(cudaStream_t stream) {
    check(cudaEventRecord(done, stream));
    recorded = true;
    last = stream;
  }
  std::string cacheFingerprint() {
    struct Part {
      int ready = 1;
      uint64_t transport = 0;
    } part;
    try {
      std::set<std::string> execution;
      for (char** item = environ; *item; ++item) {
        bool uccl = !std::strncmp(*item, "UCCL_LITE_", 10) &&
                    std::strncmp(*item, "UCCL_LITE_NETWORK_PLAN_CACHE=", 29);
        if (uccl || !std::strncmp(*item, "CUDA_", 5) ||
            !std::strncmp(*item, "NV_COMPUTE_SANITIZER", 20))
          execution.insert(*item);
      }
      std::ostringstream configuration;
      configuration << transportIdentity();
      for (auto const& entry : execution)
        configuration << ';' << entry.size() << ':' << entry;
      part.transport = hash(configuration.str());
    } catch (...) {
      part.ready = 0;
    }
    auto parts = gather(part);
    if (std::any_of(parts.begin(), parts.end(),
                    [](auto p) { return !p.ready; }))
      return {};
    std::ostringstream key;
    key << "network-plan-context-v1;" << identity << ';' << artifact
        << ";capacity=" << context.capacity;
    for (auto p : parts) key << ';' << p.transport;
    return key.str();
  }
  std::string transportIdentity() {
    if (preparationPolicy.mode == PreparationMode::Calibrate)
      return networkTransportIdentity();
    if (transportSnapshot.empty())
      transportSnapshot = networkTransportIdentity();
    return transportSnapshot;
  }
  void validateCacheContext() {
    if (!cache.identity.empty() && cacheFingerprint() != cache.identity)
      throw std::invalid_argument(
          "persistent network cache live identity changed");
  }
  NetworkPlanRecord descriptor(CollectiveRequest const& r,
                               NetworkCacheCandidate candidate =
                                   NetworkCacheCandidate::Hierarchy) const {
    NetworkPlanRecord result;
    result.candidate = candidate;
    result.workload = {
        r.operation == NetworkOperation::AllReduce ? Collective::AllReduce
        : r.operation == NetworkOperation::AllGather
            ? Collective::AllGather
            : Collective::ReduceScatter,
        options.dtype,
        r.count * scalarBytes(options.dtype) *
            (r.operation == NetworkOperation::AllReduce ? 1 : context.ranks),
        false, unsigned(scalarBytes(options.dtype))};
    for (auto l : r.layouts) result.layouts.push_back({l.inPlace, l.alignment});
    return result;
  }
  void loadCache() {
    if (cacheLoaded || options.planCache.empty()) return;
    auto current = cacheFingerprint();
    if (current.empty()) {
      cacheNotice = "transport identity unavailable";
      return;
    }
    struct Status {
      int ready = 1, hit = 0, stale = 0;
      size_t bytes = 0;
      char error[512]{};
    } status;
    std::string encoded;
    if (!context.rank) {
      try {
        auto saved = loadNetworkPlanCache(options.planCache);
        if (saved && saved->identity == current) {
          encoded = encodeNetworkPlanCache(*saved);
          status.hit = 1;
          status.bytes = encoded.size();
        } else
          status.stale = bool(saved);
      } catch (std::exception const& error) {
        status.ready = 0;
        std::snprintf(status.error, sizeof(status.error), "%s", error.what());
      }
    }
    status = gather(status).front();
    if (!status.ready)
      throw std::runtime_error(std::string("network cache read failed: ") +
                               status.error);
    NetworkPlanCache found;
    std::shared_ptr<NetworkProfile const> resources;
    int ready = 1;
    if (status.hit) {
      try {
        encoded.resize(status.bytes);
      } catch (...) {
        ready = 0;
      }
      auto votes = gather(ready);
      if (std::find(votes.begin(), votes.end(), 0) != votes.end())
        throw std::runtime_error(
            "network cache distribution allocation failed");
      control->broadcast(encoded.data(), int(encoded.size()), 0);
      try {
        found = decodeNetworkPlanCache(encoded);
        if (found.identity != current)
          throw std::invalid_argument("distributed cache identity mismatch");
        if (found.calibration && !std::getenv("UCCL_LITE_NETWORK_PROFILE")) {
          char host[256]{};
          if (gethostname(host, sizeof(host) - 1))
            throw std::runtime_error("cache host identity unavailable");
          auto const& hosts = found.calibration->hosts;
          auto h = std::find_if(hosts.begin(), hosts.end(), [&](auto const& h) {
            return h.hostname == host;
          });
          if (h == hosts.end() ||
              h->topologyIdentity !=
                  inspectTopology(context.localDevices).hardwareIdentity ||
              h->transportIdentity != networkTransportIdentity())
            throw std::invalid_argument(
                "embedded network resource identity mismatch");
          resources =
              std::make_shared<NetworkProfile const>(*found.calibration);
        }
      } catch (...) {
        ready = 0;
      }
      votes = gather(ready);
      if (std::find(votes.begin(), votes.end(), 0) != votes.end())
        throw std::runtime_error(
            "network cache/resource validation failed collectively");
      cache = std::move(found);
      if (resources) calibration = std::move(resources);
      cacheNotice = "matched snapshot";
    } else {
      cache.identity = std::move(current);
      cacheNotice = status.stale ? "identity miss" : "snapshot missing";
    }
    cacheLoaded = true;
  }
  std::optional<NetworkPlanRecord> cachedRecord(
      CollectiveRequest const& request,
      NetworkCacheCandidate candidate =
          NetworkCacheCandidate::Hierarchy) const {
    auto query = descriptor(request, candidate);
    for (auto const& record : cache.records)
      if (sameNetworkRequest(record, query)) return record;
    return {};
  }
  void persist(
      NetworkSelection const& selection, bool erase = false,
      NetworkCacheCandidate candidate = NetworkCacheCandidate::Hierarchy) {
    if (options.planCache.empty() || cache.identity.empty()) return;
    struct Result {
      int ready = 1;
      char error[512]{};
    } result;
    if (!context.rank) {
      try {
        auto record = descriptor(selection.request, candidate);
        if (erase)
          eraseNetworkPlanCacheRecord(options.planCache, cache.identity,
                                      record);
        else {
          if (candidate == NetworkCacheCandidate::Hierarchy) {
            record.candidateCorrect = selection.candidateCorrect;
            record.useHierarchy =
                selection.backend == NetworkBackend::Hierarchy;
            record.rankOrder = selection.executionRankOrder;
            record.rails = selection.rails;
            record.candidateSamples = selection.candidateSamples;
            record.baselineSamples = selection.baselineSamples;
          } else {
            record.candidateCorrect = selection.direct.correct;
            record.candidateSamples = selection.direct.samples;
            record.baselineSamples = selection.direct.baselineSamples;
            record.configurationIdentities =
                selection.direct.configurationIdentities;
            record.useDirect = qualifiedLocalBackend(record.baselineSamples,
                                                     record.candidateSamples,
                                                     record.candidateCorrect) ==
                               LocalBackend::Host;
          }
          auto snapshot = cache;
          if (calibration) snapshot.calibration = *calibration;
          updateNetworkPlanCache(options.planCache, snapshot, record);
        }
      } catch (std::exception const& error) {
        result.ready = 0;
        std::snprintf(result.error, sizeof(result.error), "%s", error.what());
      }
    }
    result = gather(result).front();
    if (!result.ready)
      throw std::runtime_error(std::string("network cache update failed: ") +
                               result.error);
  }
  void consensus(CollectiveRequest const& request, bool graph = false,
                 bool bindingsValid = true, int operation = 0,
                 size_t handle = absent) {
    if (!control) {
      control =
          std::make_shared<mscclpp::TcpBootstrap>(context.rank, context.ranks);
      control->initialize(context.id, 120);
    }
    struct Wire {
      uint64_t request, options, artifact, localIdentity, baselineLocal,
          profile;
      size_t capacity;
      size_t handle;
      uint64_t sequence, state;
      int operation, graph;
      int valid, rank, device, pid, candidate, directCandidate;
      char host[256]{}, gpu[16]{};
    } wire{};
    wire.rank = context.rank;
    wire.device = context.device;
    wire.pid = getpid();
    wire.capacity = context.capacity;
    wire.request = hash(key(request));
    wire.sequence = sequence++;
    wire.operation = operation;
    wire.graph = graph;
    wire.handle = handle;
    std::ostringstream state;
    state << plans.size() << ':' << graphs.size();
    for (bool mode : graphPlans) state << ':' << mode;
    for (auto const& plan : plans) state << ':' << int(plan.backend);
    for (auto const& binding : graphs)
      state << ':' << binding.plan << ':' << binding.active << ':'
            << (binding.executable != absent);
    wire.state = hash(state.str());
    std::string routePolicy;
    for (auto storage : shardOptions.localStoragePolicies)
      routePolicy += ":s" + std::to_string(int(storage));
    for (bool peer : shardOptions.peerMask) routePolicy += peer ? "1" : "0";
    wire.options = hash(std::to_string(int(preparationPolicy.mode)) + ";" +
                        preparationPolicy.evidenceDirectory + ";" +
                        std::to_string(shardOptions.enabled) + ";" +
                        std::to_string(int(shardOptions.reductionOrder)) + ";" +
                        std::to_string(shardOptions.maxCandidates) + ";" +
                        std::to_string(shardOptions.maxChannels) + ";" +
                        routePolicy + ";" + std::to_string(int(options.dtype)) +
                        ';' + std::to_string(options.allowNetwork) + ';' +
                        std::to_string(options.fallbackOnly) + ';' +
                        std::to_string(options.probeResources) + ';' +
                        std::to_string(options.allowHierarchy) + ';' +
                        std::to_string(options.allowDirect) + ';' +
                        options.planCache + ';' + options.fallback.identity);
    wire.baselineLocal = hash(options.fallback.localIdentity);
    size_t scalar = scalarBytes(options.dtype);
    int op = int(request.operation);
    wire.valid =
        bindingsValid && scalar && op >= 1 && op <= 3 && request.count &&
        request.count <=
            context.capacity / (scalar * (op == 3 ? 1 : context.ranks)) &&
        request.layouts.size() == size_t(context.ranks) &&
        options.fallback.backend && !options.fallback.identity.empty() &&
        options.fallback.dtype == options.dtype;
    if (wire.valid && graph)
      wire.valid &= options.fallback.backend->supportsGraphs();
    if (wire.valid)
      for (int r = 0; r < context.ranks; ++r) {
        auto l = request.layouts[r];
        wire.valid &= l.alignment >= scalar && l.alignment <= 256 &&
                      !(l.alignment & (l.alignment - 1));
        if (l.inPlace && op != 3 && l.alignment)
          wire.valid &= (size_t(r) * request.count * scalar) % l.alignment == 0;
      }
    try {
      int device;
      check(cudaGetDevice(&device));
      if (device != context.device ||
          (recorded && cudaEventQuery(done) != cudaSuccess) ||
          (network && !network->idle()) || (direct && !direct->idle()) ||
          std::any_of(shardExecutors.begin(), shardExecutors.end(),
                      [](auto const& item) { return !item.second->idle(); }))
        throw std::invalid_argument(
            "distributed preparation requires idle current device");
      check(cudaDeviceSynchronize());
      if (gethostname(wire.host, sizeof(wire.host) - 1))
        throw std::runtime_error("host identity unavailable");
      auto uuid = device_info::uuid(device);
      std::memcpy(wire.gpu, uuid.bytes, 16);
      auto devices = context.localDevices.empty() ? std::vector<int>{device}
                                                  : context.localDevices;
      if (std::find(devices.begin(), devices.end(), device) == devices.end() ||
          std::set<int>(devices.begin(), devices.end()).size() !=
              devices.size())
        throw std::invalid_argument("invalid participating local inventory");
      bool online = preparationPolicy.mode == PreparationMode::Online;
      bool nativeOnly = online && (options.fallbackOnly ||
                                   preparationPolicy.evidenceDirectory.empty());
      auto process = preparationProcessIdentity();
      if (online && discovered && process != processIdentity)
        throw std::invalid_argument(
            "online preparation process placement/configuration changed");
      if (!online || !discovered) {
        discoverySnapshot = nativeOnly ? Topology{} : inspectTopology(devices);
        processIdentity = process;
        discovered = true;
      }
      auto const& topology = discoverySnapshot;
      if (calibration) {
        auto found = std::find_if(
            calibration->hosts.begin(), calibration->hosts.end(),
            [&](auto const& h) { return h.hostname == wire.host; });
        if (found == calibration->hosts.end() ||
            found->topologyIdentity != topology.hardwareIdentity ||
            found->transportIdentity != transportIdentity())
          throw std::invalid_argument(
              "automatic network calibration identity changed");
      }
      std::set<std::string> environment;
      for (char** item = environ; *item; ++item)
        if (!std::strncmp(*item, "MSCCLPP_", 8)) environment.insert(*item);
      std::string local = topology.hardwareIdentity + ";" + process + ";" +
                          preparationSoftwareIdentity();
      for (auto const& entry : environment) local += ';' + entry;
      if (!nativeOnly && options.allowNetwork && !options.fallbackOnly &&
          context.ranks >= 2 &&
          (options.dtype == ScalarType::Float32 ||
           options.dtype == ScalarType::BFloat16)) {
        // Do not load an unselected candidate's CUDA image during online
        // discovery. Its capability is checked after reading its record.
        if (!online && options.allowDirect)
          wire.directCandidate =
              DirectExchangeCollectives::supportsCurrentDevice(options.dtype);
        local += ';' + transportIdentity();
      }
      wire.localIdentity = hash(local);
      // Resource configuration is immutable for a selector that can use it.
      // Global native-only/dtype-ineligible instances do not read this file.
      if (!nativeOnly && options.allowNetwork && options.allowHierarchy &&
          !options.fallbackOnly && options.dtype == ScalarType::Float32 &&
          context.ranks == 8) {
        if (auto file = std::getenv("UCCL_LITE_NETWORK_PROFILE")) {
          (void)loadNetworkProfile(file);
          std::ifstream input(file);
          std::string bytes((std::istreambuf_iterator<char>(input)), {});
          if (!input || bytes.empty())
            throw std::runtime_error("network profile read failed");
          wire.profile = hash(bytes);
        }
      }
      artifact = artifactIdentity(
          reinterpret_cast<uintptr_t>(&qualification::value<uint32_t>));
      wire.artifact = hash(artifact);
      Workload w{Collective::AllReduce, ScalarType::Float32, 128, false, 4};
      wire.candidate =
          device_info::attribute(device, cudaDevAttrCooperativeLaunch) &&
          peerPacketEligible(topology, w);
    } catch (std::exception const& error) {
      wire.valid = 0;
      std::fprintf(stderr, "distributed preparation rank=%d: %s\n",
                   context.rank, error.what());
    }
    auto votes = gather(wire);
    std::map<std::string, std::vector<int>> hosts;
    std::ostringstream topologyKey, baseline;
    capability = true;
    directCapability = true;
    for (int r = 0; r < context.ranks; ++r) {
      auto const& v = votes[r];
      if (!v.valid || !wire.valid || v.rank != r || v.request != wire.request ||
          v.options != wire.options || v.artifact != wire.artifact ||
          v.capacity != wire.capacity || v.profile != wire.profile ||
          v.sequence != wire.sequence || v.operation != wire.operation ||
          v.graph != wire.graph || v.handle != wire.handle ||
          v.state != wire.state)
        throw std::invalid_argument(
            "distributed workload/configuration consensus failed");
      for (int earlier : hosts[v.host])
        if (votes[earlier].pid == v.pid ||
            !std::memcmp(votes[earlier].gpu, v.gpu, 16))
          throw std::invalid_argument(
              "distributed selector requires distinct rank processes and GPUs");
      hosts[v.host].push_back(r);
      capability &= v.candidate != 0;
      directCapability &= v.directCandidate != 0;
      topologyKey << v.host << ':' << v.device << ':' << v.localIdentity << ':'
                  << v.profile << ';';
      baseline << v.baselineLocal << ';';
    }
    hostCounts.clear();
    for (auto const& h : hosts) hostCounts.push_back(int(h.second.size()));
    baselineIdentity = options.fallback.identity + ';' + baseline.str();
    auto current = topologyKey.str() + "|" + baselineIdentity;
    if (!identity.empty() && identity != current)
      throw std::invalid_argument(
          "distributed topology/software/baseline identity changed");
    identity = std::move(current);
  }
  void prepareBaseline() {
    int ready = 1;
    try {
      options.fallback.backend->prepare();
    } catch (std::exception const& error) {
      ready = 0;
      std::fprintf(stderr, "distributed baseline rank=%d: %s\n", context.rank,
                   error.what());
    }
    auto votes = gather(ready);
    if (std::find(votes.begin(), votes.end(), 0) != votes.end())
      throw std::runtime_error(
          "distributed caller baseline preparation failed");
    if (!done) check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  }
  std::unique_ptr<CollectiveBackend> createNetwork(
      NetworkBackend kind = NetworkBackend::Hierarchy) {
    auto registration = kind == NetworkBackend::Hierarchy
                            ? networkHierarchyBackend()
                            : directExchangeBackend(options.dtype);
    struct Id {
      int ready = 1;
      NetworkId value{};
    } id;
    if (!context.rank) {
      try {
        id.value = registration.uniqueId();
      } catch (...) {
        id.ready = 0;
      }
    }
    id = gather(id).front();
    if (!id.ready) throw std::runtime_error("network candidate ID unavailable");
    auto c = context;
    c.id = id.value;
    bool restoredHierarchy = kind == NetworkBackend::Hierarchy &&
                             preparationPolicy.mode == PreparationMode::Online;
    if (restoredHierarchy) c.rail = onlineHierarchyRails.at(context.rank);
    auto result =
        kind == NetworkBackend::Hierarchy
            ? preparedNetworkBackend(
                  c, restoredHierarchy ? nullptr : calibration, control)
            : registration.create(c);
    result->prepare();
    if (restoredHierarchy) {
      std::ostringstream expected;
      expected << "network-hierarchy-v1;rail=" << c.rail << ";order=";
      for (int rank : onlineHierarchyOrder) expected << rank << ',';
      auto matches =
          gather(int(result->configurationIdentity() == expected.str()));
      if (std::find(matches.begin(), matches.end(), 0) != matches.end())
        throw std::runtime_error("restored hierarchy placement/rail mismatch");
    }
    if (kind == NetworkBackend::DirectExchange) {
      auto text = result->configurationIdentity();
      auto lengths = gather(text.size());
      size_t width = *std::max_element(lengths.begin(), lengths.end());
      if (!width || width > (1UL << 20))
        throw std::runtime_error("invalid direct configuration identity");
      std::vector<char> data(width * context.ranks);
      std::memcpy(data.data() + width * context.rank, text.data(), text.size());
      control->allGather(data.data(), int(width));
      std::vector<std::string> identities;
      for (int r = 0; r < context.ranks; ++r)
        identities.emplace_back(data.data() + r * width, lengths[r]);
      if (!directIdentities.empty() && directIdentities != identities)
        throw std::runtime_error(
            "direct executor placement/transport identity changed");
      directIdentities = std::move(identities);
    }
    barrier();
    return result;
  }
  void describeDirectModel(CollectiveBackend& backend,
                           CollectiveRequest const& request,
                           DirectNetworkEvidence& evidence) {
    if (!options.probeResources) {
      evidence.model.reason = "direct model probing disabled";
      return;
    }
    if (!directModel) directModel = calibrateDirectExchange(backend);
    if (directModel->configurationIdentities != directIdentities)
      throw std::runtime_error(
          "direct calibration does not match current execution identity");
    auto op = request.operation == NetworkOperation::AllReduce
                  ? Collective::AllReduce
              : request.operation == NetworkOperation::AllGather
                  ? Collective::AllGather
                  : Collective::ReduceScatter;
    unsigned alignment = 256;
    bool inplace = false;
    for (auto layout : request.layouts) {
      alignment = std::min(alignment, layout.alignment);
      inplace |= layout.inPlace;
    }
    Workload work{op, options.dtype,
                  request.count * scalarBytes(options.dtype) *
                      (op == Collective::AllReduce ? 1 : context.ranks),
                  inplace, alignment};
    evidence.model = estimateDirectModel(*directModel, work);
    evidence.modelIdentity = directModel->identity;
    evidence.modelObservations = directModel->observations.size();
    evidence.unmodeledResources = directModel->unmodeledResources;
  }
  Workload shardWorkload(CollectiveRequest const& r) const {
    return {
        r.operation == NetworkOperation::AllReduce ? Collective::AllReduce
        : r.operation == NetworkOperation::AllGather
            ? Collective::AllGather
            : Collective::ReduceScatter,
        options.dtype,
        r.count * scalarBytes(options.dtype) *
            (r.operation == NetworkOperation::AllReduce ? 1 : context.ranks),
        false, unsigned(scalarBytes(options.dtype))};
  }
  std::unique_ptr<CollectiveBackend> createShards(
      CollectiveRequest const& request, ShardPlanOptions const& option,
      std::string const& expected = {}) {
    auto result =
        plannedDistributedBackend(shardWorkload(request), option, control)
            .create(context);
    result->prepare();
    if (!expected.empty() &&
        result->configurationIdentity().rfind(expected + ";", 0) != 0)
      throw std::runtime_error(
          "restored distributed shard plan identity changed");
    barrier();
    return result;
  }
  void qualifyShards(NetworkSelection& selection, bool graph = false) {
    shardResults.erase(plans.size());
    if (!shardOptions.enabled || !options.allowNetwork ||
        options.fallbackOnly || selection.request.fallbackOnly ||
        (options.dtype != ScalarType::Float32 &&
         options.dtype != ScalarType::BFloat16))
      return;
    resetAlternatives();
    auto median = [](std::vector<double> values) {
      if (values.empty()) return std::numeric_limits<double>::infinity();
      std::sort(values.begin(), values.end());
      size_t n = values.size();
      return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
    };
    double best =
        selection.backend == NetworkBackend::Hierarchy
            ? median(selection.fromCache ? selection.validationCandidateSamples
                                         : selection.candidateSamples)
        : selection.backend == NetworkBackend::DirectExchange
            ? median(selection.direct.fromCache
                         ? selection.direct.validationSamples
                         : selection.direct.samples)
            : std::numeric_limits<double>::infinity();
    qualification::Probe probe;
    allocate(probe, selection.request);
    DistributedShardSelection result;
    std::vector<ShardPlanOptions> catalogue;
    auto addOption = [&](Algorithm algorithm, ShardHierarchyOrder order,
                         ShardLocalStorage storage, bool hostAcross,
                         size_t chunk, unsigned channels, unsigned threads,
                         unsigned rails) {
      if ((!shardOptions.localStoragePolicies.empty() &&
           std::find(shardOptions.localStoragePolicies.begin(),
                     shardOptions.localStoragePolicies.end(),
                     storage) == shardOptions.localStoragePolicies.end()) ||
          (hostAcross && storage != ShardLocalStorage::Hybrid))
        return;
      ShardPlanOptions option;
      option.algorithm = algorithm;
      option.hierarchyOrder = order;
      option.reductionOrder = shardOptions.reductionOrder;
      option.chunkBytes = chunk;
      option.channels = unsigned(
          std::min<size_t>(std::min(channels, shardOptions.maxChannels),
                           shardChunkCount(shardWorkload(selection.request),
                                           context.ranks, chunk)));
      option.threads = threads;
      option.networkRails = rails;
      option.localStorage = storage;
      option.preferHostAcrossNuma = hostAcross;
      option.peerMask = shardOptions.peerMask;
      catalogue.push_back(std::move(option));
    };
    // Reserve throughput alternatives before low-channel families consume the
    // preparation budget. The work bound avoids idle CTAs on short requests.
    // High concurrency helps a ring but can hurt fan-in trees; retain their
    // original four-channel representatives below. These are search priors,
    // never admission evidence or a GPU-model/topology dispatch rule.
    for (auto quota : {std::array<unsigned, 3>{32, 256, 1},
                       {32, 256, 2},
                       {16, 256, 1},
                       {8, 256, 1},
                       {32, 512, 1}})
      for (auto storage : {ShardLocalStorage::Device, ShardLocalStorage::Hybrid,
                           ShardLocalStorage::MappedHost})
        for (bool hostAcross : {false, true})
          addOption(Algorithm::Ring, ShardHierarchyOrder::LocalFirst, storage,
                    hostAcross, 256 * 1024, quota[0], quota[1], quota[2]);
    for (auto storage : {ShardLocalStorage::Device, ShardLocalStorage::Hybrid,
                         ShardLocalStorage::MappedHost})
      for (bool hostAcross : {false, true}) {
        if (hostAcross && storage != ShardLocalStorage::Hybrid) continue;
        if (!shardOptions.localStoragePolicies.empty() &&
            std::find(shardOptions.localStoragePolicies.begin(),
                      shardOptions.localStoragePolicies.end(),
                      storage) == shardOptions.localStoragePolicies.end())
          continue;
        for (size_t chunk : {size_t(256 * 1024), size_t(16 * 1024)})
          for (auto algorithm :
               {Algorithm::Ring, Algorithm::Tree, Algorithm::Hierarchical})
            for (auto order : {ShardHierarchyOrder::LocalFirst,
                               ShardHierarchyOrder::NetworkFirst}) {
              if (algorithm != Algorithm::Hierarchical &&
                  order == ShardHierarchyOrder::NetworkFirst)
                continue;
              for (unsigned rails : {1u, 2u}) {
                addOption(algorithm, order, storage, hostAcross, chunk, 4, 256,
                          rails);
              }
            }
      }
    ShardFabric fabric;
    try {
      ShardPlanOptions discovery;
      discovery.localStorage = ShardLocalStorage::Hybrid;
      discovery.peerMask = shardOptions.peerMask;
      discovery.networkRails = 8;
      discovery.channels = std::min(4u, shardOptions.maxChannels);
      PlannedDistributedCollectives inspector(
          {}, context.rank, context.ranks, context.device,
          shardWorkload(selection.request), discovery);
      inspector.inspect(control);
      fabric = inspector.fabric();
    } catch (std::exception const& e) {
      ShardTrialEvidence trial;
      trial.model.reason = e.what();
      result.trials.push_back(std::move(trial));
      shardResults[plans.size()] = std::move(result);
      return;
    }
    std::set<std::string> compiled;
    size_t measured = 0;
    for (auto const& option : catalogue) {
      if (measured >= shardOptions.maxCandidates) break;
      ShardTrialEvidence trial;
      trial.options = option;
      std::shared_ptr<ShardPlanCandidate const> plan;
      std::string topology;
      try {
        plan = std::make_shared<ShardPlanCandidate>(
            compileShardPlan(fabric, shardWorkload(selection.request), option));
        topology = fabric.topology.identity;
        trial.identity = plan->plan.id;
        trial.model =
            chooseShardPlan(fabric.topology, plan->workload, graph, {*plan})
                .candidates[0];
      } catch (std::exception const& e) {
        trial.model.reason = e.what();
      }
      auto votes = gather(int(plan && trial.model.eligible));
      if (std::find(votes.begin(), votes.end(), 0) != votes.end()) {
        result.trials.push_back(std::move(trial));
        continue;
      }
      if (!compiled.insert(trial.identity).second) continue;
      ++measured;
      trial.correct = true;
      int seed = 0;
      for (int round = 0; round < 3; ++round) {
        if (!block(*options.fallback.backend, probe, selection.request, seed,
                   trial.baselineSamples, graph))
          throw std::runtime_error("native baseline failed before shard trial");
        std::unique_ptr<CollectiveBackend> candidate;
        try {
          candidate = createShards(selection.request, option, trial.identity);
        } catch (std::exception const& e) {
          trial.correct = false;
          trial.model.eligible = false;
          trial.model.reason +=
              std::string("; preparation failed: ") + e.what();
          barrier();
          break;
        }
        for (int repeat = 0; repeat < 2; ++repeat)
          trial.correct &= block(*candidate, probe, selection.request, seed,
                                 trial.samples, graph);
        candidate.reset();
        barrier();
        if (!block(*options.fallback.backend, probe, selection.request, seed,
                   trial.baselineSamples, graph))
          throw std::runtime_error(
              "native baseline failed after shard teardown");
      }
      trial.qualified =
          qualifiedLocalBackend(trial.baselineSamples, trial.samples,
                                trial.correct) == LocalBackend::Host;
      int promote =
          !context.rank && trial.qualified && median(trial.samples) < best;
      control->broadcast(&promote, sizeof(promote), 0);
      if (promote) {
        best = median(trial.samples);
        selection.backend = NetworkBackend::Shards;
        selection.reason =
            graph ? "distributed shard graph qualified against native graph "
                    "baseline"
                  : "distributed shard plan qualified against native baseline";
        result.selected = std::move(plan);
        result.selectedOptions = option;
        result.fabricIdentity = std::move(topology);
      }
      result.trials.push_back(std::move(trial));
    }
    shardResults[plans.size()] = std::move(result);
  }
  std::string evidenceIdentity(CollectiveRequest const& request, bool graph,
                               size_t prior) {
    std::ostringstream out;
    auto fingerprint = cacheFingerprint();
    if (fingerprint.empty())
      throw std::runtime_error("distributed evidence identity unavailable");
    out << "distributed-preparation-v1;" << fingerprint << ';'
        << preparationRequestKey(request, options.dtype, context.capacity,
                                 graph, shardOptions.reductionOrder);
    for (size_t i = 0; i < prior; ++i)
      out << ";retained=" << int(plans[i].backend) << ':'
          << preparationRequestKey(plans[i].request, options.dtype,
                                   context.capacity, graphPlans[i],
                                   shardOptions.reductionOrder);
    for (auto const& g : graphs) out << ";graph=" << g.plan << ':' << g.active;
    return out.str();
  }
  NetworkSelection evidenceSelection(CollectiveRequest const& request,
                                     bool graph) {
    NetworkSelection selected;
    selected.request = request;
    selected.topologyIdentity = identity;
    selected.executorIdentity = artifact;
    selected.baselineIdentity = baselineIdentity;
    selected.reason =
        "online prepare: no matching validated evidence; caller retained";
    // A standalone record does not establish a simultaneous executor/graph
    // pool. Keep its explicit offline qualification requirement.
    bool additionalPool = std::any_of(
        plans.begin(), plans.end(),
        [](auto const& p) { return p.backend != NetworkBackend::Caller; });
    if (options.fallbackOnly || request.fallbackOnly || !options.allowNetwork ||
        graph || additionalPool || !graphs.empty() ||
        preparationPolicy.evidenceDirectory.empty()) {
      selected.cacheStatus = graph || additionalPool || !graphs.empty()
                                 ? "no offline evidence for this retained pool"
                                 : "disabled or no evidence directory";
      return selected;
    }
    auto expected = evidenceIdentity(request, graph, plans.size());
    std::string encoded;
    if (!context.rank) {
      try {
        auto saved = loadPreparationRecord(preparationPolicy.evidenceDirectory,
                                           expected);
        if (saved) encoded = encodePreparationRecord(*saved);
      } catch (std::exception const&) {
        encoded.clear();
      }
    }
    auto texts =
        bootstrap::gatherStrings(*control, encoded.empty() ? "-" : encoded);
    if (texts[0] == "-") {
      selected.cacheStatus = "missing, stale or invalid evidence";
      return selected;
    }
    PreparationRecord saved;
    int ready = 1;
    try {
      saved = decodePreparationRecord(texts[0]);
      if (saved.identity != expected ||
          saved.backend > int(NetworkBackend::Shards) ||
          saved.accelerated != (saved.backend != int(NetworkBackend::Caller)) ||
          saved.sharded != (saved.backend == int(NetworkBackend::Shards)))
        throw std::invalid_argument("distributed preparation record mismatch");
      if (saved.accelerated && options.dtype != ScalarType::Float32 &&
          options.dtype != ScalarType::BFloat16)
        throw std::invalid_argument("unsupported cached distributed dtype");
      if (saved.backend == int(NetworkBackend::DirectExchange) &&
          (saved.configurations.size() != size_t(context.ranks) ||
           std::any_of(saved.configurations.begin(), saved.configurations.end(),
                       [](auto const& id) { return id.empty(); })))
        throw std::invalid_argument("missing direct execution identity");
      if (saved.backend == int(NetworkBackend::Hierarchy) &&
          (!capability || hostCounts != std::vector<int>({4, 4}) ||
           options.dtype != ScalarType::Float32 ||
           saved.networkProfile.empty() || shardWorkload(request).bytes % 128 ||
           saved.order.size() != 8 || saved.rails.size() != 8 ||
           std::any_of(saved.rails.begin(), saved.rails.end(),
                       [](int rail) { return rail < 0 || rail >= 8; })))
        throw std::invalid_argument("unsupported cached hierarchy context");
      if (saved.accelerated &&
          (saved.backend == int(NetworkBackend::Hierarchy)
               ? !options.allowHierarchy
           : saved.backend == int(NetworkBackend::DirectExchange)
               ? !options.allowDirect
               : !shardOptions.enabled ||
                     saved.shard.channels > shardOptions.maxChannels ||
                     saved.shard.reductionOrder !=
                         shardOptions.reductionOrder ||
                     saved.shard.peerMask != shardOptions.peerMask ||
                     (!shardOptions.localStoragePolicies.empty() &&
                      std::find(shardOptions.localStoragePolicies.begin(),
                                shardOptions.localStoragePolicies.end(),
                                saved.shard.localStorage) ==
                          shardOptions.localStoragePolicies.end())))
        throw std::invalid_argument("distributed preparation policy mismatch");
      if (saved.backend == int(NetworkBackend::Hierarchy)) {
        auto order = saved.order;
        std::sort(order.begin(), order.end());
        for (int r = 0; r < 8; ++r)
          if (order[r] != r)
            throw std::invalid_argument("invalid cached hierarchy permutation");
      }
    } catch (...) {
      ready = 0;
    }
    auto votes = gather(ready);
    if (std::find(votes.begin(), votes.end(), 0) != votes.end()) {
      selected.cacheStatus = "incompatible evidence";
      return selected;
    }
    if (saved.backend == int(NetworkBackend::DirectExchange)) {
      int supported = 0;
      try {
        supported =
            DirectExchangeCollectives::supportsCurrentDevice(options.dtype);
      } catch (std::exception const&) {
      }
      auto support = gather(supported);
      if (std::find(support.begin(), support.end(), 0) != support.end()) {
        selected.cacheStatus = "cached direct capability unavailable";
        return selected;
      }
      directCapability = true;
    }
    selected.backend = NetworkBackend(saved.backend);
    selected.reason =
        "online prepare: exact validated evidence reused; no calibration";
    selected.cacheStatus = "exact offline validation evidence";
    selected.fromCache = true;
    if (selected.backend == NetworkBackend::Hierarchy) {
      selected.candidateEligible = selected.candidateCorrect = true;
      selected.candidateSamples = saved.samples;
      selected.baselineSamples = saved.baselineSamples;
      selected.executionRankOrder = saved.order;
      selected.rails = saved.rails;
      onlineHierarchyOrder = saved.order;
      onlineHierarchyRails = saved.rails;
    } else if (selected.backend == NetworkBackend::DirectExchange) {
      selected.direct.eligible = selected.direct.correct =
          selected.direct.fromCache = true;
      selected.direct.samples = saved.samples;
      selected.direct.baselineSamples = saved.baselineSamples;
      selected.direct.configurationIdentities = saved.configurations;
      selected.direct.cacheStatus = selected.cacheStatus;
      directIdentities = saved.configurations;
    } else if (selected.backend == NetworkBackend::Shards) {
      PlannedDistributedCollectives inspector(
          {}, context.rank, context.ranks, context.device,
          shardWorkload(request), saved.shard);
      inspector.inspect(control);
      auto plan = std::make_shared<ShardPlanCandidate>(inspector.plan());
      auto matches = gather(int(plan->plan.id == saved.planIdentity));
      if (std::find(matches.begin(), matches.end(), 0) != matches.end())
        throw std::runtime_error("cached distributed plan identity changed");
      ShardTrialEvidence trial;
      trial.options = saved.shard;
      trial.identity = saved.planIdentity;
      trial.correct = trial.qualified = trial.model.eligible = true;
      trial.samples = saved.samples;
      trial.baselineSamples = saved.baselineSamples;
      trial.model.reason = "exact offline validation evidence";
      DistributedShardSelection shards;
      shards.selectedOptions = saved.shard;
      shards.selected = std::move(plan);
      shards.fabricIdentity = inspector.fabric().topology.identity;
      shards.trials.push_back(std::move(trial));
      shardResults[plans.size()] = std::move(shards);
    }
    return selected;
  }
  void persistEvidence(size_t index) {
    if (preparationPolicy.evidenceDirectory.empty() || graphPlans[index] ||
        !graphs.empty())
      return;
    size_t accelerated = std::count_if(
        plans.begin(), plans.end(),
        [](auto const& p) { return p.backend != NetworkBackend::Caller; });
    if (accelerated > 1) return;
    auto expected = evidenceIdentity(plans[index].request, false, index);
    int ready = 1;
    if (!context.rank) {
      try {
        auto const& selected = plans[index];
        PreparationRecord record;
        record.identity = expected;
        record.backend = int(selected.backend);
        record.accelerated = selected.backend != NetworkBackend::Caller;
        if (selected.backend == NetworkBackend::Hierarchy) {
          record.samples = selected.candidateSamples;
          record.baselineSamples = selected.baselineSamples;
          record.order = selected.executionRankOrder;
          record.rails = selected.rails;
          if (selected.calibration)
            record.networkProfile = encodeNetworkProfile(*selected.calibration);
        } else if (selected.backend == NetworkBackend::DirectExchange) {
          record.samples = selected.direct.samples;
          record.baselineSamples = selected.direct.baselineSamples;
          record.configurations = selected.direct.configurationIdentities;
        } else if (selected.backend == NetworkBackend::Shards) {
          auto const& shards = shardResults.at(index);
          record.sharded = true;
          record.shard = shards.selectedOptions;
          record.planIdentity = shards.selected->plan.id;
          for (auto const& trial : shards.trials)
            if (trial.identity == record.planIdentity && trial.qualified) {
              record.samples = trial.samples;
              record.baselineSamples = trial.baselineSamples;
            }
        }
        savePreparationRecord(preparationPolicy.evidenceDirectory, record);
      } catch (std::exception const& error) {
        std::fprintf(stderr, "distributed evidence save: %s\n", error.what());
        ready = 0;
      }
    }
    for (auto vote : gather(ready))
      if (!vote) throw std::runtime_error("distributed evidence save failed");
  }
  bool block(CollectiveBackend& backend, qualification::Probe& probe,
             CollectiveRequest const& request, int& seed,
             std::vector<double>& samples, bool graph = false) {
    struct GraphScope {
      CollectiveBackend& backend;
      size_t handle;
      ~GraphScope() {
        if (handle != absent) {
          try {
            backend.synchronize();
            backend.releaseGraph(handle);
          } catch (...) {
          }
        }
      }
    } scope{backend,
            graph ? makeGraph(backend, request, probe.input(), probe.output())
                  : absent};
    bool correct = true;
    for (int iteration = 0; iteration < 5; ++iteration, ++seed) {
      probe.initialize(seed);
      check(cudaStreamSynchronize(probe.stream));
      barrier();
      auto start = std::chrono::steady_clock::now();
      if (graph)
        backend.launchGraph(scope.handle, probe.stream);
      else
        backend.enqueue(request.operation, probe.input(), probe.output(),
                        request.count, probe.stream);
      backend.synchronize();
      double us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - start)
                      .count();
      auto times = gather(us);
      if (iteration >= 2)
        samples.push_back(*std::max_element(times.begin(), times.end()));
      check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned), probe.stream));
      probe.verify(seed);
      unsigned wrong;
      check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                            cudaMemcpyDeviceToHost, probe.stream));
      check(cudaStreamSynchronize(probe.stream));
      auto errors = gather(wrong);
      correct &= std::all_of(errors.begin(), errors.end(),
                             [](unsigned e) { return !e; });
    }
    if (scope.handle != absent) {
      backend.releaseGraph(scope.handle);
      scope.handle = absent;
    }
    return correct;
  }
  void resetAlternatives() {
    suspendGraphs();
    if (direct) direct->synchronize();
    if (network) network->synchronize();
    direct.reset();
    network.reset();
    for (auto& item : shardExecutors) item.second->synchronize();
    shardExecutors.clear();
    barrier();
  }
  void restore(bool hierarchy, bool exchange) {
    if (hierarchy && !network) network = createNetwork();
    if (exchange && !direct)
      direct = createNetwork(NetworkBackend::DirectExchange);
    for (size_t i = 0; i < plans.size(); ++i)
      if (plans[i].backend == NetworkBackend::Shards &&
          !shardExecutors.count(i))
        shardExecutors[i] =
            createShards(plans[i].request, shardResults.at(i).selectedOptions,
                         shardResults.at(i).selected->plan.id);
  }
  CollectiveBackend& executor(NetworkBackend kind, size_t plan = size_t(-1)) {
    if (kind == NetworkBackend::Shards && shardExecutors.count(plan))
      return *shardExecutors.at(plan);
    if (kind == NetworkBackend::Hierarchy && network) return *network;
    if (kind == NetworkBackend::DirectExchange && direct) return *direct;
    throw std::logic_error("prepared network executor absent");
  }
  qualification::Probe* allocate(qualification::Probe& probe,
                                 CollectiveRequest const& request) {
    int allocated = 1;
    try {
      probe.allocate(request, context.rank, context.ranks, options.dtype);
    } catch (...) {
      allocated = 0;
    }
    for (auto vote : gather(allocated))
      if (!vote)
        throw std::runtime_error("network qualification allocation failed");
    return &probe;
  }
  size_t finish(size_t plan) {
    auto needs = [&] {
      std::pair<bool, bool> result{};
      for (auto const& p : plans) {
        result.first |= p.backend == NetworkBackend::Hierarchy;
        result.second |= p.backend == NetworkBackend::DirectExchange;
      }
      return result;
    };
    auto required = needs();
    size_t members =
        size_t(required.first) + size_t(required.second) +
        std::count_if(plans.begin(), plans.end(), [](auto const& p) {
          return p.backend == NetworkBackend::Shards;
        });
    size_t activeGraphs = std::count_if(graphs.begin(), graphs.end(),
                                        [](auto const& g) { return g.active; });
    if (members + activeGraphs != qualifiedPoolMembers)
      for (auto& p : plans) {
        p.poolCandidateSamples.clear();
        p.poolBaselineSamples.clear();
      }
    bool pending = std::any_of(plans.begin(), plans.end(), [](auto const& p) {
      return p.backend != NetworkBackend::Caller &&
             p.poolCandidateSamples.empty();
    });
    size_t shardCount = std::count_if(
        plans.begin(), plans.end(),
        [](auto const& p) { return p.backend == NetworkBackend::Shards; });
    if (preparationPolicy.mode == PreparationMode::Online &&
        (members > 1 || (members && activeGraphs > 1)) && pending) {
      // Changing a pool cannot trigger hidden calibration in online mode.
      // Retire its acceleration until that exact pool has offline evidence.
      resetAlternatives();
      for (auto& p : plans) {
        p.backend = NetworkBackend::Caller;
        p.reason =
            "online prepare: retained pool lacks offline evidence; caller "
            "retained";
      }
      required = {false, false};
      members = shardCount = 0;
    }
    if ((members > 1 || (members && activeGraphs > 1)) && pending) {
      // Validate the actual simultaneous resource pool. Native blocks remain
      // free of BOTH candidate executors, including resources for older plans.
      resetAlternatives();
      for (size_t index = 0; index < plans.size(); ++index) {
        auto& p = plans[index];
        if (p.backend == NetworkBackend::Caller ||
            !p.poolCandidateSamples.empty())
          continue;
        p.poolCandidateSamples.clear();
        p.poolBaselineSamples.clear();
        qualification::Probe probe;
        allocate(probe, p.request);
        int seed = 0;
        bool correct = true;
        for (int round = 0; round < 3; ++round) {
          if (!block(*options.fallback.backend, probe, p.request, seed,
                     p.poolBaselineSamples, graphPlans[index]))
            throw std::runtime_error(
                "caller baseline failed pool qualification");
          restore(required.first, required.second);
          restoreGraphs(graphPlans[index] ? index : absent);
          for (int repeat = 0; repeat < 2; ++repeat)
            correct &= block(executor(p.backend, index), probe, p.request, seed,
                             p.poolCandidateSamples, graphPlans[index]);
          resetAlternatives();
          if (!block(*options.fallback.backend, probe, p.request, seed,
                     p.poolBaselineSamples, graphPlans[index]))
            throw std::runtime_error(
                "caller baseline failed after pool teardown");
        }
        if (qualifiedLocalBackend(p.poolBaselineSamples, p.poolCandidateSamples,
                                  correct) != LocalBackend::Host) {
          p.backend = NetworkBackend::Caller;
          p.reason =
              "caller retained: simultaneous executor pool failed "
              "correctness/gain qualification";
        }
      }
      consensus(plans[plan].request, graphPlans[plan]);
      prepareBaseline();
      required = needs();
      shardCount = std::count_if(plans.begin(), plans.end(), [](auto const& p) {
        return p.backend == NetworkBackend::Shards;
      });
      if (size_t(required.first) + size_t(required.second) + shardCount < 2 &&
          activeGraphs <= 1) {
        for (auto& p : plans)
          if (p.backend != NetworkBackend::Caller) {
            p.poolCandidateSamples.clear();
            p.poolBaselineSamples.clear();
          }
      }
    }
    if (!required.first && network) network.reset();
    if (!required.second && direct) direct.reset();
    for (auto it = shardExecutors.begin(); it != shardExecutors.end();)
      if (plans[it->first].backend != NetworkBackend::Shards)
        it = shardExecutors.erase(it);
      else
        ++it;
    restore(required.first, required.second);
    restoreGraphs();
    qualifiedPoolMembers = size_t(required.first) + size_t(required.second) +
                           shardExecutors.size() + activeGraphs;
    valid = true;
    return plan;
  }
};
NetworkId PreparedNetworkRuntime::createUniqueId() {
  return mscclpp::TcpBootstrap::createUniqueId();
}
PreparedNetworkRuntime::PreparedNetworkRuntime(BackendContext c,
                                               NetworkPreparationOptions o)
    : PreparedNetworkRuntime(std::move(c), std::move(o), {}) {}
PreparedNetworkRuntime::PreparedNetworkRuntime(BackendContext c,
                                               NetworkPreparationOptions o,
                                               ShardPreparationOptions shards)
    : PreparedNetworkRuntime(std::move(c), std::move(o), shards,
                             {PreparationMode::Calibrate, {}}) {}
PreparedNetworkRuntime::PreparedNetworkRuntime(BackendContext c,
                                               NetworkPreparationOptions o,
                                               ShardPreparationOptions shards,
                                               PreparationPolicy policy)
    : impl_(std::make_unique<Impl>(std::move(c), std::move(o), shards,
                                   std::move(policy))) {}
PreparedNetworkRuntime::~PreparedNetworkRuntime() = default;
size_t PreparedNetworkRuntime::prepare(CollectiveRequest const& request) {
  return preparePlan(request, false);
}
size_t PreparedNetworkRuntime::preparePlan(CollectiveRequest const& request,
                                           bool graph, bool bindingsValid) {
  auto& s = *impl_;
  s.valid = false;
  s.consensus(request, graph, bindingsValid);
  s.suspendGraphs();
  s.prepareBaseline();
  if (s.cacheLoaded) s.validateCacheContext();
  size_t cached = s.plans.size();
  for (size_t i = 0; i < s.plans.size(); ++i)
    if (s.graphPlans[i] == graph && key(s.plans[i].request) == key(request)) {
      cached = i;
      break;
    }
  struct Cache {
    size_t size, index;
  } cache{s.plans.size(), cached};
  for (auto v : s.gather(cache))
    if (v.size != cache.size || v.index != cached)
      throw std::logic_error("distributed plan cache consensus failed");
  if (cached < s.plans.size()) return graph ? cached : s.finish(cached);
  if (s.preparationPolicy.mode == PreparationMode::Online) {
    auto selected = s.evidenceSelection(request, graph);
    auto index = s.append(std::move(selected), graph);
    return graph ? index : s.finish(index);
  }
  s.resetAlternatives();
  NetworkSelection selected;
  selected.request = request;
  selected.topologyIdentity = s.identity;
  selected.executorIdentity = s.artifact;
  selected.baselineIdentity = s.baselineIdentity;
  if (graph) {
    selected.reason =
        "caller graph retained: no independently qualified shard graph";
    selected.cacheStatus =
        "live graph admission; independent of eager checkpoints";
    s.qualifyShards(selected, true);
    s.consensus(request, true);
    s.prepareBaseline();
    return s.append(std::move(selected), true);
  }
  size_t bytes = request.count * scalarBytes(s.options.dtype) *
                 (int(request.operation) == 3 ? 1 : s.context.ranks);
  selected.candidateEligible =
      s.options.allowNetwork && s.options.allowHierarchy &&
      !s.options.fallbackOnly && !request.fallbackOnly &&
      s.options.dtype == ScalarType::Float32 &&
      s.hostCounts == std::vector<int>({4, 4}) && s.capability &&
      !(bytes % 128);
  selected.reason =
      "caller baseline: network layout/dtype/extent/capability unavailable or "
      "disabled";
  if (selected.candidateEligible) {
    s.loadCache();
    selected.cacheStatus =
        s.options.planCache.empty() ? "disabled" : s.cacheNotice;
    int available = 1;
    NetworkPreflight proposal;
    try {
      proposal = preflightNetwork(s.context, *s.control, s.calibration,
                                  s.options.probeResources);
      s.calibration = proposal.calibration;
    } catch (NetworkCalibrationFailure const&) {
      throw;
    } catch (std::exception const& error) {
      available = 0;
      selected.reason =
          std::string("caller baseline: network preflight unavailable: ") +
          error.what();
    }
    auto votes = s.gather(available);
    selected.candidateEligible =
        std::find(votes.begin(), votes.end(), 0) == votes.end();
    if (selected.candidateEligible) {
      selected.executionRankOrder.assign(proposal.rankOrder.begin(),
                                         proposal.rankOrder.end());
      selected.rails = s.gather(proposal.rail);
    }
  }
  selected.calibration = s.calibration;
  if (selected.candidateEligible) {
    auto saved = s.cachedRecord(request);
    if (saved && (saved->rankOrder != selected.executionRankOrder ||
                  saved->rails != selected.rails)) {
      saved.reset();
      selected.cacheStatus = "execution-map miss";
    }
    if (s.network) {
      s.network->synchronize();
      s.network.reset();
    }
    s.barrier();
    qualification::Probe probe;
    int allocated = 1;
    try {
      probe.allocate(request, s.context.rank, s.context.ranks, s.options.dtype);
    } catch (...) {
      allocated = 0;
    }
    auto votes = s.gather(allocated);
    if (std::find(votes.begin(), votes.end(), 0) != votes.end())
      throw std::runtime_error("distributed qualification allocation failed");
    int seed = 0;
    selected.candidateCorrect = true;
    bool fresh = true, persistFresh = true;
    if (saved) {
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   selected.validationBaselineSamples))
        throw std::runtime_error(
            "cached caller baseline failed full-buffer revalidation");
      bool correct = true;
      if (saved->useHierarchy) {
        auto candidate = s.createNetwork();
        for (int repeat = 0; repeat < 2; ++repeat)
          correct &= s.block(*candidate, probe, request, seed,
                             selected.validationCandidateSamples);
        candidate.reset();
        s.barrier();
        if (!s.block(*s.options.fallback.backend, probe, request, seed,
                     selected.validationBaselineSamples))
          throw std::runtime_error(
              "cached caller baseline failed after candidate teardown");
      }
      if (!saved->useHierarchy ||
          (correct && qualifiedLocalBackend(selected.validationBaselineSamples,
                                            selected.validationCandidateSamples,
                                            true) == LocalBackend::Host)) {
        selected.fromCache = true;
        selected.candidateCorrect = saved->candidateCorrect;
        selected.candidateSamples = saved->candidateSamples;
        selected.baselineSamples = saved->baselineSamples;
        selected.backend = saved->useHierarchy ? NetworkBackend::Hierarchy
                                               : NetworkBackend::Caller;
        selected.cacheStatus =
            saved->useHierarchy
                ? "hit: hierarchy ABBA revalidated"
                : "hit: caller revalidated without candidate initialization";
        selected.reason = selected.cacheStatus;
        fresh = false;
      } else if (!correct) {
        selected.candidateCorrect = false;
        selected.candidateSamples = selected.validationCandidateSamples;
        selected.baselineSamples = selected.validationBaselineSamples;
        selected.cacheStatus =
            "evicted: candidate failed correctness revalidation";
        selected.reason = selected.cacheStatus;
        s.persist(selected, true);
        fresh = false;
        persistFresh = false;
      } else
        selected.cacheStatus =
            "performance drift: full qualification refreshed";
    }
    for (int round = 0; fresh && round < 3; ++round) {
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   selected.baselineSamples))
        throw std::runtime_error(
            "caller baseline failed full-buffer qualification");
      auto candidate = s.createNetwork();
      for (int repeat = 0; repeat < 2; ++repeat)
        selected.candidateCorrect &= s.block(*candidate, probe, request, seed,
                                             selected.candidateSamples);
      candidate.reset();
      s.barrier();
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   selected.baselineSamples))
        throw std::runtime_error(
            "caller baseline failed after candidate teardown");
    }
    if (fresh) {
      int chosen = s.context.rank == 0 &&
                   qualifiedLocalBackend(
                       selected.baselineSamples, selected.candidateSamples,
                       selected.candidateCorrect) == LocalBackend::Host;
      chosen = s.gather(chosen).front();
      selected.backend =
          chosen ? NetworkBackend::Hierarchy : NetworkBackend::Caller;
      selected.reason =
          chosen ? "network qualified against paired caller baseline"
                 : "caller baseline retained: no robust correct network gain";
    }
    // Revalidate live identities after both cache checkpoints and cold trials.
    s.consensus(request);
    if (s.cacheLoaded) s.validateCacheContext();
    s.prepareBaseline();
    if (fresh && persistFresh) s.persist(selected);
  }
  auto& direct = selected.direct;
  direct.eligible = s.options.allowNetwork && s.options.allowDirect &&
                    !s.options.fallbackOnly && !request.fallbackOnly &&
                    s.hostCounts.size() > 1 && s.context.ranks >= 2 &&
                    s.directCapability &&
                    (s.options.dtype == ScalarType::Float32 ||
                     s.options.dtype == ScalarType::BFloat16);
  direct.reason = "direct capability unavailable or disabled";
  bool directQualified = false;
  if (direct.eligible) {
    s.loadCache();
    direct.cacheStatus =
        s.options.planCache.empty() ? "disabled" : s.cacheNotice;
    auto saved = s.cachedRecord(request, NetworkCacheCandidate::DirectExchange);
    s.resetAlternatives();
    qualification::Probe probe;
    s.allocate(probe, request);
    int seed = 0;
    bool fresh = true, persistFresh = true;
    direct.correct = true;
    if (saved) {
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   direct.validationBaselineSamples))
        throw std::runtime_error(
            "cached direct caller baseline failed full-buffer revalidation");
      bool correct = true, matching = true;
      if (saved->useDirect) {
        auto candidate = s.createNetwork(NetworkBackend::DirectExchange);
        direct.traffic = candidate->traffic(request.operation, request.count);
        matching = saved->configurationIdentities == s.directIdentities;
        if (matching) s.describeDirectModel(*candidate, request, direct);
        if (matching)
          for (int repeat = 0; repeat < 2; ++repeat)
            correct &= s.block(*candidate, probe, request, seed,
                               direct.validationSamples);
        candidate.reset();
        s.barrier();
        if (!s.block(*s.options.fallback.backend, probe, request, seed,
                     direct.validationBaselineSamples))
          throw std::runtime_error(
              "cached direct caller baseline failed after candidate teardown");
      }
      if (!matching) {
        direct.cacheStatus =
            "execution identity miss: full direct qualification refreshed";
      } else if (!saved->useDirect ||
                 (correct &&
                  qualifiedLocalBackend(direct.validationBaselineSamples,
                                        direct.validationSamples,
                                        true) == LocalBackend::Host)) {
        direct.fromCache = true;
        direct.correct = saved->candidateCorrect;
        direct.samples = saved->candidateSamples;
        direct.baselineSamples = saved->baselineSamples;
        direct.configurationIdentities = saved->configurationIdentities;
        directQualified = saved->useDirect;
        direct.cacheStatus =
            saved->useDirect
                ? "hit: direct ABBA revalidated"
                : "hit: caller revalidated without direct initialization";
        fresh = false;
      } else if (!correct) {
        direct.correct = false;
        direct.samples = direct.validationSamples;
        direct.baselineSamples = direct.validationBaselineSamples;
        direct.configurationIdentities = s.directIdentities;
        direct.cacheStatus = "evicted: direct failed correctness revalidation";
        s.persist(selected, true, NetworkCacheCandidate::DirectExchange);
        fresh = false;
        persistFresh = false;
      } else
        direct.cacheStatus =
            "performance drift: full direct qualification refreshed";
    }
    for (int round = 0; fresh && round < 3; ++round) {
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   direct.baselineSamples))
        throw std::runtime_error("caller baseline failed direct qualification");
      auto candidate = s.createNetwork(NetworkBackend::DirectExchange);
      direct.traffic = candidate->traffic(request.operation, request.count);
      s.describeDirectModel(*candidate, request, direct);
      for (int repeat = 0; repeat < 2; ++repeat)
        direct.correct &=
            s.block(*candidate, probe, request, seed, direct.samples);
      candidate.reset();
      s.barrier();
      if (!s.block(*s.options.fallback.backend, probe, request, seed,
                   direct.baselineSamples))
        throw std::runtime_error(
            "caller baseline failed after direct teardown");
    }
    if (fresh) {
      direct.configurationIdentities = s.directIdentities;
      directQualified =
          qualifiedLocalBackend(direct.baselineSamples, direct.samples,
                                direct.correct) == LocalBackend::Host;
    }
    direct.reason = direct.fromCache ? direct.cacheStatus
                    : directQualified
                        ? "direct qualified against paired caller baseline"
                        : "caller retained: no robust correct direct gain";
    s.consensus(request);
    if (s.cacheLoaded) s.validateCacheContext();
    s.prepareBaseline();
    if (fresh && persistFresh)
      s.persist(selected, false, NetworkCacheCandidate::DirectExchange);
  }
  auto winner = chooseNetworkCandidate(
      selected.backend == NetworkBackend::Hierarchy,
      selected.fromCache && !selected.validationCandidateSamples.empty()
          ? selected.validationCandidateSamples
          : selected.candidateSamples,
      directQualified,
      direct.fromCache && !direct.validationSamples.empty()
          ? direct.validationSamples
          : direct.samples);
  if (winner == NetworkBackend::DirectExchange)
    selected.reason = direct.reason;
  else if (winner == NetworkBackend::Caller && direct.eligible)
    selected.reason =
        "caller retained: no qualified network candidate; " + direct.reason;
  selected.backend = winner;
  s.qualifyShards(selected);
  // Catch configuration changes during trials before admitting application
  // work.
  s.consensus(request);
  s.prepareBaseline();
  auto index = s.finish(s.append(std::move(selected), false));
  s.persistEvidence(index);
  return index;
}
size_t PreparedNetworkRuntime::prepareGraph(CollectiveRequest const& request,
                                            void const* input, void* output) {
  auto& s = *impl_;
  size_t plan = preparePlan(request, true, s.bindings(request, input, output));
  int ready = 1;
  try {
    s.graphs.reserve(s.graphs.size() + 1);
  } catch (...) {
    ready = 0;
  }
  for (int vote : s.gather(ready))
    if (!vote)
      throw std::runtime_error(
          "distributed graph recording failed collectively");
  s.graphs.push_back({plan, Impl::absent, input, output, nullptr, true});
  try {
    s.finish(plan);
  } catch (...) {
    auto& graph = s.graphs.back();
    if (graph.executable != Impl::absent)
      graph.owner->releaseGraph(graph.executable);
    s.graphs.pop_back();
    s.valid = false;
    throw;
  }
  return s.graphs.size() - 1;
}
void PreparedNetworkRuntime::launchGraph(size_t handle, cudaStream_t stream) {
  auto& s = *impl_;
  auto const& graph = s.graphs.at(handle);
  if (!graph.active || graph.executable == Impl::absent || !graph.owner)
    throw std::invalid_argument("invalid or suspended distributed graph");
  s.chain(stream);
  graph.owner->launchGraph(graph.executable, stream);
  s.record(stream);
}
void PreparedNetworkRuntime::releaseGraph(size_t handle) {
  auto& s = *impl_;
  if (!s.control) throw std::logic_error("no distributed graph session");
  bool good = handle < s.graphs.size() && s.graphs[handle].active;
  CollectiveRequest request =
      good ? s.plans[s.graphs[handle].plan].request : CollectiveRequest{};
  s.consensus(request, true, good, 2, handle);
  auto& graph = s.graphs[handle];
  if (graph.executable != Impl::absent) {
    graph.owner->synchronize();
    graph.owner->releaseGraph(graph.executable);
  }
  graph.executable = Impl::absent;
  graph.owner = nullptr;
  graph.active = false;
}
NetworkSelection const& PreparedNetworkRuntime::graphSelection(
    size_t graph) const {
  return impl_->plans.at(impl_->graphs.at(graph).plan);
}
DistributedShardSelection const& PreparedNetworkRuntime::graphShardSelection(
    size_t graph) const {
  return shardSelection(impl_->graphs.at(graph).plan);
}
void PreparedNetworkRuntime::enqueue(size_t plan, void const* input,
                                     void* output, cudaStream_t stream) {
  auto& s = *impl_;
  auto const& p = s.plans.at(plan);
  if (s.graphPlans.at(plan))
    throw std::invalid_argument(
        "graph admission cannot be used for eager execution");
  if (!s.bindings(p.request, input, output))
    throw std::invalid_argument(
        "distributed buffers do not match prepared layout");
  s.chain(stream);
  s.forPlan(plan).enqueue(p.request.operation, input, output, p.request.count,
                          stream);
  s.record(stream);
}
void PreparedNetworkRuntime::synchronize() {
  auto& s = *impl_;
  if (s.recorded) check(cudaEventSynchronize(s.done));
  if (s.network) s.network->synchronize();
  if (s.direct) s.direct->synchronize();
  for (auto& item : s.shardExecutors) item.second->synchronize();
  if (s.options.fallback.backend) s.options.fallback.backend->synchronize();
}
bool PreparedNetworkRuntime::idle() const {
  return (!impl_->recorded || cudaEventQuery(impl_->done) == cudaSuccess) &&
         (!impl_->network || impl_->network->idle()) &&
         (!impl_->direct || impl_->direct->idle()) &&
         std::all_of(impl_->shardExecutors.begin(), impl_->shardExecutors.end(),
                     [](auto const& item) { return item.second->idle(); });
}
bool PreparedNetworkRuntime::networkInitialized() const {
  return bool(impl_->network) || bool(impl_->direct) ||
         !impl_->shardExecutors.empty();
}
DistributedShardSelection const& PreparedNetworkRuntime::shardSelection(
    size_t plan) const {
  static DistributedShardSelection const empty;
  auto it = impl_->shardResults.find(plan);
  return it == impl_->shardResults.end() ? empty : it->second;
}
NetworkSelection const& PreparedNetworkRuntime::selection(size_t plan) const {
  return impl_->plans.at(plan);
}
}  // namespace uccl_lite::runtime
