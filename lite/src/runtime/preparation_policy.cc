#include "uccl_lite/runtime/preparation_policy.hpp"
#include "uccl_lite/local_plan.hpp"
#include "uccl_lite/runtime/build_identity.hpp"
#include <linux/mempolicy.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace uccl_lite::runtime {
namespace {
constexpr size_t limit = 16UL << 20;
void validate(PreparationRecord const& r) {
  if (r.identity.empty() || r.identity.size() > (1UL << 20) || r.backend < 0 ||
      r.backend > 8 || r.samples.size() > 18 || r.baselineSamples.size() > 18 ||
      r.parents.size() > 32 || r.order.size() > 32 || r.rails.size() > 32 ||
      r.configurations.size() > 32 || r.shard.peerMask.size() > 1024 ||
      r.shard.rankOrder.size() > 32 || r.networkProfile.size() > limit / 2)
    throw std::invalid_argument("invalid preparation record extent");
  for (auto const* samples : {&r.samples, &r.baselineSamples})
    for (double value : *samples)
      if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("invalid preparation timing evidence");
  if (r.accelerated &&
      (r.samples.size() != 18 || r.baselineSamples.size() != 18 ||
       qualifiedLocalBackend(r.baselineSamples, r.samples, true) !=
           LocalBackend::Host))
    throw std::invalid_argument("preparation evidence does not qualify");
  if (r.sharded && (!r.accelerated || r.planIdentity.empty()))
    throw std::invalid_argument("missing qualified shard identity");
  auto const& s = r.shard;
  if (r.sharded &&
      ((s.algorithm != Algorithm::Ring && s.algorithm != Algorithm::Tree &&
        s.algorithm != Algorithm::Hierarchical) ||
       (s.reductionOrder != ReductionOrder::SourceOrder &&
        s.reductionOrder != ReductionOrder::Reassociate) ||
       (s.transfer != PeerTransfer::Push && s.transfer != PeerTransfer::Pull) ||
       (s.protocol != Protocol::LoadStore && s.protocol != Protocol::Packet &&
        s.protocol != Protocol::BulkCopy) ||
       (s.localStorage != ShardLocalStorage::Device &&
        s.localStorage != ShardLocalStorage::MappedHost &&
        s.localStorage != ShardLocalStorage::Hybrid) ||
       (s.hierarchyOrder != ShardHierarchyOrder::LocalFirst &&
        s.hierarchyOrder != ShardHierarchyOrder::NetworkFirst) ||
       !s.channels || s.channels > 32 || !s.chunkBytes ||
       s.chunkBytes > (1UL << 20) || s.chunkBytes % 4 ||
       (s.threads != 128 && s.threads != 256 && s.threads != 512) ||
       !s.networkRails || s.networkRails > 8))
    throw std::invalid_argument("invalid preparation shard contract");
}
std::string path(std::string const& directory, std::string const& identity) {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : identity) hash = (hash ^ c) * 1099511628211ULL;
  std::ostringstream name;
  name << std::hex << hash << ".plan";
  return (std::filesystem::path(directory) / name.str()).string();
}
template <class T>
void write(std::ostream& out, std::vector<T> const& values) {
  out << values.size();
  for (auto value : values) out << ' ' << value;
  out << '\n';
}
template <class T>
void read(std::istream& in, std::vector<T>& values, size_t maximum) {
  size_t count = 0;
  if (!(in >> count) || count > maximum)
    throw std::invalid_argument("invalid preparation vector extent");
  values.resize(count);
  for (size_t i = 0; i < count; ++i) {
    T value;
    if (!(in >> value))
      throw std::invalid_argument("truncated preparation record");
    values[i] = value;
  }
}
}  // namespace
std::string preparationProcessIdentity() {
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed))
    throw std::runtime_error("cannot query preparation CPU affinity");
  std::ostringstream out;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &allowed)) out << cpu << ',';
  int mode = 0;
  unsigned long nodes[16]{};
  if (!syscall(SYS_get_mempolicy, &mode, nodes, sizeof(nodes) * 8, nullptr,
               0)) {
    out << ";memory=" << mode << ':';
    if ((mode & ~MPOL_MODE_FLAGS) != MPOL_DEFAULT &&
        (mode & ~MPOL_MODE_FLAGS) != MPOL_LOCAL)
      for (auto mask : nodes) out << mask << ',';
  } else
    out << ";memory=unavailable:" << errno;
  std::set<std::string> settings;
  for (char** item = environ; *item; ++item)
    if ((!std::strncmp(*item, "UCCL_LITE_", 10) &&
         std::strncmp(*item, "UCCL_LITE_PLAN_CACHE=", 21) &&
         std::strncmp(*item, "UCCL_LITE_EVAL_LOCK=", 20)) ||
        !std::strncmp(*item, "MSCCLPP_", 8) ||
        !std::strncmp(*item, "NCCL_", 5) || !std::strncmp(*item, "CUDA_", 5) ||
        !std::strncmp(*item, "LD_", 3))
      settings.insert(*item);
  for (auto const& setting : settings) out << ';' << std::quoted(setting);
  return out.str();
}
std::string preparationSoftwareIdentity() {
  std::map<std::string, uintptr_t> images;
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* data) {
        auto name = std::filesystem::path(info->dlpi_name).filename().string();
        if (name.find("libmscclpp") != 0 && name.find("libcudart") != 0 &&
            name.find("libcuda.so") != 0)
          return 0;
        auto& images = *static_cast<std::map<std::string, uintptr_t>*>(data);
        for (int i = 0; i < info->dlpi_phnum; ++i)
          if (info->dlpi_phdr[i].p_type == PT_LOAD &&
              info->dlpi_phdr[i].p_memsz) {
            images[name] = info->dlpi_addr + info->dlpi_phdr[i].p_vaddr;
            break;
          }
        return 0;
      },
      &images);
  std::ostringstream out;
  for (auto const& [name, address] : images)
    out << name << ':' << artifactIdentity(address) << ';';
  return out.str();
}
std::string preparationRequestKey(CollectiveRequest const& r, ScalarType type,
                                  size_t capacity, bool graph,
                                  ReductionOrder order) {
  std::ostringstream out;
  out << int(type) << ':' << int(r.operation) << ':' << r.count << ':'
      << capacity << ':' << graph << ':' << int(order) << ':' << r.fallbackOnly;
  for (auto layout : r.layouts)
    out << ';' << layout.inPlace << ':' << layout.alignment;
  return out.str();
}
std::string encodePreparationRecord(PreparationRecord const& r) {
  validate(r);
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17) << "uccl-lite-preparation-v1\n"
      << "max-rank-host;abba=3;warmups=2;timed=3;full-oracle\n"
      << std::quoted(r.identity) << '\n'
      << r.backend << ' ' << r.accelerated << ' ' << r.sharded << '\n';
  auto const& s = r.shard;
  out << int(s.algorithm) << ' ' << int(s.reductionOrder) << ' '
      << int(s.transfer) << ' ' << int(s.protocol) << ' ' << int(s.localStorage)
      << ' ' << s.preferHostAcrossNuma << ' ' << s.chunkBytes << ' '
      << s.channels << ' ' << s.threads << ' ' << s.networkRails << ' '
      << int(s.hierarchyOrder) << '\n';
  write(out, s.rankOrder);
  write(out, s.peerMask);
  // Runtime catalogues derive groups and levels from the matched topology.
  if (!s.groups.empty() || !s.levels.empty())
    throw std::invalid_argument("explicit hierarchy not supported in record");
  out << std::quoted(r.planIdentity) << '\n'
      << std::quoted(r.networkProfile) << '\n';
  write(out, r.parents);
  write(out, r.order);
  write(out, r.rails);
  out << r.configurations.size() << '\n';
  for (auto const& c : r.configurations) out << std::quoted(c) << '\n';
  write(out, r.samples);
  write(out, r.baselineSamples);
  auto data = out.str();
  if (data.size() > limit)
    throw std::invalid_argument("preparation record too large");
  return data;
}
PreparationRecord decodePreparationRecord(std::string const& data) {
  if (data.size() > limit)
    throw std::invalid_argument("preparation record too large");
  std::istringstream in(data);
  in.imbue(std::locale::classic());
  std::string magic, scope;
  std::getline(in, magic);
  std::getline(in, scope);
  if (magic != "uccl-lite-preparation-v1" ||
      scope != "max-rank-host;abba=3;warmups=2;timed=3;full-oracle")
    throw std::invalid_argument("unknown preparation record protocol");
  PreparationRecord r;
  in >> std::quoted(r.identity) >> r.backend >> r.accelerated >> r.sharded;
  int algorithm, order, transfer, protocol, storage, hierarchy;
  auto& s = r.shard;
  if (!(in >> algorithm >> order >> transfer >> protocol >> storage >>
        s.preferHostAcrossNuma >> s.chunkBytes >> s.channels >> s.threads >>
        s.networkRails >> hierarchy))
    throw std::invalid_argument("invalid preparation shard configuration");
  s.algorithm = Algorithm(algorithm);
  s.reductionOrder = ReductionOrder(order);
  s.transfer = PeerTransfer(transfer);
  s.protocol = Protocol(protocol);
  s.localStorage = ShardLocalStorage(storage);
  s.hierarchyOrder = ShardHierarchyOrder(hierarchy);
  read(in, s.rankOrder, 32);
  read(in, s.peerMask, 1024);
  in >> std::quoted(r.planIdentity) >> std::quoted(r.networkProfile);
  read(in, r.parents, 32);
  read(in, r.order, 32);
  read(in, r.rails, 32);
  size_t count = 0;
  if (!(in >> count) || count > 32)
    throw std::invalid_argument("invalid preparation configuration count");
  r.configurations.resize(count);
  for (auto& c : r.configurations) in >> std::quoted(c);
  read(in, r.samples, 18);
  read(in, r.baselineSamples, 18);
  in >> std::ws;
  if (!in.eof())
    throw std::invalid_argument("trailing preparation record data");
  validate(r);
  return r;
}
std::optional<PreparationRecord> loadPreparationRecord(
    std::string const& directory, std::string const& identity) {
  if (directory.empty()) return std::nullopt;
  std::ifstream in(path(directory, identity), std::ios::binary);
  if (!in) return std::nullopt;
  in.seekg(0, std::ios::end);
  auto size = in.tellg();
  if (size <= 0 || size > std::streamoff(limit))
    throw std::invalid_argument("invalid preparation file extent");
  std::string data(size_t(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), data.size()))
    throw std::runtime_error("preparation file read failed");
  auto record = decodePreparationRecord(data);
  // The filename hash is only an index; full identity must agree.
  return record.identity == identity ? std::optional<PreparationRecord>(record)
                                     : std::nullopt;
}
void savePreparationRecord(std::string const& directory,
                           PreparationRecord const& record) {
  if (directory.empty()) return;
  auto data = encodePreparationRecord(record);
  std::filesystem::create_directories(directory);
  auto target = path(directory, record.identity),
       temporary = target + ".tmp.XXXXXX";
  std::vector<char> name(temporary.begin(), temporary.end());
  name.push_back(0);
  int fd = mkstemp(name.data());
  if (fd < 0) throw std::runtime_error("cannot create preparation temporary");
  try {
    size_t written = 0;
    while (written < data.size()) {
      auto n = ::write(fd, data.data() + written, data.size() - written);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) throw std::runtime_error("preparation record write failed");
      written += size_t(n);
    }
    if (fsync(fd)) throw std::runtime_error("preparation record sync failed");
    int status = close(fd);
    fd = -1;
    if (status || std::rename(name.data(), target.c_str()))
      throw std::runtime_error("cannot publish preparation record");
  } catch (...) {
    if (fd >= 0) close(fd);
    std::remove(name.data());
    throw;
  }
}
}  // namespace uccl_lite::runtime
