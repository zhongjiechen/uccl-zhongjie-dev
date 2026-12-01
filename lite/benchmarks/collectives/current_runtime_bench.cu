#include "prepared_api.h"
#include "qualification.cuh"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <mpi.h>
#include <sys/file.h>
#include <unistd.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
using qualification::check;

namespace {
void native(ncclResult_t result) {
  if (result != ncclSuccess)
    throw std::runtime_error(std::string(ncclGetErrorString(result)) + ": " +
                             ucclLiteLastError());
}
std::string quoted(std::string const& value) {
  std::string result = "\"";
  char const* digits = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c < 32) {
      result += "\\u00";
      result += digits[c >> 4];
      result += digits[c & 15];
    } else {
      if (c == '"' || c == '\\') result += '\\';
      result += c;
    }
  }
  return result + '"';
}
struct Sample {
  int segment, block, iteration;
  double us;
};
struct Participant {
  char host[MPI_MAX_PROCESSOR_NAME]{}, gpu[256]{};
  int pid = 0, device = 0;
};
}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  int lock = -1;
  try {
    if (argc != 7)
      throw std::invalid_argument(
          "NATIVE_LIBRARY fp32|bf16 strict|partial BYTES ar|ag|rs REPORT_JSON");
    std::string dtype = argv[2], order = argv[3], op = argv[5];
    size_t end = 0, bytes = std::stoull(argv[4], &end, 0);
    if ((dtype != "fp32" && dtype != "bf16") ||
        (order != "strict" && order != "partial") ||
        (op != "ar" && op != "ag" && op != "rs") ||
        end != std::string(argv[4]).size() || bytes < 1024 ||
        bytes > (1UL << 30) || ranks < 1 || ranks > 32)
      throw std::invalid_argument("invalid measurement request");
    auto scalar = dtype == "fp32" ? ScalarType::Float32 : ScalarType::BFloat16;
    auto type = dtype == "fp32" ? ncclFloat32 : ncclBfloat16;
    auto operation = op == "ar"   ? ucclLiteAllReduce
                     : op == "ag" ? ucclLiteAllGather
                                  : ucclLiteReduceScatter;
    size_t divisor = scalarBytes(scalar) * (op == "ar" ? 1 : ranks);
    if (bytes % divisor) throw std::invalid_argument("indivisible extent");
    size_t count = bytes / divisor;
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    int available = 1, allAvailable;
    if (!localRank) {
      auto file = std::getenv("UCCL_LITE_EVAL_LOCK");
      std::string path =
          file ? file : std::string(std::getenv("HOME")) + "/uccl-eval.lock";
      lock = open(path.c_str(), O_CREAT | O_RDWR, 0600);
      available = lock >= 0 && !flock(lock, LOCK_EX | LOCK_NB);
    }
    MPI_Allreduce(&available, &allAvailable, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!allAvailable) throw std::runtime_error("GPU evaluation lock is busy");
    MPI_Comm_free(&local);
    int devices;
    check(cudaGetDeviceCount(&devices));
    if (devices != 1 && devices < localRanks)
      throw std::runtime_error("insufficient distinct visible GPUs");
    int device = devices == 1 ? 0 : localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    Participant own;
    int length;
    MPI_Get_processor_name(own.host, &length);
    own.pid = getpid();
    own.device = device;
    cudaDeviceProp property{};
    check(cudaGetDeviceProperties(&property, device));
    std::snprintf(own.gpu, sizeof(own.gpu), "%s", property.name);
    std::vector<Participant> participants(ranks);
    MPI_Allgather(&own, sizeof(own), MPI_BYTE, participants.data(), sizeof(own),
                  MPI_BYTE, MPI_COMM_WORLD);
    ncclUniqueId id;
    if (!rank) native(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    native(ncclCommInitRank(&comm, ranks, id, rank));
    {
      CollectiveRequest request{
          NetworkOperation(operation), count,
          std::vector<RankBufferLayout>(ranks, {false, 256})};
      qualification::Probe probe;
      probe.allocate(request, rank, ranks, scalar);
      ucclLiteSession session = 0;
      ucclLitePlan plan = 0;
      std::vector<Sample> nativeSamples, runtimeSamples;
      std::string selection = "null";
      double prepareSeconds = 0;
      auto report = [&](char const* status) {
        if (rank) return;
        std::ofstream out(argv[6]);
        out << std::setprecision(17) << "{\"status\":" << quoted(status)
            << ",\"measurement\":\"current-runtime-public-enqueue\""
            << ",\"dtype\":" << quoted(dtype) << ",\"order\":" << quoted(order)
            << ",\"operation\":" << quoted(op) << ",\"bytes\":" << bytes
            << ",\"count\":" << count << ",\"ranks\":" << ranks
            << ",\"capacity_bytes\":" << bytes
            << ",\"mode\":\"eager\",\"in_place\":false,\"alignment\":256"
            << ",\"warmups_per_block\":2,\"timed_per_block\":3"
            << ",\"blocks_per_segment\":3,\"pattern\":\"AAABBBBBBAAA\""
            << ",\"timing\":\"maximum-rank host enqueue through completion\""
            << ",\"native_isolation\":\"before attach and after detach\""
            << ",\"correctness\":\"unchanged full-input/output/guard oracle on "
               "every call\""
            << ",\"prepare_seconds\":" << prepareSeconds
            << ",\"participants\":[";
        for (size_t i = 0; i < participants.size(); ++i) {
          auto const& p = participants[i];
          out << (i ? "," : "") << "{\"rank\":" << i
              << ",\"host\":" << quoted(p.host) << ",\"gpu\":" << quoted(p.gpu)
              << ",\"device\":" << p.device << ",\"pid\":" << p.pid << '}';
        }
        out << "],\"selection\":" << selection;
        auto samples = [&](char const* name,
                           std::vector<Sample> const& values) {
          out << ",\"" << name << "\":[";
          for (size_t i = 0; i < values.size(); ++i) {
            auto const& v = values[i];
            out << (i ? "," : "") << "{\"segment\":" << v.segment
                << ",\"block\":" << v.block << ",\"iteration\":" << v.iteration
                << ",\"us\":" << v.us << '}';
          }
          out << ']';
        };
        samples("native_samples", nativeSamples);
        samples("runtime_samples", runtimeSamples);
        out << "}\n";
        if (!out) throw std::runtime_error("measurement report write failed");
      };
      int seed = 0;
      auto segment = [&](int number, bool useRuntime) {
        for (int block = 0; block < 3; ++block)
          for (int iteration = 0; iteration < 5; ++iteration, ++seed) {
            probe.initialize(seed);
            check(cudaStreamSynchronize(probe.stream));
            MPI_Barrier(MPI_COMM_WORLD);
            auto start = std::chrono::steady_clock::now();
            if (useRuntime) {
              native(ucclLiteEnqueue(session, plan, probe.input(),
                                     probe.output(), probe.stream));
              native(ucclLiteSynchronize(session));
            } else {
              if (op == "ar")
                native(ncclAllReduce(probe.input(), probe.output(), count, type,
                                     ncclSum, comm, probe.stream));
              else if (op == "ag")
                native(ncclAllGather(probe.input(), probe.output(), count, type,
                                     comm, probe.stream));
              else
                native(ncclReduceScatter(probe.input(), probe.output(), count,
                                         type, ncclSum, comm, probe.stream));
              check(cudaStreamSynchronize(probe.stream));
            }
            double elapsed = std::chrono::duration<double, std::micro>(
                                 std::chrono::steady_clock::now() - start)
                                 .count(),
                   maximum;
            MPI_Allreduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
            check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned),
                                  probe.stream));
            probe.verify(seed);
            unsigned wrong, any;
            check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                                  cudaMemcpyDeviceToHost, probe.stream));
            check(cudaStreamSynchronize(probe.stream));
            MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX,
                          MPI_COMM_WORLD);
            if (any)
              throw std::runtime_error("full-buffer/guard oracle failed");
            if (iteration >= 2)
              (useRuntime ? runtimeSamples : nativeSamples)
                  .push_back({number, block, iteration, maximum});
          }
      };
      report("native-before");
      segment(0, false);
      report("preparing");
      ucclLiteUniqueId runtimeId;
      if (!rank) native(ucclLiteGetUniqueId(&runtimeId));
      MPI_Bcast(&runtimeId, sizeof(runtimeId), MPI_BYTE, 0, MPI_COMM_WORLD);
      ucclLiteOptions options;
      native(ucclLiteOptionsInit(&options));
      options.nativeLibrary = argv[1];
      options.configurationIdentity =
          "current-runtime-public-enqueue;isolated-native-brackets";
      options.capacityBytes = bytes;
      options.dtype = type;
      if (order == "partial") options.flags |= UCCL_LITE_ALLOW_REASSOCIATE;
      std::vector<ucclLiteRankLayout> layouts(ranks, {0, 256});
      ucclLiteRequest r{operation, count, layouts.data(), size_t(ranks), 0};
      auto start = std::chrono::steady_clock::now();
      native(ucclLiteAttach(comm, &runtimeId, &options, &session));
      native(ucclLitePrepare(session, &r, &plan));
      double elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
      MPI_Allreduce(&elapsed, &prepareSeconds, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      size_t size = 0;
      native(ucclLitePlanReport(session, plan, nullptr, &size));
      std::vector<char> description(size);
      native(ucclLitePlanReport(session, plan, description.data(), &size));
      selection = description.data();
      report("runtime");
      segment(1, true);
      segment(2, true);
      native(ucclLiteDetach(session));
      session = 0;
      report("native-after");
      segment(3, false);
      report("complete");
    }
    native(ncclCommDestroy(comm));
    if (!rank)
      std::cout << "PASS current runtime " << op << " bytes=" << bytes
                << " ranks=" << ranks << "; 18 fresh samples/side\n";
    if (lock >= 0) close(lock);
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
