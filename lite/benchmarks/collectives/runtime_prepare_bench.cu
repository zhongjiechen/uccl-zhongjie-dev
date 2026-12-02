#include "prepared_api.h"
#include "qualification.cuh"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <fcntl.h>
#include <mpi.h>
#include <sys/file.h>
#include <unistd.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
using qualification::check;
using Clock = std::chrono::steady_clock;
namespace {
void native(ncclResult_t status) {
  if (status != ncclSuccess)
    throw std::runtime_error(ncclGetErrorString(status));
}
void api(ncclResult_t status) {
  if (status != ncclSuccess) throw std::runtime_error(ucclLiteLastError());
}
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}
}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  int lock = -1;
  try {
    if (argc != 6 && argc != 7)
      throw std::invalid_argument(
          "NATIVE_LIBRARY default|fallback|calibrate|calibrate-packet BYTES "
          "REPETITIONS OUTPUT_JSONL [ar|ag|rs]");
    std::string mode = argv[2];
    std::string op = argc == 7 ? argv[6] : "ar";
    size_t bytes = std::stoull(argv[3]);
    int repetitions = std::stoi(argv[4]);
    if ((mode != "default" && mode != "fallback" && mode != "calibrate" &&
         mode != "calibrate-packet") ||
        (op != "ar" && op != "ag" && op != "rs") || bytes < 1024 ||
        bytes > (1UL << 30) || bytes % 4 || repetitions < 1 ||
        repetitions > 100)
      throw std::invalid_argument("invalid prepare benchmark configuration");
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    int available = 1, allAvailable;
    if (!localRank) {
      auto file = std::getenv("UCCL_LITE_EVAL_LOCK");
      auto path = file ? std::string(file)
                       : std::string(std::getenv("HOME")) + "/uccl-eval.lock";
      lock = open(path.c_str(), O_CREAT | O_RDWR, 0600);
      available = lock >= 0 && !flock(lock, LOCK_EX | LOCK_NB);
    }
    MPI_Allreduce(&available, &allAvailable, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!allAvailable) throw std::runtime_error("GPU evaluation lock busy");
    int visible;
    check(cudaGetDeviceCount(&visible));
    if (visible != 1 && visible < localRanks)
      throw std::runtime_error("insufficient distinct GPUs");
    int device = visible == 1 ? 0 : localRanks - 1 - localRank;
    check(cudaSetDevice(device));
    auto operation = op == "ar"   ? ucclLiteAllReduce
                     : op == "ag" ? ucclLiteAllGather
                                  : ucclLiteReduceScatter;
    size_t divisor = 4 * (op == "ar" ? 1 : ranks);
    if (bytes % divisor) throw std::invalid_argument("indivisible request");
    size_t count = bytes / divisor;
    CollectiveRequest request{
        NetworkOperation(operation), count,
        std::vector<RankBufferLayout>(ranks, {false, 256})};
    qualification::Probe probe;
    probe.allocate(request, rank, ranks, ScalarType::Float32);
    // Exclude context/oracle setup. Online measurements additionally retain
    // one priming pair at repeat=-1, so both kernel modules are warm before
    // comparing fresh communicators; do not aggregate those two warmup rows.
    probe.initialize(0);
    check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned), probe.stream));
    probe.verify(0);
    check(cudaStreamSynchronize(probe.stream));
    std::ofstream out;
    if (!rank) {
      out.open(argv[5]);
      if (!out) throw std::runtime_error("cannot open report");
      out << std::setprecision(17);
    }
    bool calibration = mode == "calibrate" || mode == "calibrate-packet";
    for (int repeat = calibration ? 0 : -1; repeat < repetitions; ++repeat)
      for (int arm = 0; arm < 2; ++arm) {
        // Alternate arm order. Each arm gets a fresh native communicator;
        // the runtime arm does not warm native before preparing its plan.
        bool runtime = (arm + repeat) % 2;
        ncclUniqueId id;
        ucclLiteUniqueId runtimeId;
        if (!rank) {
          native(ncclGetUniqueId(&id));
          api(ucclLiteGetUniqueId(&runtimeId));
        }
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&runtimeId, sizeof(runtimeId), MPI_BYTE, 0, MPI_COMM_WORLD);
        int seed = (repeat + 1) * 2 + arm;
        probe.initialize(seed);
        check(cudaStreamSynchronize(probe.stream));
        MPI_Barrier(MPI_COMM_WORLD);
        double times[7]{};
        auto total = Clock::now(), start = total;
        ncclComm_t comm;
        native(ncclCommInitRank(&comm, ranks, id, rank));
        times[0] = elapsed(start);
        ucclLiteSession session = 0;
        ucclLitePlan plan = 0;
        std::vector<ucclLiteRankLayout> layouts(ranks, {0, 256});
        ucclLiteRequest req{operation, count, layouts.data(), size_t(ranks), 0};
        if (runtime) {
          ucclLiteOptions options;
          api(ucclLiteOptionsInit(&options));
          options.nativeLibrary = argv[1];
          options.configurationIdentity = "runtime-prepare-bench-v1";
          options.capacityBytes = bytes;
          options.dtype = ncclFloat32;
          options.flags |= UCCL_LITE_ALLOW_REASSOCIATE;
          if (mode == "fallback") options.flags |= UCCL_LITE_FALLBACK_ONLY;
          if (mode == "calibrate" || mode == "calibrate-packet")
            options.flags |= UCCL_LITE_CALIBRATE;
          if (mode == "calibrate-packet")
            options.flags |= UCCL_LITE_PEER_PACKET_ONLY;
          start = Clock::now();
          api(ucclLiteAttach(comm, &runtimeId, &options, &session));
          times[1] = elapsed(start);
          start = Clock::now();
          api(ucclLitePrepare(session, &req, &plan));
          times[2] = elapsed(start);
        }
        start = Clock::now();
        if (runtime) {
          api(ucclLiteEnqueue(session, plan, probe.input(), probe.output(),
                              probe.stream));
          api(ucclLiteSynchronize(session));
        } else {
          if (op == "ar")
            native(ncclAllReduce(probe.input(), probe.output(), count,
                                 ncclFloat32, ncclSum, comm, probe.stream));
          else if (op == "ag")
            native(ncclAllGather(probe.input(), probe.output(), count,
                                 ncclFloat32, comm, probe.stream));
          else
            native(ncclReduceScatter(probe.input(), probe.output(), count,
                                     ncclFloat32, ncclSum, comm, probe.stream));
          check(cudaStreamSynchronize(probe.stream));
        }
        times[3] = elapsed(start);
        times[4] = elapsed(total);
        check(cudaMemsetAsync(probe.wrong, 0, sizeof(unsigned), probe.stream));
        probe.verify(seed);
        unsigned wrong = 0, any;
        check(cudaMemcpyAsync(&wrong, probe.wrong, sizeof(wrong),
                              cudaMemcpyDeviceToHost, probe.stream));
        check(cudaStreamSynchronize(probe.stream));
        MPI_Allreduce(&wrong, &any, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
        if (any)
          throw std::runtime_error("complete input/output/guard failure");
        std::string selection = "null";
        if (runtime) {
          start = Clock::now();
          ucclLitePlan again;
          api(ucclLitePrepare(session, &req, &again));
          times[5] = elapsed(start);
          if (again != plan) throw std::runtime_error("plan handle not reused");
          if (!calibration) {
            auto next = req;
            next.count /= 2;
            start = Clock::now();
            api(ucclLitePrepare(session, &next, &again));
            times[6] = elapsed(start);
          }
          size_t size = 0;
          api(ucclLitePlanReport(session, plan, nullptr, &size));
          std::vector<char> description(size);
          api(ucclLitePlanReport(session, plan, description.data(), &size));
          selection = description.data();
          api(ucclLiteDetach(session));
        }
        native(ncclCommDestroy(comm));
        double maximum[7];
        MPI_Allreduce(times, maximum, 7, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (!rank) {
          out << "{\"repeat\":" << repeat << ",\"arm\":" << arm
              << ",\"warmup\":" << (repeat < 0 ? "true" : "false")
              << ",\"runtime\":" << (runtime ? "true" : "false")
              << ",\"mode\":\"" << mode << "\",\"bytes\":" << bytes
              << ",\"ranks\":" << ranks
              << ",\"dtype\":\"fp32\",\"operation\":\"" << op << "\""
              << ",\"scope\":\"max-rank host; fresh communicator; eager\""
              << ",\"native_init_us\":" << maximum[0]
              << ",\"attach_us\":" << maximum[1]
              << ",\"prepare_us\":" << maximum[2]
              << ",\"first_call_us\":" << maximum[3]
              << ",\"cold_total_us\":" << maximum[4]
              << ",\"cached_prepare_us\":" << maximum[5]
              << ",\"new_size_prepare_us\":" << maximum[6]
              << ",\"selection\":" << selection << "}" << std::endl;
          std::cout << "repeat=" << repeat << " runtime=" << runtime
                    << " prepare_us=" << maximum[2]
                    << " total_us=" << maximum[4] << std::endl;
        }
      }
    MPI_Comm_free(&local);
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  if (lock >= 0) close(lock);
  MPI_Finalize();
}
