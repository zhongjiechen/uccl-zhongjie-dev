#include "prepared_api.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>
// Record the existing complete-buffer qualification protocol, unchanged:
// maximum-rank host enqueue-to-stream completion, three ABBA rounds, two
// warmups and three timed calls per block. No additional best-of timing loop.
void check(ncclResult_t status) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(ncclGetErrorString(status)) + ": " +
                             ucclLiteLastError());
}
void checkCuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (argc < 4 || argc > 7)
      throw std::invalid_argument(
          "NATIVE_LIBRARY fp32|bf16 strict|partial "
          "[REPORT_JSONL [BYTES [eager|graph]]]");
    std::string dtype = argv[2], order = argv[3];
    std::string mode = argc == 7 ? argv[6] : "eager";
    std::ofstream reportFile;
    if (!rank && argc >= 5) {
      reportFile.open(argv[4]);
      if (!reportFile) throw std::runtime_error("cannot open report file");
    }
    if ((dtype != "fp32" && dtype != "bf16") ||
        (order != "strict" && order != "partial") ||
        (mode != "eager" && mode != "graph"))
      throw std::invalid_argument("invalid benchmark arguments");
    std::vector<size_t> extents{1024, 65536, 1048576, 16777216};
    if (argc >= 6) {
      size_t parsed = 0;
      size_t bytes = std::stoull(argv[5], &parsed, 0);
      if (parsed != std::string(argv[5]).size() || !bytes ||
          bytes > (32UL << 20) || bytes % ((dtype == "fp32" ? 4 : 2) * ranks))
        throw std::invalid_argument("invalid complete tensor extent");
      extents = {bytes};
    }
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local);
    int localRank, localRanks, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localRanks);
    MPI_Comm_free(&local);
    if (cudaGetDeviceCount(&devices) != cudaSuccess ||
        (devices != 1 && devices < localRanks) ||
        cudaSetDevice(devices == 1 ? 0 : localRanks - 1 - localRank) !=
            cudaSuccess)
      throw std::runtime_error(
          "benchmark requires one visible local GPU per rank");
    ncclUniqueId nativeId;
    if (!rank) check(ncclGetUniqueId(&nativeId));
    MPI_Bcast(&nativeId, sizeof(nativeId), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t native;
    check(ncclCommInitRank(&native, ranks, nativeId, rank));
    ucclLiteUniqueId id;
    if (!rank) check(ucclLiteGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ucclLiteOptions options;
    check(ucclLiteOptionsInit(&options));
    options.nativeLibrary = argv[1];
    options.configurationIdentity =
        "shard-qualification-benchmark;unmodified-native;max-rank-host-ABBA";
    options.capacityBytes = 32UL << 20;
    options.dtype = dtype == "fp32" ? ncclFloat32 : ncclBfloat16;
    if (order == "partial") options.flags |= UCCL_LITE_ALLOW_REASSOCIATE;
    ucclLiteSession session;
    check(ucclLiteAttach(native, &id, &options, &session));
    std::vector<ucclLiteRankLayout> layouts(ranks, {0, 256});
    for (size_t bytes : extents)
      for (auto op :
           {ucclLiteAllReduce, ucclLiteAllGather, ucclLiteReduceScatter}) {
        size_t scale =
            (dtype == "fp32" ? 4 : 2) * (op == ucclLiteAllReduce ? 1 : ranks);
        if (bytes % scale) continue;
        ucclLiteRequest request{op, bytes / scale, layouts.data(),
                                size_t(ranks), 0};
        ucclLitePlan plan;
        void *input = nullptr, *output = nullptr;
        if (mode == "graph") {
          checkCuda(cudaMalloc(&input, bytes));
          checkCuda(cudaMalloc(&output, bytes));
          check(ucclLitePrepareGraph(session, &request, input, output, &plan));
        } else {
          check(ucclLitePrepare(session, &request, &plan));
        }
        size_t size = 0;
        check(ucclLitePlanReport(session, plan, nullptr, &size));
        std::vector<char> report(size);
        check(ucclLitePlanReport(session, plan, report.data(), &size));
        if (!rank) {
          if (reportFile.is_open())
            reportFile << report.data() << std::endl;
          else
            std::cout << "REPORT " << report.data() << std::endl;
        }
        if (mode == "graph") {
          check(ucclLiteReleaseGraph(session, plan));
          checkCuda(cudaFree(input));
          checkCuda(cudaFree(output));
        }
      }
    check(ucclLiteDetach(session));
    check(ncclCommDestroy(native));
    if (!rank)
      std::cout << "PASS: exact workload qualification; no delayed baseline; "
                << dtype << ' ' << order << ' ' << mode << '\n';
  } catch (std::exception const& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
