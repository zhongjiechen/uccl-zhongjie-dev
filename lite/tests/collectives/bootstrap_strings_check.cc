#include "uccl_lite/bootstrap/string_exchange.hpp"
#include <mscclpp/core.hpp>
#include <iostream>
#include <mpi.h>

namespace {
char value(int rank, size_t index, int generation) {
  return char((index * 197 + rank * 53 + generation * 11) % 256);
}
size_t extent(size_t base, int rank, int ranks) {
  return ranks > 1 && rank == ranks - 1 ? 0 : base + size_t(rank) * 13;
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    auto id = mscclpp::TcpBootstrap::createUniqueId();
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    mscclpp::TcpBootstrap control(rank, ranks);
    control.initialize(id, 120);
    for (int generation = 0; generation < 2; ++generation)
      for (size_t base : {size_t(1), size_t(32769), (32UL << 20) + 17}) {
        std::string own(extent(base, rank, ranks), '\0');
        for (size_t i = 0; i < own.size(); ++i)
          own[i] = value(rank, i, generation);
        auto all = uccl_lite::bootstrap::gatherStrings(control, own);
        if (all.size() != size_t(ranks))
          throw std::runtime_error("wrong rank count");
        for (int r = 0; r < ranks; ++r) {
          if (all[r].size() != extent(base, r, ranks))
            throw std::runtime_error("wrong metadata extent");
          for (size_t i = 0; i < all[r].size(); ++i)
            if (all[r][i] != value(r, i, generation))
              throw std::runtime_error("metadata byte mismatch");
        }
      }
    for (bool oversized : {false, true}) {
      bool rejected = false;
      try {
        std::string own = oversized && rank == ranks - 1
                              ? std::string((1UL << 26) + 1, 'x')
                              : std::string();
        (void)uccl_lite::bootstrap::gatherStrings(control, own);
      } catch (std::invalid_argument const&) {
        rejected = true;
      }
      if (!rejected) throw std::runtime_error("invalid extent was accepted");
    }
    auto recovery =
        uccl_lite::bootstrap::gatherStrings(control, std::to_string(rank));
    for (int r = 0; r < ranks; ++r)
      if (recovery[r] != std::to_string(r))
        throw std::runtime_error("recovery failed");
    if (!rank)
      std::cout << "PASS bootstrap strings: " << ranks
                << " ranks, unequal/empty strings, embedded NULs, "
                   "32-MiB payloads, rejection and recovery\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
