#pragma once
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace uccl_lite::bootstrap {
// Some bootstrap allGather implementations send before receiving on a ring.
// A metadata string can exceed socket buffering and deadlock that protocol.
// Gather only fixed-size lengths, then use receive-before-forward broadcasts.
// Keep exact byte agreement, including embedded NULs; no hash substitutes for
// the executable-plan comparison. This helper has no transport dependency.
template <class Control>
std::vector<std::string> gatherStrings(Control& control,
                                       std::string const& own) {
  int rank = control.getRank(), ranks = control.getNranks();
  std::vector<size_t> sizes(ranks);
  sizes[rank] = own.size();
  control.allGather(sizes.data(), sizeof(size_t));
  size_t width = *std::max_element(sizes.begin(), sizes.end());
  if (!width || width > (1UL << 26))
    throw std::invalid_argument("invalid shard metadata extent");
  std::vector<std::string> result;
  int ready = 1;
  try {
    result.resize(ranks);
    for (int r = 0; r < ranks; ++r) result[r].resize(sizes[r]);
    std::memcpy(result[rank].data(), own.data(), own.size());
  } catch (...) {
    ready = 0;
  }
  std::vector<int> votes(ranks);
  votes[rank] = ready;
  control.allGather(votes.data(), sizeof(int));
  if (std::find(votes.begin(), votes.end(), 0) != votes.end())
    throw std::runtime_error("shard metadata allocation failed collectively");
  for (int root = 0; root < ranks; ++root)
    if (sizes[root])
      control.broadcast(result[root].data(), int(sizes[root]), root);
  return result;
}
}  // namespace uccl_lite::bootstrap
