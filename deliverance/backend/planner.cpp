// CPU planner for one EP8 rank. No device calls or heap allocations.
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
constexpr int P = 8;
constexpr int64_t inf = int64_t{1} << 50;

// Successive shortest augmenting paths on the remaining bipartite graph.
// Disallowed edges never enter the search. Prefer an unmatched column on ties.
bool match(const int64_t *d, bool blocked[P][P], int *permutation) {
  int owner[P], pred[P];
  int64_t u[P] = {}, v[P] = {};
  std::fill_n(owner, P, -1);
  std::fill_n(permutation, P, -1);
  for (int root = 0; root < P; ++root) {
    int todo[P], left = P, row = root, sink = -1;
    int64_t dist[P], path = 0;
    bool reached[P] = {}, visited[P] = {};
    for (int j = 0; j < P; ++j) {
      todo[j] = P - 1 - j;
      dist[j] = inf;
    }
    while (sink < 0) {
      reached[row] = true;
      int pick = -1;
      int64_t best = inf;
      for (int t = 0; t < left; ++t) {
        int j = todo[t];
        if (!blocked[row][j]) {
          int64_t cost = path - d[row * P + j] - u[row] - v[j];
          if (cost < dist[j]) {
            dist[j] = cost;
            pred[j] = row;
          }
        }
        if (dist[j] < best || (dist[j] == best && owner[j] < 0)) {
          best = dist[j];
          pick = t;
        }
      }
      if (best == inf) return false;
      path = best;
      int j = todo[pick];
      todo[pick] = todo[--left];
      visited[j] = true;
      if (owner[j] < 0)
        sink = j;
      else
        row = owner[j];
    }
    u[root] += path;
    for (int i = 0; i < root; ++i)
      if (reached[i]) u[i] += path - dist[permutation[i]];
    for (int j = 0; j < P; ++j)
      if (visited[j]) v[j] -= path - dist[j];
    while (sink >= 0) {
      int i = pred[sink];
      owner[sink] = i;
      std::swap(permutation[i], sink);
    }
  }
  for (int i = 0; i < P; ++i) blocked[i][permutation[i]] = true;
  return true;
}
// Exact subset DP over the seven already decomposed matchings. Minimize
// the sum, over proper prefixes, of the largest absolute deviation from
// proportional service on any directed cut. No bandwidth constants.
void balance(const int64_t *d, uint64_t cuts, int *order) {
  constexpr int R = P - 1, Full = (1 << R) - 1;
  int64_t cost[Full + 1] = {}, best[Full + 1] = {};
  int choice[Full] = {};
  for (; cuts; cuts >>= 8) {
    unsigned group = cuts & 255;
    for (int direction = 0; direction < 2; ++direction) {
      int64_t load[R] = {}, prefix[Full + 1] = {}, total = 0;
      for (int k = 0; k < R; ++k)
        for (int i = 0; i < P; ++i) {
          int j = order[k * P + i];
          if (((group >> i) & 1) != direction && ((group >> j) & 1) == direction)
            load[k] += d[i * P + j];
        }
      for (auto x : load) total += x;
      for (int mask = 1; mask < Full; ++mask) {
        prefix[mask] = prefix[mask & (mask - 1)] + load[__builtin_ctz(mask)];
        int64_t delta = R * prefix[mask] - __builtin_popcount(mask) * total;
        cost[mask] = std::max(cost[mask], delta < 0 ? -delta : delta);
      }
    }
  }
  for (int mask = Full - 1; mask >= 0; --mask) {
    best[mask] = inf;
    for (int k = 0; k < R; ++k)
      if (!(mask & (1 << k))) {
        int next = mask | (1 << k);
        int64_t score = best[next] + cost[next];
        if (score < best[mask]) {
          best[mask] = score;
          choice[mask] = k;
        }
      }
  }
  int copy[R * P];
  std::copy_n(order, R * P, copy);
  for (int k = 0, mask = 0; k < R; ++k) {
    int next = choice[mask];
    std::copy_n(copy + next * P, P, order + k * P);
    mask |= 1 << next;
  }
}

// Share a deterministic split between both endpoints. Keep every original
// GEMM row tile intact, including partial tiles at each expert boundary.
int tile_part(int rows, int tile, int prefix, int total, int part, int parts) {
  auto end = [&](int index) -> int {
    int stop = (int64_t(total) * index + parts - 1) / parts;
    return int(std::min<int64_t>(rows, int64_t(std::max(0, stop - prefix)) * tile));
  };
  return end(part + 1) - end(part);
}
}  // namespace

extern "C" int make_ep8_plan(const int64_t *d, const int64_t *counts, int rank, int experts,
                             int tile, int segments, int tiled, uint64_t cuts,
                             int *order, int *buffer) {
  if (rank < 0 || rank >= P || experts < 1 || experts > 65536 || (tile != 32 && tile != 64) ||
      (segments != 1 && segments != 2 && segments != 4))
    return -1;
  int send[P][P], recv[P][P], peak = 1;
  bool blocked[P][P] = {};
  for (int i = 0; i < P; ++i) {
    int tx = 0, rx = 0;
    for (int j = 0; j < P; ++j) {
      int64_t a = d[i * P + j], b = d[j * P + i];
      if (a < 0 || b < 0 || a >= (1 << 30) - tx || b >= (1 << 30) - rx) return -2;
      send[i][j] = tx;
      recv[j][i] = rx;
      tx += int(a);
      rx += int(b);
    }
    peak = std::max(peak, std::max(tx, rx));
    blocked[i][i] = true;
  }
  int largest[P - 1] = {};
  for (int r = 0; r < P - 1; ++r) {
    int perm[P];
    if (!match(d, blocked, perm)) {
      return -3;
    }
    int high = 0;
    for (int i = 0; i < P; ++i) high = std::max(high, int(d[i * P + perm[i]]));
    int pos = r;
    while (pos && largest[pos - 1] < high) {
      largest[pos] = largest[pos - 1];
      std::copy_n(order + (pos - 1) * P, P, order + pos * P);
      --pos;
    }
    largest[pos] = high;
    std::copy_n(perm, P, order + pos * P);
  }
  if (cuts) balance(d, cuts, order);
  int *info = buffer + (1 + (P - 1) * segments) * 8;
  for (int k = 0; k < P; ++k) {
    int dst = rank, src = rank;
    if (k) {
      const int *perm = order + (k - 1) * P;
      dst = perm[rank];
      src = int(std::find(perm, perm + P, rank) - perm);
      if (src == P) return -4;
    }
    int parts = k ? segments : 1;
    int prior_tx = 0, prior_rx = 0, total_tx = 0, total_rx = 0;
    const auto *out = counts + (rank * P + dst) * experts;
    const auto *in = counts + (src * P + rank) * experts;
    int64_t sum_tx = 0, sum_rx = 0;
    for (int e = 0; e < experts; ++e) {
      if (out[e] < 0 || in[e] < 0 || out[e] > d[rank * P + dst] || in[e] > d[src * P + rank])
        return -5;
      sum_tx += out[e];
      sum_rx += in[e];
    }
    if (sum_tx != d[rank * P + dst] || sum_rx != d[src * P + rank]) return -6;
    if (tiled && parts > 1)
      for (int e = 0; e < experts; ++e) {
        total_tx += (out[e] + tile - 1) / tile;
        total_rx += (in[e] + tile - 1) / tile;
      }
    for (int part = 0; part < parts; ++part) {
      int ns = 0, nr = 0, tiles = 0, tx_tile = 0, rx_tile = 0;
      for (int e = 0; e < experts; ++e) {
        int a = 0, b = 0;
        if (tiled && parts > 1) {
          a = tile_part(out[e], tile, tx_tile, total_tx, part, parts);
          b = tile_part(in[e], tile, rx_tile, total_rx, part, parts);
          tx_tile += (out[e] + tile - 1) / tile;
          rx_tile += (in[e] + tile - 1) / tile;
        } else if (e * parts / experts == part) {
          a = out[e];
          b = in[e];
        }
        ns += a;
        nr += b;
        tiles += (b + tile - 1) / tile;
        info[e] = nr;
        info[experts + e] = tiles;
      }
      int fields[8] = {dst,
                       src,
                       send[rank][dst] + prior_tx,
                       recv[src][rank] + prior_rx,
                       recv[rank][dst] + prior_tx,
                       send[src][rank] + prior_rx,
                       ns,
                       nr};
      std::copy_n(fields, 8, buffer);
      buffer += 8;
      info += 2 * experts;
      prior_tx += ns;
      prior_rx += nr;
    }
    if (prior_tx != d[rank * P + dst] || prior_rx != d[src * P + rank]) return -6;
  }
  return peak;
}
