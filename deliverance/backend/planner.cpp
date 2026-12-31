// CPU planner for one expert rank. No device calls or heap allocations.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {
constexpr int P = DELIVERANCE_EP;
static_assert(P >= 2 && P <= 32);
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

// Share a deterministic split between both endpoints. Keep every original
// GEMM row tile intact, including partial tiles at each expert boundary.
int tile_part(int rows, int tile, int prefix, int total, int part, int parts) {
  auto end = [&](int index) -> int {
    int stop = (int64_t(total) * index + parts - 1) / parts;
    return int(std::min<int64_t>(rows, int64_t(std::max(0, stop - prefix)) * tile));
  };
  return end(part + 1) - end(part);
}

// Label each directed edge by the size of a child of its lowest common
// ancestor. Pick the most congested balanced cut, then split both sides.
// Rows have equal wire size, so the common bytes/row cancels in the score.
bool split_cut(const int64_t *d, const double *caps, unsigned group, int level[P][P]) {
  const int half = __builtin_popcount(group) / 2;
  if (!half) return true;
  unsigned best = 0;
  double best_load = -1, best_cap = 0;
  for (unsigned a = (group - 1) & group; a; a = (a - 1) & group) {
    const unsigned b = group ^ a;
    if (a > b || __builtin_popcount(a) != half) continue;
    const double cap = caps[a * 256 + b];
    if (!(cap > 0)) return false;
    int64_t ab = 0, ba = 0;
    for (unsigned x = a; x; x &= x - 1)
      for (unsigned y = b; y; y &= y - 1) {
        int i = __builtin_ctz(x), j = __builtin_ctz(y);
        ab += d[i * P + j];
        ba += d[j * P + i];
      }
    const double load = std::max(ab, ba) / cap;
    if (load > best_load || (load == best_load && cap <= best_cap)) {
      best = a;
      best_load = load;
      best_cap = cap;
    }
  }
  if (!best) return false;
  const unsigned other = group ^ best;
  for (unsigned x = best; x; x &= x - 1)
    for (unsigned y = other; y; y &= y - 1) {
      int i = __builtin_ctz(x), j = __builtin_ctz(y);
      level[i][j] = level[j][i] = half;
    }
  return split_cut(d, caps, best, level) && split_cut(d, caps, other, level);
}

// Each stage is a union of disjoint regular bipartite graphs. One global
// assignment is equivalent to independently maximizing each sibling exchange.
bool recursive_matchings(const int64_t *d, const double *caps, int *order) {
  if (P != 8) return false;
  int level[P][P] = {};
  if (!split_cut(d, caps, 255u, level)) return false;
  // Prioritize the root cut, then its children. These are send priorities,
  // so a free lane can advance without waiting for a whole level to finish.
  int next = 0;
  for (int width = P / 2; width > 0; width /= 2) {
    bool blocked[P][P];
    for (int i = 0; i < P; ++i)
      for (int j = 0; j < P; ++j)
        blocked[i][j] = level[i][j] != width;
    for (int r = 0; r < width; ++r, ++next)
      if (!match(d, blocked, order + next * P)) return false;
  }
  return true;
}

// Keep the first root matching. Spread each class of traffic across prefixes,
// weighting root-cut rows twice as heavily as rows within the two halves.
void bandwidth_order(const int64_t *d, int *order) {
  constexpr int rounds = 7, full = (1 << rounds) - 1;
  int64_t total[2][P] = {}, cost[full + 1] = {};
  for (int r = 0; r < rounds; ++r)
    for (int i = 0; i < P; ++i)
      total[r < 4][i] += d[i * P + order[r * P + i]];

  for (int mask = 1; mask < full; mask += 2) {
    int64_t rows[2][P] = {};
    for (int r = 0; r < rounds; ++r)
      if (mask & (1 << r))
        for (int i = 0; i < P; ++i)
          rows[r < 4][i] += d[i * P + order[r * P + i]];
    int depth = __builtin_popcount(mask);
    for (int c = 0; c < 2; ++c)
      for (int i = 0; i < P; ++i)
        cost[mask] += (1 + c) * std::abs(rounds * rows[c][i] - depth * total[c][i]);
  }

  int path[rounds] = {}, best[rounds] = {};
  int64_t minimum = INT64_MAX;
  auto dfs = [&](auto &visit, int mask, int depth, int64_t score) -> void {
    if (score >= minimum) return;
    if (mask == full) {
      minimum = score;
      std::copy_n(path, rounds, best);
      return;
    }
    for (int r = 1; r < rounds; ++r) {
      if (mask & (1 << r)) continue;
      path[depth] = r;
      int next = mask | (1 << r);
      visit(visit, next, depth + 1, score + cost[next]);
    }
  };
  dfs(dfs, 1, 1, 0);
  int original[rounds * P];
  std::copy_n(order, rounds * P, original);
  for (int r = 0; r < rounds; ++r)
    std::copy_n(original + best[r] * P, P, order + r * P);
}

enum Decomposition { MaxWeight, RoundRobin, RoundRobinOblivious, MinCut, MinCutOverlap };

// Cover every pair once. MaxWeight and RoundRobin sort by largest edge, and ties keep their
// order. Evaluation controls: in round r of RoundRobin, rank i sends to i + r.
// RoundRobinOblivious is the same without sorting, so it ignores d. The optional gpus[] lists
// the rank that plays the role of each number in the round-robin circuits.
//
// MinCut splits the ranks into the two equal halves given by gpus[], the side of each rank. The
// first P / 2 - 1 rounds are max-weight matchings inside both halves. The last P / 2 are
// max-weight matchings on the remaining demand, which all crosses the cut. Each phase is
// sorted by itself. MinCutOverlap has the same matchings, but alternates the two phases and
// starts with the cut.
bool matchings(const int64_t *d, bool blocked[P][P], int *order, int kind, const int *gpus) {
  int64_t largest[P - 1] = {};
  constexpr int Inside = P / 2 - 1;
  const bool cut = kind == MinCut || kind == MinCutOverlap;
  for (int r = 0; r < P - 1; ++r) {
    int perm[P];
    if (cut && (!r || r == Inside))
      for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j)
          blocked[i][j] = i == j || (gpus[i] != gpus[j]) == (r < Inside);
    if (kind == MaxWeight || cut) {
      if (!match(d, blocked, perm)) return false;
    } else {
      for (int i = 0; i < P; ++i) {
        const int j = (i + r + 1) % P;
        perm[gpus ? gpus[i] : i] = gpus ? gpus[j] : j;
      }
    }
    int64_t high = 0;
    for (int i = 0; i < P; ++i) high = std::max(high, d[i * P + perm[i]]);
    int pos = r;
    const int first = cut && r >= Inside ? Inside : 0;
    for (; kind != RoundRobinOblivious && pos > first && largest[pos - 1] < high; --pos) {
      largest[pos] = largest[pos - 1];
      std::copy_n(order + (pos - 1) * P, P, order + pos * P);
    }
    largest[pos] = high;
    std::copy_n(perm, P, order + pos * P);
  }
  if (kind == MinCutOverlap) {
    int phases[(P - 1) * P];
    std::copy_n(order, (P - 1) * P, phases);
    for (int r = 0; r < P - 1; ++r)
      std::copy_n(phases + (r % 2 ? r / 2 : Inside + r / 2) * P, P, order + r * P);
  }
  return true;
}
}  // namespace

extern "C" int make_ep_plan(const int64_t *d, const int64_t *counts, int rank, int experts,
                             int tile, int segments, int tiled, int cyclic, int bwrecurse,
                             const double *cut_caps,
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
  if (cut_caps) {
    if (cyclic || !recursive_matchings(d, cut_caps, order)) return -3;
    if (bwrecurse) bandwidth_order(d, order);
  } else if (!matchings(d, blocked, order, cyclic ? RoundRobin : MaxWeight, nullptr)) {
    return -3;
  }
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

// Plan for sending each token once per GPU. Every rank passes the same gathered table.
// Line src holds P row counts, then assignments per (dst, segment, expert). The local pair
// is one segment. The layout is documented by Round and Work in the kernel sources.
extern "C" int make_unique_plan(const int *table, int rank, int experts, int tile, int segments,
                                int kind, const int *gpus, int *order, int *buffer) {
  constexpr int MaxSegments = 4;
  if (rank < 0 || rank >= P || experts < 1 || experts > 65536 || (tile != 32 && tile != 64) ||
      segments < 1 || segments > MaxSegments || kind < MaxWeight || kind > MinCutOverlap ||
      (kind >= MinCut && (P % 2 || !gpus)))
    return -1;
  const int S = segments, line = P + P * S * experts;
  struct Block {
    int rows, work, row_send, row_recv, work_send, work_recv;
  };
  static thread_local Block block[P][P][MaxSegments];
  int64_t d[P * P];
  bool blocked[P][P] = {};
  auto counts = [&](int src, int dst, int s) {
    return table + int64_t(src) * line + P + (dst * S + s) * experts;
  };
  for (int i = 0; i < P; ++i) {
    blocked[i][i] = true;
    for (int j = 0; j < P; ++j) {
      const int64_t rows = d[i * P + j] = table[int64_t(i) * line + j];
      if (rows < 0) return -2;
      const int parts = i == j ? 1 : S;
      auto start = [&](int s) { return s >= parts ? rows : (rows * s + parts - 1) / parts; };
      for (int s = 0; s < S; ++s) {
        int64_t work = 0;
        const int *c = counts(i, j, s);
        for (int e = 0; e < experts; ++e) {
          if (c[e] < 0) return -2;
          work += c[e];
        }
        Block &b = block[i][j][s];
        b.rows = int(start(s + 1) - start(s));
        if (work >= (1 << 30) || b.rows > work || !b.rows != !work) return -5;
        b.work = int(work);
      }
    }
  }
  // Senders order blocks by (destination, segment), receivers by (source, segment).
  int64_t peak = 1;
  for (int i = 0; i < P; ++i) {
    int64_t row_tx = 0, row_rx = 0, tx = 0, rx = 0;
    for (int j = 0; j < P; ++j)
      for (int s = 0; s < S; ++s) {
        Block &out = block[i][j][s], &in = block[j][i][s];
        out.row_send = int(row_tx), out.work_send = int(tx);
        in.row_recv = int(row_rx), in.work_recv = int(rx);
        row_tx += out.rows, tx += out.work;
        row_rx += in.rows, rx += in.work;
        if (tx >= (1 << 30) || rx >= (1 << 30)) return -2;
      }
    peak = std::max(peak, std::max(tx, rx));
  }
  if (!matchings(d, blocked, order, kind, gpus)) return -3;
  const int rounds = 1 + (P - 1) * S;
  int *info = buffer + rounds * 8, *work = info + rounds * 2 * experts;
  for (int k = 0; k < rounds; ++k) {
    int dst = rank, src = rank, s = 0;
    if (k) {
      const int *perm = order + (k - 1) / S * P;
      s = (k - 1) % S;
      dst = perm[rank];
      src = int(std::find(perm, perm + P, rank) - perm);
    }
    const Block &out = block[rank][dst][s], &in = block[src][rank][s];
    const int fields[8] = {dst, src, out.row_send, in.row_recv,
                           out.row_recv, in.row_send, out.rows, in.rows};
    std::copy_n(fields, 8, buffer + k * 8);
    const int assigned[5] = {out.work_send, in.work_recv, out.work_recv, out.work, in.work};
    std::copy_n(assigned, 5, work + k * 5);
    const int *c = counts(src, rank, s);
    int rows = 0, tiles = 0;
    for (int e = 0; e < experts; ++e) {
      info[e] = rows += c[e];
      info[experts + e] = tiles += (c[e] + tile - 1) / tile;
    }
    info += 2 * experts;
  }
  return int(peak);
}
