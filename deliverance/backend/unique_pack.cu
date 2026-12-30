// Pack a routing map for sending each token once per GPU. Must match pack_unique() in
// unique.py exactly. Segments are token ranges within a destination, so running counts give
// every position and nothing is sorted.
//
// A block handles one destination and 128 consecutive tokens, one token per thread.
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Chunk = 128;
struct PackArgs {
  const uint8_t *map;  // [tokens, P * E]
  const float *probs;
  int *table;  // [P, E + 1, chunks] counts before each chunk. Column E counts rows.
  int *bound;  // [P, S + 1, E + 1] the same counts before each segment
  int *base;   // [P, S, E] place of the first assignment of a group, less its bound
  int *start;  // [P, S + 1] first assignment of each segment in the list
  int *first;  // [P] first row of each destination
  int *out;    // [P + P * S * E] rows per destination, then assignments per group
  int *row_token, *lists;
  int64_t stride;
  int tokens, ep, experts, segments, rank, chunks;
};

__device__ __forceinline__ bool uses(const PackArgs &a, int token, int dst, int e) {
  return token < a.tokens && a.map[(int64_t(token) * a.ep + dst) * a.experts + e];
}
__device__ __forceinline__ int &table(const PackArgs &a, int dst, int e, int chunk) {
  return a.table[(dst * (a.experts + 1) + e) * a.chunks + chunk];
}
__device__ __forceinline__ int &bound(const PackArgs &a, int dst, int s, int e) {
  return a.bound[(dst * (a.segments + 1) + s) * (a.experts + 1) + e];
}
__device__ __forceinline__ int parts(const PackArgs &a, int dst) {
  return dst == a.rank ? 1 : a.segments;
}
// First row of segment s. Matches segment_rows() in unique.py.
__device__ __forceinline__ int row_start(int rows, int s, int parts) {
  return s >= parts ? rows : int((int64_t(rows) * s + parts - 1) / parts);
}

__global__ void count(PackArgs a) {
  const int chunk = blockIdx.x, dst = blockIdx.y, token = chunk * Chunk + threadIdx.x;
  bool any = false;
  for (int e = 0; e < a.experts; ++e) {
    bool hit = uses(a, token, dst, e);
    any |= hit;
    int n = __syncthreads_count(hit);
    if (!threadIdx.x) table(a, dst, e, chunk) = n;
  }
  int n = __syncthreads_count(any);
  if (!threadIdx.x) table(a, dst, a.experts, chunk) = n;
}

// Exclusive scan of one column over the chunks. The total goes to the last bound.
__global__ void scan(PackArgs a) {
  __shared__ int v[Chunk];
  const int e = blockIdx.x, dst = blockIdx.y;
  int sum = 0;
  for (int at = 0; at < a.chunks; at += Chunk) {
    const int c = at + threadIdx.x;
    v[threadIdx.x] = c < a.chunks ? table(a, dst, e, c) : 0;
    __syncthreads();
    if (!threadIdx.x)
      for (int i = 0; i < Chunk; ++i) {
        int n = v[i];
        v[i] = sum;
        sum += n;
      }
    __syncthreads();
    if (c < a.chunks) table(a, dst, e, c) = v[threadIdx.x];
    __syncthreads();
  }
  if (!threadIdx.x) bound(a, dst, a.segments, e) = sum;
}

// Counts before the first row of every segment.
__global__ void split(PackArgs a) {
  const int s = blockIdx.x, dst = blockIdx.y, E = a.experts;
  const int rows = bound(a, dst, a.segments, E), row = row_start(rows, s, parts(a, dst));
  if (row == rows) {
    for (int e = threadIdx.x; e <= E; e += Chunk) bound(a, dst, s, e) = bound(a, dst, a.segments, e);
    return;
  }
  // The last chunk that starts at or before this row and is not empty holds it.
  int low = 0, high = a.chunks - 1;
  while (low < high) {
    int mid = (low + high + 1) / 2;
    if (table(a, dst, E, mid) <= row)
      low = mid;
    else
      high = mid - 1;
  }
  const int token = low * Chunk + threadIdx.x;
  bool any = false;
  for (int e = 0; e < E; ++e) any |= uses(a, token, dst, e);
  __shared__ int warp[4];
  const unsigned mask = __ballot_sync(0xffffffff, any);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (!lane) warp[w] = __popc(mask);
  __syncthreads();
  int before = table(a, dst, E, low) + __popc(mask & ((1u << lane) - 1));
  for (int i = 0; i < w; ++i) before += warp[i];
  // Tokens before the one that carries `row`. Rows are numbered in token order.
  const bool earlier = before < row || (before == row && !any);
  for (int e = 0; e < E; ++e) {
    int n = __syncthreads_count(earlier && uses(a, token, dst, e));
    if (!threadIdx.x) bound(a, dst, s, e) = table(a, dst, e, low) + n;
  }
  if (!threadIdx.x) bound(a, dst, s, E) = row;
}

// Rows per destination and where each destination starts. One thread is enough.
__global__ void layout(PackArgs a) {
  int rows = 0;
  for (int dst = 0; dst < a.ep; ++dst) {
    a.first[dst] = rows;
    int n = bound(a, dst, a.segments, a.experts);
    a.out[dst] = n;
    rows += n;
  }
}

__global__ void groups(PackArgs a) {
  // Per destination: assignments per group, and their places relative to the destination.
  const int dst = blockIdx.x, E = a.experts;
  if (threadIdx.x >= a.segments) return;
  const int s = threadIdx.x;
  int before = 0, inside = 0;
  for (int e = 0; e < E; ++e) before += bound(a, dst, s, e);
  for (int e = 0; e < E; ++e) {
    int n = bound(a, dst, s + 1, e) - bound(a, dst, s, e);
    a.out[a.ep + (dst * a.segments + s) * E + e] = n;
    a.base[(dst * a.segments + s) * E + e] = before + inside - bound(a, dst, s, e);
    inside += n;
  }
  a.start[dst * (a.segments + 1) + s] = before;
  if (s == a.segments - 1) a.start[dst * (a.segments + 1) + a.segments] = before + inside;
}

__global__ void emit(PackArgs a) {
  __shared__ int warp[4];
  const int chunk = blockIdx.x, dst = blockIdx.y, E = a.experts, S = a.segments;
  const int token = chunk * Chunk + threadIdx.x, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned lower = (1u << lane) - 1;
  // Number of earlier tokens in this block with a set predicate.
  auto rank = [&](bool hit) {
    unsigned mask = __ballot_sync(0xffffffff, hit);
    __syncthreads();
    if (!lane) warp[w] = __popc(mask);
    __syncthreads();
    int n = __popc(mask & lower);
    for (int i = 0; i < w; ++i) n += warp[i];
    return n;
  };
  int used = 0, before = 0;
  for (int e = 0; e < E; ++e) {
    bool hit = uses(a, token, dst, e);
    used += hit;
    before += table(a, dst, e, chunk) + rank(hit);
  }
  const int row = table(a, dst, E, chunk) + rank(used);
  const int rows = a.out[dst], count = parts(a, dst);
  const int s = used ? int(int64_t(row) * count / rows) : 0;
  // Destinations follow each other in the lists.
  int origin = 0;
  for (int d = 0; d < dst; ++d) origin += a.start[d * (S + 1) + S];
  const int start = a.start[dst * (S + 1) + s], local = row - row_start(rows, s, count);
  if (used) {
    a.row_token[a.first[dst] + row] = token;
    a.lists[3 * a.stride + origin + start + local] = before + used - start;
  }
  int member = origin + before;
  for (int e = 0; e < E; ++e) {
    bool hit = uses(a, token, dst, e);
    int n = rank(hit);
    if (!hit) continue;
    int place = a.base[(dst * S + s) * E + e] + table(a, dst, e, chunk) + n;
    float p = a.probs[(int64_t(token) * a.ep + dst) * E + e];
    a.lists[origin + place] = __float_as_int(p);
    a.lists[a.stride + origin + place] = local;
    a.lists[2 * a.stride + member++] = place - start;
  }
}
}  // namespace

static_assert(sizeof(PackArgs) == 112);
#define RUN(...)                                                        \
  do {                                                                  \
    __VA_ARGS__;                                                        \
    if (cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err; \
  } while (0)

// Counts only. `out` is what the ranks exchange.
extern "C" int pack_counts(cudaStream_t q, const void *raw) {
  PackArgs a = *static_cast<const PackArgs *>(raw);
  RUN(count<<<dim3(a.chunks, a.ep), Chunk, 0, q>>>(a));
  RUN(scan<<<dim3(a.experts + 1, a.ep), Chunk, 0, q>>>(a));
  RUN(split<<<dim3(a.segments, a.ep), Chunk, 0, q>>>(a));
  RUN(layout<<<1, 1, 0, q>>>(a));
  RUN(groups<<<a.ep, 32, 0, q>>>(a));
  return cudaSuccess;
}
// Needs the tables of pack_counts() and list buffers of the counted size.
extern "C" int pack_lists(cudaStream_t q, const void *raw) {
  PackArgs a = *static_cast<const PackArgs *>(raw);
  RUN(emit<<<dim3(a.chunks, a.ep), Chunk, 0, q>>>(a));
  return cudaSuccess;
}
