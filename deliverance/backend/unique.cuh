#pragma once
// Send each token once per GPU. Rows and assignments have separate offsets.
// Round holds the transferred rows, Work the (row, expert) assignments that read them.
struct Work {
  int send, recv, dest, sent, received;
};
static_assert(sizeof(Work) == 5 * sizeof(int));
enum List { Weight, Index, Member, End };

__device__ __forceinline__ const Work *works(const Args &a) {
  return reinterpret_cast<const Work *>(reinterpret_cast<const int *>(a.plan + rounds(a)) +
                                        rounds(a) * 2 * a.experts);
}
// Received lists follow the activations in the symmetric buffer.
__device__ __forceinline__ int *peer_list(const Args &a, int r, int which) {
  return reinterpret_cast<int *>(scores(a, r)) + int64_t(which) * a.cap;
}
// The local round reads the sender's own lists. Entries are relative to the segment.
__device__ __forceinline__ const int *segment_list(const Args &a, int k, const Work &w,
                                                   int which) {
  return k ? peer_list(a, a.rank, which) + w.recv : a.lists + which * a.stride + w.send;
}
__device__ __forceinline__ int *claim_base(const Args &a);
// FC2 completion of the local round, after the claim counters.
__device__ __forceinline__ int *local_completed(const Args &a) {
  return claim_base(a) + 2 * rounds(a);
}

__device__ __forceinline__ void send_lists(const Args &a, int k, int stripe) {
  const Round r = a.plan[k];
  const Work w = works(a)[k];
  for (int i = stripe * Threads + threadIdx.x; i < w.sent; i += a.comm * Threads)
#pragma unroll
    for (int q = 0; q < 4; ++q)
      peer_list(a, r.dst, q)[w.dest + i] = a.lists[q * a.stride + w.send + i];
}

// Sum the expert outputs of every row in FP32 and write one BF16 row to its source.
// One warp owns a row, so each store instruction covers 512 contiguous bytes.
__device__ __forceinline__ void return_sums(const Args &a, int k, int stripe) {
  constexpr int Unroll = 8, Warps = Threads / 32;
  const Round r = a.plan[k];
  const Work w = works(a)[k];
  const int *member = segment_list(a, k, w, Member), *end = segment_list(a, k, w, End);
  const BF *y = a.result + int64_t(w.recv) * a.h;
  BF *out = returns(a, r.src) + int64_t(r.back) * a.h;
  const int chunks = a.h / 8, lane = threadIdx.x % 32;
  for (int row = stripe * Warps + threadIdx.x / 32; row < r.received; row += a.comm * Warps) {
    const int start = row ? __ldcg(end + row - 1) : 0, stop = __ldcg(end + row);
    auto d = reinterpret_cast<uint4 *>(out + int64_t(row) * a.h);
    for (int base = lane; base < chunks; base += 32 * Unroll) {
      uint4 v[Unroll];
      float sum[Unroll][8];
      for (int m = start; m < stop; ++m) {
        auto s = reinterpret_cast<const uint4 *>(y + int64_t(__ldcg(member + m)) * a.h);
#pragma unroll
        for (int u = 0; u < Unroll; ++u)
          if (base + 32 * u < chunks) v[u] = __ldcg(s + base + 32 * u);
        if (stop - start == 1) break;
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
          auto p = reinterpret_cast<const __nv_bfloat162 *>(&v[u]);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float2 z = __bfloat1622float2(p[q]);
            sum[u][2 * q] = m == start ? z.x : sum[u][2 * q] + z.x;
            sum[u][2 * q + 1] = m == start ? z.y : sum[u][2 * q + 1] + z.y;
          }
        }
      }
#pragma unroll
      for (int u = 0; u < Unroll; ++u) {
        if (base + 32 * u >= chunks) break;
        if (stop - start > 1) {
          auto p = reinterpret_cast<__nv_bfloat162 *>(&v[u]);
#pragma unroll
          for (int q = 0; q < 4; ++q)
            p[q] = __floats2bfloat162_rn(sum[u][2 * q], sum[u][2 * q + 1]);
        }
        d[base + 32 * u] = v[u];
      }
    }
  }
}
