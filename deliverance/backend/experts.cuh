#pragma once

#ifdef DELIVERANCE_TRAINING
// Training appends a per-round/expert mapping and cumulative expert counts.
__device__ __forceinline__ const int *saved_offsets(const Args &a) {
  return reinterpret_cast<const int *>(a.plan + rounds(a)) + rounds(a) * 2 * a.experts;
}
__device__ __forceinline__ int saved_base(const Args &a, int k, int e) {
  return saved_offsets(a)[k * a.experts + e];
}
__device__ __forceinline__ void copy_rows(BF *dest, const BF *src, int rows, int h,
                                          int col, int cols) {
  for (int i = col * Threads + threadIdx.x; i < rows * (h / 8); i += cols * Threads)
    reinterpret_cast<uint4 *>(dest)[i] = __ldcg(reinterpret_cast<const uint4 *>(src) + i);
}
#endif

// CUTLASS threadblock mainloop, targeting the portable BF16 m16n8k16 instruction.
// FC1 maps each pair of accumulator fragments to eight gate and eight up channels
// directly from the checkpoint layout, without packing or duplicating the weights.
struct GateUp {
  int width, stride;
  CUTLASS_HOST_DEVICE GateUp(cutlass::layout::PitchLinearCoord extent, int64_t pitch)
      : width(extent.strided() / 2), stride(pitch) {}
  CUTLASS_HOST_DEVICE int64_t operator()(cutlass::layout::PitchLinearCoord coord) const {
    int j = coord.strided();
    int physical = (j >> 4) * 8 + (j & 7) + ((j & 8) ? width : 0);
    return int64_t(physical) * stride + coord.contiguous();
  }
};
using Element = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using CTA = cutlass::gemm::GemmShape<M, N, K>;
using Warp = cutlass::gemm::GemmShape<32, M, K>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
static_assert((M == 32 || M == 64) && Threads == 32 * (M / 32) * (N / M));

#ifdef DELIVERANCE_UNIQUE
constexpr bool Unique = true;
#else
constexpr bool Unique = false;
#endif

// FC1 can read its rows through an index list, so several experts share one row.
template <bool First>
using Mainloop = typename cutlass::gemm::threadblock::DefaultMma<
    Element, Row, 8, Element, Column, 8, float, Row, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, CTA, Warp, Inst, PIPE_STAGES, cutlass::arch::OpMultiplyAdd, false,
    cutlass::gemm::SharedMemoryClearOption::kZfill, First && Unique, false, cutlass::layout::NoPermute,
    std::conditional_t<First, GateUp, cutlass::layout::NoPermute>>::ThreadblockMma;
using Storage = typename Mainloop<true>::SharedStorage;
static_assert(std::is_same<Storage, typename Mainloop<false>::SharedStorage>::value);

template <bool First>
__device__ __forceinline__ void gemm(Storage &storage, const BF *x, const BF *w, BF *y,
                                     const float *p, int rows, int depth, int width, int col, float *jac,
                                     const int *index = nullptr) {
  using Op = Mainloop<First>;
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  typename Op::IteratorA::Params pa{Row(depth)};
  typename Op::IteratorB::Params pb{Column(depth)};
  typename Op::IteratorA a(pa, reinterpret_cast<Element *>(const_cast<BF *>(x)), {rows, depth}, tid,
                           {0, 0}, index);
  typename Op::IteratorB b(pb, reinterpret_cast<Element *>(const_cast<BF *>(w)),
                           {depth, First ? 2 * width : width}, tid, {0, First ? 2 * col : col});
  Op mainloop(storage, tid, warp, lane);
  typename Op::FragmentC acc;
  static_assert(Op::FragmentC::kElements == M);
  acc.clear();
  mainloop(depth / K, acc, a, b, acc);
  // CUTLASS warp index is M-fastest, and its non-interleaved accumulator
  // fragment index is m + n * (WarpM / 16). Each lane owns two adjacent columns.
  int wr = warp % (M / 32) * 32, wc = warp / (M / 32) * M;
#pragma unroll
  for (int i = 0; i < 2; i++) {
#pragma unroll
    for (int s = 0; s < 2; s++) {
      int row = wr + 16 * i + 8 * s + lane / 4;
      if (row < rows) {
#pragma unroll
        for (int j = 0; j < M / 8; j += (First ? 2 : 1)) {
          int c = col + (First ? (wc + 8 * j) / 2 : wc + 8 * j) + 2 * (lane % 4);
          float pair[2];
#pragma unroll
          for (int q = 0; q < 2; q++) {
            int index = (i + j * 2) * 4 + 2 * s + q;
            float z = acc[index];
            if constexpr (First) {
              float gate = __bfloat162float(__float2bfloat16(z));
              float up = __bfloat162float(__float2bfloat16(acc[index + 8]));
              float denom = 1.f + expf(-gate);
              float silu = gate / denom, score = __ldcg(p + row);
              z = silu * up * score;
#ifdef DELIVERANCE_TRAINING
              float *v = jac + int64_t(row) * 3 * width + c + q;
              v[0] = silu * up;
              v[width] = score * up * (1.f + gate - silu) / denom;
              v[2 * width] = score * silu;
#endif
            }
            pair[q] = z;
          }
          *reinterpret_cast<__nv_bfloat162 *>(y + int64_t(row) * width + c) =
              __floats2bfloat162_rn(pair[0], pair[1]);
        }
      }
    }
  }
}

template <bool First, bool Single = false>
__device__ __forceinline__ void grouped(const Args &a, Storage &panels, int k, int worker,
                                        int workers) {
  Round r = a.plan[k];
  const int *ends = reinterpret_cast<const int *>(a.plan + rounds(a)) + k * a.experts * 2;
  const int *tiles = ends + a.experts;
  int width = First ? a.f : a.h, depth = First ? a.h : a.f;
  int cols = width / (First ? N / 2 : N);
  const BF *x = k ? inputs(a, a.rank) + int64_t(r.recv) * a.h : a.x + int64_t(r.send) * a.h;
  const float *p = k ? scores(a, a.rank) + r.recv : a.prob + r.send;
  BF *y = k ? a.result + int64_t(r.recv) * a.h : a.out + int64_t(r.send) * a.h;
  // Tile progress is ordered by first row, then by (source, segment, expert).
  int first = r.recv, source = r.src;
  const int *index = nullptr;
#ifdef DELIVERANCE_UNIQUE
  const Work w0 = works(a)[k];
  first = w0.recv;
  source = r.src * a.segments + (k ? (k - 1) % a.segments : 0);
  index = segment_list(a, k, w0, Index);
  p = reinterpret_cast<const float *>(segment_list(a, k, w0, Weight));
  y = a.result + int64_t(first) * a.h;
#endif
  if (a.serial == 2) {
    x = a.x + int64_t(r.recv) * a.h;
    p = a.prob + r.recv;
    y = a.out + int64_t(r.recv) * a.h;
  }

  int e = 0;
  for (int task = worker; task < tiles[a.experts - 1] * cols; task += workers) {
    int rowtile = task / cols;
    while (tiles[e] <= rowtile) ++e;
    int row = (e ? ends[e - 1] : 0) + (rowtile - (e ? tiles[e - 1] : 0)) * M;
    int col = (task % cols) * (First ? N / 2 : N);
    const BF *w = a.weights[(First ? 0 : a.experts) + e];
    if constexpr (!First) arrived(progress(a, first + row, source, e, 0), a.f / (N / 2), false);
    int height = min(M, ends[e] - row);
    float *jac = nullptr;
#ifdef DELIVERANCE_TRAINING
    int base = saved_base(a, k, e) + row - (e ? ends[e - 1] : 0);
    if constexpr (First) {
      copy_rows(a.saved_x + int64_t(base) * a.h, x + int64_t(row) * a.h,
                height, a.h, task % cols, cols);
      jac = a.jac + int64_t(base) * 3 * a.f;
    }
#else
    int base = first + row;
#endif
    BF *hidden = a.activation + int64_t(base) * a.f;
    const BF *input = First ? (Unique ? x : x + int64_t(row) * depth) : hidden;
    gemm<First>(panels, input, w, First ? hidden : y + int64_t(row) * width, p + row, height,
                depth, width, col, jac, Unique ? index + row : nullptr);
    // Only remote projections have a cross-block reader during the grid.
    // Retain the shared-storage barrier for the next mainloop iteration.
    if (!Unique && !First && (!k || a.serial == 2)) {
      if constexpr (Single) return;
      __syncthreads();
      continue;
    }
    int *completed = (!First && a.ready && k) ? queue_base(a) + Completed + k - 1 : nullptr;
#ifdef DELIVERANCE_UNIQUE
    if (!First && !k) completed = local_completed(a);
#endif
    finish_tile(progress(a, first + row, source, e, First ? 0 : 1), completed, cols);
    if constexpr (Single) return;
  }
}
