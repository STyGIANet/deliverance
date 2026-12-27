#pragma once

// Both gradient products read untransformed BF16 checkpoint/activation matrices.
// dInput = dOutput @ W (RR), dWeight = dOutput.T @ input (CR).
template <bool Weight>
using GradMma = typename cutlass::gemm::threadblock::DefaultMma<
    Element, std::conditional_t<Weight, Column, Row>, 8, Element, Row, 8,
    float, Row, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    CTA, Warp, Inst, PIPE_STAGES, cutlass::arch::OpMultiplyAdd, false,
    cutlass::gemm::SharedMemoryClearOption::kZfill>::ThreadblockMma;

union GradStorage {
  typename GradMma<false>::SharedStorage data;
  typename GradMma<true>::SharedStorage weight;
  int ticket;
};

// One CTA owns the whole K reduction, including all sources for a weight tile.
// Partial expert batches and the last F tile are predicated by the iterators.
template <bool Weight, bool Activation = false>
__device__ __forceinline__ void grad_gemm(
    GradStorage &smem, const BF *left, const BF *right, BF *out,
    int height, int depth, int width, int col, int stride,
    const float *jac = nullptr, float *partial = nullptr) {
  using Op = GradMma<Weight>;
  using LayoutA = std::conditional_t<Weight, Column, Row>;
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  typename Op::FragmentC acc;
  acc.clear();
  if (depth) {
    typename Op::IteratorA::Params pa{LayoutA(stride)};
    typename Op::IteratorB::Params pb{Row(width)};
    typename Op::IteratorA a(pa, reinterpret_cast<Element *>(const_cast<BF *>(left)),
                             {height, depth}, tid, {0, 0});
    typename Op::IteratorB b(pb, reinterpret_cast<Element *>(const_cast<BF *>(right)),
                             {depth, width}, tid, {0, col});
    auto &storage = [&]() -> typename Op::SharedStorage & {
      if constexpr (Weight) return smem.weight;
      else return smem.data;
    }();
    Op mma(storage, tid, warp, lane);
    mma((depth + K - 1) / K, acc, a, b, acc);
  }
  const int wr = warp % (M / 32) * 32, wc = warp / (M / 32) * M;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int row = wr + 16 * i + 8 * s + lane / 4;
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < M / 8; ++j) {
        int c = col + wc + 8 * j + 2 * (lane % 4);
        if (row >= height || c >= width) continue;
        int idx = (i + j * 2) * 4 + 2 * s;
        BF *dst = out + int64_t(row) * (Activation ? 2 : 1) * width + c;
        if constexpr (Activation) {
          // FP32 Jacobian in [row, probability/gate/up, F] order.
          const float *v = jac + int64_t(row) * 3 * width + c;
          float dg[2], du[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            float dh = __bfloat162float(__float2bfloat16(acc[idx + q]));
            sum += dh * v[q];
            dg[q] = dh * v[width + q];
            du[q] = dh * v[2 * width + q];
          }
          *reinterpret_cast<__nv_bfloat162 *>(dst) = __floats2bfloat162_rn(dg[0], dg[1]);
          *reinterpret_cast<__nv_bfloat162 *>(dst + width) = __floats2bfloat162_rn(du[0], du[1]);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(dst) =
              __floats2bfloat162_rn(acc[idx], acc[idx + 1]);
        }
      }
      if constexpr (Activation) {
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (row < height && !(lane & 3) && col + wc < width)
          partial[int64_t(row) * (width / M) + (col + wc) / M] = sum;
      }
    }
  }
}

template <bool First>
__device__ __forceinline__ void data_gradients(const Args &a, GradStorage &smem,
                                                int k, int worker, int workers) {
  Round r = a.plan[k];
  const int *ends = reinterpret_cast<const int *>(a.plan + rounds(a)) + k * 2 * a.experts;
  const int *tiles = ends + a.experts;
  const int cols = First ? (a.f + N - 1) / N : a.h / N;
  const BF *dy = k ? inputs(a, a.rank) + int64_t(r.recv) * a.h : a.x + int64_t(r.send) * a.h;
  BF *dx = k ? a.result + int64_t(r.recv) * a.h : a.out + int64_t(r.send) * a.h;
  int e = 0;
  for (int task = worker; task < tiles[a.experts - 1] * cols; task += workers) {
    int tile = task / cols;
    while (tiles[e] <= tile) ++e;
    int start = e ? ends[e - 1] : 0;
    int row = start + (tile - (e ? tiles[e - 1] : 0)) * M;
    int height = min(M, ends[e] - row);
    int col = task % cols;
    int base = saved_base(a, k, e) + row - start;
    BF *dz = a.dz + int64_t(base) * 2 * a.f;
    float *partial = a.partial + int64_t(base) * (a.f / M);
    int *gate = progress(a, r.recv + row, r.src, e, 0);
    if constexpr (First) {
      const BF *source = dy + int64_t(row) * a.h;
      copy_rows(a.sorted_dy + int64_t(base) * a.h, source, height, a.h, col, cols);
      grad_gemm<false, true>(smem, source, a.weights[a.experts + e], dz,
                             height, a.h, a.f, col * N, a.h,
                             a.jac + int64_t(base) * 3 * a.f, partial);
      finish_tile(gate);
    } else {
      arrived(gate, (a.f + N - 1) / N, false);
      if (!col && threadIdx.x < height) {
        float sum = 0.f;
        for (int t = 0; t < a.f / M; ++t)
          sum += partial[threadIdx.x * (a.f / M) + t];
        if (k) a.dp[r.recv + row + threadIdx.x] = sum;
        else scores(a, a.rank)[r.send + row + threadIdx.x] = sum;
      }
      grad_gemm<false>(smem, dz, a.weights[e], dx + int64_t(row) * a.h,
                       height, 2 * a.f, a.h, col * N, 2 * a.f);
      int *done = k && a.ready ? queue_base(a) + Completed + k - 1 : nullptr;
      finish_tile(progress(a, r.recv + row, r.src, e, 1), done, cols);
    }
    __syncthreads();
  }
}

// Each independent expert reduction uses the same row order on every replay.
// No cross-CTA FP32 atomics and no split-K scratch buffers.
template <bool Down>
__device__ __forceinline__ void weight_gradients(const Args &a, GradStorage &smem,
                                                  int worker, int workers) {
  BF *result = Down ? a.dw2 : a.dw1;
  if (!result) return;
  int height = Down ? a.h : 2 * a.f;
  int width = Down ? a.f : a.h;
  int cols = (width + N - 1) / N;
  int per = (height / M) * cols;
  const int *ends = saved_offsets(a) + rounds(a) * a.experts;
  for (int task = worker; task < per * a.experts; task += workers) {
    int e = task / per;
    int first = e ? ends[e - 1] : 0;
    int depth = ends[e] - first;
    int row = (task % per) / cols * M;
    const BF *left = Down ? a.sorted_dy : a.dz;
    const BF *right = Down ? a.activation : a.saved_x;
    BF *tile = result + (int64_t(e) * height + row) * width;
    grad_gemm<true>(smem, left + int64_t(first) * height + row,
                    right + int64_t(first) * width, tile,
                    M, depth, width, task % cols * N, height);
    __syncthreads();
  }
}

__global__ void deliverance_backward(Args a) {
  __shared__ GradStorage smem;
  int worker, workers;
  if (transport(a, smem.ticket, worker, workers)) return;
  for (int pos = 0; pos < rounds(a); ++pos) {
    int k = queue_index(a, pos, Receive);
    if (!a.ready && k && threadIdx.x < a.comm)
      await(flag(a, a.rank, region(a, k, 1), a.plan[k].src, threadIdx.x), a.epoch);
    __syncthreads();
    data_gradients<true>(a, smem, k, worker, workers);
    data_gradients<false>(a, smem, k, worker, workers);
  }
  // Only compute CTAs rendezvous. Transfers can drain dX and dP concurrently.
  arrived(a.state + 1, workers, true);
  arrived(a.state + 1, workers, false);
  weight_gradients<true>(a, smem, worker, workers);
  weight_gradients<false>(a, smem, worker, workers);
}
