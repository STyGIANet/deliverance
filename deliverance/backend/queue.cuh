// Alternative forward scheduler. One atomic ticket identifies one GEMM output
// tile. Both queues are indexed by segment, never by receive arrival order.
struct Assignment {
  int segment, task;
};

__device__ __forceinline__ int *claim_base(const Args &a) {
  // Match state_words(). Use the workspace capacity, including growth slack.
  return queue_base(a) + SendTicket + 1 + 2 * ((a.cap + M - 1) / M + P * a.experts
#ifdef DELIVERANCE_UNIQUE
                                                      * a.segments
#endif
                                                      );
}

// Compute blocks visit the local segment first, then segments in receive
// order. Each cursor advances once all tiles of a projection are claimed.
__device__ __forceinline__ Assignment take_work(const Args &a, int &cursor) {
  const int *info = reinterpret_cast<const int *>(a.plan + rounds(a));
  while (cursor < 2 * rounds(a)) {
    int pos = cursor >> 1, k = 0;
    if (pos) {
      LocalWord slot(queue_base(a)[Receive * Slots + pos - 1]);
      k = slot.load(cuda::memory_order_acquire);
      if (!k) return {-1, 0};
    }
    int tiles = info[(k + 1) * 2 * a.experts - 1];
    bool down = cursor & 1;
    int limit = tiles * (down ? a.h / N : a.f / (N / 2));
    LocalWord head(claim_base(a)[2 * k + int(down)]);
    if (head.load(cuda::memory_order_relaxed) < limit) {
      int task = head.fetch_add(1, cuda::memory_order_relaxed);
      if (task < limit) return {k, down ? ~task : task};
    }
    ++cursor;
  }
  return {-2, 0};
}

__global__ void pooled_forward(Args a) {
  __shared__ union {
    Storage panels;
    Assignment assignment;
    int ticket;
  } scratch;
  int worker, workers;
  if (transport(a, scratch.ticket, worker, workers)) return;
  int cursor = 0;
  for (;;) {
    // The assignment and GEMM storage alias. All threads finish using
    // one before any thread overwrites it with the other.
    __syncthreads();
    if (!threadIdx.x) {
      auto started = clock64();
      for (;;) {
        Assignment w = take_work(a, cursor);
        if (w.segment != -1) {
          scratch.assignment = w;
          break;
        }
        if (clock64() - started > 30000000000ULL) asm volatile("trap;");
        __nanosleep(64);
      }
    }
    __syncthreads();
    Assignment w = scratch.assignment;
    __syncthreads();
    if (w.segment == -2) return;
    if (w.task >= 0)
      grouped<true, true>(a, scratch.panels, w.segment, w.task, 1);
    else
      grouped<false, true>(a, scratch.panels, w.segment, ~w.task, 1);
  }
}
