#pragma once

__device__ __forceinline__ unsigned *flag(const Args &a, int peer, int region, int from,
                                          int stripe) {
  return reinterpret_cast<unsigned *>(a.peers[peer]) + region * Region + from * MaxComm + stripe;
}
__device__ __forceinline__ BF *inputs(const Args &a, int r) {
  return reinterpret_cast<BF *>(a.peers[r] + Header);
}
__device__ __forceinline__ BF *returns(const Args &a, int r) {
  return inputs(a, r) + int64_t(a.cap) * a.h;
}
__device__ __forceinline__ float *scores(const Args &a, int r) {
  return reinterpret_cast<float *>(returns(a, r) + int64_t(a.cap) * a.h);
}
__device__ __forceinline__ void publish(unsigned *address, unsigned epoch) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(address), "r"(epoch) : "memory");
}
__device__ __forceinline__ void await(unsigned *address, unsigned epoch) {
  auto started = clock64();
  for (;;) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    if (v >= epoch) return;
    if (clock64() - started > 30000000000ULL) asm volatile("trap;");
    __nanosleep(64);
  }
}

// A dispatch producer only publishes. Waiting is the consumer's responsibility.
__device__ __forceinline__ void arrived(int *word, int expected, bool participant) {
  __syncthreads();
  cuda::atomic_ref<int, cuda::thread_scope_device> counter(*word);
  if (participant) {
    if (!threadIdx.x) counter.fetch_add(1, cuda::memory_order_acq_rel);
    return;
  }
  if (!threadIdx.x) {
    auto start = clock64();
    while (counter.load(cuda::memory_order_acquire) != expected) {
      if (clock64() - start > 30000000000ULL) asm volatile("trap;");
      __nanosleep(64);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void copy_stripe(BF *dst, const BF *src, int rows, const Args &a,
                                            int stripe) {
  auto d = reinterpret_cast<uint4 *>(dst);
  auto s = reinterpret_cast<const uint4 *>(src);
  int64_t size = int64_t(rows) * (a.h / 8);
  // Multiple independent outstanding reads per lane, including PCIe peer reads.
  int step = a.comm * Threads;
  int64_t i = stripe * Threads + threadIdx.x;
  for (; i + 3 * step < size; i += 4 * step) {
    uint4 v0 = __ldcg(s + i);
    uint4 v1 = __ldcg(s + i + step);
    uint4 v2 = __ldcg(s + i + 2 * step);
    uint4 v3 = __ldcg(s + i + 3 * step);
    d[i] = v0;
    d[i + step] = v1;
    d[i + 2 * step] = v2;
    d[i + 3 * step] = v3;
  }
  for (; i < size; i += step) d[i] = __ldcg(s + i);
}

// Each lane owns a strided sequence of complete matchings. Within one
// matching the segments remain in expert order, each with its own flags.
__device__ __forceinline__ int rounds(const Args &a) { return 1 + (P - 1) * a.segments; }
__device__ __forceinline__ int next_chunk(const Args &a, int k) {
  return k + 1 + (k % a.segments == 0 ? (a.lanes - 1) * a.segments : 0);
}
__device__ __forceinline__ int region(const Args &a, int k, int role) {
  return 4 * ((k - 1) % a.segments) + role;
}

// Keep the queue metadata at a fixed offset for fast addressing. The two
// tickets follow the segment completion counters. See state_words in Python.
constexpr int Slots = (P - 1) * 4;
// The launch contract limits active segments to one ballot (31 entries).
enum Queue { Receive, Return, Send };
constexpr int Completed = 3 * Slots, ReturnTicket = 4 * Slots, SendTicket = ReturnTicket + 1;
__device__ __forceinline__ int *queue_base(const Args &a) { return a.state + 2; }

// One warp per queue. FC2 completion order is independent of arrival order.
// All three queues are rank-local and ties follow the original matching order.
template <Queue Q>
__device__ void schedule_ready(const Args &a) {
  int lane = threadIdx.x % 32, k = lane + 1;
  int expected = 0;
  if constexpr (Q == Return) {
    if (k < rounds(a)) {
      const int *info = reinterpret_cast<const int *>(a.plan + rounds(a));
      expected = info[(k + 1) * 2 * a.experts - 1];
    }
  }
  int count = Q == Send ? P - 1 : rounds(a) - 1;
  unsigned remaining = (1u << count) - 1;
  int slot = 0;
  auto start = clock64();
  while (remaining) {
    bool ready = (remaining & (1u << lane)) != 0;
    if (ready) {
      if constexpr (Q == Send) {
        const int dst = a.plan[1 + lane * a.segments].dst;
        auto addr = flag(a, a.rank, 0, dst, 0);
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
        ready = v >= a.epoch;
      } else if constexpr (Q == Return) {
        cuda::atomic_ref<int, cuda::thread_scope_device> rows(queue_base(a)[Completed + lane]);
        ready = rows.load(cuda::memory_order_acquire) == expected;
      } else
        for (int stripe = 0; stripe < a.comm; ++stripe) {
          unsigned v;
          auto addr = flag(a, a.rank, region(a, k, 1), a.plan[k].src, stripe);
          asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
          ready &= v >= a.epoch;
        }
    }
    unsigned pending = __ballot_sync(0xffffffff, ready);
    // Hand off all stripe acquires to the publishing lane.
    __syncwarp();
    remaining &= ~pending;
    while (pending) {
      if (!lane) {
        cuda::atomic_ref<int, cuda::thread_scope_device> item(queue_base(a)[Q * Slots + slot]);
        item.store(__ffs(pending), cuda::memory_order_release);
      }
      ++slot;
      pending &= pending - 1;
    }
    if (clock64() - start > 30000000000ULL) asm volatile("trap;");
  }
}

__device__ __forceinline__ int queue_index(const Args &a, int pos, Queue q) {
  if (!a.ready || !pos) return pos;
  int index = 0;
  if (!(threadIdx.x % 32)) {
    cuda::atomic_ref<int, cuda::thread_scope_device> item(queue_base(a)[q * Slots + pos - 1]);
    auto start = clock64();
    while (!(index = item.load(cuda::memory_order_acquire))) {
      if (clock64() - start > 30000000000ULL) asm volatile("trap;");
      __nanosleep(64);
    }
  }
  __syncwarp();
  return __shfl_sync(0xffffffff, index, 0);
}

#ifdef DELIVERANCE_UNIQUE
#include "unique.cuh"
constexpr int Local = 1;
#else
constexpr int Local = 0;
#endif

__device__ __forceinline__ void write_dispatch(const Args &a, int k, int stripe) {
  Round r = a.plan[k];
  copy_stripe(inputs(a, r.dst) + int64_t(r.dest) * a.h, a.x + int64_t(r.send) * a.h, r.sent, a,
              stripe);
#ifdef DELIVERANCE_UNIQUE
  send_lists(a, k, stripe);
#else
#ifdef DELIVERANCE_TRAINING
  if (!a.dp)
#endif
    for (int i = stripe * Threads + threadIdx.x; i < r.sent; i += a.comm * Threads)
      scores(a, r.dst)[r.dest + i] = a.prob[r.send + i];
#endif
  // Every writer orders its peer stores before lane zero publishes the stripe.
  if (r.sent) __threadfence_system();
  __syncthreads();
  if (!threadIdx.x) publish(flag(a, r.dst, region(a, k, 1), a.rank, stripe), a.epoch);
}
__device__ __forceinline__ void write_return(const Args &a, int k, int stripe) {
  Round r = a.plan[k];
#ifdef DELIVERANCE_UNIQUE
  return_sums(a, k, stripe);
#else
  copy_stripe(returns(a, r.src) + int64_t(r.back) * a.h, a.result + int64_t(r.recv) * a.h,
              r.received, a, stripe);
#endif
#ifdef DELIVERANCE_TRAINING
  if (a.dp)
    for (int i = stripe * Threads + threadIdx.x; i < r.received; i += a.comm * Threads)
      scores(a, r.src)[r.back + i] = a.dp[r.recv + i];
#endif
  if (r.received) __threadfence_system();
  __syncthreads();
  // Kernel completion covers the local round. No peer waits for it.
  if (Local && !k) return;
  if (!threadIdx.x) publish(flag(a, r.src, region(a, k, 3), a.rank, stripe), a.epoch);
}

// Joint mode reuses the separate Send and Return queue storage as lane
// acknowledgements and mailboxes. One warp owns admission. Each lane has
// exactly a.comm consumers and at most one outstanding descriptor.
constexpr int Joint = 2, Inverse = 32, Generation = 64;
using LocalWord = cuda::atomic_ref<int, cuda::thread_scope_device>;

__device__ void admit(const Args &a, int workers) {
  const int t = threadIdx.x & 31, k = t + 1;
  const int n = rounds(a) - 1;
  const bool edge = t < n, lane = t < a.lanes;
  // With one row per (token, GPU), the local round also needs its sums written.
  // It is one more return, to this rank and with the lowest priority.
  const bool own = Local && t == n;
  const Round r = a.plan[edge ? k : 0];
  const int *info = reinterpret_cast<const int *>(a.plan + rounds(a));
  const int tiles = edge || own ? info[(edge ? k + 1 : 1) * 2 * a.experts - 1] : 0;
  bool send = edge, back = edge || own;
  int issued = 0, active = 0;
  auto start = clock64();
  for (int remaining = 2 * n + Local;;) {
    if (clock64() - start > 30000000000ULL) asm volatile("trap;");
    if (lane && active) {
      LocalWord ack(queue_base(a)[Send * Slots + t]);
      if (ack.load(cuda::memory_order_acquire) == issued * a.comm) active = 0;
    }
    unsigned free = __ballot_sync(0xffffffff, lane && !active);
    if (!remaining && free == (1u << a.lanes) - 1) break;
    if (!remaining || !free) {
      __nanosleep(64);
      continue;
    }
    // Serialized ablation keeps the same control and transfer blocks.
    // Only this warp pauses. Receive publication must progress independently.
    if (a.serial && remaining == n) {
      if (free != (1u << a.lanes) - 1) continue;
      __syncwarp();
      if (!t) {
        LocalWord sent(a.state[0]), computed(a.state[1]);
        sent.store(a.lanes * a.comm, cuda::memory_order_release);
        while (computed.load(cuda::memory_order_acquire) != workers) {
          if (clock64() - start > 30000000000ULL) asm volatile("trap;");
          __nanosleep(64);
        }
      }
      __syncwarp();
    }
    // A peer cannot occupy two lanes at once. Ready dispatches win ties
    // in MW order. FC2-ready returns fill otherwise idle capacity.
    unsigned busy = __reduce_or_sync(0xffffffff, unsigned(active));
    bool forward = send && !(busy & (1u << r.dst));
    bool inverse = back && !(busy & (1u << r.src));
    if (forward) {
      unsigned v;
      auto addr = flag(a, a.rank, 0, r.dst, 0);
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
      forward = v >= a.epoch;
    }
    unsigned candidates = __ballot_sync(0xffffffff, forward);
    bool returning = !candidates;
    if (a.serial && returning && remaining > n) continue;
    if (returning) {
      if (inverse) {
        unsigned v;
        auto addr = flag(a, a.rank, 0, r.src, 0);
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
#ifdef DELIVERANCE_UNIQUE
        LocalWord rows(*(own ? local_completed(a) : queue_base(a) + Completed + t));
#else
        LocalWord rows(queue_base(a)[Completed + t]);
#endif
        inverse = v >= a.epoch && rows.load(cuda::memory_order_acquire) == tiles;
      }
      candidates = __ballot_sync(0xffffffff, inverse);
    }
    if (!candidates) {
      __nanosleep(64);
      continue;
    }
    int choice = __ffs(candidates) - 1;
    int peer = __shfl_sync(0xffffffff, returning ? r.src : r.dst, choice);
    if (t == choice) {
      if (returning)
        back = false;
      else
        send = false;
    }
    // Carry the chosen edge's acquire to the mailbox publisher.
    __syncwarp();
    if (t == __ffs(free) - 1) {
      active = 1u << peer;
      ++issued;
      LocalWord box(queue_base(a)[Return * Slots + t]);
      box.store(issued * Generation + (returning ? Inverse : 0) +
                    (Local && choice == n ? 0 : choice + 1),
                cuda::memory_order_release);
    }
    --remaining;
  }
  if (lane) {
    LocalWord box(queue_base(a)[Return * Slots + t]);
    box.store((issued + 1) * Generation, cuda::memory_order_release);
  }
}

__device__ void transfer(const Args &a, int id, int &command) {
  int lane = id / a.comm, stripe = id % a.comm;
  for (int generation = 1;; ++generation) {
    if (!threadIdx.x) {
      LocalWord box(queue_base(a)[Return * Slots + lane]);
      int value;
      auto start = clock64();
      while ((value = box.load(cuda::memory_order_acquire)) < generation * Generation) {
        if (clock64() - start > 30000000000ULL) asm volatile("trap;");
        __nanosleep(64);
      }
      command = value % Generation;
    }
    __syncthreads();
    int cmd = command;
    if (!cmd) return;
    int k = cmd & (Inverse - 1);
    if (cmd & Inverse)
      write_return(a, k, stripe);
    else
      write_dispatch(a, k, stripe);
    // Both writers synchronize the entire block before publishing.
    if (!threadIdx.x) {
      LocalWord ack(queue_base(a)[Send * Slots + lane]);
      ack.fetch_add(1, cuda::memory_order_acq_rel);
    }
  }
}

// Dispatch uses independent stripes. Even zero-length edges publish a completion.
__device__ void dispatch(const Args &a, int id, int &ticket) {
  int job = id;
  while (job < (P - 1) * a.comm) {
    const int stripe = job % a.comm;
    const int matching = queue_index(a, 1 + job / a.comm, Send);
    const int first = 1 + (matching - 1) * a.segments;
    // Ready order has already acquired the destination epoch in the scheduler.
    // The fixed path needs one acquire per matching, not one per segment.
    if (!a.ready && !threadIdx.x) await(flag(a, a.rank, 0, a.plan[first].dst, 0), a.epoch);
    __syncthreads();
    for (int k = first; k < first + a.segments; ++k) {
      write_dispatch(a, k, stripe);
    }
    if (!a.ready) {
      job += a.comm * a.lanes;
    } else {
      if (!threadIdx.x) ticket = atomicAdd(queue_base(a) + SendTicket, 1);
      __syncthreads();
      job = a.comm * a.lanes + ticket;
    }
  }
  if (a.serial || a.dispatch_first) arrived(a.state, a.comm * a.lanes, true);
}

// Receive rows are source-major then expert-major. Within each such pair,
// tile starts differ by M. Across boundaries the source/expert ordinal
// strictly increases, even if two starts share the same floor(row/M).
__device__ __forceinline__ int *progress(const Args &a, int row, int src, int expert,
                                         int projection) {
  const int tile = row / M + src * a.experts + expert;
  return queue_base(a) + SendTicket + 1 + 2 * tile + projection;
}
__device__ __forceinline__ void finish_tile(int *word, int *completed = nullptr, int width = 0) {
  // Order every lane's projection stores before the leader increments the
  // tile counter. FC2 and the return CTAs consume these across SMs.
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    cuda::atomic_ref<int, cuda::thread_scope_device> counter(*word);
    int prior = counter.fetch_add(1, cuda::memory_order_acq_rel);
    if (completed && prior + 1 == width) {
      // The last column of this row tile carries all projection writes forward.
      cuda::atomic_ref<int, cuda::thread_scope_device> rows(*completed);
      rows.fetch_add(1, cuda::memory_order_acq_rel);
    }
  }
}

// Publish the per-source FC2 completion once to all local transfer blocks.
__device__ void combine(const Args &a, int lane) {
  for (int k = 1 + lane * a.segments; k < rounds(a); k = next_chunk(a, k)) {
    Round r = a.plan[k];
    const int *ends = reinterpret_cast<const int *>(a.plan + rounds(a)) + k * a.experts * 2;
    const int *tiles = ends + a.experts;
    int e = 0;
    for (int t = threadIdx.x; t < tiles[a.experts - 1]; t += Threads) {
      while (tiles[e] <= t) ++e;
      int row = (e ? ends[e - 1] : 0) + (t - (e ? tiles[e - 1] : 0)) * M;
      cuda::atomic_ref<int, cuda::thread_scope_device> counter(
          *progress(a, r.recv + row, r.src, e, 1));
      auto start = clock64();
      while (counter.load(cuda::memory_order_acquire) != a.h / N) {
        if (clock64() - start > 30000000000ULL) asm volatile("trap;");
        __nanosleep(64);
      }
    }
    __syncthreads();
    if (!threadIdx.x) publish(flag(a, a.rank, region(a, k, 2), r.src, 0), a.epoch);
  }
  if (threadIdx.x < a.comm)
    for (int k = 1 + (lane)*a.segments; k < rounds(a); k = next_chunk(a, k))
      await(flag(a, a.rank, region(a, k, 3), a.plan[k].dst, threadIdx.x), a.epoch);
}

// Write the inverse matching in source output order. The next stream operation
// consumes the symmetric output only after every incoming stripe has landed.
__device__ void drain(const Args &a, int id, int &ticket) {
  int stripe = id % a.comm;
  int pos = 1 + (id / a.comm) * (a.ready ? 1 : a.segments);
  // The first claim is implicit in the block ID, as on the dispatch side.
  while (pos < rounds(a)) {
    int k = queue_index(a, pos, Return);
    Round r = a.plan[k];
    if (!threadIdx.x) {
      await(flag(a, a.rank, 0, r.src, 0), a.epoch);
      if (!a.ready) await(flag(a, a.rank, region(a, k, 2), r.src, 0), a.epoch);
    }
    __syncthreads();
    write_return(a, k, stripe);
    if (!a.ready) {
      pos = next_chunk(a, pos);
    } else {
      if (!threadIdx.x) ticket = atomicAdd(queue_base(a) + ReturnTicket, 1);
      __syncthreads();
      pos = 1 + a.lanes + ticket / a.comm;
      stripe = ticket % a.comm;
    }
  }
}
