// One resident grid per EP rank. All CTAs are concurrently resident by construction.
// Only system-scope release/acquire signals cross devices. No remote atomic RMW.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_multistage.h>

#include <cstdint>
#include <cuda/atomic>
#ifndef TILE_ROWS
#define TILE_ROWS 64
#endif
#ifndef PIPE_STAGES
#define PIPE_STAGES 3
#endif

namespace {
using BF = __nv_bfloat16;
constexpr int P = DELIVERANCE_EP, Threads = 128, M = TILE_ROWS, N = 128, K = 32;
static_assert(P >= 2 && P <= 32);
constexpr int MaxComm = 16;
constexpr int Region = P * MaxComm;
constexpr int Header = 16 * Region * sizeof(unsigned);
constexpr int RoundWords = 8;
struct Round {
  int dst, src, send, recv, dest, back, sent, received;
};
static_assert(sizeof(Round) == RoundWords * sizeof(int));

struct Args {
  unsigned char **peers;
  const Round *plan;
  const BF **weights;
  const BF *x;
  const float *prob;
  BF *activation, *result, *out;
  int *state;
  int rank, cap, h, f, experts, comm;
  unsigned epoch;
  int serial, lanes, segments;
  int ready, dispatch_first;
#ifdef DELIVERANCE_TRAINING
  BF *saved_x;
  float *jac;
  BF *sorted_dy, *dz;
  float *partial, *dp;
  BF *dw1, *dw2;
#endif
#ifdef DELIVERANCE_UNIQUE
  const int *lists;
  int64_t stride;
#endif
};

#include "transport.cuh"
#include "experts.cuh"

__device__ __forceinline__ bool transport(const Args &a, int &ticket, int &worker, int &workers) {
  bool isolated = a.serial == 2;
  int senders = a.comm * a.lanes;
  int reserved = (a.ready == Joint ? senders : 2 * senders) + (a.ready ? 1 : a.lanes);
  int id = blockIdx.x;
  workers = gridDim.x - reserved;
  if (!isolated) {
    if (id == 0 && threadIdx.x < P) publish(flag(a, threadIdx.x, 0, a.rank, 0), a.epoch);
    if (id < senders && a.ready == Joint) return transfer(a, id, ticket), true;
    if (id < senders) return dispatch(a, id, ticket), true;
    if (a.ready && id == senders) {
      // The fourth warp joins incoming returns. Its wait is independent
      // of both outgoing queues and cannot hold up their producers.
      if (threadIdx.x < 32)
        schedule_ready<Receive>(a);
      else if (threadIdx.x < 64 && a.ready == Joint)
        admit(a, workers);
      else if (threadIdx.x < 64)
        schedule_ready<Return>(a);
      else if (threadIdx.x < 96) {
        if (a.ready != Joint) schedule_ready<Send>(a);
      } else if (threadIdx.x - 96 < a.comm)
        for (int k = 1; k < rounds(a); ++k)
          await(flag(a, a.rank, region(a, k, 3), a.plan[k].dst, threadIdx.x - 96), a.epoch);
      return true;
    }
    if (a.serial && id < reserved) arrived(a.state + 1, workers, false);
    if (!a.ready && id < senders + a.lanes) return combine(a, id - senders), true;
    if (id < reserved) {
      if (a.dispatch_first) arrived(a.state, senders, false);
      return drain(a, id - (reserved - senders), ticket), true;
    }
    if (a.serial) {
      arrived(a.state, a.comm * a.lanes, false);
      if (threadIdx.x < a.comm) {
        for (int k = 1; k < rounds(a); ++k)
          await(flag(a, a.rank, region(a, k, 1), a.plan[k].src, threadIdx.x), a.epoch);
      }
      __syncthreads();
    }
  } else if (id < reserved)
    return true;
  worker = id - reserved;
  return false;
}

#ifdef DELIVERANCE_TRAINING
#include "backward.cuh"
#endif

// In compute-only diagnostics the same grid reads the pre-dispatched
// source-major buffer directly and writes to source-major output.
__global__ void deliverance(Args a) {
  // Transfer and GEMM blocks have disjoint roles. Share the static allocation
  // to preserve the 48 KiB limit of the 64-row four-stage mainloop.
  __shared__ union {
    Storage panels;
    int ticket;
  } scratch;
  int worker, workers;
  if (transport(a, scratch.ticket, worker, workers)) return;
  for (int pos = 0; pos < rounds(a); ++pos) {
    int k = queue_index(a, pos, Receive);
    if (!a.ready && !a.serial && k && threadIdx.x < a.comm)
      await(flag(a, a.rank, region(a, k, 1), a.plan[k].src, threadIdx.x), a.epoch);
    __syncthreads();
    // A worker finishes its own FC1 tasks before consuming FC2 tiles.
    // No FC1 task can depend on an FC2 task in this or a later round.
    grouped<true>(a, scratch.panels, k, worker, workers);
    grouped<false>(a, scratch.panels, k, worker, workers);
  }
  if (a.serial == 1) finish_tile(a.state + 1);
}

#include "queue.cuh"

}  // namespace

#ifdef DELIVERANCE_TRAINING
static_assert(sizeof(Args) == 184);
extern "C" int backward_capacity(int *grid) {
  int device, sms, resident;
  cudaError_t err;
  if ((err = cudaGetDevice(&device)) != cudaSuccess) return err;
  if ((err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
    return err;
  if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
           &resident, deliverance_backward, Threads, 0)) != cudaSuccess) return err;
  *grid = sms * resident;
  return resident ? cudaSuccess : cudaErrorLaunchOutOfResources;
}
extern "C" int launch_backward(cudaStream_t stream, int grid, void *raw) {
  auto *args = static_cast<Args *>(raw);
  if (args->serial || !args->dp || (P - 1) * args->segments >= 32 || grid <= args->lanes * (2 * args->comm + 1))
    return cudaErrorInvalidConfiguration;
  void *params[] = {args};
  return cudaLaunchCooperativeKernel((void *)deliverance_backward, dim3(grid), dim3(Threads), params, 0, stream);
}
#elif defined(DELIVERANCE_UNIQUE)
static_assert(sizeof(Args) == 136);
#else
static_assert(sizeof(Args) == 120);
#endif
extern "C" int capacity(int *grid) {
  int device, coop, sms, resident;
  cudaError_t err;
  if ((err = cudaGetDevice(&device)) != cudaSuccess) return err;
  if ((err = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device)) != cudaSuccess)
    return err;
  if (!coop) return cudaErrorNotSupported;
  if ((err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
    return err;
  if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, deliverance, Threads, 0)) !=
      cudaSuccess)
    return err;
  *grid = sms * resident;
  return resident ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

extern "C" int launch(cudaStream_t stream, int grid, void *raw) {
  auto *args = static_cast<Args *>(raw);
#ifdef DELIVERANCE_UNIQUE
  // Only the tile queue reports completion of the local round.
  return cudaErrorInvalidConfiguration;
#endif
  if (args->ready < 0 || args->ready > Joint || (args->ready == Joint && args->dispatch_first) ||
      (args->ready && args->serial == 2) || (args->dispatch_first && args->serial) ||
      args->segments < 1 || args->segments > 4 || (P - 1) * args->segments >= 32 || args->lanes < 1 || args->lanes >= P ||
      grid <= args->lanes * (2 * args->comm + 1) || args->comm < 1 || args->comm > MaxComm)
    return cudaErrorInvalidConfiguration;
  void *params[] = {args};
  return cudaLaunchCooperativeKernel((void *)deliverance, dim3(grid), dim3(Threads), params, 0,
                                     stream);
}

extern "C" int pooled_capacity(int *grid) {
  int device, sms, resident;
  cudaError_t err;
  if ((err = cudaGetDevice(&device)) != cudaSuccess) return err;
  if ((err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
    return err;
  if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
           &resident, pooled_forward, Threads, 0)) != cudaSuccess) return err;
  *grid = sms * resident;
  return resident ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

extern "C" int launch_pooled(cudaStream_t stream, int grid, void *raw) {
  auto *a = static_cast<Args *>(raw);
  if (a->ready != Joint || a->serial || a->dispatch_first ||
      a->segments < 1 || a->segments > 4 || (P - 1) * a->segments >= 32 || a->lanes < 1 || a->lanes >= P ||
      a->comm < 1 || a->comm > MaxComm || grid <= a->comm * a->lanes + 1)
    return cudaErrorInvalidConfiguration;
  void *params[] = {raw};
  return cudaLaunchCooperativeKernel((void *)pooled_forward, dim3(grid), dim3(Threads), params, 0, stream);
}
