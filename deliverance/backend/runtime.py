"""CUDA build, kernel configuration and rank-local symmetric memory."""

import ctypes as ct
import functools
import hashlib
import json
import os
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

def validate_ep(ep):
    if not 2 <= ep <= 32:
        raise ValueError("Deliverance requires 2-32 ranks per peer group")
    return ep


def group_tuning(tuning, ep):
    """Fit transfer concurrency to the group's peer and ballot capacity."""
    validate_ep(ep)
    m, stages, stripes, lanes, segments = _valid(tuning)
    while segments * (ep - 1) >= 32:
        segments //= 2
    return m, stages, stripes, min(lanes, ep - 1), segments


POLICIES = (
    "fixed",
    "ready",
    "dispatch_first",
    "ready_dispatch_first",
    "joint",
)


def _valid(t):
    # Earlier saved configurations ran one segment per matching.
    if len(t) == 3:
        t = (*t, 1)
    if len(t) == 4:
        t = (*t, 1)
    rows, stages, comm, lanes, segments = map(int, t)
    if (
        rows not in (32, 64)
        or stages not in (3, 4)
        or not 1 <= comm <= 16
        or not 1 <= lanes <= 31
        or segments not in (1, 2, 4)
    ):
        raise ValueError(f"Invalid persistent kernel configuration {t}")
    return rows, stages, comm, lanes, segments


def _initial():
    filename = os.getenv("DELIVERANCE_TUNING")
    if filename and Path(filename).is_file():
        return _valid(json.loads(Path(filename).read_text())["selected"])
    if filename:
        raise FileNotFoundError(filename)
    return 64, 4, 8, 4, 1


_TUNING = _initial()


class _Args(ct.Structure):
    _fields_ = (
        [
            (k, ct.c_void_p)
            for k in "peers plan weights x prob activation result out state".split()
        ]
        + [(k, ct.c_int) for k in "rank cap h f experts comm".split()]
        + [
            ("epoch", ct.c_uint),
            ("serial", ct.c_int),
            ("lanes", ct.c_int),
            ("segments", ct.c_int),
            ("ready", ct.c_int),
            ("dispatch_first", ct.c_int),
        ]
    )


class _TrainArgs(_Args):
    _fields_ = [
        (name, ct.c_void_p)
        for name in "saved_x jac sorted_dy dz partial dp dw1 dw2".split()
    ]


class _UniqueArgs(_Args):
    _fields_ = [("lists", ct.c_void_p), ("stride", ct.c_int64)]


def _compile(src, so, arch, flags):
    """Build a CUDA library once per cache key."""
    import fcntl

    nvcc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
    with (so.parent / "deliverance.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if so.exists():
            return
        with tempfile.TemporaryDirectory(dir=so.parent) as tmp:
            target = Path(tmp) / so.name
            command = [nvcc, "-std=c++17", *flags, "-O3", "-arch=" + arch]
            command += ["-Xcompiler=-fPIC", "--shared", str(src), "-o", str(target)]
            subprocess.run(command, check=True)
            target.replace(so)


class _PackArgs(ct.Structure):
    _fields_ = (
        [
            (k, ct.c_void_p)
            for k in "map probs table bound base start first out row_token lists".split()
        ]
        + [("stride", ct.c_int64)]
        + [(k, ct.c_int) for k in "tokens ep experts segments rank chunks".split()]
    )


@functools.lru_cache(None)
def pack_library():
    """Native packing for sending each token once per GPU."""
    major, minor = torch.cuda.get_device_capability()
    arch, src = f"sm_{major}{minor}", Path(__file__).with_name("unique_pack.cu")
    nvcc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
    cache = Path(torch.hub.get_dir()).parent / "deliverance"
    cache.mkdir(exist_ok=True, parents=True)
    key = hashlib.sha256(src.read_bytes() + subprocess.check_output([nvcc, "--version"]))
    so = cache / f"unique-pack-{arch}-{key.hexdigest()[:20]}.so"
    _compile(src, so, arch, [])
    lib = ct.CDLL(str(so))
    for call in (lib.pack_counts, lib.pack_lists):
        call.argtypes = [ct.c_void_p, ct.POINTER(_PackArgs)]
    return lib


@functools.lru_cache(None)
def library(arch, rows, stages, ep, training=False, unique=False):
    validate_ep(ep)
    if training and unique:
        raise NotImplementedError("Sending a token once per GPU currently supports inference only")

    src = Path(__file__).with_name("deliverance.cu")
    nvcc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
    cache = Path(torch.hub.get_dir()).parent / "deliverance"
    cache.mkdir(exist_ok=True, parents=True)
    search = (
        [Path(os.environ["CUTLASS_INCLUDE"])]
        if os.getenv("CUTLASS_INCLUDE")
        else [
            Path("/usr/local/cuda/include"),
            Path(sysconfig.get_path("purelib")) / "flashinfer/data/cutlass/include",
        ]
    )
    include = next(
        (i for i in search if (i / "cutlass/gemm/threadblock/default_mma.h").is_file()),
        None,
    )
    if include is None:
        raise FileNotFoundError("Set CUTLASS_INCLUDE to the CUTLASS include directory")
    key = hashlib.sha256(
        src.read_bytes()
        + bytes([training, ep])
        + (b"unique" if unique else b"")
        + b"".join(header.read_bytes() for header in sorted(src.parent.glob("*.cuh")))
        + str(include.resolve()).encode()
        + (include / "cutlass/version.h").read_bytes()
        + subprocess.check_output([nvcc, "--version"])
    ).hexdigest()[:20]
    so = cache / f"deliverance-ep{ep}-{arch}-{rows}-{stages}-{key}.so"
    flags = [
        *(["-DDELIVERANCE_TRAINING"] if training else []),
        *(["-DDELIVERANCE_UNIQUE"] if unique else []),
        "-I" + str(include),
        f"-DDELIVERANCE_EP={ep}",
        f"-DTILE_ROWS={rows}",
        f"-DPIPE_STAGES={stages}",
    ]
    _compile(src, so, arch, flags)
    lib = ct.CDLL(str(so))
    lib.capacity.argtypes = [ct.POINTER(ct.c_int)]
    lib.launch.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.POINTER(_TrainArgs if training else _UniqueArgs if unique else _Args),
    ]
    lib.pooled_capacity.argtypes = lib.capacity.argtypes
    lib.launch_pooled.argtypes = lib.launch.argtypes
    if training:
        lib.backward_capacity.argtypes = lib.capacity.argtypes
        lib.launch_backward.argtypes = lib.launch.argtypes
    return lib


def check(rc):
    if rc:
        raise RuntimeError(f"Deliverance CUDA error {rc}")


@functools.lru_cache(None)
def pooled_grid(lib, device):
    """Query the new kernel's own occupancy once per device and specialization."""
    grid = ct.c_int()
    with torch.cuda.device(device):
        check(lib.pooled_capacity(ct.byref(grid)))
    return grid.value


def training_library(arena, tuning):
    key = tuning[:2]
    if getattr(arena, "training_key", None) != key:
        lib = library(arena.arch, *key, arena.ep, training=True)
        fwd, bwd = ct.c_int(), ct.c_int()
        check(lib.capacity(ct.byref(fwd)))
        check(lib.backward_capacity(ct.byref(bwd)))
        arena.training_config = lib, fwd.value, bwd.value
        arena.training_key = key
    lib, fwd, bwd = arena.training_config
    if min(fwd, bwd) <= (2 * tuning[2] + 1) * tuning[3]:
        raise ValueError("Insufficient cooperative grid for training")
    return lib, fwd, bwd


def state_words(cap, tile_rows, experts, ep):
    """Two barriers, three queues, FC2 counts, two tickets and two counters per tile."""
    slots = 4 * (ep - 1)
    return 2 + 4 * slots + 2 + 2 * ((cap + tile_rows - 1) // tile_rows + ep * experts)


class Workspace:
    @torch.inference_mode(False)
    def __init__(self, group, h, f, cap, unique=False):
        self.unique = unique
        self.rank = dist.get_rank(group)
        self.epoch = 0
        self.cap = cap
        self.stream = torch.cuda.current_stream()
        major, minor = torch.cuda.get_device_capability()
        self.ep = validate_ep(dist.get_world_size(group))
        self.header = 16 * 16 * self.ep * 4
        if major < 8:
            raise RuntimeError("Requires SM80 or later")
        self.arch = f"sm_{major}{minor}"
        self.configure(_TUNING)
        self._allocate(group, h, f, cap, major, minor)

    def configure(self, tuning):
        rows, stages, self.comm, self.lanes, self.segments = group_tuning(tuning, self.ep)
        self.lib = library(self.arch, rows, stages, self.ep, unique=self.unique)
        self.grid = ct.c_int()
        check(self.lib.capacity(ct.byref(self.grid)))
        if (
            not 1 <= self.comm <= 16
            or self.grid.value <= (2 * self.comm + 1) * self.lanes
        ):
            raise ValueError(
                "Insufficient cooperative grid capacity for configured communication blocks"
            )

    def _allocate(self, group, h, f, cap, major, minor):
        import torch.distributed._symmetric_memory as symm

        device = torch.cuda.current_device()
        P = self.ep
        details = [None] * P
        import socket

        visible = {
            str(torch.cuda.get_device_properties(j).uuid): j
            for j in range(torch.cuda.device_count())
        }
        own = str(torch.cuda.get_device_properties(device).uuid)
        reachable = {uid for uid, j in visible.items()
                     if j == device or torch.cuda.can_device_access_peer(device, j)}
        dist.all_gather_object(
            details, (socket.gethostname(), own, _TUNING, cap, h, f, reachable), group=group
        )
        members = {v[1] for v in details}
        if (
            len({(v[0], *v[2:-1]) for v in details}) != 1
            or len(members) != P
            or not all(members <= v[-1] for v in details)
        ):
            raise RuntimeError("Expected distinct peer-accessible GPUs on one host")
        if self.rank == 0:
            print(
                f"deliverance sm_{major}{minor} grid={self.grid.value} stripes={self.comm} concurrent matchings={self.lanes} segments={self.segments} H={h} F={f} rows={cap}",
                flush=True,
            )
        self.buf = symm.empty(
            self.header + cap * (4 * h + (16 if self.unique else 4)), dtype=torch.uint8, device="cuda"
        )
        self.buf[:self.header].zero_()
        self.handle = symm.rendezvous(self.buf, group=group)
        if len(self.handle.buffer_ptrs) != P or not all(self.handle.buffer_ptrs):
            raise RuntimeError("Symmetric memory did not map all peer buffers")
        self.peers = torch.tensor(
            self.handle.buffer_ptrs, dtype=torch.int64, device="cuda"
        )
        self.hidden = torch.empty((cap, f), device="cuda", dtype=torch.bfloat16)
        self.result = torch.empty((cap, h), device="cuda", dtype=torch.bfloat16)
        self.output = (
            self.buf[self.header + 2 * cap * h : self.header + 4 * cap * h]
            .view(torch.bfloat16)
            .view(cap, h)
        )
        # Shape changes are rare outside calibration. A stream handoff in
        # workspace() also orders reuse of these buffers.
        self.plan_buffers = {}
        self.state = None
        # No rank may still be clearing flags after another rank starts publishing.
        self.stream.synchronize()
        dist.barrier(group=group)


    def plan_table(self, plan, device):
        """Copy a pinned plan to a reused device buffer."""
        table = self.plan_buffers.get(plan.numel())
        if table is None:
            with torch.inference_mode(False):
                table = torch.empty(plan.numel(), device=device, dtype=torch.int32)
            self.plan_buffers[plan.numel()] = table
        table.copy_(plan, non_blocking=True)
        return table

    def clear_state(self, experts, tuning, device):
        """Queue state with one tile group per (source, segment, expert)."""
        segments = tuning[4]
        words = state_words(self.cap, tuning[0], experts * segments, self.ep)
        words += 2 * (1 + (self.ep - 1) * segments) + 1
        if self.state is None or words > self.state.numel():
            with torch.inference_mode(False):
                if self.state is not None:
                    self.state.record_stream(self.stream)
                self.state = torch.empty(words, device=device, dtype=torch.int32)
        self.state[:words].zero_()


_ARENAS = {}


def configure_kernel(tuning):
    """Every rank must switch together between completed passes."""
    global _TUNING
    torch.cuda.synchronize()
    dist.barrier()
    _TUNING = _valid(tuning)
    for a in _ARENAS.values():
        a.configure(_TUNING)
    dist.barrier()


def workspace(group, h, f, peak, unique=False):
    key = (group, h, f, unique)
    a = _ARENAS.get(key)
    if a is None or peak > a.cap:
        cap = max(64, 1 << (peak - 1).bit_length())
        if a is not None:
            a.stream.synchronize()
            dist.barrier(group=group)
        a = _ARENAS[key] = Workspace(group, h, f, cap, unique)
    if torch.cuda.current_stream() != a.stream:
        # Same arena is shared across layers. Serialize reuse across inference streams.
        new = torch.cuda.current_stream()
        new.wait_stream(a.stream)
        a.stream = new
    return a


def current_tuning():
    """Return the active kernel and default transfer configuration."""
    return _TUNING
