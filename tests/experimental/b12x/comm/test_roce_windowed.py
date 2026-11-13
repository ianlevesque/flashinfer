"""Windowed RoCE proxy ops and the integrator hooks, without RDMA hardware or a GPU.

The proxy cases compile the real ``_roce_proxy.c`` against the in-process libibverbs
stand-in under ``roce_fake_verbs/`` (an RDMA write is a checked ``memcpy``), connect one
proxy per rank inside this process, and play the GPU kernel's part of the protocol from
the host through ``RoceOneshotAllReduce.fused_handles()``: stage into ``send[seq & 1]``,
publish the doorbell word and the sequence, wait for the stripe flags, read
``recv[peer][seq & 1]``, advance the epoch.  They need a C compiler and nothing else.

What they cannot show: a real NIC and its provider, the GPU's system-scope view of the
pinned region, and CUDA graph capture.  ``test_roce_oneshot_gpu.py`` covers those on a
multi-node launch.
"""

from __future__ import annotations

import contextlib
import ctypes
import re
import subprocess
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from b12x.comm.roce import _proxy, roce_oneshot  # noqa: E402
from b12x.comm.roce._oneshot_cute import PACK_BYTES  # noqa: E402

FAKE_VERBS = Path(__file__).with_name("roce_fake_verbs")
SLOT_BYTES = 8192
SENTINEL = 0xA5
WAIT_SECONDS = 20.0


# ---- the encoding is one contract in three places ------------------------------------


def _c_define(name: str) -> int:
    match = re.search(
        rf"^#define {name} (0x[0-9A-Fa-f]+|\d+)u?$", _proxy._SOURCE.read_text(), re.M
    )
    assert match is not None, name
    return int(match.group(1), 0)


def test_python_constants_match_the_proxy_source():
    assert _c_define("ROCE_FEATURE_WINDOWS") == _proxy.FEATURE_WINDOWS
    assert _c_define("ROCE_WINDOWED") == _proxy.WINDOWED_FLAG == 1 << 31
    assert _c_define("ROCE_SINGLE_RAIL") == _proxy.SINGLE_RAIL_FLAG == 1 << 30
    # Bits 16..29 hold the window and bits 0..15 the common part, in 16-byte packs.
    assert _proxy.MAX_WINDOW_PACKS == (1 << 14) - 1
    assert _proxy.MAX_WINDOWED_COMMON_PACKS == (1 << 16) - 1
    assert (_proxy.MAX_WINDOW_PACKS << 16) & _proxy.SINGLE_RAIL_FLAG == 0
    # The windowed format is a feature of ABI 5, not a new ABI.
    assert _c_define("ROCE_ABI_VERSION") == 5


def _word(common_packs: int, window_packs: int, *, single_rail: bool = False) -> int:
    assert 0 <= common_packs <= _proxy.MAX_WINDOWED_COMMON_PACKS
    assert 0 <= window_packs <= _proxy.MAX_WINDOW_PACKS
    word = _proxy.WINDOWED_FLAG | window_packs << 16 | common_packs
    return word | _proxy.SINGLE_RAIL_FLAG if single_rail else word


def test_installed_proxy_builds_against_libibverbs_and_reports_windows(
    monkeypatch, tmp_path
):
    """The shipped source, the host compiler and the real libibverbs: no fabric needed.

    Skips where the libibverbs headers are not installed.  Where they are (every image
    that serves RoCEnante), a build or link failure of the carried source fails here.
    """
    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    probe = subprocess.run(
        [compiler, "-E", "-x", "c", "-"],
        input="#include <infiniband/verbs.h>\n",
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("libibverbs headers are not installed")
    monkeypatch.setenv("B12X_ROCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_proxy, "_LIB", None)
    lib = _proxy.load()
    assert [path.suffix for path in tmp_path.iterdir()] == [".so"]
    assert lib.roce_abi_version() == 5
    assert _proxy.features() & _proxy.FEATURE_WINDOWS
    # The layout the kernels and integrators index is unchanged by the windowed format.
    layout = _proxy.Layout(16, 2 << 20)
    assert (layout.slots, layout.flag_stride) == (2, 128)
    assert layout.flag_off == 16 * 2 * (2 << 20)
    assert layout.send_off == layout.flag_off + 16 * 2 * 2 * 128
    assert layout.ctrl_off == layout.send_off + 2 * (2 << 20)


# ---- runtime hooks that need neither a proxy nor a device ---------------------------


class _StubProxy:
    def __init__(self) -> None:
        self.dead = False

    def failed(self) -> bool:
        return self.dead

    def error(self) -> str:
        return "stub proxy died"

    def close(self) -> None:
        pass


class _HostRuntime(roce_oneshot.RoceOneshotAllReduce):
    """The runtime class minus its destructor.

    These objects own no device state, and the inherited ``__del__`` would call
    ``torch.cuda.synchronize`` from whatever frame the collector runs in.
    """

    def __del__(self) -> None:
        pass


def _bare_runtime(*, world: int = 4, rank: int = 1, slot_bytes: int = SLOT_BYTES):
    """A runtime object with the fields the hooks read, built without CUDA or RDMA."""
    rt = _HostRuntime.__new__(_HostRuntime)
    rt.world_size = world
    rt.rank = rank
    rt.device = torch.device("cpu")
    rt.hca_names = ("fake0", "fake1")
    rt.rail_count = 2
    rt.spin_limit = 1234
    rt._slot_bytes = slot_bytes
    rt._closed = False
    rt._lock = threading.Lock()
    rt._proxy = _StubProxy()
    rt._ctrl_np = np.zeros(7, dtype=np.int32)
    return rt


@pytest.mark.parametrize(
    "common,window,fits",
    [
        (0, 0, False),  # an op must carry something
        (16, 0, True),
        (0, 16, True),
        (8, 16, False),  # whole 16-byte packs only
        (16, 24, False),
        (SLOT_BYTES, 0, True),
        (SLOT_BYTES + 16, 0, False),
        (0, SLOT_BYTES // 4, True),  # world * window == slot
        (16, SLOT_BYTES // 4, False),
        (SLOT_BYTES - 4 * 32, 32, True),
        (SLOT_BYTES - 4 * 32 + 16, 32, False),
    ],
)
def test_windowed_capacity_is_bounded_by_the_slot(common, window, fits):
    rt = _bare_runtime(world=4)
    assert rt.windowed_capacity(common, window) is fits


def test_windowed_capacity_is_bounded_by_the_doorbell_word():
    # A slot far larger than the word can describe: the 14-bit window and the 16-bit
    # common fields are then the limit.
    rt = _bare_runtime(world=2, slot_bytes=1 << 30)
    most_window = _proxy.MAX_WINDOW_PACKS * PACK_BYTES
    most_common = _proxy.MAX_WINDOWED_COMMON_PACKS * PACK_BYTES
    assert rt.windowed_capacity(most_common, most_window)
    assert not rt.windowed_capacity(most_common, most_window + PACK_BYTES)
    assert not rt.windowed_capacity(most_common + PACK_BYTES, most_window)


def test_supports_windows_follows_the_proxy_feature_bits(monkeypatch):
    rt = _bare_runtime()
    monkeypatch.setattr(roce_oneshot, "_proxy_features", lambda: 0)
    assert rt.supports_windows is False
    monkeypatch.setattr(
        roce_oneshot, "_proxy_features", lambda: _proxy.FEATURE_WINDOWS | 8
    )
    assert rt.supports_windows is True


def test_fused_handles_refuse_a_closed_runtime():
    rt = _bare_runtime()
    rt._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        rt.fused_handles()


class _CudaStub:
    """What ``fused_launch`` asks of ``torch.cuda``, recorded."""

    def __init__(self, capturing: bool) -> None:
        self.capturing = capturing
        self.events: list[object] = []

    @contextlib.contextmanager
    def device(self, device):
        self.events.append(("device", device))
        yield

    @contextlib.contextmanager
    def stream(self, stream):
        self.events.append(("stream", stream))
        yield

    def is_current_stream_capturing(self) -> bool:
        return self.capturing


def _launch_runtime(monkeypatch, *, capturing: bool):
    rt = _bare_runtime()
    cuda = _CudaStub(capturing)
    # Only this module's view of torch.cuda is replaced.
    monkeypatch.setattr(roce_oneshot, "torch", types.SimpleNamespace(cuda=cuda))
    health: list[str] = []
    real_check = rt.check_health

    def check_health():
        health.append("check")
        real_check()

    rt.check_health = check_health
    rt._order_stream = lambda flag: cuda.events.append(("order", flag))
    rt._mark_stream = lambda flag: cuda.events.append(("mark", flag))
    return rt, cuda, health


@pytest.mark.parametrize("capturing", [False, True])
def test_fused_launch_admits_orders_and_marks_one_launch(monkeypatch, capturing):
    rt, cuda, health = _launch_runtime(monkeypatch, capturing=capturing)
    stream = object()
    with rt.fused_launch(stream) as flag:
        assert flag is capturing
        # Admission through enqueue holds the lifecycle lock, as all_reduce does.
        assert rt._lock.locked()
        assert health == ["check"]
        cuda.events.append("launch")
    assert not rt._lock.locked()
    assert cuda.events == [
        ("device", rt.device),
        ("stream", stream),
        ("order", capturing),
        "launch",
        ("mark", capturing),
    ]
    # A captured launch cannot be checked inline; an eager one is checked again.
    assert health == (["check"] if capturing else ["check", "check"])


def test_fused_launch_without_a_stream_uses_the_current_one(monkeypatch):
    rt, cuda, _ = _launch_runtime(monkeypatch, capturing=False)
    with rt.fused_launch():
        pass
    assert ("device", rt.device) in cuda.events
    assert not [event for event in cuda.events if event[0] == "stream"]


def test_fused_launch_refuses_a_poisoned_or_closed_runtime(monkeypatch):
    rt, cuda, _ = _launch_runtime(monkeypatch, capturing=False)
    rt._ctrl_np[2] = 7  # a kernel wait timed out at sequence 7
    with pytest.raises(RuntimeError, match="timed out"), rt.fused_launch():
        raise AssertionError("a poisoned runtime must not admit a launch")
    assert cuda.events == [] and not rt._lock.locked()

    rt, cuda, _ = _launch_runtime(monkeypatch, capturing=False)
    rt._proxy.dead = True
    with pytest.raises(RuntimeError, match="proxy failed"), rt.fused_launch():
        raise AssertionError("a dead proxy must not admit a launch")
    assert cuda.events == [] and not rt._lock.locked()

    rt, cuda, _ = _launch_runtime(monkeypatch, capturing=False)
    rt._closed = True
    with pytest.raises(RuntimeError, match="closed"), rt.fused_launch():
        raise AssertionError("a closed runtime must not admit a launch")
    assert cuda.events == [] and not rt._lock.locked()


def test_fused_launch_releases_the_lock_when_the_launch_raises(monkeypatch):
    rt, cuda, _ = _launch_runtime(monkeypatch, capturing=False)
    with pytest.raises(ZeroDivisionError), rt.fused_launch():
        raise ZeroDivisionError
    assert not rt._lock.locked()
    # The failed launch never enqueued, so it must not become the ordering point.
    assert ("mark", False) not in cuda.events


# ---- the real proxy on the libibverbs stand-in ---------------------------------------


@pytest.fixture(scope="module")
def fake_proxy_path(tmp_path_factory) -> Path:
    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    target = tmp_path_factory.mktemp("roce-fake") / "roce_proxy_fake.so"
    cmd = [
        compiler,
        "-O2",
        "-std=gnu11",
        "-shared",
        "-fPIC",
        f"-I{FAKE_VERBS}",
        "-o",
        str(target),
        str(_proxy._SOURCE),
        "-lpthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, " ".join(cmd) + "\n" + proc.stderr
    return target


@pytest.fixture
def fake(monkeypatch, fake_proxy_path):
    """``b12x.comm.roce._proxy`` bound to the stand-in build for one test."""
    monkeypatch.setattr(_proxy, "_build", lambda: fake_proxy_path)
    monkeypatch.setattr(_proxy, "_LIB", None)
    lib = _proxy.load()
    lib.fake_verbs_write_count.restype = ctypes.c_uint64
    lib.fake_verbs_write.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.fake_verbs_violation_count.restype = ctypes.c_uint64
    lib.fake_verbs_last_violation.restype = ctypes.c_char_p
    lib.fake_verbs_queue_high_water.restype = ctypes.c_uint32
    lib.fake_verbs_reset_log()
    return lib


def _bytes_at(address: int, length: int) -> np.ndarray:
    return np.ctypeslib.as_array((ctypes.c_uint8 * length).from_address(address))


def _words_at(address: int, count: int) -> np.ndarray:
    return np.ctypeslib.as_array((ctypes.c_uint32 * count).from_address(address))


def _index_routes(world: int, rails: int):
    """Switched fabric: rail ``h`` is device ``h`` at both ends."""
    return [
        [[] if p == r else [(h, h) for h in range(rails)] for p in range(world)]
        for r in range(world)
    ]


def _crossed_routes(world: int, rails: int):
    """Two devices cabled crosswise: the lower rank's device 0 meets the higher rank's device 1.

    For the higher rank of every pair, rail 0 is therefore device 1 at its own end.
    """
    assert rails == 2
    routes = []
    for r in range(world):
        routes.append(
            [
                [] if p == r else ([(0, 1), (1, 0)] if r < p else [(1, 0), (0, 1)])
                for p in range(world)
            ]
        )
    return routes


def _ring_routes(world: int, rails: int):
    """Three nodes in a switchless ring, four devices each (two per cabled port).

    A rank reaches the next rank through its devices 0 and 1 and the previous one through
    its devices 2 and 3, so no peer's rails are devices 0 and 1 on both ends.
    """
    assert world == 3 and rails == 2
    routes = []
    for r in range(world):
        per_peer = [[] for _ in range(world)]
        per_peer[(r + 1) % world] = [(0, 2), (1, 3)]
        per_peer[(r - 1) % world] = [(2, 0), (3, 1)]
        routes.append(per_peer)
    return routes


class _Fabric:
    """``world`` runtimes in this process, each with a real proxy on the stand-in.

    The runtime objects are built without CUDA; everything the tests touch goes through
    ``fused_handles()``, exactly as an integrator's kernel would address the region.
    """

    def __init__(
        self, lib, world: int, *, rails: int = 2, routes=_index_routes, forge=None
    ):
        self.lib = lib
        self.world = world
        self.rails = rails
        self.routes = routes(world, rails)
        devices = 1 + max(
            local
            for per_peer in self.routes
            for links in per_peer
            for local, _ in links
        )
        names = tuple(f"fake{i}" for i in range(devices))
        self.layout = _proxy.Layout(world, SLOT_BYTES)
        self.regions = [
            np.zeros(self.layout.total_bytes, dtype=np.uint8) for _ in range(world)
        ]
        # Device words of a real runtime: the epoch and, last, the poison word.
        self.counters = [np.zeros(8, dtype=np.uint32) for _ in range(world)]
        self.runtimes = []
        try:
            for rank in range(world):
                rt = _bare_runtime(world=world, rank=rank)
                base = self.regions[rank].ctypes.data
                rt.hca_names = names
                rt.rail_count = rails
                rt._layout = self.layout
                rt._recv_base = base + self.layout.recv_off
                rt._flag_base = base + self.layout.flag_off
                rt._send_base = base + self.layout.send_off
                rt._ctrl_base = base + self.layout.ctrl_off
                rt._ctrl_np = _words_at(rt._ctrl_base, 7).view(np.int32)
                rt._epoch_address = self.counters[rank].ctypes.data
                rt._poison_address = rt._epoch_address + 4 * 7
                rt._proxy = _proxy.Proxy(
                    world_size=world,
                    rank=rank,
                    hca_names=names,
                    gid_index=3,
                    region_ptr=base,
                    region_bytes=self.layout.total_bytes,
                    slot_bytes=SLOT_BYTES,
                )
                self.runtimes.append(rt)
            blobs = [rt._proxy.local_blob() for rt in self.runtimes]
            for rank, rt in enumerate(self.runtimes):
                seen = blobs if forge is None else forge(rank, list(blobs))
                rt._proxy.connect(seen, self.routes[rank])
                rt._proxy.start()
        except BaseException:
            self.close()
            raise
        self.handles = [rt.fused_handles() for rt in self.runtimes]

    def close(self) -> None:
        for rt in self.runtimes:
            rt._closed = True
            rt._proxy.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- the kernel's side of the protocol, addressed through fused_handles() --------

    def send(self, rank: int, seq: int) -> np.ndarray:
        h = self.handles[rank]
        return _bytes_at(h["send_base"] + (seq & 1) * h["slot_bytes"], h["slot_bytes"])

    def recv(self, rank: int, src: int, seq: int) -> np.ndarray:
        h = self.handles[rank]
        address = h["recv_base"] + (src * h["slots"] + (seq & 1)) * h["slot_bytes"]
        return _bytes_at(address, h["slot_bytes"])

    def flag(self, rank: int, peer: int, seq: int, rail: int) -> int:
        h = self.handles[rank]
        index = (peer * h["slots"] + (seq & 1)) * h["hca_count"] + rail
        return int(_words_at(h["flag_base"] + index * h["flag_stride"], 1)[0])

    def next_seq(self, rank: int = 0) -> int:
        return int(_words_at(self.handles[rank]["epoch_address"], 1)[0]) + 1

    def publish(self, rank: int, seq: int, word: int) -> None:
        ctrl = _words_at(self.handles[rank]["ctrl_base"], 7)
        ctrl[1] = word
        ctrl[4 + (seq & 1)] = word

    def ring(self, rank: int, seq: int) -> None:
        _words_at(self.handles[rank]["ctrl_base"], 7)[0] = seq

    def wait(self, seq: int, rails: int, ranks=None) -> None:
        """Every listed rank sees the flag of every peer on the first ``rails`` rails."""
        pending = {
            (rank, peer, rail)
            for rank in (range(self.world) if ranks is None else ranks)
            for peer in range(self.world)
            if peer != rank
            for rail in range(rails)
        }
        deadline = time.monotonic() + WAIT_SECONDS
        while pending:
            pending = {
                key for key in pending if self.flag(*key[:2], seq, key[2]) != seq
            }
            for rt in self.runtimes:
                assert not rt._proxy.failed(), rt._proxy.error()
            assert time.monotonic() < deadline, (
                f"sequence {seq}: no flag for (rank, peer, rail) {sorted(pending)[:8]}"
            )
            if pending:
                time.sleep(0.0005)

    def settle(self, seq: int) -> None:
        """Every proxy is done posting ``seq``, so its counters are final for that op.

        A peer sees the last flag from inside the post, before the posting thread has
        added that stripe to its counters.
        """
        deadline = time.monotonic() + WAIT_SECONDS
        while any(rt._proxy.stats()["last_seq"] != seq for rt in self.runtimes):
            assert time.monotonic() < deadline
            time.sleep(0.0005)

    def finish(self, seq: int) -> None:
        for h in self.handles:
            _words_at(h["epoch_address"], 1)[0] = seq

    def run(self, word: int, payloads, rails: int) -> int:
        """One round on every rank: stage ``payloads[rank]``, ring, wait, advance."""
        seq = self.next_seq()
        for rank, payload in enumerate(payloads):
            self.send(rank, seq)[: len(payload)] = payload
            self.publish(rank, seq, word)
        for rank in range(self.world):
            self.ring(rank, seq)
        self.wait(seq, rails)
        self.settle(seq)
        self.finish(seq)
        return seq

    # -- what the stand-in recorded ------------------------------------------------

    def writes(self) -> list[dict]:
        """Executed RDMA writes, in order, decoded against the regions."""
        out = (ctypes.c_uint64 * 8)()
        records = []
        for index in range(int(self.lib.fake_verbs_write_count())):
            assert self.lib.fake_verbs_write(index, out) == 0
            address, peer_arg, length, device, remote_device, flags = (
                int(v) for v in out[:6]
            )
            dest = next(
                rank
                for rank, region in enumerate(self.regions)
                if 0 <= address - region.ctypes.data < self.layout.total_bytes
            )
            offset = address - self.regions[dest].ctypes.data
            assert peer_arg == dest
            if offset >= self.layout.flag_off:
                index_in_flags, rem = divmod(
                    offset - self.layout.flag_off, self.layout.flag_stride
                )
                assert rem == 0 and length == 4
                slot_index, rail = divmod(index_in_flags, self.rails)
                src, slot = divmod(slot_index, self.layout.slots)
                kind, where = "flag", rail
            else:
                slot_index, where = divmod(offset - self.layout.recv_off, SLOT_BYTES)
                src, slot = divmod(slot_index, self.layout.slots)
                kind = "data"
            records.append(
                {
                    "src": src,
                    "dest": dest,
                    "slot": slot,
                    "kind": kind,
                    "where": where,
                    "length": length,
                    "device": device,
                    "remote_device": remote_device,
                    "signaled": bool(flags & 2),
                    "inline": bool(flags & 8),
                }
            )
        return records


def _payloads(world: int, nbytes: int, seed: int) -> list[np.ndarray]:
    return [
        np.random.default_rng(1000 * seed + rank).integers(
            0, 256, size=nbytes, dtype=np.uint8
        )
        for rank in range(world)
    ]


def _expected_writes(
    fabric: _Fabric, src: int, dest: int, common: int, window: int, rails: int
):
    """The work requests one op posts from ``src`` to ``dest``, in posting order."""
    packs = common // PACK_BYTES
    expected, offset = [], 0
    for rail in range(rails):
        local, remote = fabric.routes[src][dest][rail]
        stripe = (packs // rails + (1 if rail < packs % rails else 0)) * PACK_BYTES
        if stripe:
            expected.append(("data", offset, stripe, local, remote, False, False))
        if window and rail == 0:
            expected.append(("data", common, window, local, remote, False, False))
        expected.append(("flag", rail, 4, local, remote, True, True))
        offset += stripe
    return expected


TOPOLOGIES = [
    pytest.param(2, 1, _index_routes, id="world2-1rail"),
    pytest.param(2, 2, _index_routes, id="world2-2rails"),
    pytest.param(4, 2, _index_routes, id="world4-2rails"),
    pytest.param(4, 2, _crossed_routes, id="world4-crossed"),
    pytest.param(3, 2, _ring_routes, id="world3-ring-4devices"),
    pytest.param(16, 2, _index_routes, id="world16-2rails"),
]
GEOMETRIES = [
    pytest.param(0, 3, id="window-only"),
    pytest.param(5, 0, id="common-only"),
    pytest.param(5, 3, id="common-odd-and-window"),
    pytest.param(8, 1, id="common-even-and-window"),
    pytest.param(1, 7, id="common-one-pack-and-window"),
]


@pytest.mark.parametrize("world,rails,routes", TOPOLOGIES)
@pytest.mark.parametrize("common_packs,window_packs", GEOMETRIES)
@pytest.mark.parametrize("single_rail", [False, True], ids=["all-rails", "single-rail"])
def test_windowed_op_delivers_the_common_part_then_each_peers_window(
    fake, world, rails, routes, common_packs, window_packs, single_rail
):
    common, window = common_packs * PACK_BYTES, window_packs * PACK_BYTES
    used_rails = 1 if single_rail else rails
    with _Fabric(fake, world, rails=rails, routes=routes) as fabric:
        assert all(rt.supports_windows for rt in fabric.runtimes)
        assert all(rt.windowed_capacity(common, window) for rt in fabric.runtimes)
        # Flags are one word per rail, not per opened device.
        assert {h["hca_count"] for h in fabric.handles} == {rails}
        # Two plain rounds first, so the flags of this op's slot hold an older sequence.
        older = fabric.run(64, _payloads(world, 64, seed=1), rails)
        fabric.run(64, _payloads(world, 64, seed=1), rails)
        seq = fabric.next_seq()
        assert seq == older + 2
        for rank in range(world):
            for src in range(world):
                fabric.recv(rank, src, seq)[:] = SENTINEL
        stats_before = [rt._proxy.stats() for rt in fabric.runtimes]
        fake.fake_verbs_reset_log()

        payloads = _payloads(world, common + world * window, seed=2)
        word = _word(common_packs, window_packs, single_rail=single_rail)
        assert fabric.run(word, payloads, used_rails) == seq

        for rank in range(world):
            for src in range(world):
                got = fabric.recv(rank, src, seq)
                if src == rank:
                    assert (got == SENTINEL).all()
                    continue
                sent = payloads[src]
                assert (got[:common] == sent[:common]).all()
                mine = sent[common + rank * window : common + (rank + 1) * window]
                assert (got[common : common + window] == mine).all()
                assert (got[common + window :] == SENTINEL).all()
                for rail in range(rails):
                    # A rail the op did not use keeps the flag of the slot's last op.
                    expected = seq if rail < used_rails else older
                    assert fabric.flag(rank, src, seq, rail) == expected

        writes = fabric.writes()
        assert fake.fake_verbs_violation_count() == 0
        for src in range(world):
            for dest in range(world):
                if dest == src:
                    continue
                got = [
                    (
                        w["kind"],
                        w["where"],
                        w["length"],
                        w["device"],
                        w["remote_device"],
                        w["signaled"],
                        w["inline"],
                    )
                    for w in writes
                    if w["src"] == src and w["dest"] == dest
                ]
                assert got == _expected_writes(
                    fabric, src, dest, common, window, used_rails
                )
        assert all(w["slot"] == seq & 1 for w in writes)
        # The first rail's chain is the longest: its stripe, the window, its flag.
        assert fake.fake_verbs_queue_high_water() == 1 + bool(common) + bool(window)
        for rank, rt in enumerate(fabric.runtimes):
            posted = [0] * len(rt.hca_names)
            for w in writes:
                if w["src"] == rank and w["kind"] == "data":
                    posted[w["device"]] += w["length"]
            before = stats_before[rank]["bytes_posted_per_hca"]
            after = rt._proxy.stats()["bytes_posted_per_hca"]
            assert [a - b for a, b in zip(after, before, strict=True)] == posted
            assert sum(posted) == (world - 1) * (common + window)


@pytest.mark.parametrize("world,rails,routes", TOPOLOGIES)
@pytest.mark.parametrize("nbytes", [16, 48, 80, 4096, SLOT_BYTES])
def test_plain_byte_count_op_is_striped_across_every_rail(
    fake, world, rails, routes, nbytes
):
    with _Fabric(fake, world, rails=rails, routes=routes) as fabric:
        fabric.run(32, _payloads(world, 32, seed=3), rails)
        seq = fabric.next_seq()
        for rank in range(world):
            for src in range(world):
                fabric.recv(rank, src, seq)[:] = SENTINEL
        fake.fake_verbs_reset_log()
        payloads = _payloads(world, nbytes, seed=4)
        fabric.run(nbytes, payloads, rails)
        for rank in range(world):
            for src in range(world):
                got = fabric.recv(rank, src, seq)
                if src == rank:
                    assert (got == SENTINEL).all()
                else:
                    assert (got[:nbytes] == payloads[src]).all()
                    assert (got[nbytes:] == SENTINEL).all()
        writes = fabric.writes()
        for src in range(world):
            for dest in range(world):
                if dest == src:
                    continue
                got = [
                    (
                        w["kind"],
                        w["where"],
                        w["length"],
                        w["device"],
                        w["remote_device"],
                        w["signaled"],
                        w["inline"],
                    )
                    for w in writes
                    if w["src"] == src and w["dest"] == dest
                ]
                assert got == _expected_writes(fabric, src, dest, nbytes, 0, rails)
        assert fake.fake_verbs_violation_count() == 0
        assert fake.fake_verbs_queue_high_water() <= 2


@pytest.mark.parametrize(
    "word,text",
    [
        (_proxy.WINDOWED_FLAG, "invalid RoCE windowed op"),  # carries nothing
        # world * window is one pack more than the slot holds
        (_word(1, SLOT_BYTES // PACK_BYTES // 4), "invalid RoCE windowed op"),
        (_word(SLOT_BYTES // PACK_BYTES + 1, 0), "invalid RoCE windowed op"),
        (0, "positive multiple of 16"),
        (24, "positive multiple of 16"),
    ],
)
def test_proxy_stops_on_an_op_the_slot_cannot_hold(fake, word, text):
    with _Fabric(fake, 4) as fabric:
        rt = fabric.runtimes[2]
        assert not (
            word & _proxy.WINDOWED_FLAG
            and rt.windowed_capacity(
                (word & 0xFFFF) * PACK_BYTES, (word >> 16 & 0x3FFF) * PACK_BYTES
            )
        )
        seq = fabric.next_seq()
        fabric.publish(2, seq, word)
        fabric.ring(2, seq)
        deadline = time.monotonic() + WAIT_SECONDS
        while not rt._proxy.failed():
            assert time.monotonic() < deadline
            time.sleep(0.0005)
        assert text in rt._proxy.error()
        # Nothing was posted for the refused op, and the runtime reports it.
        assert fake.fake_verbs_violation_count() == 0
        assert all(w["src"] != 2 for w in fabric.writes())
        with pytest.raises(RuntimeError, match="RoCE proxy failed"):
            rt.check_health()


@pytest.mark.parametrize("forgery", ["address", "rkey"])
def test_stand_in_refuses_what_a_nic_would(fake, forgery):
    """The stand-in fails closed: a wrong remote address or key stops the proxy.

    Rank 0 connects with a forged record for rank 1: its region moved to just before
    its own end, or the keys of its two devices swapped (what indexing the per-rail key
    table by device would produce on crossed links).
    """

    def forge(rank, blobs):
        if rank == 0:
            record = bytearray(blobs[1])
            if forgery == "address":
                total = _proxy.Layout(2, SLOT_BYTES).total_bytes
                address = int.from_bytes(record[:8], "little") + total - PACK_BYTES
                record[:8] = address.to_bytes(8, "little")
            else:
                record[8:12], record[12:16] = record[12:16], record[8:12]
            blobs[1] = bytes(record)
        return blobs

    with _Fabric(fake, 2, forge=forge) as fabric:
        proxy = fabric.runtimes[0]._proxy
        seq = fabric.next_seq()
        fabric.send(0, seq)[:64] = 7
        fabric.publish(0, seq, 64)
        fabric.ring(0, seq)
        deadline = time.monotonic() + WAIT_SECONDS
        while not proxy.failed():
            assert time.monotonic() < deadline
            time.sleep(0.0005)
        assert "RDMA write to rank 1 failed: remote access error" in proxy.error()
        assert fake.fake_verbs_violation_count() >= 1
        assert b"outside rkey" in fake.fake_verbs_last_violation()
        assert (fabric.recv(1, 0, seq) == 0).all()


def test_restarted_proxy_replays_missed_ops_with_their_own_words(fake):
    """Two doorbells ring while one rank's proxy is stopped: a windowed op, then a plain one.

    The doorbell holds only the newest sequence, so the catch-up path must take each
    missed op's word from its slot, in order.
    """
    world, common, window = 4, 2 * PACK_BYTES, 3 * PACK_BYTES
    with _Fabric(fake, world) as fabric:
        fabric.run(32, _payloads(world, 32, seed=5), 2)
        slow = 1
        fabric.runtimes[slow]._proxy.stop()
        first = fabric.next_seq()
        second = first + 1
        windowed = _payloads(world, common + world * window, seed=6)
        plain = _payloads(world, 5 * PACK_BYTES, seed=7)
        for rank in range(world):
            for src in range(world):
                fabric.recv(rank, src, first)[:] = SENTINEL
                fabric.recv(rank, src, second)[:] = SENTINEL
        word = _word(common // PACK_BYTES, window // PACK_BYTES)
        for rank in range(world):
            fabric.send(rank, first)[: len(windowed[rank])] = windowed[rank]
            fabric.publish(rank, first, word)
        for rank in range(world):
            fabric.ring(rank, first)
        # The stopped rank completes on its peers' payloads alone and moves on.
        fabric.wait(first, 2, ranks=[slow])
        fabric.send(slow, second)[: len(plain[slow])] = plain[slow]
        fabric.publish(slow, second, len(plain[slow]))
        fabric.ring(slow, second)
        assert fabric.flag(0, slow, first, 0) != first
        fabric.runtimes[slow]._proxy.start()
        fabric.wait(first, 2)
        for rank in range(world):
            if rank != slow:
                fabric.send(rank, second)[: len(plain[rank])] = plain[rank]
                fabric.publish(rank, second, len(plain[rank]))
                fabric.ring(rank, second)
        fabric.wait(second, 2)
        fabric.finish(second)
        for rank in range(world):
            for src in range(world):
                if src == rank:
                    continue
                got = fabric.recv(rank, src, first)
                assert (got[:common] == windowed[src][:common]).all()
                mine = windowed[src][common + rank * window :][:window]
                assert (got[common : common + window] == mine).all()
                assert (got[common + window :] == SENTINEL).all()
                got = fabric.recv(rank, src, second)
                assert (got[: len(plain[src])] == plain[src]).all()
                assert (got[len(plain[src]) :] == SENTINEL).all()
        assert fake.fake_verbs_violation_count() == 0


def test_many_rounds_never_fill_a_send_queue(fake):
    """Windowed and plain rounds alternate; the unsignaled requests must keep draining."""
    world = 4
    with _Fabric(fake, world) as fabric:
        words = [
            (_word(5, 3), 2, 5 * PACK_BYTES + world * 3 * PACK_BYTES),
            (48, 2, 48),
            (_word(0, 6, single_rail=True), 1, world * 6 * PACK_BYTES),
            (_word(7, 0, single_rail=True), 1, 7 * PACK_BYTES),
        ]
        for round_index in range(400):
            word, rails, nbytes = words[round_index % len(words)]
            fabric.run(word, _payloads(world, nbytes, seed=round_index), rails)
        stats = [rt._proxy.stats() for rt in fabric.runtimes]
        assert all(s["ops_posted"] == 400 and s["last_seq"] == 400 for s in stats)
        assert fake.fake_verbs_violation_count() == 0
        assert fake.fake_verbs_queue_high_water() == 3


# ---- an integrator's two-round collective on windowed ops ----------------------------


@pytest.mark.parametrize("world,rails,routes", TOPOLOGIES)
@pytest.mark.parametrize("rows,owner_packs", [(1, 1), (6, 2), (9, 3)])
@pytest.mark.parametrize("single_rail", [True, False], ids=["single-rail", "all-rails"])
def test_two_shot_all_reduce_on_windowed_ops(
    fake, world, rails, routes, rows, owner_packs, single_rail
):
    """Reduce-scatter then all-gather of ``[rows, N]`` 16-bit values, as an integrator runs it.

    Index for index the staging, reduction and gather loops of vLLM's
    ``roce_two_shot_all_reduce_kernel`` (ianlevesque/vllm 019c1c6ab7,
    ``vllm/models/kimi_k3/nvidia/ops/sm121/roce_fused.cuh``), with integer payloads so
    the sum is exact: round 1 sends peer ``p`` only the columns ``p`` owns as window
    ``p``; each owner sums its columns over the ranks; round 2 gathers the reduced
    shards as the common part.  That kernel sends rounds of up to 192 packs per peer
    on one rail; both encodings are legal at any size and both run here.
    """
    row_packs = world * owner_packs
    window_packs = rows * owner_packs
    window = window_packs * PACK_BYTES
    columns = row_packs * 8
    rng = np.random.default_rng(world * 100 + rows)
    inputs = [
        rng.integers(-1000, 1000, size=(rows, columns), dtype=np.int16)
        for _ in range(world)
    ]
    used_rails = 1 if single_rail else rails
    with _Fabric(fake, world, rails=rails, routes=routes) as fabric:
        assert all(rt.windowed_capacity(0, window) for rt in fabric.runtimes)
        assert all(rt.windowed_capacity(window, 0) for rt in fabric.runtimes)
        seq1 = fabric.next_seq()
        seq2 = seq1 + 1
        packs = [x.reshape(rows * row_packs, 8) for x in inputs]

        # Round 1 (reduce-scatter).
        for rank in range(world):
            send1 = fabric.send(rank, seq1).view(np.int16)
            for i in range(rows * row_packs):
                m, c = divmod(i, row_packs)
                p, w = divmod(c, owner_packs)
                if p != rank:
                    at = (p * window + (m * owner_packs + w) * PACK_BYTES) // 2
                    send1[at : at + 8] = packs[rank][i]
            fabric.publish(rank, seq1, _word(0, window_packs, single_rail=single_rail))
        for rank in range(world):
            fabric.ring(rank, seq1)
        fabric.wait(seq1, used_rails)

        # Each owner reduces its columns in rank order, into the next send slot.
        for rank in range(world):
            send2 = fabric.send(rank, seq2).view(np.int16)
            for j in range(window_packs):
                m, w = divmod(j, owner_packs)
                acc = np.zeros(8, dtype=np.int32)
                for src in range(world):
                    if src == rank:
                        acc += packs[rank][m * row_packs + rank * owner_packs + w]
                    else:
                        peer = fabric.recv(rank, src, seq1).view(np.int16)
                        acc += peer[j * 8 : j * 8 + 8]
                send2[j * 8 : j * 8 + 8] = acc.astype(np.int16)
            fabric.publish(rank, seq2, _word(window_packs, 0, single_rail=single_rail))

        # Round 2 (all-gather of the reduced shards).
        for rank in range(world):
            fabric.ring(rank, seq2)
        fabric.wait(seq2, used_rails)
        expected = np.sum(np.stack(inputs).astype(np.int32), axis=0).astype(np.int16)
        for rank in range(world):
            out = np.empty((rows * row_packs, 8), dtype=np.int16)
            for i in range(rows * row_packs):
                m, c = divmod(i, row_packs)
                p, w = divmod(c, owner_packs)
                offset = (m * owner_packs + w) * 8
                source = (
                    fabric.send(rank, seq2) if p == rank else fabric.recv(rank, p, seq2)
                ).view(np.int16)
                out[i] = source[offset : offset + 8]
            assert (out.reshape(rows, columns) == expected).all(), rank
        fabric.finish(seq2)
        assert fake.fake_verbs_violation_count() == 0
        # The runtime's own protocol continues on the next sequence.
        assert fabric.run(16, _payloads(world, 16, seed=9), rails) == seq2 + 1
