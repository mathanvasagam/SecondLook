"""T268 (I3, C6): CUDA stream priorities for the per-frame models of the main process (LV_STREAM_PRIO, default off) and the
`stream_bench` entry point of scripts/modal_live.py. No GPU: the stream objects are fakes; one test uses real CUDA streams when present."""
import contextlib
import importlib.util
import os
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import modal_live as L
from secondlook.watch import track as T


def _load(name: str):
    old = os.environ.get("LV_MODAL_GPU_OK")
    os.environ["LV_MODAL_GPU_OK"] = "1"
    try:
        spec = importlib.util.spec_from_file_location(f"{name}_t268", SCRIPTS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{name}_t268"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if old is None:
            os.environ.pop("LV_MODAL_GPU_OK", None)
        else:
            os.environ["LV_MODAL_GPU_OK"] = old


VT = _load("modal_vjepa_trt")
MV = _load("modal_vjlm_confirm")


# ---- the switch and the priority order

@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), ("off", False), ("False", False), ("no", False),
                                      ("1", True), ("on", True), ("yes", True), (" TRUE ", True)])
def test_switch_values(value, on):
    env = {} if value is None else {T.STREAM_PRIO_ENV: value}
    assert T.stream_prio_on(env) is on


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv(T.STREAM_PRIO_ENV, raising=False)
    assert T.stream_prio_on() is False
    assert T.make_stream("tracker") is None


@pytest.mark.parametrize("rng,enc,trk,sam", [((0, -5), -5, -4, 0), ((0, -2), -2, -1, 0), ((0, -1), -1, -1, 0), ((0, 0), 0, 0, 0)])
def test_priority_order(rng, enc, trk, sam):
    got = {r: T.stream_priority(r, rng) for r in T.STREAM_ROLES}
    assert got == {"encoder": enc, "tracker": trk, "sam": sam}
    assert got["encoder"] <= got["tracker"] <= got["sam"]       # lower number = higher priority: encoder > tracker > SAM


def test_unknown_role():
    with pytest.raises(ValueError):
        T.stream_priority("vlm", (0, -5))


class FakeStream:
    def __init__(self, priority=0):
        self.priority = priority
        self.waits: list = []

    def wait_stream(self, other):
        self.waits.append(other)

    @staticmethod
    def priority_range():
        return (0, -5)


def fake_torch(log):
    cur = FakeStream()

    @contextlib.contextmanager
    def stream_ctx(s):
        log.append(("enter", s))
        yield
        log.append(("exit", s))

    class Tensor:
        def __init__(self):
            self.recorded = []

        def record_stream(self, s):
            self.recorded.append(s)

    cuda = types.SimpleNamespace(Stream=FakeStream, stream=stream_ctx, current_stream=lambda: cur)
    return types.SimpleNamespace(cuda=cuda, Tensor=Tensor), cur


def test_make_stream_priorities():
    torch, _ = fake_torch([])
    assert T.make_stream("encoder", True, torch).priority == -5
    assert T.make_stream("tracker", True, torch).priority == -4
    assert T.make_stream("sam", True, torch).priority == 0
    assert T.make_stream("sam", False, torch) is None


def test_on_stream():
    log = []
    torch, _ = fake_torch(log)
    with T.on_stream(None, torch):
        pass
    assert log == []
    s = FakeStream(-4)
    with T.on_stream(s, torch):
        log.append("work")
    assert log == [("enter", s), "work", ("exit", s)]


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA device")
def test_real_streams_priorities():
    import torch
    low, high = torch.cuda.Stream.priority_range()
    s = {r: T.make_stream(r, True) for r in T.STREAM_ROLES}
    assert s["encoder"].priority == high and s["sam"].priority == low
    assert s["encoder"].priority <= s["tracker"].priority <= s["sam"].priority
    x = torch.arange(10, device="cuda", dtype=torch.float32)
    with T.on_stream(s["tracker"]):
        y = (x * 2).cpu()
    assert y.tolist() == [2.0 * i for i in range(10)]


# ---- the tracker

class FakeBoxes:
    def __init__(self):
        arr = np.array([[1.0, 2.0, 3.0, 4.0]])
        self.xyxy, self.conf, self.id = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: arr)), \
            types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([0.9]))), \
            types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([7])))

    def __len__(self):
        return 1


def test_tracker_update_runs_on_its_stream(monkeypatch):
    log = []

    @contextlib.contextmanager
    def ctx(stream):
        log.append(("enter", stream))
        yield
        log.append(("exit", stream))

    class Model:
        predictor = types.SimpleNamespace(trackers=[])

        def track(self, frame, **kw):
            log.append("track")
            return [types.SimpleNamespace(boxes=FakeBoxes())]

    monkeypatch.setattr(T, "on_stream", ctx)
    tr = T.PersonTracker.__new__(T.PersonTracker)
    tr.model, tr.conf, tr.forget_s, tr.first, tr.track_kw = Model(), 0.25, None, True, {}
    tr.recent = __import__("collections").defaultdict(list)
    tr.stream = "S"
    out = tr.update(0.0, None)
    assert out == [{"id": 7, "box": [1.0, 2.0, 3.0, 4.0], "conf": 0.9}]
    assert log == [("enter", "S"), "track", ("exit", "S")]
    del tr.stream                       # an object made before T268 (no attribute): the current stream
    log.clear()
    tr.update(0.1, None)
    assert log[0] == ("enter", None)


# ---- the encoder

def test_run_on_stream_orders_both_ways():
    log = []
    torch, cur = fake_torch(log)
    s = FakeStream(-5)
    t = torch.Tensor()
    out = VT.run_on_stream(torch, s, lambda: (log.append("engine"), t)[1])
    assert out is t
    assert s.waits == [cur] and cur.waits == [s]                # the stream waits for the input, the caller for the output
    assert log == [("enter", s), "engine", ("exit", s)]
    assert t.recorded == [cur]


def test_encoder_stream_switch():
    assert VT.encoder_stream({}) is None
    torch, _ = fake_torch([])
    assert VT.encoder_stream({T.STREAM_PRIO_ENV: "1"}, torch).priority == -5


class FakeX:
    def __init__(self, tag):
        self.tag = tag

    def to(self, *a):
        return FakeX(self.tag + [a[-1]])

    def contiguous(self):
        return self


def _encoder(stream):
    enc = VT.TrtEncoder.__new__(VT.TrtEncoder)
    enc.engine = lambda x: FakeX(x.tag + ["engine"])
    enc.engine_dtype, enc.dtype, enc.stream = "half", "bf16", stream
    return enc


def test_trt_encoder_off_is_unchanged(monkeypatch):
    monkeypatch.setattr(VT, "run_on_stream", lambda *a: pytest.fail("no stream when the switch is off"))
    enc = _encoder(None)
    out = enc._trt(FakeX([]))
    assert out.tag == ["half", "engine", "bf16"] and enc.last is out


def test_trt_encoder_on_uses_the_stream(monkeypatch):
    calls = []

    def ros(torch, stream, fn):
        calls.append(stream)
        return fn()
    monkeypatch.setattr(VT, "run_on_stream", ros)
    enc = _encoder("HI")
    enc.torch = None
    out = enc._trt(FakeX([]))
    assert calls == ["HI"] and out.tag == ["half", "engine", "bf16"]


# ---- SAM 3

def test_sam_steps_run_on_its_stream():
    log = []

    @contextlib.contextmanager
    def ctx(stream):
        log.append(("enter", stream))
        yield
        log.append(("exit", stream))
    st = MV.Sam3Stepper.__new__(MV.Sam3Stepper)
    st._on_stream, st.stream = ctx, "LOW"
    st._step_group = lambda g, j, seeds=None: (log.append("group"), {"P1": (None, 0.0)})[1]
    st._step = lambda s, j: (log.append("one"), (None, 0.0))[1]
    assert st.step_group({}, b"", None) == {"P1": (None, 0.0)}
    assert st.step({}, b"") == (None, 0.0)
    assert log == [("enter", "LOW"), "group", ("exit", "LOW"), ("enter", "LOW"), "one", ("exit", "LOW")]
    bare = MV.Sam3Stepper.__new__(MV.Sam3Stepper)      # made without __init__ (as other tests do): no stream, no error
    bare._step = lambda s, j: (None, 0.0)
    assert bare.step({}, b"") == (None, 0.0)


# ---- stream_bench

def test_arms_order_and_plan():
    arms = L.stream_bench_arms((1, 4))
    assert [a["key"] for a in arms] == ["1p_off", "1p_on", "4p_off", "4p_on"]
    assert [a["prio"] for a in arms] == [False, True, False, True]
    plan = L.stream_bench_plan((1, 4), 30.0, "s")
    assert plan["dry_run"] is True and plan["gpu"] == "L40S" and plan["arms"] == arms
    assert set(plan["load"]) == {"tracker", "sam", "encoder"}
    with pytest.raises(ValueError):
        L.stream_bench_arms((0,))
    with pytest.raises(ValueError):
        L.stream_bench_arms((1,), ("off", "maybe"))
    assert L.parse_people("1, 4") == (1, 4)


def test_entrypoint_has_dry_run():
    src = (SCRIPTS / "modal_live.py").read_text()
    assert "def stream_bench(people: str" in src and "dry_run: bool = False" in src.split("def stream_bench(", 1)[1].split("\n")[0]
    assert "if dry_run:" in src.split("def stream_bench(", 1)[1].split("_arm_checks", 1)[0]     # printed before any check or GPU


def _arm(t50, t95, sam, e50, e95, ident=True):
    return {"tracker": {"step_ms": {"p50": t50, "p95": t95}}, "sam": {"steps_per_s": sam}, "encoder": {"ms": {"p50": e50, "p95": e95}},
            "parity": {"identical": ident}}


def test_verdict_rule():
    off = _arm(10.0, 34.0, 10.0, 60.0, 80.0)
    good = {"1p_off": off, "1p_on": _arm(8.0, 12.0, 9.6, 60.0, 79.0), "4p_off": off, "4p_on": _arm(9.0, 20.0, 9.5, 59.0, 80.0)}
    v = L.stream_verdict(good, (1, 4))
    assert v["1p"]["pass"] and v["4p"]["pass"] and v["adopt"]
    for bad in (_arm(10.0, 12.0, 10.0, 60.0, 80.0),          # p50 not lower
                _arm(8.0, 12.0, 9.4, 60.0, 80.0),            # SAM more than 5% slower
                _arm(8.0, 12.0, 10.0, 61.0, 80.0),           # encoder p50 higher
                _arm(8.0, 12.0, 10.0, 60.0, 80.0, False)):   # outputs differ
        v = L.stream_verdict({**good, "4p_on": bad}, (1, 4))
        assert v["1p"]["pass"] and not v["4p"]["pass"] and not v["adopt"]
    v = L.stream_verdict({"1p_off": off, "1p_on": {"error": "x"}}, (1,))
    assert not v["1p"]["pass"] and not v["adopt"]


def test_parity_helpers():
    a = [[[0.0, 0.0, 10.0, 10.0]], []]
    assert L.tracker_parity(a, [list(x) for x in a])["identical"]
    assert not L.tracker_parity(a, [[[0.0, 0.0, 10.0, 9.0]], []])["identical"]
    assert not L.tracker_parity(a, [[], []])["identical"]
    s = [({"P1": [0.0, 0.0, 5.0, 5.0]}, "h1"), ({"P1": None}, "h2")]
    assert L.sam_parity(s, list(s))["identical"]
    assert not L.sam_parity(s, [s[0], ({"P1": None}, "h3")])["identical"]
    assert not L.sam_parity(s, [({"P1": [0.0, 0.0, 5.0, 4.0]}, "h1"), s[1]])["identical"]
    m = np.zeros((2, 4, 4), bool)
    m2 = m.copy()
    m2[1, 2, 2] = True
    assert L.mask_digest(m) == L.mask_digest(m.copy()) != L.mask_digest(m2)
    assert L.mask_digest(None) is None
