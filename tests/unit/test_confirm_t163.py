"""T163: compile cache, warm-up, batched per-person checks and stage timings of the confirm service (scripts/modal_vjlm_confirm.py).
No GPU, no vLLM, no Modal call: the engine, the model and the vocabulary are fakes."""
import importlib.util
import pathlib
import threading
import types

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_vjlm_confirm.py"
LETTER_IDS = [3, 4, 5]


def fresh_module(monkeypatch, **env):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    for k in ("LV_ATTRIB_BATCH", "LV_ATTRIB_BATCHED"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t163", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mv(monkeypatch):
    return fresh_module(monkeypatch)


# ------------------------------------------------------------------------------------------------ 1. compile cache
@pytest.mark.parametrize("gpu, tag", [("A10", "a10"), ("L40S", "l40s"), ("A100-40GB", "a100-40"), ("T4", "t4"), ("H100 80GB", "h100-80gb")])
def test_cache_paths_per_gpu_tag(mv, gpu, tag):
    env = mv.compile_cache_env(gpu)
    base = f"/vol/cache/vllm/{tag}"
    assert mv.cache_tag(gpu) == tag and mv.compile_cache_base(gpu) == base
    assert env == {"VLLM_CACHE_ROOT": base, "TORCHINDUCTOR_CACHE_DIR": f"{base}/inductor", "TRITON_CACHE_DIR": f"{base}/triton"}


def test_cache_folders_of_two_gpus_do_not_overlap(mv):
    a, b = (set(mv.compile_cache_env(g).values()) for g in ("A10", "L40S"))
    assert not a & b and all(p.startswith("/vol/cache/vllm/") for p in a | b)
    assert mv.compile_cache_base("A10", root="/mnt/x") == "/mnt/x/cache/vllm/a10"


def test_cache_tag_rejects_an_empty_name(mv):
    with pytest.raises(ValueError):
        mv.cache_tag("  ")


def test_cache_state_and_growth(mv, tmp_path):
    base = tmp_path / "vllm" / "a10"
    assert mv.cache_state(base) == (0, 0)                     # not created yet
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "k1.cubin").write_bytes(b"x" * 10)
    first = mv.cache_state(base)
    assert first == (1, 10) and not mv.cache_grew(first, mv.cache_state(base))      # nothing written: no commit
    (base / "inductor").mkdir()
    (base / "inductor" / "g.py").write_bytes(b"y" * 5)
    second = mv.cache_state(base)
    assert second == (2, 15) and mv.cache_grew(first, second)


# ------------------------------------------------------------------------------------------------ 2. warm-up
def test_warm_up_runs_one_confirm_and_one_check_per_count(mv):
    calls = []
    out = mv.warm_up(lambda: calls.append("confirm"), lambda k: calls.append(("check", k)), log=lambda s: None)
    assert calls == ["confirm", ("check", 1), ("check", 4)]
    assert out["errors"] == [] and set(out["check_s"]) == {1, 4} and out["confirm_s"] >= 0


def test_warm_up_without_checks_and_with_a_failing_step(mv):
    logged, calls = [], []

    def bad(k):
        calls.append(k)
        raise RuntimeError("boom")
    out = mv.warm_up(lambda: None, bad, log=logged.append)
    assert calls == [1, 4] and len(out["errors"]) == 2 and "boom" in out["errors"][0] and out["check_s"] == {1: None, 4: None}
    assert any("FAILED" in line for line in logged)
    assert mv.warm_up(lambda: None, None, log=lambda s: None)["check_s"] == {}


def test_synthetic_window_has_eight_decodable_frames(mv):
    import cv2
    import numpy as np
    jpegs, times = mv.synthetic_window(8, (640, 360), 3.5)
    assert len(jpegs) == len(times) == 8 and times[0] == 0.0 and times[-1] == pytest.approx(3.5)
    assert cv2.imdecode(np.frombuffer(jpegs[3], np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)


# ------------------------------------------------------------------------------------------------ 3. batched checks
class _Lp:
    def __init__(self, logprob):
        self.logprob = logprob


def _out(row):
    """A vLLM request output whose first generated position holds the log-probs of A, B, C = `row` (None for C: absent)."""
    top = {tid: _Lp(lp) for tid, lp in zip(LETTER_IDS, row, strict=True) if lp is not None}
    return types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])])


class FakeLlm:
    """`generate` answers request k of a call with the k-th row of `table` (the rows are used in order, over all calls)."""

    def __init__(self, table):
        self.table, self.calls, self.requests = list(table), [], []

    def generate(self, requests, sampling, use_tqdm=True):
        k = sum(self.calls)
        self.calls.append(len(requests))
        self.requests += requests
        return [_out(self.table[k + i]) for i in range(len(requests))]


class FakeProc:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "|".join(c["type"] for c in messages[0]["content"])


ROWS = [[0.0, -5.0, -5.0], [-5.0, 0.0, -5.0], [-1.0, -1.0, -1.0], [-9.0, -9.0, 0.0]]


def _engine(llm):
    return llm, object(), LETTER_IDS, FakeProc(), 0.0


def test_scores_map_back_to_people_by_position(mv):
    res, missing = mv.scores_from_outputs(["P3", "P1", "P2", "P4"], [_out(r) for r in ROWS], LETTER_IDS)
    assert list(res) == ["P3", "P1", "P2", "P4"] and missing == 0
    for name, row in zip(["P3", "P1", "P2", "P4"], ROWS, strict=True):
        assert res[name] == pytest.approx(mv.p_yes_from_logprobs(row))
    # P2 equal letters: P(C) = 1/3 < 0.5, P(A | A or B) = 1/2; P4: P(C) ~ 1 >= 0.5, abstains with 0.0
    assert res["P3"] > 0.98 and res["P1"] < 0.01 and res["P2"] == pytest.approx(1 / 2) and res["P4"] == 0.0


def test_scores_count_missing_letters_and_reject_a_wrong_count(mv):
    res, missing = mv.scores_from_outputs(["P1", "P2"], [_out([0.0, -1.0, None]), _out([0.0, -1.0, -1.0])], LETTER_IDS)
    assert missing == 1 and set(res) == {"P1", "P2"}
    with pytest.raises(RuntimeError, match="3 outputs for 2 requests"):
        mv.scores_from_outputs(["P1", "P2"], [_out(ROWS[0])] * 3, LETTER_IDS)


def test_all_people_of_a_call_go_to_the_engine_in_one_generate(mv):
    jpegs, times = mv.synthetic_window(8, (640, 360), 3.5)
    tracks = mv.selftest_people(4)
    llm = FakeLlm(ROWS)
    att = mv.BacVllmAttrib(engine=_engine(llm))
    people = {k: tracks[k] for k in ("P3", "P1", "P4", "P2")}          # the order of the dict is the order of the answers
    got = att(jpegs, times, people, [640, 360], "is moving")
    assert llm.calls == [4] and len(llm.requests) == 4
    assert list(got) == ["P3", "P1", "P4", "P2"]
    for name, row in zip(people, ROWS, strict=True):
        assert got[name] == pytest.approx(mv.p_yes_from_logprobs(row))
    assert all(len(r["multi_modal_data"]["image"]) == 8 for r in llm.requests)


def test_the_flag_is_off_by_default_and_read_from_the_environment(monkeypatch):
    assert fresh_module(monkeypatch).ATTRIB_BATCHED is False
    assert fresh_module(monkeypatch, LV_ATTRIB_BATCH="0").ATTRIB_BATCHED is False
    assert fresh_module(monkeypatch, LV_ATTRIB_BATCH="1").ATTRIB_BATCHED is True
    assert fresh_module(monkeypatch, LV_ATTRIB_BATCHED="1").ATTRIB_BATCHED is True             # the T106 name
    assert fresh_module(monkeypatch, LV_ATTRIB_BATCH="0", LV_ATTRIB_BATCHED="1").ATTRIB_BATCHED is False   # the new name wins


def test_the_flag_rejects_other_values(mv):
    assert mv.attrib_batch({}) is False and mv.attrib_batch({"LV_ATTRIB_BATCH": ""}) is False
    with pytest.raises(ValueError, match="LV_ATTRIB_BATCH"):
        mv.attrib_batch({"LV_ATTRIB_BATCH": "yes"})


def test_parity_compares_one_call_per_person_with_one_call_for_all(mv):
    single = {"P1": 0.10, "P2": 0.79, "P3": 0.95}
    batched = {"P1": 0.11, "P2": 0.81, "P3": 0.95}        # P2 crosses 0.8
    seen = []

    def score(jp, tm, grp, size, phrase):
        seen.append(sorted(grp))
        return {n: (batched if len(grp) > 1 else single)[n] for n in grp}
    tracks = {"P1": [[0, 1, 1, 2, 2]], "P2": [[0, 1, 1, 2, 2]], "P3": [[0, 1, 1, 2, 2]]}
    r = mv.attrib_parity(score, [b"x"], [0.0], tracks, [640, 360], "is moving")
    assert seen == [["P1"], ["P2"], ["P3"], ["P1", "P2", "P3"]]
    assert r["max_abs_p_yes_diff"] == pytest.approx(0.02) and r["decision_flips"] == 1 and r["flipped"] == ["P2"]
    m = mv.merge_parity([r, r])
    assert m == {"max_abs_p_yes_diff": r["max_abs_p_yes_diff"], "decision_flips": 2, "comparisons": 6, "runs": 2}


def test_parity_rejects_paths_that_answer_for_different_people(mv):
    def score(jp, tm, grp, size, phrase):
        return {n: 0.5 for n in grp} if len(grp) == 1 else {"P1": 0.5}
    with pytest.raises(RuntimeError, match="different people"):
        mv.attrib_parity(score, [b"x"], [0.0], {"P1": [[0]], "P2": [[0]]}, None, "x")


# ------------------------------------------------------------------------------------------------ 4. stage timings
class Vp:
    @staticmethod
    def sync(device):
        pass

    @staticmethod
    def finite_scores(s):
        return True

    @staticmethod
    def softmax_scores(s):
        return [0.25, 0.75]


class Lease:
    def renew(self, session=None):
        pass


class Model:
    def load_video(self, path, start_sec, end_sec):
        return "video", "frame_times"

    def encode_video(self, video, ft):
        return "evidence"


def _confirm(mv, monkeypatch, **kw):
    monkeypatch.setattr(mv, "shared_scores", lambda m, ev, qs: [[0.1, 0.2] for _ in qs])
    monkeypatch.setattr(mv, "STAGE_TIMES", mv.StageTimes())
    jpegs, times = mv.synthetic_window(8, (640, 360), 3.5)
    return mv.confirm_clip(Vp, Model(), Lease(), threading.Lock(), jpegs, times, ["q1", "q2"], None, **kw)


def test_the_confirm_reply_has_every_stage_key(mv, monkeypatch):
    assert mv.STAGE_KEYS == ("decode_sec", "resize_sec", "encoder_sec", "lm_score_sec", "sam_step_sec", "person_check_sec")
    out = _confirm(mv, monkeypatch, path="direct", prefill="shared")
    assert all(k in out for k in mv.STAGE_KEYS)
    assert out["decode_sec"] > 0 and out["resize_sec"] > 0 and out["lm_score_sec"] == out["score_sec"] >= 0
    assert out["decode_sec"] + out["resize_sec"] == pytest.approx(out["prep_sec"], rel=0.2, abs=0.05)
    assert out["sam_step_sec"] is None and out["person_check_sec"] is None       # nothing ran yet
    s = mv.STAGE_TIMES.summary()
    assert s["decode"]["n"] == s["resize"]["n"] == s["lm_score"]["n"] == 1 and s["sam_step"] == {"n": 0, "p50": None, "p95": None}


def test_the_mp4_evidence_path_has_the_keys_too(mv, monkeypatch):
    monkeypatch.setattr(mv, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    out = _confirm(mv, monkeypatch, path="mp4", prefill="shared")
    assert all(k in out for k in mv.STAGE_KEYS) and out["resize_sec"] is None and out["decode_sec"] is None   # `load_sec` has both here
    assert out["load_sec"] is not None


def test_sam_step_and_person_check_seconds_are_recorded_and_reported(mv, monkeypatch):
    st = mv.StageTimes()
    monkeypatch.setattr(mv, "STAGE_TIMES", st)

    class Stepper:
        @mv.timed_stage("sam_step")
        def step(self, x):
            return x * 2

        @mv.timed_stage("person_check")
        def check(self):
            raise RuntimeError("busy")
    s = Stepper()
    assert s.step(3) == 6 and s.step.__name__ == "step"
    with pytest.raises(RuntimeError):
        s.check()                                     # a failing check is timed too
    out = mv.stage_report({"score_sec": 0.5, "decode_sec": 0.1, "encoder_sec": 0.2})
    assert out["sam_step_sec"] == st.last("sam_step") >= 0 and out["person_check_sec"] == st.last("person_check") >= 0
    assert out["lm_score_sec"] == 0.5 and out["resize_sec"] is None


def test_stage_summary_is_p50_p95(mv):
    st = mv.StageTimes(keep=4)
    for x in (1.0, 2.0, 3.0, 4.0, 5.0):
        st.record("encoder", x)
    st.record("encoder", None)                         # no sample
    assert st.summary()["encoder"] == {"n": 4, "p50": 3.5, "p95": pytest.approx(4.85)}     # the newest 4: 2, 3, 4, 5
    st.clear()
    assert st.summary()["encoder"]["n"] == 0
    with pytest.raises(KeyError):
        st.record("nap", 1.0)
