"""T131: pure helpers of scripts/modal_bac_vllm.py. No GPU, no Modal run, no vLLM."""
import json
import math
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_attrib as A
import modal_bac_vllm as B

IDS = [10, 11, 12]


def test_no_vllm_import_at_load():
    assert "vllm" not in sys.modules


def test_letter_softmax_matches_attrib():
    lps, missing = B.letter_logprobs({10: -0.5, 11: -1.5, 12: -2.5, 99: -0.1}, IDS)
    assert missing == []
    assert B.p_yes_from_logprobs(lps) == pytest.approx(A.p_yes(lps))


def test_missing_letter_is_minus_inf():
    lps, missing = B.letter_logprobs({10: -0.5, 12: -2.0}, IDS)
    assert missing == ["B"] and lps[1] == -math.inf
    # P(C) < 0.5 and B is -inf -> conditional P(A | A or B) = 1.0
    assert B.p_yes_from_logprobs(lps) == pytest.approx(1.0)
    lps, missing = B.letter_logprobs({11: -1.0, 12: -1.0}, IDS)
    assert missing == ["A"] and B.p_yes_from_logprobs(lps) == 0.0
    lps, missing = B.letter_logprobs({}, IDS)
    assert missing == ["A", "B", "C"] and B.p_yes_from_logprobs(lps) == 0.0


def gt(duration=9.0):
    kf = [{"t": float(t), "persons": [{"id": pid, "box": [10, 10, 50, 90]} for pid in (7, 3, 5)]} for t in range(int(duration) + 1)]
    return {"duration": duration, "keyframes": kf, "target": {"person": 5, "start": 5.0, "end": 7.0, "action": "a", "phrase": "p"}}


def test_row_schema_matches_dense_row():
    g = gt()
    ref = A.dense_row("f_1", g, "f", 5, 3, 4.0, 1.6, [0.0, 0.0, 0.0], [[10, 10, 50, 90]] * 8, 100, 100, 0.1, "crop", "bac4b", "p", "")
    lps, missing = [-0.2, -2.0, -math.inf], ["C"]
    row = B.score_row(A.dense_row("f_1", g, "f", 5, 3, 4.0, 1.6, [-0.2, -2.0, -1e9], [[10, 10, 50, 90]] * 8, 100, 100, 0.1, "crop",
                                  "x", "p", ""), lps, missing, "fp8")
    assert set(ref) | {"missing_letters"} == set(row)
    assert row["model"] == "bac4b_vllm_fp8" and row["missing_letters"] == ["C"] and row["logit_c"] is None
    assert row["p_yes"] == pytest.approx(math.exp(-0.2) / (math.exp(-0.2) + math.exp(-2.0)))
    json.dumps(row, allow_nan=False)
    assert B.MODEL_NAMES["none"] == "bac4b_vllm"
    with pytest.raises(ValueError):
        B.check_quant("int4")


def mk(clip, t, person, p, target=False, ov=0.0, scale=A.CROP_SCALE, model="bac4b", view="crop"):
    return {"clip": clip, "t": t, "person": person, "p_yes": p, "is_target": target, "overlap_s": ov, "crop_scale": scale,
            "model": model, "view": view}


def test_compare_matching():
    ref = [mk("c", 4.0, 1, 0.9, True, 3.0), mk("c", 4.0, 2, 0.2), mk("c", 6.0, 1, 0.8, True, 4.0), mk("c", 6.0, 2, 0.1),
           mk("c", 4.0, 1, 0.5, scale=2.2), mk("c", 8.0, 1, 0.5)]
    new = [mk("c", 4.0, "1", 0.8, True, 3.0, model="bac4b_vllm"), mk("c", 4.0, "2", 0.3, model="bac4b_vllm"),
           mk("c", 6.0, "1", 0.7, True, 4.0, model="bac4b_vllm"), mk("c", 6.0, "2", 0.1, model="bac4b_vllm"),
           mk("zz", 4.0, 1, 0.1, model="bac4b_vllm")]
    out = B.compare_rows(ref, new)
    assert out["matched"] == 4 and out["ref_rows"] == 5 and out["new_rows"] == 5
    assert out["mean_abs_diff"] == pytest.approx(0.075) and out["max_abs_diff"] == pytest.approx(0.1)
    assert out["spearman"] == pytest.approx(1.0)
    assert out["auc_ref"] == 1.0 and out["auc_new"] == 1.0


def test_compare_files(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(mk("c", 4.0, 1, 0.9, True, 3.0)) + "\n" + json.dumps(mk("c", 4.0, 2, 0.1)) + "\n")
    b.write_text(json.dumps(mk("c", 4.0, 1, 0.9, True, 3.0, model="bac4b_vllm")) + "\n")
    assert B.compare(a, b)["matched"] == 1
    assert "matched 1 rows" in capsys.readouterr().out


def test_ranks_and_spearman():
    assert B.ranks([3, 1, 1, 2]) == [4.0, 1.5, 1.5, 3.0]
    assert B.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert B.spearman([1, 1, 1], [1, 2, 3]) is None


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, requests, sampling):
        self.calls.append(list(requests))
        top = {10: types.SimpleNamespace(logprob=-0.1), 11: types.SimpleNamespace(logprob=-3.0)}
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])]) for _ in requests]


def test_one_generate_call_per_clip():
    g = gt()
    jobs = B.clip_jobs(g)
    assert len(jobs) == len(A.tick_times(9.0)) * 3
    assert [pid for _, pid in jobs[:3]] == [5, 3, 7] and jobs[0][0] == jobs[2][0] == 4.0
    llm = FakeLLM()
    reqs = [{"prompt": "x", "multi_modal_data": {"image": []}} for _ in jobs]
    res, dt = B.score_clip(llm, None, reqs, IDS)
    assert len(llm.calls) == 1 and len(llm.calls[0]) == len(jobs) and len(res) == len(jobs) and dt >= 0
    assert res[0][1] == ["C"]
    assert B.score_clip(llm, None, [], IDS) == ([], 0.0) and len(llm.calls) == 1


def test_latency_stats():
    s = B.latency_stats([float(i) for i in range(1, 101)])
    assert s == {"n": 100, "p50_s": 50.0, "p95_s": 95.0}


def test_engine_defaults():
    assert B.GPU_UTIL == 0.85 and B.MAX_NUM_SEQS == 16
    import inspect
    for fn in (B.make_engine, B.run_parity, B.run_bench, B._bench_vllm):
        p = inspect.signature(fn).parameters
        assert p["gpu_util"].default == 0.85 and p["max_num_seqs"].default == 16 and p["max_num_batched_tokens"].default == 0


def test_batched_tokens():
    assert B.batched_tokens(1700) == 1700 + B.PHRASE_MARGIN
    assert B.batched_tokens(1700, margin=0) == 1700
    with pytest.raises(ValueError):
        B.batched_tokens(0)


def test_image_size_limits():
    cap = A.LONG_SIDE ** 2
    assert B.image_size_limits({"shortest_edge": 65536, "longest_edge": 16777216}, A.LONG_SIDE) == {
        "shortest_edge": 65536, "longest_edge": cap}
    assert B.image_size_limits({"shortest_edge": 1, "longest_edge": 100}, A.LONG_SIDE)["longest_edge"] == 100
    assert B.image_size_limits({"shortest_edge": 1}, A.LONG_SIDE)["longest_edge"] == cap


def _fake_modules(monkeypatch, captured):
    class FakeProc:
        image_processor = types.SimpleNamespace(size={"shortest_edge": 65536, "longest_edge": 16777216})
        tokenizer = types.SimpleNamespace(encode=lambda letter, add_special_tokens=False: [ord(letter)])

    class FakeLLMClass:
        def __init__(self, **kw):
            captured.update(kw)
            self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
                cache_config=types.SimpleNamespace(num_gpu_blocks=123)))

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLMClass, SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda path: FakeProc())))


def test_make_engine_passes_kwargs(monkeypatch, capsys):
    kw = {}
    _fake_modules(monkeypatch, kw)
    monkeypatch.setattr(B, "full_request_tokens", lambda proc: 1700)
    B.make_engine("none")
    assert kw["gpu_memory_utilization"] == 0.85 and kw["max_num_seqs"] == 16
    assert kw["max_num_batched_tokens"] == 1700 + B.PHRASE_MARGIN
    assert kw["mm_processor_kwargs"] == {"size": {"shortest_edge": 65536, "longest_edge": A.LONG_SIDE ** 2}}
    assert "quantization" not in kw
    out = capsys.readouterr().out
    assert "blocks 123" in out and "gpu_util 0.85" in out and "max_num_seqs 16" in out
    kw.clear()
    B.make_engine("fp8", gpu_util=0.7, max_num_seqs=4, max_num_batched_tokens=3000)
    assert kw["gpu_memory_utilization"] == 0.7 and kw["max_num_seqs"] == 4 and kw["max_num_batched_tokens"] == 3000
    assert kw["quantization"] == "fp8"


def test_engine_line_unknown_values():
    line = B.engine_line(object(), 0.85, 16, 1764)
    assert "blocks n/a" in line and "KV cache GiB n/a" in line and "weights GiB n/a" in line


class FakeChatProc:
    """apply_chat_template records the message content and returns a string naming the placeholders."""
    def __init__(self):
        self.contents = []

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        c = msgs[0]["content"]
        self.contents.append(c)
        return "|".join(x["type"] for x in c)


def _imgs(n=8, size=(64, 48)):
    from PIL import Image
    return [Image.new("RGB", (size[0] + i, size[1])) for i in range(n)]


def test_select_frames():
    assert B.select_frames(list(range(8)), 8) == list(range(8))
    assert B.select_frames(list(range(8)), 4) == [0, 2, 4, 6]
    with pytest.raises(ValueError):
        B.select_frames(list(range(8)), 3)
    with pytest.raises(ValueError):
        B.select_frames(list(range(7)), 4)
    t8, t4 = B.frame_times(10.0, 100.0, 8), B.frame_times(10.0, 100.0, 4)
    assert t4 == t8[::2] and t4[0] == 6.0 and len(t8) == 8
    assert B.frame_times(1.0, 100.0, 8)[0] == 0.0       # clamped to the clip


def test_image_request():
    proc = FakeChatProc()
    req = B.make_request(proc, _imgs(4), "p")
    assert req["prompt"] == "image|image|image|image|text" and len(req["multi_modal_data"]["image"]) == 4
    assert "video" not in req["multi_modal_data"]


def test_video_request():
    proc = FakeChatProc()
    imgs, times = _imgs(8), B.frame_times(10.0, 100.0, 8)
    req = B.make_request(proc, imgs, "p", as_video=True, times=times)
    assert req["prompt"] == "video|text" and set(req["multi_modal_data"]) == {"video"}
    (arr, meta), = req["multi_modal_data"]["video"]
    assert arr.shape == (8, 48, 64, 3) and arr.dtype.name == "uint8"      # all frames resized to the first frame's size
    assert meta["total_num_frames"] == 8 and meta["frames_indices"] == list(range(8)) and meta["do_sample_frames"] is False
    assert meta["fps"] == pytest.approx(7 / 4.0) and meta["duration"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        B.make_request(proc, imgs, "p", as_video=True)


def test_arm_request_subsamples_and_caps():
    proc = FakeChatProc()
    from PIL import Image
    imgs = [Image.new("RGB", (400, 400)) for _ in range(8)]
    req = B.arm_request(proc, imgs, 10.0, 100.0, "p", 4, False, 10000)
    got = req["multi_modal_data"]["image"]
    assert len(got) == 4 and all(w * h <= 10000 for w, h in (g.size for g in got))
    req = B.arm_request(proc, imgs, 10.0, 100.0, "p", 4, True, 0)
    assert req["multi_modal_data"]["video"][0][0].shape[0] == 4 and req["multi_modal_data"]["video"][0][1]["total_num_frames"] == 4
    assert B.cap_pixels(imgs[0], B.DEFAULT_MAX_PIXELS) is imgs[0]


def test_model_name_suffix():
    assert B.arm_model_name("none") == "bac4b_vllm" == B.MODEL_NAMES["none"]
    assert B.arm_model_name("none", 8, True) == "bac4b_vllm_v8"
    assert B.arm_model_name("none", 4, True) == "bac4b_vllm_v4"
    assert B.arm_model_name("none", 4, False) == "bac4b_vllm_i4"
    assert B.arm_model_name("none", 8, False, 100000) == "bac4b_vllm_px100000"
    assert B.arm_model_name("fp8", 4, False, 100000) == "bac4b_vllm_fp8_i4_px100000"
    assert B.arm_model_name("none", 8, False, B.DEFAULT_MAX_PIXELS) == "bac4b_vllm"
    with pytest.raises(ValueError):
        B.arm_model_name("none", 5)
    with pytest.raises(ValueError):
        B.check_arm(8, -1)
    row = B.score_row({}, [-0.1, -2.0, -3.0], [], "none", "bac4b_vllm_v8")
    assert row["model"] == "bac4b_vllm_v8"


def test_prompt_token_readout():
    class Out:
        def __init__(self, n):
            self.prompt_token_ids = list(range(n))
            top = {10: types.SimpleNamespace(logprob=-0.1)}
            self.outputs = [types.SimpleNamespace(logprobs=[top])]

    class LLM:
        def generate(self, requests, sampling):
            return [Out(100 + 10 * i) for i in range(len(requests))]

    tokens = []
    B.score_clip(LLM(), None, [{}, {}, {}], IDS, tokens)
    assert tokens == [100, 110, 120] and B.mean_prompt_tokens(tokens) == 110
    assert B.mean_prompt_tokens([]) is None
    B.score_clip(LLM(), None, [{}], IDS)          # tokens is optional


def test_image_size_limits_max_pixels():
    assert B.image_size_limits({"shortest_edge": 1, "longest_edge": 10 ** 7}, 448, 50000)["longest_edge"] == 50000


def test_guard():
    with pytest.raises(RuntimeError):
        B.require_gpu_ok(False)
    with pytest.raises(RuntimeError):
        B.require_gpu_ok(None)
    B.require_gpu_ok(True)


def test_run_parity_passes_arm_args_to_arm_request(tmp_path, monkeypatch):
    """T135: the decoded video frames must not shadow the arm's `frames` argument."""
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "f_1.json").write_text(json.dumps({"duration": 9.0, "target": {"phrase": "p", "action": "a"}}))
    (tmp_path / "plan.json").write_text(json.dumps({"segments": [{"film": "f", "t0": 1}]}))
    monkeypatch.setattr(B, "V", str(tmp_path))
    monkeypatch.setattr(A, "CLIPS_DIR", str(clips))
    monkeypatch.setattr(A, "DENSE_DIR", str(tmp_path / "dense"))
    monkeypatch.setattr(A, "_frames", lambda path: ([types.SimpleNamespace(shape=(48, 64, 3))] * 10, 25.0))
    monkeypatch.setattr(A, "dense_people", lambda gt: [7])
    monkeypatch.setattr(A, "dense_row", lambda *a, **k: {"model": "x", "clip": "f_1"})
    monkeypatch.setattr(B, "_gpu_used_mib", lambda: 0)
    monkeypatch.setattr(B, "make_engine", lambda *a: (None, None, IDS, None, 0.0))
    monkeypatch.setattr(B, "clip_jobs", lambda gt: [(1.0, 7)])
    monkeypatch.setattr(B, "crop_images", lambda *a: (["img"] * 8, [[0, 0, 1, 1]] * 8))
    monkeypatch.setattr(B, "score_clip", lambda *a: ([([0.0, 0.0, 0.0], [])], 0.1))
    monkeypatch.setattr(B, "score_row", lambda base, lps, missing, quant, name: base)
    calls = []

    def fake_arm_request(proc, imgs, t, duration, phrase, frames, as_video, max_pixels):
        calls.append((frames, as_video, max_pixels))
        return {}

    monkeypatch.setattr(B, "arm_request", fake_arm_request)
    summ = B.run_parity("/plan.json", "stamp", frames=4, as_video=True)
    assert calls == [(4, True, B.check_arm(4, 0))]
    assert summ["arm"]["frames"] == 4 and summ["arm"]["as_video"] is True


# ---------------------------------------------------------------- T170: marks arm and arm scoring

def test_mark_numbers_do_not_follow_target_first_order():
    people = A.dense_people(gt())                    # [5, 3, 7]: the target first
    assert B.mark_numbers(people) == {3: 1, 5: 2, 7: 3}
    assert B.mark_numbers(["b", "a"]) == {"a": 1, "b": 2}


def test_mark_geometry_positions():
    # clip 200 x 100 -> image 100 x 50 (scale 0.5); label height max(14, 50 // 16) = 14
    g = B.mark_geometry((40, 20, 120, 80), 200, 100, 100, 50)
    assert g["rect"] == (20, 10, 60, 40) and g["label"] == (20, 10, 34, 24)
    # box starting left of / above the frame: the label stays inside the image
    g = B.mark_geometry((-10, -10, 60, 40), 200, 100, 100, 50)
    assert g["rect"][:2] == (0, 0) and g["label"] == (0, 0, 14, 14)
    # box at the bottom right corner: the label is moved to fit
    g = B.mark_geometry((190, 95, 200, 100), 200, 100, 100, 50)
    assert g["label"] == (86, 36, 100, 50) and g["rect"][2] <= 99


def test_draw_marks_changes_pixels_at_marks_only():
    from PIL import Image
    img = Image.new("RGB", (100, 50), (10, 10, 10))
    out = B.draw_marks(img, {1: (40, 20, 120, 80)}, 200, 100)
    assert out is not img and img.getpixel((20, 10)) == (10, 10, 10)          # the input is untouched
    assert out.getpixel((20, 10)) == B.MARK_RGB[0]                            # label corner = box top-left, colour of number 1
    assert out.getpixel((90, 45)) == (10, 10, 10)                             # far from every mark
    assert B.draw_marks(img, {}, 200, 100).tobytes() == img.tobytes()


def test_marks_question_lists_numbers_and_none():
    q = B.marks_question("reads a book", [3, 1, 2])
    assert "(1, 2, 3)" in q and "reads a book" in q and "NONE" in q and "8 frames" in q and "4 seconds" in q


def test_parse_marks_answer():
    assert B.parse_marks_answer("2", [1, 2, 3]) == [2]
    assert B.parse_marks_answer("3, 1", [1, 2, 3]) == [3, 1]
    assert B.parse_marks_answer("Person 2 and 2.", [1, 2, 3]) == [2]
    assert B.parse_marks_answer("NONE", [1, 2]) == [] and B.parse_marks_answer(" none.", [1, 2]) == []
    assert B.parse_marks_answer("9", [1, 2]) is None                          # not a number present
    assert B.parse_marks_answer("nobody", [1, 2]) is None


def test_marks_probs_constrained_choice():
    ids = {1: 21, 2: 22, 3: 23}
    top = {21: math.log(0.5), 22: math.log(0.25), 23: math.log(0.05), 30: math.log(0.1), 99: math.log(0.1)}
    probs, p_none, mass = B.marks_probs(top, ids, 30)
    assert sum(probs.values()) + p_none == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.5 / 0.9) and p_none == pytest.approx(0.1 / 0.9) and mass == pytest.approx(0.9)
    probs, p_none, mass = B.marks_probs({21: -0.1}, ids, 30)                  # absent candidates have probability 0
    assert probs == {1: 1.0, 2: 0.0, 3: 0.0} and p_none == 0.0
    assert B.marks_probs({99: -0.1}, ids, 30) == ({1: 0.0, 2: 0.0, 3: 0.0}, 0.0, 0.0)


def test_marks_row_schema():
    base = A.dense_row("f_1", gt(), "f", 5, 3, 4.0, None, [0.0, 0.0, 0.0], [[10, 10, 50, 90]] * 8, 100, 100, 0.1, B.MARKS_VIEW,
                       B.MARKS_MODEL, "p", "")
    row = B.marks_row(base, 2, {1: 0.2, 2: 0.6, 3: 0.1}, 0.1, 0.95, [2], B.MARKS_MODEL)
    assert set(base) <= set(row) and row["p_yes"] == 0.6 and row["p_none"] == 0.1 and row["mark_listed"] == [2]
    assert row["model"] == "bac4b_vllm_marks" and row["view"] == "marks" and row["logit_a"] is None
    json.dumps(row, allow_nan=False)


def test_marks_token_ids_and_request():
    class Tok:
        @staticmethod
        def encode(s, add_special_tokens=False):
            return {"1": [11], "2": [12], "NONE": [40, 41]}[s]

    proc = FakeChatProc()
    proc.tokenizer = Tok()
    assert B.marks_token_ids(proc, [1, 2]) == ({1: 11, 2: 12}, 40)
    req = B.marks_request(proc, _imgs(8), "p", [1, 2])
    assert req["prompt"] == "|".join(["image"] * 8 + ["text"]) and len(req["multi_modal_data"]["image"]) == 8
    proc.tokenizer = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [11])
    with pytest.raises(RuntimeError):
        B.marks_token_ids(proc, [1])                                          # NONE shares a token with a number


def rw(clip, t, person, p, target=False, ov=0.0, model="bac4b_vllm", p_none=None, view="crop"):
    r = {"clip": clip, "t": t, "person": person, "p_yes": p, "is_target": target, "overlap_s": ov, "model": model, "view": view}
    if p_none is not None:
        r["p_none"] = p_none
    return r


def test_alerts_rearm():
    rows = [rw("c", t, 1, 0.9) for t in (4.0, 6.0, 8.0, 10.0)] + [rw("c", 4.0, 2, 0.1)]
    got = B.alerts(rows, lambda r: r["p_yes"], 0.8)
    assert [(r["person"], r["t"]) for r in got] == [(1, 4.0), (1, 8.0)]       # re-armed after 4 s


def test_event_counts():
    rows = [rw("c", 4.0, 1, 0.9, True, 3.0), rw("c", 4.0, 2, 0.9), rw("c", 6.0, 1, 0.1, True, 0.0), rw("c", 6.0, 2, 0.9),
            rw("c", 10.0, 1, 0.1, True, 0.0), rw("c", 10.0, 2, 0.9), rw("d", 4.0, 1, 0.1, True, 3.0), rw("d", 4.0, 2, 0.1)]
    al = B.alerts(rows, lambda r: r["p_yes"], 0.8)
    # c@4: person 1 hit, person 2 wrong-person; person 2 at 6 is inside the re-arm time; person 2 at 10 (target not acting) is false
    assert B.event_counts(rows, al) == {"clips": 2, "hits": 1, "hit_alerts": 1, "wrong_person": 1, "false": 1}


def test_agreement_maths():
    cur = {B._key(r): r for r in [rw("c", 4.0, "1", 0.9, True, 3.0), rw("c", 4.0, "2", 0.9), rw("c", 6.0, "1", 0.6, True, 3.0)]}
    mk_ = {B._key(r): r for r in [
        rw("c", 4.0, "1", 0.7, True, 3.0, B.MARKS_MODEL, 0.2, "marks"), rw("c", 4.0, "2", 0.1, False, 0.0, B.MARKS_MODEL, 0.6, "marks"),
        rw("c", 6.0, "1", 0.4, True, 3.0, B.MARKS_MODEL, 0.5, "marks")]}
    and_ = {B._key(r)[1:]: r["p_yes"] for r in B.combine(cur, mk_, "and", 0.8, 0.5)}
    assert and_[(4.0, "1")] == pytest.approx(0.9 / 0.8) and and_[(4.0, "2")] == pytest.approx(0.1 / 0.5)
    assert and_[(6.0, "1")] == pytest.approx(0.6 / 0.8)
    veto = {B._key(r)[1:]: r["p_yes"] for r in B.combine(cur, mk_, "veto", 0.8, 0.5)}
    # listed = P(person) > P(NONE): person 1 at 4 yes, person 2 at 4 no, person 1 at 6 no (0.4 < 0.5)
    assert veto == {(4.0, "1"): pytest.approx(0.9 / 0.8), (4.0, "2"): 0.0, (6.0, "1"): 0.0}
    point = {B._key(r): r for r in [rw("c", 4.0, "1", 1.0, model="molmo2_4b_point", p_none=0.0, view="point"),
                                    rw("c", 4.0, "2", 0.0, model="molmo2_4b_point", p_none=0.0, view="point")]}
    veto = {B._key(r)[1:]: r["p_yes"] for r in B.combine(cur, point, "veto", 0.8, 0.5)}
    assert veto == {(4.0, "1"): pytest.approx(0.9 / 0.8), (4.0, "2"): 0.0}    # no marks view: listed = p_yes >= its threshold
    with pytest.raises(ValueError):
        B.combine(cur, mk_, "or", 0.8, 0.5)


def test_arm_report_dev_only_and_rules():
    rows = [rw("c", 4.0, "1", 0.9, True, 3.0), rw("c", 4.0, "2", 0.9),
            rw("c", 4.0, "1", 0.9, True, 3.0, B.MARKS_MODEL, 0.05, "marks"), rw("c", 4.0, "2", 0.05, False, 0.0, B.MARKS_MODEL, 0.9, "marks"),
            rw("zz", 4.0, "1", 0.9, True, 3.0)]
    rep = B.arm_report(rows, {"bac4b_vllm": 0.8, B.MARKS_MODEL: 0.5}, clips={"c"})
    assert rep["arms"]["bac4b_vllm"]["rows"] == 2 and rep["arms"]["bac4b_vllm"]["wrong_person"] == 1
    assert rep["arms"][B.MARKS_MODEL]["wrong_person"] == 0 and rep["arms"][B.MARKS_MODEL]["hits"] == 1
    for rule in ("and", "veto"):
        r = rep["agreement"][f"bac4b_vllm+{B.MARKS_MODEL}:{rule}"]
        assert r["hits"] == 1 and r["wrong_person"] == 0 and r["rows"] == 2
    with pytest.raises(ValueError):
        B.arm_report(rows, {B.MARKS_MODEL: 0.5})


def test_score_arms_files(tmp_path, capsys):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [rw("f_1", 4.0, "1", 0.9, True, 3.0), rw("g_2", 4.0, "1", 0.9, True, 3.0)]) + "\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"segments": [{"film": "f", "t0": 1}]}))
    assert B.dev_clips(plan.read_text()) == {"f_1"}
    rep = B.score_arms(p, str(plan))
    assert rep["arms"]["bac4b_vllm"]["rows"] == 1 and rep["arms"]["bac4b_vllm"]["hits"] == 1
    assert '"arms"' in capsys.readouterr().out
    assert B.score_arms(p, "", "bac4b_vllm=0.95")["thresholds"] == {"bac4b_vllm": 0.95}
    assert B.DEFAULT_THRESHOLDS["bac4b_vllm"] == 0.8
