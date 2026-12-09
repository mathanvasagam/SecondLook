"""T301: who did it from the proposer's own box. Box scaling, IoU match, empty answer, malformed JSON (no alert change), the gate arm on
and off (per-person alerts only; scene alerts never vetoed), the vLLM / llama request and the AVA eval's grounding-match share. Fakes
only: no model, no GPU, no network."""
import argparse
import io
import math
import pathlib
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import ava_person_eval as E
from secondlook.watch import confirm as C
from secondlook.watch import ground as G
from secondlook.watch import vllm_backend as vb
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchLoop
from secondlook.watch.plan import WatchItem

W, H = 640, 360
P1_BOX, P2_BOX = [64.0, 36.0, 192.0, 324.0], [384.0, 36.0, 512.0, 324.0]
P1_REL, P2_REL = [100, 100, 300, 900], [600, 100, 800, 900]       # the same boxes on the 0-1000 grid of a 640 x 360 frame


def jpeg(w=W, h=H) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ pure helpers
def test_box_scaling_is_the_cookbook_rule_with_reversed_corners_swapped_and_clipped():
    assert G.to_pixels(P1_REL, W, H) == pytest.approx(P1_BOX)
    assert G.to_pixels([300, 900, 100, 100], W, H) == pytest.approx(P1_BOX)          # reversed corners
    assert G.to_pixels([-5, 0, 1200, 1000], W, H) == pytest.approx([0.0, 0.0, W, H])  # off the grid -> clipped


def test_parse_reads_lists_fences_and_empty_and_rejects_the_rest():
    assert G.parse('[{"bbox_2d": [1, 2, 3, 4], "label": "person"}]') == [[1.0, 2.0, 3.0, 4.0]]
    assert G.parse('```json\n[{"bbox_2d": [1, 2, 3, 4], "label": "p"}]\n```') == [[1.0, 2.0, 3.0, 4.0]]
    assert G.parse('{"bbox_2d": [5, 6, 7, 8]}') == [[5.0, 6.0, 7.0, 8.0]]
    assert G.parse("[]") == []
    for bad in ("none", "", '[{"bbox_2d": [1, 2, 3]}]', '[{"box": [1, 2, 3, 4]}]', '"[1,2,3,4]"', '[{"bbox_2d": [1, 2, 3, true]}]',
                '[{"bbox_2d": [1, 2'):
        with pytest.raises(G.GroundParseError):
            G.parse(bad)


def test_iou_match_names_the_best_person_above_the_threshold():
    people = {"P1": P1_BOX, "P2": P2_BOX, "track 7": None}
    m = G.match([G.to_pixels(P2_REL, W, H)], people)
    assert m["who_label"] == "P2" and m["iou"] == pytest.approx(1.0) and m["matched"] == ["P2"]
    shifted = [P2_BOX[0] + 80, P2_BOX[1], P2_BOX[2] + 80, P2_BOX[3]]          # IoU 48 / 208 = 0.23 with P2
    m = G.match([shifted], people)
    assert m["who_label"] is None and m["who_box"] == shifted and m["matched"] == []
    m = G.match([shifted], people, thr=0.2)                                      # the threshold is a setting
    assert m["who_label"] == "P2"
    m = G.match([P1_BOX, shifted], people)                                       # two boxes: the best pair names the person
    assert m["who_label"] == "P1" and m["matched"] == ["P1"]
    assert G.match([], people) == {"who_box": None, "who_label": None, "iou": 0.0, "matched": []}


def test_settings_default_to_label_on_gate_off_and_bad_values_are_errors():
    assert G.from_env({}) == G.GroundCfg(label=False, gate=False, iou=0.3, frames=1)
    assert G.from_env({"LV_GROUND": "1"}) == G.GroundCfg(label=True, gate=False, iou=0.3, frames=1)
    assert G.from_env({"LV_GROUND_GATE": "1", "LV_GROUND_IOU": "0.5", "LV_GROUND_FRAMES": "2"}) == G.GroundCfg(False, True, 0.5, 2)
    assert not G.from_env({"LV_GROUND": "0"}).on and G.from_env({"LV_GROUND": "0", "LV_GROUND_GATE": "1"}).on
    for env in ({"LV_GROUND_GATE": "yes"}, {"LV_GROUND_IOU": "0"}, {"LV_GROUND_IOU": "x"}, {"LV_GROUND_FRAMES": "3"}):
        with pytest.raises(ValueError):
            G.from_env(env)


def test_gate_rule():
    assert G.gate_pass(None, G.EMPTY, []) and G.gate_pass(None, G.OK, ["P2"])           # scene alerts are never vetoed
    assert G.gate_pass("P1", G.OK, ["P1"]) and G.gate_pass("P1", G.OK, ["P1", "P2"])
    assert not G.gate_pass("P1", G.OK, ["P2"]) and not G.gate_pass("P1", G.OK, []) and not G.gate_pass("P1", G.EMPTY, [])
    assert G.gate_pass("P1", G.MALFORMED, []) and G.gate_pass("P1", G.ERROR, []) and G.gate_pass("P1", G.NO_SIZE, [])


def test_prompt_is_the_tickets():
    assert G.prompt("is waving") == "Locate the person who is waving. Output bbox_2d in JSON; [] if nobody."
    assert "in the last image" in G.prompt("drinks?", 2) and "drinks?" not in G.prompt("drinks?", 2)


# ------------------------------------------------------------------------------------------------ the backends
class CountProc:
    class tokenizer:
        @staticmethod
        def encode(s, add_special_tokens=False):
            return [1 + (len(s) % 7)] * max(1, math.ceil(len(s) / 4))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join("<img>" if p["type"] == "image" else p["text"] for p in messages[0]["content"])


class LLM:
    def __init__(self, text):
        self.text, self.requests, self.sampling = text, [], []

    def generate(self, requests, sampling, use_tqdm=True):
        self.requests += requests
        self.sampling.append(sampling)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=self.text, logprobs=None)]) for _ in requests]


def vllm_backend(text):
    llm = LLM(text)
    sc = vb.VllmScorer("fake/model", llm=llm, processor=CountProc(), sampling_factory=lambda **k: k,
                       structured_factory=lambda schema: ("json", schema))
    return vb.VllmWatchBackend(sc), llm


def test_vllm_ground_is_one_guided_json_call_on_the_given_frames():
    be, llm = vllm_backend('[{"bbox_2d": [600, 100, 800, 900], "label": "person"}]')
    assert be.ground([jpeg(), jpeg()], "is waving") == [[600.0, 100.0, 800.0, 900.0]]
    (req,) = llm.requests
    assert len(req["multi_modal_data"]["image"]) == 2
    assert req["prompt"] == "<img><img>" + G.prompt("is waving", 2)               # images first, the prompt alone (no frames note)
    (sp,) = llm.sampling
    assert sp["structured_outputs"] == ("json", G.SCHEMA) and sp["temperature"] == 0.0 and sp["max_tokens"] == G.MAX_TOKENS
    be, _ = vllm_backend("I think it is the man on the left")
    with pytest.raises(G.GroundParseError):
        be.ground([jpeg()], "is waving")


def test_gated_backend_takes_the_lock_stage_for_ground():
    be, _ = vllm_backend("[]")
    stages = []

    class Gate(C.ModelGate):
        def stage(self, name):
            stages.append(name)
            return super().stage(name)
    gb = C.GatedBackend(be, Gate())
    assert gb.ground([jpeg()], "is waving") == [] and stages[-1] == "proposer"


def test_llama_ground_asks_with_the_json_schema():
    from secondlook.watch.backend import LlamaWatchBackend
    bodies = []

    class Be:
        def _post(self, body):
            bodies.append(body)
            return {"choices": [{"message": {"content": '[{"bbox_2d": [1, 2, 3, 4], "label": "person"}]'}}]}
    lb = LlamaWatchBackend(SimpleNamespace(be=Be()))
    assert lb.ground([jpeg()], "is waving") == [[1.0, 2.0, 3.0, 4.0]]
    (b,) = bodies
    assert b["response_format"]["json_schema"]["schema"] == G.SCHEMA and b["temperature"] == 0
    assert b["messages"][0]["content"][-1] == {"type": "text", "text": G.prompt("is waving")}


# ------------------------------------------------------------------------------------------------ the loop
class Clock:
    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Tracks:
    def __init__(self, t_frame):
        self.t_frame = t_frame

    def trail_since(self, t):
        return [(self.t_frame, [{"id": 1, "box": P1_BOX}, {"id": 2, "box": P2_BOX}, {"id": 9, "box": [0.0, 0.0, 30.0, 30.0]}])]

    def latest(self):
        return {"w": W, "h": H, "persons": []}

    def persons(self):
        return []


class Focus:
    def active(self):
        return {"P1": 1, "P2": 2}

    def track_id(self, label):
        return self.active().get(label)


class GroundBe:
    """A proposer that only grounds: `answer` is the boxes (0-1000), an exception to raise, or a callable."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def ground(self, frames, phrase):
        self.calls.append((len(frames), phrase))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def describe(self, frames):
        return "someone moves"


PERSON = WatchItem("waving (P1)", "Is P1 waving?", scope="P1", phrase="is waving")
SCENE = WatchItem("waving", "Is someone waving?")


def make_loop(answer, gate=False, frames=1):
    clock = Clock()
    buf = FrameBuffer()
    ev = []
    loop = WatchLoop(GroundBe(answer), clock, buf, ev.append, WatchCfg(), tracks=Tracks(clock.t + 4.0), focus=Focus())
    loop.ground_cfg = G.GroundCfg(label=True, gate=gate, frames=frames)
    loop.items = [PERSON, SCENE]
    loop.sentence_mode = "off"
    for k in range(9):                                  # frames every 0.5 s up to loop second 4.0 (and one after it)
        buf.add(loop.t0 + 0.5 * k, jpeg())
    buf.add(loop.t0 + 4.5, jpeg())
    return loop, ev


def types(ev, kind):
    return [e for e in ev if e["type"] == kind]


@pytest.mark.parametrize("gate", [False, True])
def test_a_person_alert_on_the_selected_person_is_labelled_and_passes(gate):
    loop, ev = make_loop([P1_REL], gate=gate)
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    (a,) = types(ev, "alert")
    assert a["who_label"] == "P1" and a["who_box"] == pytest.approx(P1_BOX) and a["ground_status"] == G.OK
    (g,) = types(ev, "ground")
    assert g["frame_t"] == pytest.approx(4.0) and g["frames"] == 1 and g["passed"] and g["gate"] is gate   # newest frame <= end
    assert loop.be.calls == [(1, "is waving")]


def test_gate_off_labels_a_wrong_person_but_lets_the_alert_out():
    loop, ev = make_loop([P2_REL], gate=False)
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    (a,) = types(ev, "alert")
    assert a["who_label"] == "P2" and not types(ev, "ground_veto")


def test_gate_on_vetoes_a_person_alert_grounded_on_someone_else_and_keeps_the_rule_armed():
    loop, ev = make_loop([P2_REL], gate=True)
    loop._pc_state[PERSON.label] = {"armed": False, "below_t": None}
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    assert not types(ev, "alert")
    (v,) = types(ev, "ground_veto")
    assert v["who_label"] == "P2" and v["person"] == "P1"
    assert loop._pc_state[PERSON.label]["armed"] and loop.ground_summary()["vetoed"] == 1


@pytest.mark.parametrize("gate,alerts", [(False, 1), (True, 0)])
def test_an_empty_answer_names_nobody_and_the_gate_vetoes_a_person_alert(gate, alerts):
    loop, ev = make_loop([], gate=gate)
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    assert len(types(ev, "alert")) == alerts
    assert types(ev, "ground")[0]["status"] == G.EMPTY
    if alerts:
        a = types(ev, "alert")[0]
        assert a["who_label"] is None and a["who_box"] is None


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("answer,status", [(G.GroundParseError("not JSON"), G.MALFORMED), (RuntimeError("engine busy"), G.ERROR)])
def test_a_malformed_or_failed_answer_changes_nothing(gate, answer, status):
    loop, ev = make_loop(answer, gate=gate)
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    (a,) = types(ev, "alert")
    assert "who_box" not in a and "who_label" not in a and a["ground_status"] == status
    assert {k: a[k] for k in ("label", "person", "p_yes", "source")} == {"label": PERSON.label, "person": "P1", "p_yes": 0.9,
                                                                         "source": "person_check"}
    assert types(ev, "ground")[0]["status"] == status and not types(ev, "ground_veto")


@pytest.mark.parametrize("answer,who", [([], None), ([P2_REL], "P2"), ([[0, 0, 47, 83]], "track 9")])
def test_scene_alerts_are_labelled_and_never_vetoed(answer, who):
    loop, ev = make_loop(answer, gate=True)
    loop._alerts([jpeg()], [(SCENE, 0.9)], 4.0, 4.0)
    (a,) = types(ev, "alert")
    assert a["who_label"] == who and not types(ev, "ground_veto")


def test_two_frames_are_the_newest_two_at_or_before_the_window_end():
    loop, ev = make_loop([P1_REL], frames=2)
    loop._alerts([jpeg()], [(SCENE, 0.9)], 4.0, 4.0)
    assert loop.be.calls == [(2, "is waving")] and types(ev, "ground")[0]["frame_t"] == pytest.approx(4.0)


def test_label_off_makes_no_call_and_the_alert_is_as_before(monkeypatch):
    loop, ev = make_loop([P1_REL])
    loop.ground_cfg = G.OFF
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    (a,) = types(ev, "alert")
    assert not loop.be.calls and not types(ev, "ground") and not any(k.startswith(("who_", "ground_")) for k in a)
    monkeypatch.setenv("LV_GROUND", "0")
    assert not WatchLoop(GroundBe([]), Clock(), FrameBuffer(), ev.append, WatchCfg()).ground_cfg.on


def test_a_backend_without_ground_is_unchanged():
    loop, ev = make_loop([P1_REL], gate=True)
    loop.be = SimpleNamespace(describe=lambda frames: "x")
    loop._pc_alert(PERSON.label, "P1", 4.0, 0.9, 0.05)
    (a,) = types(ev, "alert")
    assert not types(ev, "ground") and "who_box" not in a


def test_ground_summary_has_the_latency_percentiles():
    loop, _ = make_loop([P1_REL])
    for _ in range(3):
        loop._ground(SCENE.label, 4.0)
    s = loop.ground_summary()
    assert s["calls"] == 3 and s[G.OK] == 3 and s["named"] == 3 and s["ground_s_p50"] is not None and s["ground_s_p95"] is not None


# ------------------------------------------------------------------------------------------------ the AVA eval
def gt():
    kfs = [{"t": k, "persons": [{"id": 1, "box": P1_BOX, "actions": []}, {"id": 2, "box": P2_BOX, "actions": []}]} for k in range(12)]
    return {"duration": 12, "width": W, "height": H, "target": {"person": 1, "action": "wave", "start": 4, "end": 8}, "keyframes": kfs}


def test_eval_grounding_match_share_counts_every_fired_window():
    evs = [{"type": "ground", "t": 4.0, "scope": "P1", "status": "ok", "who_box": P1_BOX, "size": [W, H], "frames": 1, "ground_s": 0.2},
           {"type": "ground", "t": 6.0, "scope": "P2", "status": "ok", "who_box": P2_BOX, "size": [W, H], "frames": 1, "ground_s": 0.4},
           {"type": "ground", "t": 7.0, "scope": "P1", "status": "ok", "who_box": [v / 2 for v in P1_BOX], "size": [W / 2, H / 2],
            "frames": 1, "ground_s": 0.3},                                         # a half-size tracker frame: scaled to the GT's
           {"type": "ground", "t": 8.0, "scope": "P1", "status": "malformed", "who_box": None, "size": [W, H], "frames": 1,
            "ground_s": 0.1}]
    r = E.ground_score(evs, 1, gt(), lambda sc: "target" if sc == "P1" else "other")
    assert (r["match"], r["n"]) == (2, 4) and r["by_rule"] == {"other": [0, 1], "target": [2, 3]}
    assert r["by_status"] == {"malformed": 1, "ok": 3} and r["vetoes"] == 1
    t = E.ground_totals([{"ground": r}, {"failed": "x"}])
    assert t["share"] == 0.5 and t["clips"] == 1 and t["wilson95"][0] < 0.5 < t["wilson95"][1]
    assert t["ground_s_p50"] == 0.3 and t["ground_s_p95"] == 0.4
    assert any("grounding-match share" in ln and "2/4" in ln for ln in E.ground_lines("pair", t))
    assert E.ground_totals([{"failed": "x"}]) is None and E.ground_lines("pair", None) == []


def test_eval_ground_gate_flag_sets_the_environment(monkeypatch):
    monkeypatch.delenv("LV_GROUND_GATE", raising=False)
    a = E.make_parser().parse_args(["clips", "--ground-gate"])
    assert E.run_env(a)["LV_GROUND_GATE"] == "1"
    assert "LV_GROUND_GATE" not in E.run_env(argparse.Namespace(deterministic=True, pc_smooth=1, ground_gate=False))
