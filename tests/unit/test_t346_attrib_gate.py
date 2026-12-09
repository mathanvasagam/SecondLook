"""T346: person phrases only in BAC/grounding, 'everyone' alerts with unselected in view, P10+ choice, _first_id."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_watch import FakeClock, Stub, js
from test_watch_focus import PLANS, JBuf, Tracks, person

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch import ground as G
from secondlook.watch import held as H
from secondlook.watch import plan as P
from secondlook.watch.loop import WatchCfg, WatchLoop, attrib_phrase, rule_phrase
from secondlook.watch.plan import WatchItem
from secondlook.watch.vllm_backend import VllmScorer

REPO = Path(__file__).resolve().parents[2]
QWEN2_TOK = REPO / "logs" / "t288" / "ref" / "MolmoPoint-8B" / "tokenizer.json"


def _bac_prompt(phrase: str) -> str:
    return f"Is it true that this person {phrase} in this interval?"


def _bac_loop(rules, answers, select=(7, 9), plans=PLANS, held=None, ground=None):
    clk = FakeClock()
    fr = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)]
    tr = Tracks(clk, fr)
    be = C.StubConfirmer(default=0.9)
    be.attrib_answers, be.attrib_default, be.attrib_fail, be.attrib_fail_n = answers, 0.5, None, None
    if ground is not None:
        be.ground = ground
    st = Stub(clk, plans, yes=lambda q, k: 0.9)
    ev: list = []
    sp = F.SessionPeople(tr)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=C.ConfirmService(be), attrib="bac",
                     attrib_thr=0.5, policy="once", attrib_on_error="open", held=held)
    for i in select:
        sp.select_id(i, check=False)
    for r in rules:
        loop.submit(r)
    loop.run(until_s=10.0)
    loop.finish_confirms(5.0)
    return be, ev, loop


# ------------------------------------------------------------------ Req 1 & 2: person phrases only (F18 2a/2b)
@pytest.mark.parametrize("q,want", [
    ("Is it true that someone drinks?", "drinks"),
    ("Is it true that a man falls?", "falls"),
    ("Is it true that the woman sits down?", "sits down"),
    ("Is it true that the child drinks?", "drinks"),
    ("Is it true that he falls?", "falls"),
    ("Is it true that she waves?", "waves"),
    ("Is it true that they run?", "run"),
    ("Is he falling?", "is falling"),
    ("Is P1 waving?", "is waving"),
    ("Is the door opening?", ""),
    ("Is a laptop being closed?", ""),
    ("Is it true that the door opens?", ""),
    ("Does anyone wave?", ""),
])
def test_attrib_phrase_person_only_and_never_raw(q, want):
    got = attrib_phrase(q)
    assert got == want
    if got:
        pr = _bac_prompt(got)
        assert "this person Is " not in pr and "this person the door" not in pr


def test_rule_phrase_filters_non_person_and_strips_person_subject():
    e_door = WatchItem("door", "Is a door moving?")
    P.keep_user_wording([e_door], "tell me when the door opens")
    assert rule_phrase(e_door) == ""

    e_man = WatchItem("falling", "Is someone falling?")
    P.keep_user_wording([e_man], "tell me when a man falls")
    assert rule_phrase(e_man) == "falls"

    e_glasses = WatchItem("falling", "Is someone falling?")
    P.keep_user_wording([e_glasses], "tell me when the man with glasses falls")
    got = rule_phrase(e_glasses)
    assert got and "the man" not in got.lower() and "this person the " not in _bac_prompt(got)


def test_non_person_scene_rule_skips_attrib_and_ground():
    door = "tell me when the door opens"
    plans = {**PLANS, door: js("add", [("door opening", "Is the door opening?")])}
    ground_calls = []
    be, ev, loop = _bac_loop([door], {"P1": 0.9, "P2": 0.1}, plans=plans,
                             ground=lambda frames, phrase: ground_calls.append(phrase) or [])
    assert not be.attrib_calls
    assert not ground_calls
    assert any(e["type"] == "alert" and e["label"] == "door opening" for e in ev)
    assert loop._attrib_prefetch("door opening", 9.0) is None
    loop.ground_cfg = G.GroundCfg(label=True)
    assert loop._ground("door opening", 9.0) == {}


def test_person_noun_rule_reaches_bac_with_verb_phrase():
    text = "tell me when a man falls"
    plans = {**PLANS, text: js("add", [("man falling", "Is it true that a man falls?")])}
    be, ev, _ = _bac_loop([text], {"P1": 0.9, "P2": 0.1}, plans=plans)
    assert be.attrib_calls
    assert all(c["phrase"] == "falls" for c in be.attrib_calls)
    assert any(e["type"] == "alert" and e.get("people") == ["P1"] for e in ev)


# ------------------------------------------------------------------ Req 3, 4, 5: 'everyone' alerts & Held.c2_unnamed (F04 C4)
def test_everyone_alert_unselected_in_view_with_c2_unnamed_and_default_off():
    assert H.OFF.c2_unnamed is False
    _be, ev, _ = _bac_loop(["tell me when someone opens the door"], {"P1": 0.1}, select=(7,), held=H.Held(c2_unnamed=True))
    al = [e for e in ev if e["type"] == "alert"]
    assert al and al[0]["people"] == [] and al[0]["unnamed"] is True and al[0]["unselected_in_view"] == 1


def test_selected_person_passing_is_still_attributed():
    _be, ev, _ = _bac_loop(["tell me when someone opens the door"], {"P1": 0.9}, select=(7,), held=H.Held(c2_unnamed=True))
    al = [e for e in ev if e["type"] == "alert"]
    assert al and al[0]["people"] == ["P1"] and "unnamed" not in al[0]


# ------------------------------------------------------------------ Req 6 & 7: P10+ choice & _first_id (F20 C4)
def test_choice_positions_prevent_p10_collision():
    class _SplitDigitTok:
        def encode(self, s, add_special_tokens=False):
            return [10 + int(ch) for ch in s] if s.isdigit() else [99]

    tags = ["P1", "P10", "P11", "P12"]
    toks = F.choice_tokens(tags)
    assert toks == ["1", "2", "3", "4", "0"]
    ids = [VllmScorer._first_id(_SplitDigitTok(), t) for t in toks]
    assert len(set(ids)) == len(ids)
    q = F.choice_question("Is someone talking?", tags)
    assert "P1 = 1, P10 = 2, P11 = 3, P12 = 4" in q
    assert "= 10" not in q
    assert F.parse_choice([0.05, 0.7, 0.1, 0.1, 0.05], tags) == "P10"


def test_qwen2_tokenizer_choice_tokens_distinct_for_p10():
    if not QWEN2_TOK.exists():
        pytest.skip(f"missing {QWEN2_TOK}")
    from tokenizers import Tokenizer
    tok_raw = Tokenizer.from_file(str(QWEN2_TOK))
    tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: tok_raw.encode(s, add_special_tokens=add_special_tokens).ids)
    toks = F.choice_tokens(["P1", "P10"])
    ids = [VllmScorer._first_id(tok, t) for t in toks]
    assert len(set(ids)) == len(ids)
    with pytest.raises(RuntimeError, match="expected single token"):
        VllmScorer._first_id(tok, "10")
