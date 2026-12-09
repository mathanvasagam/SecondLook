"""Deadline rules ("alert if P1 doesn't drink water within 5 seconds from now"): the action is watched; it happening in time ends the
rule without an alert; the time passing without it raises a missed check."""
from __future__ import annotations

import pytest

make_loop = pytest.importorskip("test_infer_t215", reason="the live-loop test helper is not in this repository").make_loop

from secondlook.watch import temporal as TM
from secondlook.watch.plan import WatchItem


def test_the_deadline_and_the_action_are_read_from_the_words():
    for text, want_text, due in (("alert if p1 doesnt drink water after 5 seconds from now", "alert if p1 drink water", 5),
                                 ("tell me if P1 does not take medicine within 10 minutes", "tell me if P1 take medicine", 600),
                                 ("alert if p1 doesn't sit down 5 seconds from now", "alert if p1 sit down", 5)):
        r = TM.parse_temporal(text)
        assert (r.text, r.due_s, r.hold_s) == (want_text, due, 0), text
    assert TM.parse_temporal("tell me if someone stays on the floor for 30 seconds").due_s == 0          # a hold, not a deadline
    assert TM.parse_temporal("alert if nobody is in the kitchen for 2 hours").absent_s == 7200            # an absence, as before
    assert TM.parse_temporal("tell me when P1 drinks water within 5 seconds").due_s == 0                  # no negation: no deadline


def test_in_time_is_quiet_and_missed_raises_a_missed_check():
    clk, _be, ev, lp = make_loop()
    met = WatchItem(label="drinks water (P1)", question="Is P1 drinking water?", scope="P1", due_s=5.0, due_at=lp._rel() + 5.0)
    missed = WatchItem(label="sits down (P1)", question="Is P1 sitting down?", scope="P1", due_s=5.0, due_at=lp._rel() + 5.0)
    lp.items = [met, missed]
    assert lp._emit_alert({"t": 1.0, "label": met.label}, {"_win": {}}) is False          # the action, in time: no alert
    assert not [e for e in ev if e["type"] == "alert"] and any(e["type"] == "deadline_met" for e in ev)
    lp._check_deadlines()
    assert [w.label for w in lp.items] == [missed.label]                                      # the met rule ended
    clk.t += 6.0
    lp._check_deadlines()
    miss = [e for e in ev if e["type"] == "routine_missed"]
    assert len(miss) == 1 and miss[0]["what"] == missed.label and miss[0]["person"] == "P1" and miss[0]["by"] == "within 5 s"
    assert lp.items == [] and not [e for e in ev if e["type"] == "alert"]


def test_the_model_reads_the_kind_and_the_words_give_the_number():
    """merge_time: the planner model decides the kind for any wording; the one duration in the words gives the number; a deadline's
    action is positive; a "deadline" with nothing missing in the words and a code-read hold is a hold; no duration word: none."""
    def m(kind, secs=0, rest="", a="", b=""):
        return {"kind": kind, "seconds": secs, "from": a, "to": b, "rest": rest}
    t = "give him 5 minutes to drink water, otherwise tell me"
    r = TM.merge_time(t, TM.parse_temporal(t), m("deadline", 60, "tell me if he drinks water"))
    assert (r.due_s, r.text) == (300, "tell me if he drinks water")                 # the words' 5 minutes, not the model's 60 s
    t = "wait 2 minutes and if nobody has opened the door, alert me"
    r = TM.merge_time(t, TM.parse_temporal(t), m("deadline", 120, "if nobody has opened the door, alert me"))
    assert (r.due_s, r.text) == (120, "if someone has opened the door, alert me")   # watched positively
    t = "warn me if the door stays open for over 30 seconds"
    r = TM.merge_time(t, TM.parse_temporal(t), m("deadline", 30, "warn me if the door stays open"))
    assert (r.hold_s, r.due_s) == (30, 0)
    t = "notify me if the baby cries between 9 pm and 6 am"
    r = TM.merge_time(t, TM.parse_temporal(t), m("deadline", 60, "notify me if the baby cries", "21:00", "06:00"))
    assert (r.due_s, r.hold_s) == (0, 0) and r.hours == [(1260, 360)]
    t = "tell me when P1 drinks water"
    assert TM.merge_time(t, TM.parse_temporal(t), None).text == t                     # no model answer: the code's reading


def test_a_time_after_person_is_not_a_person_number():
    from secondlook.watch import focus as F
    assert F.named_people("P2: give this person 20 seconds to drink some water, otherwise tell me") == ["P2"]
    assert F.named_people("watch person 2 for falls") == ["P2"] and F.named_people("give the person 5 min to stand up") == []


def test_a_label_the_instruction_did_not_name_never_enters_the_rule():
    t = "give this person 20 seconds to drink some water, otherwise tell me"
    r = TM.merge_time(t, TM.parse_temporal(t), {"kind": "deadline", "seconds": 20, "from": "", "to": "",
                                                "rest": "tell me if P1 drinks some water"})
    assert r.text == "tell me if the person drinks some water" and r.due_s == 20
