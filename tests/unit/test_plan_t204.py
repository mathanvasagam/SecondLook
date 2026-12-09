"""T204: the plan keeps the user's wording. Model outputs are recorded (logs/live_final, M138); no GPU."""
import json

import pytest

from secondlook.watch.plan import EVENTS_SYSTEM, WatchItem, action_phrase, keep_user_wording, plan_chain


def run(instruction, events, current=()):
    """plan_chain with recorded step answers; `events` is the recorded events answer."""
    steps = {"mode": {"mode": "replace"}, "choice": {"asks_choice": False, "options": []}, "events": {"events": events}}
    return plan_chain(lambda system, user, schema, step: json.dumps(steps[step]), instruction, list(current))


def test_the_m138_output_that_dropped_or_holding_is_repaired():
    # recorded: label "person carrying object", question without "or holding" (confirm p_x 0.7982 on every window)
    p = run("tell me when someone is carrying or holding an object",
            [{"label": "person carrying object", "question": "Is a person carrying an object?"}])
    assert [w.question for w in p.watch] == ["Is someone carrying or holding an object?"]
    assert any("lacks ['holding']" in n for n in p.notes)


def test_a_question_that_keeps_every_word_is_not_touched():
    q = "Is someone carrying or holding an object?"
    p = run("tell me when someone is carrying or holding an object", [{"label": "carrying or holding object", "question": q}])
    assert p.watch == [WatchItem("carrying or holding object", q)] and not any("lacks" in n for n in p.notes)


@pytest.mark.parametrize("instruction, question, repaired", [
    ("let me know if a dog is chewing the red shoe", "Is a dog chewing the shoe?",            # the colour was dropped
     "Is it true that a dog is chewing the red shoe?"),
    ("tell me when someone is picking up a cup", "Is someone lifting a cup?",                 # the action was changed
     "Is someone picking up a cup?"),
])
def test_a_dropped_or_changed_word_gives_the_users_phrase(instruction, question, repaired):
    assert run(instruction, [{"label": "x", "question": question}]).watch[0].question == repaired


def test_a_phrase_that_is_not_an_ing_action_is_asked_as_it_is_written():
    p = run("tell me when the kettle boils over", [{"label": "kettle", "question": "Is the water hot?"}])
    assert p.watch[0].question == "Is it true that the kettle boils over?"


def test_inflections_are_not_missing_words():
    p = run("tell me when a cat jumps on the shelf", [{"label": "cat on shelf", "question": "Is a cat jumping on the shelf?"}])
    assert p.watch[0].question == "Is a cat jumping on the shelf?"


def test_the_choice_clause_is_not_part_of_the_phrase():
    assert action_phrase("tell me when a car arrives, and say whether it is red or blue") == "a car arrives"
    assert action_phrase("tell me when the kettle boils over or a cat jumps on the shelf") == \
        "the kettle boils over or a cat jumps on the shelf"
    assert action_phrase("what did P1 do") == ""


def test_two_events_are_checked_clause_by_clause_only_when_they_line_up():
    a = WatchItem("car arriving", "Is a car arriving?")
    b = WatchItem("dog barking", "Is an animal making noise?")
    notes = keep_user_wording([a, b], "tell me when a car arrives and a dog is barking loudly")
    assert a.question == "Is a car arriving?" and b.question == "Is it true that a dog is barking loudly?" and len(notes) == 1
    # one clause for two events (an "or" in one sentence): nothing is guessed
    c, d = WatchItem("kettle", "Is it?"), WatchItem("cat", "Is it?")
    assert keep_user_wording([c, d], "tell me when the kettle boils over or a cat jumps on the shelf") == [] and c.question == "Is it?"


def test_the_prompt_asks_for_the_whole_wording():
    assert "EVERY action, alternative" in EVENTS_SYSTEM and "window opened or closed" in EVENTS_SYSTEM


# ---------------------------------------------------------------------------------------------- T242 (audit C)
JUDGE = "Is it true that this person {} in this interval?"      # scripts/modal_vjlm_confirm.py builds the person check from the phrase


def _person_rule(text):
    from secondlook.watch import focus as F
    from secondlook.watch.loop import WatchLoop, rule_phrase
    from secondlook.watch.plan import fast_plan
    scope, ptext = F.split_scope(text, None)
    plan = fast_plan(ptext, [])
    WatchLoop._scope_plan(plan, scope)
    return scope, plan.watch[0], rule_phrase(plan.watch[0])


@pytest.mark.parametrize("text, phrase", [
    ("Tell me when P1 drinks", "drinks"),
    ("tell me when P1 leaves", "leaves"),
    ("tell me when P1 falls down", "falls down"),
    ("Watch P1 for standing up", "is standing up"),
    ("tell me when P2 is drinking water", "is drinking water"),
    ("P1: drinking", "is drinking"),
    ("P3: opens the door", "opens the door"),
    ("let me know when P1 sits down.", "sits down"),
])
def test_t242_the_judge_gets_one_question_with_the_action(text, phrase):
    scope, item, got = _person_rule(text)
    assert scope.startswith("P") and item.phrase == phrase and got == phrase
    assert JUDGE.format(got).count("Is it true") == 1 and "?" not in got      # C-1: no question inside the question


def test_t242_old_rules_without_a_phrase_and_the_model_path():
    from secondlook.watch.loop import attrib_phrase, rule_phrase
    assert attrib_phrase("Is it true that someone drinks?") == "drinks"
    assert attrib_phrase("Is it true that the person falls down?") == "falls down"
    assert rule_phrase(WatchItem("x", "Looking at person P1 (outlined): Is it true that someone drinks?",
                                 scene_q="Is it true that someone drinks?")) == "drinks"
    ev = [WatchItem("drinking", "Is someone drinking a cup?")]
    keep_user_wording(ev, "tell me when someone drinks water")
    assert ev[0].phrase == "drinks water"


NOISE = ["Thank you for watching.", "you", "Bitte sag mir wenn jemand trinkt", "Thanks for watching!", "Subscribe to my channel",
         "okay", "hmm", "so yeah", "I'm going to get coffee", "what a day", "Merci beaucoup", "Gracias", "the weather is nice today",
         "he said nothing", "bye", "see you later", "music", "[BLANK_AUDIO]", "is it raining", "Untertitel der Amara.org-Community"]
REAL = ["tell me when someone sits down", "let me know if anyone picks up a phone", "watch for a person eating", "stop watching the door",
        "clear the watch list", "forget everything", "also watch for falling", "notify me when the kettle boils",
        "alert me when a child enters the room", "P1: drinking", "only tell me when someone falls", "remove the door rule",
        "no longer watch drinking", "watch P2 for waving", "warn me if someone runs", "ping me when the dog barks", "ignore the door",
        "drop drinking", "add someone sleeping", "the person opens the door",
        "track the red shirt guy and update on any action he does", "monitor the door", "keep an eye on the bottle",
        "detect when someone falls"]


def test_t242_text_that_is_not_an_instruction_never_reaches_the_planner():
    from secondlook.watch.plan import NOT_INSTRUCTION, FastPlanner, PlanError, is_instruction
    assert not [t for t in NOISE if is_instruction(t)] and not [t for t in REAL if not is_instruction(t)]

    class Inner:
        calls = 0

        def plan(self, text, current):
            Inner.calls += 1
            raise AssertionError("the model must not be asked")
    fp = FastPlanner(Inner(), log=lambda *a, **k: None)
    for t in NOISE:
        with pytest.raises(PlanError, match="did not catch an instruction"):
            fp.plan(t, ["someone drinking"])
    assert Inner.calls == 0 and "tell me when someone sits down" in NOT_INSTRUCTION


def test_t293_the_mode_step_cannot_answer_none():
    # T293 replaces T242's "the mode step can answer none": the planner models answered it for valid instructions; noise is
    # rejected by is_instruction in FastPlanner (test above), not by the model
    from secondlook.watch.plan import PlanError
    asked = []

    def ask(system, user, schema, step):
        asked.append(step)
        assert "none" not in schema["properties"]["mode"]["enum"] and "none:" not in system
        return '{"mode": "none"}'
    with pytest.raises(PlanError, match="unknown mode 'none'"):
        plan_chain(ask, "tell me something nice", ["someone drinking"])
    assert asked == ["mode"]


def test_t242_near_duplicate_rules_are_one_rule():
    from secondlook.watch.plan import Plan, apply_plan, rule_key
    assert rule_key("someone drinking") == rule_key("anyone drinking") == rule_key("someone drinks") == rule_key("a person is drinking")
    assert rule_key("someone drinking") != rule_key("someone eating")
    assert rule_key("thing0 happens") != rule_key("thing1 happens")      # a word with a digit is not stemmed away
    cur = [WatchItem("someone drinking", "Is someone drinking?")]
    for label, q in (("anyone drinking", "Is someone drinking?"), ("someone drinks", "Is it true that someone drinks?"),
                     ("sipping", "Is someone drinking?")):
        new, _ = apply_plan(Plan("add", [WatchItem(label, q)]), cur, None)
        assert [w.label for w in new] == ["someone drinking"], label      # C-6: kept once, one alert per sip
    p1 = WatchItem("someone drinking (P1)", "Is person P1 (outlined) drinking?", scope="P1")
    new, _ = apply_plan(Plan("add", [p1]), cur, None, "P1")
    assert len(new) == 2                                                   # another scope is another rule
    new, _ = apply_plan(Plan("add", [WatchItem("someone eating", "Is someone eating?")]), cur, None)
    assert len(new) == 2


def test_t242_stop_watching_a_person_and_two_people_in_one_instruction():
    from secondlook.watch import focus as F
    from secondlook.watch.plan import apply_plan, fast_plan
    scope, ptext = F.split_scope("stop watching P1", None)
    p = fast_plan(ptext, ["someone drinking (P1)", "someone eating"])
    assert scope == "P1" and p is not None and p.mode == "clear"           # C-12: no model call
    cur = [WatchItem("someone drinking (P1)", "q", scope="P1"), WatchItem("someone eating", "q2")]
    assert [w.label for w in apply_plan(p, cur, None, "P1")[0]] == ["someone eating"]
    assert F.named_people("watch P1 and P2 for waving") == ["P1", "P2"]    # C-16
    assert F.named_people("tell me when P1 hugs person 2") == ["P1", "P2"]
    assert F.named_people("tell me when P1 drinks, P1 only") == ["P1"]
