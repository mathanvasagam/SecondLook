"""T305: does memory v2 answer questions about the past, and what does it cost the alert checks?

    python-ml scripts/bench_memory_t305.py --dry-run --rule <set>            (CPU: the videos, the questions and the cost; no Modal)
    python-ml scripts/bench_memory_t305.py --dry-run --rule t323 [--brief]   (T323: set D, its counts per kind, role and cost)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_memory_t305.py::bench_main --rule <set>   (one L40S: the paid run, after review)

`--rule` is required on both (T323 send-back 1: no default, so neither takes set D, the held-out decision set, by accident).

One stream of about 6 minutes from 10-12 Charades v1 validation videos (Volume lv-bench /charades/Charades_v1_480, local labels
data/charades/Charades_v1_test.csv), concatenated; every video's action intervals and human description shifted to stream time. The
stream is pushed at real time into the live service as the phone would push it (`modal_live.start_service`, the live config with
LV_LIVE_CONFIRM=inproc, memory v2 on: person and appearance captions, scene captions, keyframes, asker v2; speech and voice off), with
two alert rules on so the alert checks run. Scene captions alternate off / on in 30 s blocks of stream time, starting with off (T306).
After the stream: 20 questions written by a fixed rule from the labels (`make_questions`), asked through the live asker one after the
other.

Score (fixed before the run, tickets/T305.md): a "when" answer passes when its time (the asker's `at_ms`, else a clock time in the
answer) falls inside the labelled interval +-3 s; a "what" answer passes when it names the labelled action (verb stem through
`memory.keys_of`, or a listed synonym, and the object when the class has one); an object answer when it names the object.
Also: alert-check tick (`loop.windows` seconds) p50 / p95 with scene captions on vs off; caption and scene-caption coverage; lock
waits behind captions; ask latency p50 / p95. Adoption rule: at least 12 of 20 pass, ask p95 at most 4 s, and the tick p95 of the
scene-on blocks at most 20% above the paired off blocks.

The speed comparison (T306, fixed before any run; the T305 run paired minutes against a stream start on the wrong clock and held the
warm-up in an "on" minute): stream time [0, WARMUP_S) is the warm-up and is not counted for either arm (it alternates like the rest,
so both arms warm up). Blocks of BLOCK_S seconds alternate off, on, off, on from stream second 0; block 2j (off) is paired with block
2j + 1 (on), from the first pair after the warm-up. A tick counts by the stream time of its window end (`loop.windows` "end", loop
time, minus the loop time of stream second 0); ticks within GUARD_S after a block starts are dropped (a scene caption begun in the
previous block may still hold the GPU lock: T305 hold p95 0.58 s), and so are ticks after the stream ends. A pair counts when both
blocks have at least MIN_BLOCK_TICKS ticks. p95 of all counted on ticks vs all counted off ticks; fewer than MIN_PAIRS pairs: no ratio,
and the tick check fails (not measured). The thresholds are unchanged.

T307 score (fixed before any run; `score_similar`, `right_classes`, `tick_check`, `adopt2`; the T305 keyword score `score` stays as a
second column, "pass_keyword"):
- Any active label counts. The right answers of a before / after question are every Charades class of the target's video with an
  action active (overlapping) in the target's labelled interval [start, end], less the anchor's class (the question names it). A
  "when" answer passes when its time (the asker's `at_ms`, else a clock time in the answer) falls inside any instance of the asked
  class in the stream, +-WHEN_TOL_T307_S (2 s). An object question's right answers are the classes whose object words
  (`object_words`) share a word with the expected object's.
- Similarity, not words. The answer text is classified over the 157 Charades class names (assets/eval/charades157_text.json, "/"
  read as " or ") by cosine with the meaning model of memory v2 (recall.TEXT_MODEL, zero-shot, no threshold); it passes when one of
  its top SIM_TOP (3) classes is a right answer. The text classified: the answer without the asker's "[used: ...]" part and without
  clock times; for before / after also without the anchor's phrase as the question says it, and the anchor's class is not a
  candidate (an answer that repeats the question says nothing). An empty answer, an error or a "Not observed" answer fails.
  "pass_top1" (the top class alone is a right answer; "when" as "pass") is reported next to it, not used for adoption.
- Ticks (T307): per counted pair the off and on blocks' median and p95; on is slower in a pair when both its median and its p95 are
  above the off block's. The tick check passes when on is not slower in more than half of the pairs, with at least
  MIN_PAIRS_T307 (5) pairs. The pooled p95 ratio is reported, not used (M191: it turned on one or two spikes).
- Adoption (`adopt2`): at least 12 / 20 by the T307 score, ask p95 at most 4 s, and the tick check.

T309 speed blocks (fixed before the run, tickets/T309.md design C; M194 had 4 pairs from 30 s blocks): blocks of BLOCK_S_T309 (20 s)
counted from the end of the WARMUP_S warm-up (stream second 60 starts block 0, off; scene captions alternate on the same grid in
the warm-up, so both arms warm up), so a 345 s stream gives 7 pairs. Everything else is the T306 / T307 rule (guard, MIN_BLOCK_TICKS,
per-pair slower test, MIN_PAIRS_T307). T309 diagnostic (design D, not part of the score): per question the verify step's candidate
count, the rank and p(yes) of the moment used, and whether the expected window (the anchor's instance for before / after, the asked
class's instances for when / object, +-WHEN_TOL_T307_S) was among the moments checked (`verify_diag`).

T310 (fixed before any run, tickets/T310.md): (A) the scorer fails a "not seen" answer before the similarity or time step
(`not_seen`: a negation from NEGATIONS in the same sentence as the asked event's head verb or object, NOT_IDIOMS such as "not long
after" excepted; the asker's uncertain note removed first); the pre-T310 scorer is reported as "pass_pre_t310". (C) The questions
are set B (QUESTION_RULE_T310, the committed assets/eval/memory_t310_questions.json), from videos no earlier memory bench used.
(D) The summary adds set B's chance rate, the pre-T310 count and its chance, and the chooser diagnostic (`chooser_diag`: whether the
earliest, the strongest and the strongest-run rule pick a moment in the expected window; the asker uses strongest-run).

T312 (tickets/T312.md; the scorer, the adoption rule and the tick rule are unchanged): the questions are set C (QUESTION_RULE_T312, the
committed assets/eval/memory_t312_questions.json, the default). The summary adds the verify time per kind with the images and items
(`verify_summary`: anchors and "when" are now checked on frame pairs) and the stream-edge check (`edge_check`, from the keyframe times
the run now stores in keyframes.json, the rows and the checked moments).

T314 (tickets/T314.md; fixed before the rescore of the stored runs, then applied unchanged; no threshold read from stored answers):
- Grounded pass (GROUNDED_RULE). `pass_grounded` = `pass` (the text-only T307 / T310 score, kept as a reported column) AND the
  answer's evidence comes from the target: its [from_ms, to_ms] window, or the verify moment it used (verify.spans[verify.used],
  status ok), overlaps the target interval within +-WHEN_TOL_T307_S. Target: the asked class's labelled instance for when / object;
  the expected label span [expected.start, expected.end] (the action after or before the anchor) for before / after. No wall0 or no
  window: not grounded. The summary's headline and `adopt2` use `pass_grounded`.
- Anchor strip (`strip_phrase`): the anchor phrase is matched word by word on stems (memory.stem), a determiner (DETERMINERS) between
  two words optional and interchangeable; an object question's own verb phrase (the question's words, else `lead`) is stripped the
  same way before classification.
- "when": the primary time only (the asker's `at_ms`, else the first clock time of the answer) is scored; other listed times are
  reported (`stream_s`) and rescue nothing.
- `not_seen`: n't contractions (after the apostrophe is normalised), "no sign", "no evidence", "no indication", and a bare "no"
  within three words before the asked event's verb or object are negations; a "not ... until <clock time>" clause is temporal and
  removed first; a contrast ", not Y" (or ", but not Y") after a clause with no negation denies Y only: it is removed, and the
  answer is a denial when Y names the asked event's verb or object.
- Ticks (`tick_check`, TICK_RULE_T314): per counted pair, on is slower at a percentile when its block value is above off's; the p50
  and the p95 are each a paired sign test across pairs (ties left out, two-sided exact p, `sign_test_p`). The check fails when a
  percentile is slower in a majority of the pairs with p < ALPHA_T314 (0.05), or with fewer than MIN_PAIRS_T314 pairs (6: the fewest
  pairs whose two-sided p can fall below 0.05). `pctl` is nearest-rank; a p95 of fewer than 20 ticks is the block maximum and is
  labelled `p95_is_max`. The T307 both-percentiles count and verdict are reported only ("slower_t307", "pass_t307").

T323 (tickets/T323.md; fixed before any run on set D):
- Set D (QUESTION_RULE_T323, `make_questions_t323`, the committed assets/eval/memory_t323_questions.json, written once by
  `--write-set-d`): 82 questions on a 600-720 s stream of Charades videos no earlier memory set used and not in
  configs/bench_charades_v1.json. Kinds: before / after, when, object (the T308 rule) and who, negative, time_window, repeat.
- The new kinds are scored by SCORE_RULE_T323 (`score_t323`; who needs the run's rows, read before the questions).
- Set roles (SET_ROLES, in every plan and run summary): the T305 set and set A dev, set B dev (read in M198), set C held-out with
  overlap (unread), set D the held-out decision set.
- Adoption on set D (ADOPT_RULE_T323, `adopt_t323`): the grounded count with its Wilson 95% interval and a paired exact sign test
  against the control on the same questions (Decision 53); the 12-of-20 threshold is not used there.

Only stdlib (+ modal) at the top level; modal_live and the secondlook modules are imported where they are used.
"""
import argparse
import datetime
import itertools
import json
import math
import os
import pathlib
import random
import re
import sys
import threading
import time

try:
    import modal
except ImportError:  # the tests and the dry run need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts", str(ROOT / "src"), "/repo/src"):
    if pathlib.Path(_d).is_dir() and _d not in sys.path:
        sys.path.insert(0, _d)

CSV_PATH = ROOT / "data" / "charades" / "Charades_v1_test.csv"
# T313: the usable rows of CSV_PATH (`usable`; columns ROWS_FIXTURE_COLUMNS), gzip, for the unit tests where the CSV is not
# (the Setup image is git-tracked files only). Rebuilt by scripts/build_bench_rows_t313.py; never read by a bench run.
# ROWS_FIXTURE_COLUMNS: every column this module reads from a CSV row (`usable`, `stream_of`, `pick_videos`); a new row read
# here adds its column here and the fixture is rebuilt, or the fixture silently differs from the CSV.
ROWS_FIXTURE = ROOT / "assets" / "eval" / "charades_v1_test_bench_rows.csv.gz"
ROWS_FIXTURE_COLUMNS = ("id", "verified", "length", "actions", "descriptions", "objects")
NAMES_PATH = ROOT / "assets" / "eval" / "charades157_text.json"
VIDEOS_REMOTE = "/charades/Charades_v1_480"      # on lv-bench, mounted at modal_live.BENCH
SEED = 305
N_VIDEOS = (10, 12)
STREAM_S = (330.0, 400.0)          # the stream's length: about 6 minutes
VIDEO_S = (20.0, 45.0)             # a video's length
N_BEFORE_AFTER, N_WHEN, N_OBJECT = 10, 5, 5
WHEN_TOL_S = 3.0
NEAR_GAP_S = 10.0                  # before / after: the next action starts at most this long after the previous one ends
BLOCK_S = 30.0                     # T306: scene captions off in even blocks of stream time, on in odd ones (off first)
WARMUP_S = 60.0                    # T306: not counted for either arm
GUARD_S = 1.0                      # T306: ticks this soon after a block switch are dropped
MIN_BLOCK_TICKS = 8                # T306: a pair counts when both blocks have this many ticks (T305: ~15 per 30 s)
MIN_PAIRS = 4                      # T306: fewer counted pairs: no ratio (the tick check fails)
BLOCK_S_T309 = 20.0                # T309: the block length of the bench run, counted from the end of the warm-up
TAIL_S = 8.0                       # seconds after the stream before the questions (the last captions and rows are written)
RULES = ("sits down", "drinks from a cup, glass or bottle")      # two alert rules (sentences of configs/bench_charades_v1.json)
ADOPT = {"min_pass": 12, "ask_p95_s": 4.0, "tick_p95_ratio": 1.20}
VAGUE = {"something", "somewhere", "someone", "some", "of", "a", "an", "the", "on", "in", "at", "from", "to", "into", "onto", "with",
         "through", "out", "off", "up", "down", "outside", "inside", "their", "his", "her", "own", "else", "and", "or", "themselves",
         "himself", "herself", "itself", "while", "other"}
# "a listed synonym": verb stems a correct answer may use for the labelled verb (fixed before the run)
SYNONYMS = {"sit": ("seat", "seated"), "stand": ("rise", "get up", "getting up"), "walk": ("go", "move", "step"), "drink": ("sip",),
            "eat": ("chew", "bite", "snack"), "lie": ("lay", "lying"), "look": ("watch", "gaze", "stare", "view"), "watch": ("look", "view"),
            "hold": ("carry", "grasp", "grip"), "put": ("place", "set", "lay"), "take": ("pick", "grab", "remove", "get"),
            "throw": ("toss",), "tidy": ("clean", "arrange", "organize", "fold"), "close": ("shut",), "open": ("unlock",),
            "play": ("use", "type", "tap"), "work": ("type", "use"), "laugh": ("smile",), "sneez": ("cough",), "run": ("jog",),
            "dress": ("put on", "wear"), "undress": ("take off",), "snuggl": ("hug", "cuddle"), "talk": ("speak", "chat"),
            "wash": ("rinse", "clean"), "cook": ("stir", "fry"), "fix": ("repair", "adjust"), "turn": ("switch",), "pour": ("fill",),
            "smil": ("laugh",), "grasp": ("hold", "grab"), "lean": ("rest",), "read": ("look", "flip")}
# cost (the formula of scripts/bench_charades.py: container seconds x L40S + 8 cores + 32 GiB rates; prices docs/MODAL_COST_POLICY.md)
RATE_PER_S = 0.000542 + 8 * 0.0000131 + 32 * 0.00000222
ASSUME_START_S = 214.0             # T252: one live service start (not a measurement of this script)
ASSUME_ASK_S = 4.0                 # per question (the adoption bound; not measured yet)
TIMEOUT_S = 1500      # the earlier sets (T305 / A / B / C): worst case near 1.1 USD; their runs took 580-720 s
TIMEOUT_S_T323 = 2100      # T323: set D only (82 questions, a ~11 min stream; estimate ~1220 s)
# T323 (send-back 1): the run function's cap per question set (bench_main passes it with Function.with_options)
TIMEOUT_S_BY_SET = {"t305": TIMEOUT_S, "t308": TIMEOUT_S, "t310": TIMEOUT_S, "t312": TIMEOUT_S, "t323": TIMEOUT_S_T323}


# ------------------------------------------------------------------ the stream and the questions (tested)

def parse_actions(s: str) -> list[tuple[str, float, float]]:
    out = []
    for part in (s or "").split(";"):
        f = part.split()
        if len(f) == 3:
            out.append((f[0], float(f[1]), float(f[2])))
    return sorted(out, key=lambda x: (x[1], x[2], x[0]))


def read_rows(path=None) -> list[dict]:
    """The rows of `path` (default: CSV_PATH, read at call time; the bench run reads the full CSV and fails here when it is missing).
    T313: a ".gz" path is read through gzip (ROWS_FIXTURE: the unit tests only, where they point CSV_PATH at it)."""
    import csv
    import gzip
    path = pathlib.Path(CSV_PATH if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: the bench reads the Charades v1 validation labels (git-ignored data)")
    with (gzip.open(path, "rt", newline="") if path.suffix == ".gz" else open(path, newline="")) as fh:
        return list(csv.DictReader(fh))


def class_names(path=NAMES_PATH) -> dict[str, str]:
    d = json.loads(pathlib.Path(path).read_text())
    return dict(zip(d["ids"], d["texts"], strict=True))


def usable(r: dict) -> bool:
    try:
        length = float(r.get("length") or 0)
    except ValueError:
        return False
    return (r.get("verified") == "Yes" and VIDEO_S[0] <= length <= VIDEO_S[1] and len(parse_actions(r.get("actions", ""))) >= 2
            and bool((r.get("descriptions") or "").strip()) and bool(sequences(parse_actions(r.get("actions", "")))))


def sequences(acts) -> list[tuple]:
    """Consecutive actions (A, B) of one video with different classes, B starting at most NEAR_GAP_S after A ends and not before A is
    mostly over (1 s overlap allowed): what a before / after question can be asked about. `acts`: (cls, start, end) or dicts."""
    norm = sorted(((a["cls"], a["start"], a["end"]) if isinstance(a, dict) else tuple(a) for a in acts), key=lambda x: (x[1], x[2]))
    return [(a, b) for a, b in itertools.pairwise(norm) if a[0] != b[0] and b[1] >= a[2] - 1.0 and b[1] - a[2] <= NEAR_GAP_S]


def stream_of(videos: list[dict]) -> list[dict]:
    """The videos one after the other: each one's offset, length, actions (class, start, end in stream seconds, clipped to the video)
    and its description and objects."""
    out, t = [], 0.0
    for r in videos:
        length = float(r["length"])
        acts = [{"cls": c, "start": round(t + max(0.0, s), 2), "end": round(t + min(length, e), 2)}
                for c, s, e in parse_actions(r["actions"]) if min(length, e) > max(0.0, s)]
        out.append({"video": r["id"], "offset_s": round(t, 2), "length_s": length, "actions": acts,
                    "description": r.get("descriptions", ""), "objects": [o for o in (r.get("objects") or "").split(";") if o]})
        t += length
    return out


def clean_name(name: str) -> str:
    """A class name as a gerund phrase: "someone is cooking something" -> "cooking something" (slash alternatives kept)."""
    return re.sub(r"^someone (is )?", "", name.strip().lower())


def _alts(token: str) -> list[str]:
    """"cup/glass/bottle" -> [cup, glass, bottle]; "towel/s" -> [towel] (a plural ending is no alternative)."""
    return [a for a in re.sub(r"[^a-z/]", "", token).split("/") if a and a not in ("s", "es")]


def phrase(name: str) -> str:
    """The class name as the questions say it: the verb's last slash alternative ("watching/looking at" -> "looking at"), the first
    of every other group ("holding a towel/s" -> "holding a towel")."""
    toks = [_alts(t) for t in clean_name(name).split()]
    return " ".join(a[-1] if i == 0 else a[0] for i, a in enumerate(toks) if a)


def gerund(text: str) -> str:
    """T308: the first word as an -ing form when it is a bare verb ("wash a dish" -> "washing a dish"; one Charades name, c121, has no
    -ing form, and its T305 question read "What was someone wash?")."""
    words = text.split()
    if not words or words[0].endswith("ing"):
        return text
    w = words[0]
    words[0] = (w[:-1] if w.endswith("e") and not w.endswith("ee") else w) + "ing"
    return " ".join(words)


def verb_alts(name: str) -> list[str]:
    return _alts(clean_name(name).split()[0])


def object_words(name: str) -> list[str]:
    """Every alternative of the first two content words after the verb ("drinking from a cup/glass/bottle" -> [cup, glass, bottle];
    "taking some medicine" -> [medicine]; "eating something" -> [])."""
    out: list[str] = []
    groups = 0
    for t in clean_name(name).split()[1:]:
        alts = [a for a in _alts(t) if a not in VAGUE and not a.endswith("ing")]      # "going from standing to sitting": no object
        if alts:
            out += alts
            groups += 1
            if groups == 2:
                break
    return out


def lead(name: str) -> str:
    """The words of `phrase` before the first object word: "drinking from a cup" -> "drinking from", "making a sandwich" -> "making"."""
    words = phrase(name).split()
    objs = set(object_words(name))
    cut = next((i for i, w in enumerate(words) if w in objs), len(words))
    return " ".join(w for w in words[:cut] if w not in ("a", "an", "the", "some", "their", "his", "her"))


def action_keys(name: str) -> tuple[list[str], list[str]]:
    """(verb stems, object stems) of a class name, through memory.keys_of / stem (the asker's own matching keys)."""
    from secondlook.watch import memory as M
    return [M.keys_of(v, None)[0] for v in verb_alts(name)], [M.stem(w) for w in object_words(name)]


def _round_robin(groups: list[list]) -> list:
    out, i = [], 0
    while any(i < len(g) for g in groups):
        out += [g[i] for g in groups if i < len(g)]
        i += 1
    return out


QUESTION_RULES = ("t305", "t308")
QUESTION_RULE_T308 = (
    "T308 (fixed before any run): as T305, except that a before / after anchor's class occurs exactly once in the stitched stream "
    "(one video, one instance), as a 'when' class and an object class already must. The right answers of a before / after question "
    "are every action of the target's video active in the expected window (the T307 score, top-3, chance rate reported). The 20 "
    "questions come from the T305 bench's 11 videos when the rule makes 20 there; else from the first complete draw of the same rule "
    "(`pick_videos`, seed 305, Charades v1 validation). No question is chosen by looking at stored answers.")


def make_questions(stream: list[dict], names: dict[str, str], rule: str = "t308",
                   n: tuple[int, int, int] = (N_BEFORE_AFTER, N_WHEN, N_OBJECT)) -> list[dict]:
    """The 20 questions by the fixed rule. Before / after (10, alternating, round robin over the videos): consecutive actions A, B of
    one video, different classes, B starting at most NEAR_GAP_S after A ends and not before A is mostly over; the anchor is the first
    occurrence of its class in the stream (rule "t305") or (rule "t308", QUESTION_RULE_T308) a class that occurs once in the stream;
    the expected answer is the other action. When (5): classes that occur exactly once in the stream. Object (5): classes whose first
    word (the verb) is unique in the stream and whose object appears in that video's human description.
    -> [{"id", "kind", "text", "expected": {...}}]. T323: `n` = (before + after, when, object) counts (default 10, 5, 5)."""
    if rule not in QUESTION_RULES:
        raise ValueError(f"rule is one of {QUESTION_RULES}, not {rule!r}")
    first: dict[str, float] = {}
    count: dict[str, int] = {}
    verbs: dict[str, set] = {}
    for seg in stream:
        for a in seg["actions"]:
            first.setdefault(a["cls"], a["start"])
            count[a["cls"]] = count.get(a["cls"], 0) + 1
            verbs.setdefault(verb_alts(names[a["cls"]])[0], set()).add(a["cls"])
    pairs_by_video, when_by_video, obj_by_video = [], [], []
    for seg in stream:
        acts = sorted(seg["actions"], key=lambda a: (a["start"], a["end"]))
        key = {(a["cls"], a["start"], a["end"]): a for a in acts}
        pairs_by_video.append([(key[a], key[b]) for a, b in sequences(acts)])
        when_by_video.append([a for a in acts if count[a["cls"]] == 1 and a["end"] - a["start"] >= 2.0])
        desc = seg["description"].lower()
        obj_by_video.append([a for a in acts if count[a["cls"]] == 1 and len(verbs[verb_alts(names[a["cls"]])[0]]) == 1
                             and object_words(names[a["cls"]]) and any(re.search(rf"\b{re.escape(w)}", desc)
                                                                      for w in object_words(names[a["cls"]]))])
    out: list[dict] = []
    used: set[str] = set()
    say = gerund if rule == "t308" else (lambda s: s)

    def bad_anchor(a: dict) -> bool:
        once = count[a["cls"]] == 1 if rule == "t308" else first[a["cls"]] == a["start"]
        return not once or a["cls"] in used
    for a, b in _round_robin(pairs_by_video):
        if len([q for q in out if q["kind"] in ("before", "after")]) >= n[0]:
            break
        kind = "before" if len(out) % 2 == 0 else "after"
        anchor, target = (b, a) if kind == "before" else (a, b)
        if bad_anchor(anchor):
            kind = "after" if kind == "before" else "before"      # the other direction may have an anchor the rule allows
            anchor, target = (b, a) if kind == "before" else (a, b)
            if bad_anchor(anchor):
                continue
        used.add(anchor["cls"])
        said = say(phrase(names[anchor["cls"]]))
        text = (f"What was the person doing before they started {said}?" if kind == "before"
                else f"What was the person doing after they finished {said}?")
        out.append({"id": f"q{len(out) + 1:02d}", "kind": kind, "text": text,
                    "expected": {"cls": target["cls"], "name": names[target["cls"]], "start": target["start"], "end": target["end"],
                                 "anchor": anchor["cls"], "anchor_start": anchor["start"]}})
    for a in _round_robin(when_by_video):
        if len([q for q in out if q["kind"] == "when"]) >= n[1]:
            break
        if a["cls"] in used:
            continue
        used.add(a["cls"])
        out.append({"id": f"q{len(out) + 1:02d}", "kind": "when", "text": f"When was someone {say(phrase(names[a['cls']]))}?",
                    "expected": {"cls": a["cls"], "name": names[a["cls"]], "start": a["start"], "end": a["end"]}})
    for a in _round_robin(obj_by_video):
        if len([q for q in out if q["kind"] == "object"]) >= n[2]:
            break
        if a["cls"] in used:
            continue
        used.add(a["cls"])
        out.append({"id": f"q{len(out) + 1:02d}", "kind": "object", "text": f"What was someone {say(lead(names[a['cls']]))}?",
                    "expected": {"cls": a["cls"], "name": names[a["cls"]], "start": a["start"], "end": a["end"],
                                 "objects": object_words(names[a["cls"]])}})
    return out


def complete(qs: list[dict]) -> bool:
    k = [q["kind"] for q in qs]
    return (k.count("before") + k.count("after"), k.count("when"), k.count("object")) == (N_BEFORE_AFTER, N_WHEN, N_OBJECT)


def pick_videos(rows: list[dict], names: dict[str, str], seed: int = SEED, tries: int = 200,
                rule: str = "t305", exclude=(), stream_s: tuple[float, float] = STREAM_S,
                done=None, n_videos: tuple[int, int] = N_VIDEOS, make=None) -> tuple[list[dict], list[dict], int]:
    """The fixed rule: usable videos sorted by id, shuffled by Random(seed + k); taken in that order until the stream is at least
    STREAM_S[0] long (at most STREAM_S[1], N_VIDEOS videos); the first k = 0, 1, ... whose questions (`make_questions(rule)`) are
    complete is used. -> (videos, questions, k). The default stays "t305": the T305 bench's videos (the stored runs' stream).
    T310 (set B): `exclude` video ids are never drawn, `stream_s` bounds the stream, `done(questions)` replaces `complete`.
    T323 (set D): `n_videos` bounds the video count; `make(stream)` replaces `make_questions(stream, names, rule)`."""
    done = done or complete
    skip = set(exclude)
    pool = sorted((r for r in rows if usable(r) and r["id"] not in skip), key=lambda r: r["id"])
    for k in range(tries):
        order = pool[:]
        random.Random(seed + k).shuffle(order)
        vids, total = [], 0.0
        for r in order:
            if len(vids) >= n_videos[1]:
                break
            if total + float(r["length"]) > stream_s[1]:
                continue
            vids.append(r)
            total += float(r["length"])
            if total >= stream_s[0] and len(vids) >= n_videos[0]:
                break
        if not (n_videos[0] <= len(vids) <= n_videos[1] and stream_s[0] <= total <= stream_s[1]):
            continue
        qs = make(stream_of(vids)) if make is not None else make_questions(stream_of(vids), names, rule)
        if done(qs):
            return vids, qs, k
    raise ValueError(f"no complete question set in {tries} draws")


def videos_t308(rows: list[dict], names: dict[str, str], seed: int = SEED) -> tuple[list[dict], list[dict], int, str]:
    """QUESTION_RULE_T308's videos: the T305 bench's (`pick_videos` rule t305) when the T308 rule makes 20 questions there, else the
    first complete draw of the T308 rule. -> (videos, questions, draw, "t305_videos" | "t308_draw")."""
    vids, _qs, k = pick_videos(rows, names, seed, rule="t305")
    qs = make_questions(stream_of(vids), names, "t308")
    if complete(qs):
        return vids, qs, k, "t305_videos"
    vids, qs, k = pick_videos(rows, names, seed, rule="t308")
    return vids, qs, k, "t308_draw"


# T310 (design C): set B, fresh held-out questions (fixed before any run; tickets/T310.md)
QUESTIONS_T308 = ROOT / "assets" / "eval" / "memory_t308_questions.json"
QUESTIONS_T310 = ROOT / "assets" / "eval" / "memory_t310_questions.json"
SEED_T310 = 310
STREAM_S_T310 = (330.0, 360.0)
KINDS_T310 = {"before": 4, "after": 6, "when": 5, "object": 5}      # the T308 set's kinds and counts
TRIES_T310 = 5000      # 5 object questions with exact kind counts are rare: few draws of the T308 rule are complete
QUESTION_RULE_T310 = (
    "T310 set B (fixed before any run): the T308 rule (a before / after anchor's class and every 'when' and object class occur once "
    "in the stitched stream) on Charades v1 validation videos that no earlier memory bench used (the T305 draw of the T305 run and "
    "M191, the T308 draw of M194 and M195), a stream of 330-360 s, exactly 4 before, 6 after, 5 when and 5 object questions. The "
    "first complete draw of `pick_videos` (seed 310, Random(310 + k)) is used. The list is written to "
    "assets/eval/memory_t310_questions.json and committed before any run; no question is changed after it is written.")


def used_videos_before_t310(rows: list[dict], names: dict[str, str]) -> list[str]:
    """The video ids of every earlier memory bench: the T305 draw (the T305 run, M191; the T308 replay's stream) and the T308 draw
    (M194, M195; assets/eval/memory_t308_questions.json)."""
    old, _qs, _k = pick_videos(rows, names, SEED, rule="t305")
    fixed = json.loads(QUESTIONS_T308.read_text())
    return sorted({r["id"] for r in old} | {v["video"] for v in fixed["bench"]["videos"]} | set(fixed["replay"]["videos"]))


def complete_t310(qs: list[dict]) -> bool:
    k = [q["kind"] for q in qs]
    return len(qs) == sum(KINDS_T310.values()) and all(k.count(x) == n for x, n in KINDS_T310.items())


def videos_t310(rows: list[dict], names: dict[str, str]) -> tuple[list[dict], list[dict], int, list[str]]:
    """QUESTION_RULE_T310's videos and questions. -> (videos, questions, draw, the excluded video ids)."""
    used = used_videos_before_t310(rows, names)
    vids, qs, k = pick_videos(rows, names, SEED_T310, tries=TRIES_T310, rule="t308", exclude=used, stream_s=STREAM_S_T310,
                              done=complete_t310)
    return vids, qs, k, used


# T312 (design D): set C, fresh held-out questions (fixed before any run; tickets/T312.md)
QUESTIONS_T312 = ROOT / "assets" / "eval" / "memory_t312_questions.json"
SEED_T312 = 312
QUESTION_RULE_T312 = (
    "T312 set C (fixed before any run): the T308 rule (a before / after anchor's class and every 'when' and object class occur once "
    "in the stitched stream) on Charades v1 validation videos that no earlier memory bench used (the T305 set: the T305 draw of the "
    "T305 run and M191; set A: the T308 draw of M194 and M195; set B: the T310 list of M196-M198), a stream of 330-360 s, exactly 4 "
    "before, 6 after, 5 when and 5 object questions. The first complete draw of `pick_videos` (seed 312, Random(312 + k)) is used. "
    "The list is written to assets/eval/memory_t312_questions.json and committed before any run; no question is changed after it "
    "is written.")


def used_videos_before_t312(rows: list[dict], names: dict[str, str]) -> list[str]:
    """T312: the video ids of every earlier memory bench: `used_videos_before_t310` and set B (assets/eval/memory_t310_questions.json)."""
    set_b = json.loads(QUESTIONS_T310.read_text())
    return sorted(set(used_videos_before_t310(rows, names)) | {v["video"] for v in set_b["videos"]})


def videos_t312(rows: list[dict], names: dict[str, str]) -> tuple[list[dict], list[dict], int, list[str]]:
    """QUESTION_RULE_T312's videos and questions (T310's kinds, counts and stream length). -> (videos, questions, draw, excluded)."""
    used = used_videos_before_t312(rows, names)
    vids, qs, k = pick_videos(rows, names, SEED_T312, tries=TRIES_T310, rule="t308", exclude=used, stream_s=STREAM_S_T310,
                              done=complete_t310)
    return vids, qs, k, used


# T323: set D, the held-out decision set (fixed before any run; tickets/T323.md). The rule text, the counts and the builder are written
# here before the draw; the list is written once to assets/eval/memory_t323_questions.json (`write_set_d`) and never changed after.
QUESTIONS_T323 = ROOT / "assets" / "eval" / "memory_t323_questions.json"
CHARADES_V1 = ROOT / "configs" / "bench_charades_v1.json"
SEED_T323 = 323
STREAM_S_T323 = (600.0, 720.0)      # about 10-12 minutes: enough videos for 14 time windows and 14 people
N_VIDEOS_T323 = (16, 24)
N_T323 = {"before_after": 8, "when": 16, "object": 2, "who": 14, "negative": 14, "time_window": 14, "repeat": 14}      # 82
MIN_DIRECTION_T323 = 3              # of the 8 before / after questions, at least this many of each direction
KINDS_T323 = ("before", "after", "when", "object", "who", "negative", "time_window", "repeat")
NEW_KINDS_T323 = ("who", "negative", "time_window", "repeat")
TW_S_T323 = 12                      # a time window's length (whole stream seconds)
TW_MIN_OVERLAP_S = 1.0              # an action is "inside" a window when its labelled instance overlaps it by at least this
REPEAT_VIDEOS_T323 = (2, 4)         # a repeat class occurs in this many videos, exactly once in each
WHO_MIN_S = 2.0                     # a who action's labelled time in its video at least this long
TRIES_T323 = 20000
TEXT_T323 = {"who": "Who was {}?", "negative": "When was someone {}?",
             "time_window": "What was someone doing between {start} and {end}?", "repeat": "When was someone {}? Give every time."}
QUESTION_RULE_T323 = (
    "T323 set D (fixed before any run): Charades v1 validation videos that no earlier memory set used (the T305 set, set A, set B, "
    "set C) and that are not in configs/bench_charades_v1.json; a stream of 600-720 s from 16-24 videos; the first complete draw of "
    "`pick_videos` (seed 323, Random(323 + k)). Kinds and counts (82): 8 before / after (the T308 rule: an anchor's class occurs "
    "once in the stream; at least 3 of each direction), 16 when and 2 object (the T308 rule; in a 20-video stream few classes "
    "occur once, so these are fewer than in sets A-C), 14 who (a class that occurs in exactly one "
    "video, labelled there for at least 2 s; the expected answer is that video's person; round robin over the videos), 14 negative "
    "(a Charades class that never occurs in the stream, none of whose object words is an object word of a stream class or a word "
    "of a stream video's description or objects, and, for a class without an object, whose verb is no stream class's verb; asked "
    "as a 'when' question; the correct answer is 'not seen'), 14 time-window (a 12 s window at the middle of a video, spread evenly "
    "over the videos that have an action overlapping it by at least 1 s; asked with the window's two local clock times; the right "
    "answers are the classes labelled inside it), 14 repeat (a class that occurs in 2-4 videos, exactly once in each; the answer "
    "must give every occurrence's time). A class is asked about once (no two questions share an asked class or an anchor). The "
    "negative and repeat classes are taken in one fixed order of the 157 classes (Random(323) shuffle of the sorted ids). The "
    "list is written to assets/eval/memory_t323_questions.json and committed before any run; no question is changed after it is "
    "written, and no question is chosen by reading an arm's answers.")


def charades_v1_videos(path=None) -> set[str]:
    """T323: the video ids of configs/bench_charades_v1.json (the alert bench); set D uses none of them."""
    return {p["video"] for p in json.loads(pathlib.Path(path or CHARADES_V1).read_text())["pairs"]}


def used_videos_before_t323(rows: list[dict], names: dict[str, str]) -> list[str]:
    """T323: the video ids of every earlier memory set: `used_videos_before_t312` (the T305 set, set A, set B) and set C
    (assets/eval/memory_t312_questions.json)."""
    set_c = json.loads(QUESTIONS_T312.read_text())
    return sorted(set(used_videos_before_t312(rows, names)) | {v["video"] for v in set_c["videos"]})


def class_order_t323(names: dict[str, str]) -> list[str]:
    """T323: the one fixed order of the classes the negative and repeat questions are taken in."""
    ids = sorted(names)
    random.Random(SEED_T323).shuffle(ids)
    return ids


def _stream_classes(stream: list[dict]) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """class -> video -> [(start, end)] of the stream."""
    out: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for seg in stream:
        for a in seg["actions"]:
            out.setdefault(a["cls"], {}).setdefault(seg["video"], []).append((a["start"], a["end"]))
    return out


def negative_ok(cls: str, stream: list[dict], names: dict[str, str]) -> bool:
    """T323: `cls` never occurs in the stream, and nothing like it does (QUESTION_RULE_T323's negative rule)."""
    present = _stream_classes(stream)
    if cls in present:
        return False
    objs = set(object_words(names[cls]))
    stream_objs = {w for c in present for w in object_words(names[c])}
    text = " ".join([s["description"].lower() for s in stream] + [o.lower() for s in stream for o in s["objects"]])
    if objs:
        return not (objs & stream_objs) and not any(re.search(rf"\b{re.escape(w)}", text) for w in objs)
    verbs = {verb_alts(names[c])[0] for c in present}
    return verb_alts(names[cls])[0] not in verbs


def tw_window(seg: dict) -> tuple[int, int]:
    """T323: the TW_S_T323 window at the middle of a video, in whole stream seconds."""
    a = round(seg["offset_s"] + seg["length_s"] / 2.0 - TW_S_T323 / 2.0)
    return a, a + TW_S_T323


def tw_right(seg: dict, window: tuple[float, float]) -> list[str]:
    """T323: the classes of the video labelled inside `window` (overlap at least TW_MIN_OVERLAP_S)."""
    a, b = window
    return sorted({x["cls"] for x in seg["actions"] if min(b, x["end"]) - max(a, x["start"]) >= TW_MIN_OVERLAP_S})


def _evenly(items: list, n: int) -> list:
    return list(items) if len(items) <= n else [items[int(i * len(items) / n)] for i in range(n)]


def make_questions_t323(stream: list[dict], names: dict[str, str]) -> list[dict]:
    """QUESTION_RULE_T323's questions: the T308 kinds first (`make_questions`, counts N_T323), then who, repeat, negative and
    time-window. -> [{"id", "kind", "text", "expected"}]; the time-window text has {start} and {end} for the clock times (filled at
    ask time, `asked_text`)."""
    base = make_questions(stream, names, "t308", (N_T323["before_after"], N_T323["when"], N_T323["object"]))
    used = {q["expected"]["anchor"] if q["kind"] in ("before", "after") else q["expected"]["cls"] for q in base}
    present = _stream_classes(stream)
    seg_of = {s["video"]: s for s in stream}
    out = list(base)

    def add(kind: str, text: str, expected: dict) -> None:
        out.append({"id": f"q{len(out) + 1:02d}", "kind": kind, "text": text, "expected": expected})
    # who: a class of exactly one video, round robin over the videos (each video's such classes by their first start)
    per_video = []
    for seg in stream:
        cands = sorted(((min(s for s, _ in present[a["cls"]][seg["video"]]), a["cls"]) for a in seg["actions"]
                        if len(present[a["cls"]]) == 1
                        and sum(e - s for s, e in present[a["cls"]][seg["video"]]) >= WHO_MIN_S), key=lambda x: (x[0], x[1]))
        per_video.append(list(dict.fromkeys(c for _, c in cands)))
    for cls in _round_robin(per_video):
        if sum(q["kind"] == "who" for q in out) >= N_T323["who"]:
            break
        if cls in used:
            continue
        used.add(cls)
        (vid, spans), = present[cls].items()
        seg = seg_of[vid]
        add("who", TEXT_T323["who"].format(gerund(phrase(names[cls]))),
            {"cls": cls, "name": names[cls], "start": spans[0][0], "end": spans[0][1], "video": vid,
             "video_s": [seg["offset_s"], round(seg["offset_s"] + seg["length_s"], 2)], "instances": [list(x) for x in spans]})
    order = class_order_t323(names)
    for cls in order:      # repeat
        if sum(q["kind"] == "repeat" for q in out) >= N_T323["repeat"]:
            break
        vids = present.get(cls, {})
        if cls in used or not REPEAT_VIDEOS_T323[0] <= len(vids) <= REPEAT_VIDEOS_T323[1] or any(len(v) != 1 for v in vids.values()):
            continue
        used.add(cls)
        inst = sorted(v[0] for v in vids.values())
        add("repeat", TEXT_T323["repeat"].format(gerund(phrase(names[cls]))),
            {"cls": cls, "name": names[cls], "instances": [list(x) for x in inst],
             "videos": sorted(vids, key=lambda v: seg_of[v]["offset_s"])})
    for cls in order:      # negative
        if sum(q["kind"] == "negative" for q in out) >= N_T323["negative"]:
            break
        if cls in used or not negative_ok(cls, stream, names):
            continue
        used.add(cls)
        add("negative", TEXT_T323["negative"].format(gerund(phrase(names[cls]))), {"cls": cls, "name": names[cls]})
    elig = [(seg, tw_window(seg)) for seg in stream]
    elig = [(seg, w) for seg, w in elig if seg["offset_s"] <= w[0] and w[1] <= seg["offset_s"] + seg["length_s"] and tw_right(seg, w)]
    for seg, w in _evenly(elig, N_T323["time_window"]):
        add("time_window", TEXT_T323["time_window"], {"window_s": list(w), "right": tw_right(seg, w), "video": seg["video"]})
    return out


def complete_t323(qs: list[dict]) -> bool:
    k = [q["kind"] for q in qs]
    return (k.count("before") + k.count("after") == N_T323["before_after"]
            and min(k.count("before"), k.count("after")) >= MIN_DIRECTION_T323
            and all(k.count(x) == n for x, n in N_T323.items() if x != "before_after"))


def videos_t323(rows: list[dict], names: dict[str, str]) -> tuple[list[dict], list[dict], int, list[str]]:
    """QUESTION_RULE_T323's videos and questions. -> (videos, questions, draw, the excluded video ids)."""
    used = sorted(set(used_videos_before_t323(rows, names)) | charades_v1_videos())
    vids, qs, k = pick_videos(rows, names, SEED_T323, tries=TRIES_T323, exclude=used, stream_s=STREAM_S_T323, done=complete_t323,
                              n_videos=N_VIDEOS_T323, make=lambda st: make_questions_t323(st, names))
    return vids, qs, k, used


def build_set_d(rows=None, names=None) -> dict:
    """T323: set D's file content, from the rule alone (labels, seed, excluded ids; no stored answer is read)."""
    rows = read_rows() if rows is None else rows
    names = class_names() if names is None else names
    vids, qs, k, used = videos_t323(rows, names)
    stream = stream_of(vids)
    kinds = [q["kind"] for q in qs]
    return {"ticket": "T323", "set": "D", "role": "held_out_decision", "rule": QUESTION_RULE_T323, "seed": SEED_T323, "draw": k,
            "stream_s": round(sum(s["length_s"] for s in stream), 2), "excluded_videos": used,
            "kinds": {x: kinds.count(x) for x in KINDS_T323},
            "videos": [{"video": s["video"], "offset_s": s["offset_s"], "length_s": s["length_s"], "actions": len(s["actions"])}
                       for s in stream],
            "questions": qs}


def write_set_d(path=None) -> pathlib.Path:
    """T323: write set D once; an existing file is never overwritten (the set is fixed once written)."""
    path = pathlib.Path(path or QUESTIONS_T323)
    if path.exists():
        raise SystemExit(f"{path} exists: set D is fixed once written (tickets/T323.md)")
    path.write_text(json.dumps(build_set_d(), indent=1) + "\n")
    return path


def asked_text(q: dict, wall0_ms: int | None, tz: str = "Asia/Kolkata") -> str:
    """T323: the text asked. A time-window question's {start} and {end} become the window's local clock times (24 h, HH:MM:SS, the
    asker's zone) of stream seconds window_s; every other question is asked as written."""
    if q["kind"] != "time_window":
        return q["text"]
    if wall0_ms is None:
        raise ValueError("a time-window question needs the stream's wall time")
    from secondlook.watch import memory as M
    off = M.zone_offset(tz)

    def clock(s: float) -> str:
        return M._local(wall0_ms + round(s * 1000), off).strftime("%H:%M:%S")
    a, b = q["expected"]["window_s"]
    return q["text"].format(start=clock(a), end=clock(b))


# ------------------------------------------------------------------ scoring (tested)

CLOCK_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b", re.IGNORECASE)


def answer_body(answer: str) -> str:
    """The answer without the asker's "[used: ...]" part (code-written times and labels)."""
    return re.sub(r"\s*\[used:[^\]]*\]\s*$", "", answer or "")


def stems_of(text: str) -> set[str]:
    from secondlook.watch import memory as M
    return {M.stem(w) for w in re.findall(r"[a-z]+", (text or "").lower())}


def names_action(answer: str, name: str) -> bool:
    """The labelled action named: a verb stem (or a listed synonym) and, when the class has one, an object stem."""
    from secondlook.watch import memory as M
    body = answer_body(answer).lower()
    st = stems_of(body)
    verbs, objs = action_keys(name)
    verb_ok = any(v in st or any((M.stem(s) in st) if " " not in s else (s in body) for s in SYNONYMS.get(v, ())) for v in verbs)
    return verb_ok and (not objs or any(o in st for o in objs))


def clock_times_ms(answer: str, day_ms: int, offset_min: int) -> list[int]:
    """Clock times in an answer ("4:14:02 pm") as UTC ms of the local day that starts at `day_ms` (UTC ms of local midnight)."""
    out = []
    for h, m, s, ap in CLOCK_RE.findall(answer_body(answer)):
        hh = int(h) % 12 + (12 if (ap or "").lower() == "pm" else 0) if ap else int(h)
        out.append(day_ms + ((hh * 60 + int(m)) * 60 + int(s or 0)) * 1000)
    return out


def score(q: dict, res: dict, wall0_ms: int, offset_min: int = 330) -> dict:
    """One question: {"pass", "how"}. `wall0_ms`: UTC ms of stream second 0; `offset_min`: the asker's zone (minutes east of UTC)."""
    ans = res.get("answer") or ""
    e = q["expected"]
    if q["kind"] == "when":
        times = [res["at_ms"]] if res.get("at_ms") is not None else []
        off = offset_min * 60_000
        day = ((wall0_ms + off) // 86_400_000) * 86_400_000 - off
        times += clock_times_ms(ans, day, offset_min)
        ts = [(t - wall0_ms) / 1000.0 for t in times]
        ok = any(e["start"] - WHEN_TOL_S <= t <= e["end"] + WHEN_TOL_S for t in ts)
        return {"pass": ok, "how": "time", "stream_s": [round(t, 2) for t in ts]}
    if q["kind"] == "object":
        st = stems_of(answer_body(ans))
        from secondlook.watch import memory as M
        return {"pass": any(M.stem(o) in st for o in e["objects"]), "how": "object"}
    return {"pass": names_action(ans, e["name"]), "how": "action"}


def _rank(n: int, q: float) -> int:
    """T314: the nearest rank (1-based) of quantile `q` in `n` values: ceil(q * n), at least 1."""
    return min(n, max(1, math.ceil(q * n - 1e-9)))


def pctl(xs: list[float], q: float) -> float | None:
    """T314: the nearest-rank percentile (the value of rank ceil(q * n)); None for no values. A p95 of fewer than 20 values is
    their maximum (`pctl_is_max`)."""
    s = sorted(xs)
    return s[_rank(len(s), q) - 1] if s else None


def pctl_is_max(n: int, q: float = 0.95) -> bool | None:
    """T314: whether `pctl` of `n` values at `q` is their maximum (p95: n < 20); None for no values."""
    return None if not n else _rank(n, q) >= n


def scene_on_at(ts: float, block_s: float = BLOCK_S, origin_s: float = 0.0) -> bool:
    """T306: scene captions on at stream second `ts` (odd blocks; the first block is off). T309: blocks of `block_s` counted from
    stream second `origin_s` (the T309 run: `scene_on_t309`); before it the grid runs on backwards (block -1 on, -2 off, ...)."""
    return int((ts - origin_s) // block_s) % 2 == 1


def scene_on_t309(ts: float) -> bool:
    """T309: the bench run's blocks (BLOCK_S_T309 from the end of the warm-up)."""
    return scene_on_at(ts, BLOCK_S_T309, WARMUP_S)


def tick_pairs(windows: list[dict], t0: float, stream_s: float | None = None, block_s: float = BLOCK_S,
               origin_s: float = 0.0) -> dict:
    """T306: alert-check ticks by block (the rule in the module docstring). `windows`: the loop's window records ({"end": loop time,
    "seconds"}); `t0`: loop time (`loop._rel()`, the clock of "end") of stream second 0; `stream_s`: the stream's length. T309:
    `block_s` and `origin_s` as `scene_on_at` (block numbers count from `origin_s`)."""
    by: dict[int, list[float]] = {}
    n_warm = n_guard = n_after = 0
    for w in windows:
        ts = float(w["end"]) - t0
        if ts < 0:
            continue
        if ts < WARMUP_S:
            n_warm += 1
            continue
        if stream_s is not None and ts > stream_s:
            n_after += 1
            continue
        rel = ts - origin_s
        if rel - (rel // block_s) * block_s < GUARD_S:
            n_guard += 1
            continue
        by.setdefault(int(rel // block_s), []).append(float(w["seconds"]))
    first = int(-(-(WARMUP_S - origin_s) // block_s))
    first += first % 2                      # an off block starts every pair
    pairs = [(b, b + 1) for b in sorted(by) if b >= first and b % 2 == 0 and b + 1 in by
             and len(by[b]) >= MIN_BLOCK_TICKS and len(by[b + 1]) >= MIN_BLOCK_TICKS]
    off = [x for a, _ in pairs for x in by[a]]
    on = [x for _, b in pairs for x in by[b]]
    p95_on, p95_off = pctl(on, 0.95), pctl(off, 0.95)
    ratio = round(p95_on / p95_off, 3) if p95_on and p95_off and len(pairs) >= MIN_PAIRS else None
    return {"pairs": len(pairs), "min_pairs": MIN_PAIRS, "block_s": block_s, "origin_s": origin_s, "n_on": len(on), "n_off": len(off), "p50_on": pctl(on, 0.5),
            "p50_off": pctl(off, 0.5), "p95_on": p95_on, "p95_off": p95_off, "p95_ratio": ratio,
            "dropped": {"warmup": n_warm, "guard": n_guard, "after_stream": n_after},
            "p95_is_max": {"on": pctl_is_max(len(on)), "off": pctl_is_max(len(off))},      # T314
            "per_pair": [{"off_block": a, "on_block": b, "n_off": len(by[a]), "n_on": len(by[b]), "p95_off": pctl(by[a], 0.95),
                          "p95_on": pctl(by[b], 0.95), "p50_off": pctl(by[a], 0.5), "p50_on": pctl(by[b], 0.5),
                          "p95_is_max": bool(pctl_is_max(len(by[a])) or pctl_is_max(len(by[b])))} for a, b in pairs],
            "per_block": {str(b): {"on": b % 2 == 1, "n": len(v), "p50": pctl(v, 0.5), "p95": pctl(v, 0.95), "p95_is_max": pctl_is_max(len(v))}
                          for b, v in sorted(by.items())}}


def adopt(n_pass: int, ask_p95_s: float | None, ratio: float | None) -> dict:
    checks = {"passes": n_pass >= ADOPT["min_pass"], "ask_p95": ask_p95_s is not None and ask_p95_s <= ADOPT["ask_p95_s"],
              "tick_p95": ratio is not None and ratio <= ADOPT["tick_p95_ratio"]}
    return {**checks, "adopt": all(checks.values()), "rule": ADOPT}


# ------------------------------------------------------------------ T307: similarity score, any active label, per-pair ticks (tested)

SIM_TOP = 3
UNCERTAIN_NOTE = "The match is uncertain: none of the frames checked clearly showed it."      # = memory.UNCERTAIN (T308; tested)
WHEN_TOL_T307_S = 2.0
MIN_PAIRS_T307 = 5
ADOPT_T307 = {"min_pass": 12, "ask_p95_s": 4.0, "ticks": "on is slower in a pair when its median and its p95 are both above off's; "
                                                         "pass when on is not slower in a majority of >= 5 pairs",
              "score": "similarity top-3 over the 157 classes, any active label", "fixed": "T307"}
_CLASS_VECS: dict = {}


def class_text(name: str) -> str:
    return re.sub(r"\s*/\s*", " or ", clean_name(name))


def video_of(stream: list[dict], t: float) -> dict:
    """The stream segment (video) whose time range holds stream second `t`."""
    return next(s for s in stream if s["offset_s"] <= t < s["offset_s"] + s["length_s"] + 1e-6)


def right_classes(q: dict, stream: list[dict], names: dict[str, str]) -> set[str]:
    """The right answers of a question (the module docstring's T307 rule): class ids."""
    e = q["expected"]
    if q["kind"] in ("when", "who", "repeat"):      # T323: who and repeat: the asked class
        return {e["cls"]}
    if q["kind"] == "negative":      # T323: nothing is right but "not seen"
        return set()
    if q["kind"] == "time_window":      # T323: the classes labelled inside the window
        return set(e["right"])
    if q["kind"] == "object":
        want = set(e.get("objects") or object_words(names[e["cls"]]))
        return {c for c, n in names.items() if want & set(object_words(n))}
    seg = video_of(stream, e["start"])
    return {a["cls"] for a in seg["actions"] if a["start"] < e["end"] and a["end"] > e["start"]} - {e.get("anchor")}


def instances(stream: list[dict], cls: str) -> list[tuple[float, float]]:
    return [(a["start"], a["end"]) for s in stream for a in s["actions"] if a["cls"] == cls]


DETERMINERS = ("a", "an", "the", "some", "his", "her", "their")      # T314: optional and interchangeable in a stripped phrase
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _phrase_stems(text: str) -> tuple[str, ...]:
    from secondlook.watch import memory as M
    return tuple(M.stem(w) for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in DETERMINERS)


def strip_phrase(body: str, text: str) -> str:
    """T314: `body` with every occurrence of the phrase `text` replaced by a space. Matched word by word on stems (memory.stem:
    "put the box" matches "putting a box"); between two matched words one determiner (DETERMINERS) may stand, whichever it is, and
    the phrase's own determiners are not required."""
    from secondlook.watch import memory as M
    want = _phrase_stems(text)
    if not want:
        return body
    toks = list(_WORD_RE.finditer(body))
    low = [t.group(0).lower() for t in toks]
    st = [M.stem(w) for w in low]
    cuts, i = [], 0
    while i < len(toks):
        j, k, dets = i, 0, 0
        while k < len(want) and j < len(toks):
            if st[j] == want[k]:
                k, j, dets = k + 1, j + 1, 0
            elif k > 0 and low[j] in DETERMINERS and dets == 0:
                j, dets = j + 1, 1
            else:
                break
        if k == len(want):
            cuts.append((toks[i].start(), toks[j - 1].end()))
            i = j
        else:
            i += 1
    for a, b in reversed(cuts):
        body = body[:a] + " " + body[b:]
    return body


def _said(q: dict) -> str | None:
    """The asked event as the question's own words say it (`_QUESTION_EVENT`), or None."""
    return next((m.group(1) for r in _QUESTION_EVENT if (m := r.search(q.get("text") or ""))), None)


def answer_for_classes(q: dict, answer: str, names: dict[str, str]) -> str:
    """The text that is classified: no "[used: ...]", no clock times, for before / after no anchor phrase (as the question says it,
    and as the class name says it; T314: `strip_phrase`, determiners and word forms tolerated), and (T314) for an object question
    no verb phrase of the question ("snuggling with" in "What was someone snuggling with?")."""
    body = CLOCK_RE.sub(" ", answer_body(answer))
    body = body.replace(UNCERTAIN_NOTE, " ")      # T308: the asker's code-written note (memory.UNCERTAIN), like "[used: ...]"
    e = q.get("expected") or {}
    forms: list[str] = []
    if q["kind"] in ("before", "after") and e.get("anchor"):
        said = phrase(names[e["anchor"]])
        forms = [gerund(said), said]      # T308: the -ing form the T308 questions say, then the T305 form
        if own := _said(q):
            forms.append(own)
    elif q["kind"] == "object":
        own = _said(q)
        forms = [own] if own else ([lead(names[e["cls"]])] if e.get("cls") in names else [])
    for s in dict.fromkeys(forms):
        body = strip_phrase(body, s)
    return re.sub(r"\s+", " ", body).strip()


# T310 (design A, fixed before any run): an answer whose claim is that the asked event or object was not seen fails before the
# similarity (or time) step. A negation from NEGATIONS in the same sentence as the event's head verb or one of its object words.
NEGATIONS = ("not", "no one", "nobody", "never", "cannot", "can't", "unable", "no record", "not observed", "there is no",
             "there are no", "do not show", "does not show", "doesn't show", "don't show",
             "no sign", "no evidence", "no indication")      # T314: the last three
NOT_IDIOMS = ("not long", "not only", "not until")      # "not" that negates no claim ("Not long after, she picked up the cup")
_NEG_RE = re.compile(r"(?<![a-z'])(?:" + "|".join(re.escape(n) for n in sorted(NEGATIONS, key=len, reverse=True)) + r")(?![a-z'])")
_IDIOM_RE = re.compile(r"(?<![a-z'])(?:" + "|".join(re.escape(n) for n in NOT_IDIOMS) + r")(?![a-z'])")
# T314: a contraction ("wasn't", "didn't"; after the apostrophe is normalised), a bare "no" with the three words after it, a
# "not ... until <clock time>" clause (when, not whether) and a contrast ", not Y" / ", but not Y" (Y up to the next punctuation)
_CONTRACTION_RE = re.compile(r"(?<![a-z'])[a-z]+n't(?![a-z'])")
_BARE_NO_RE = re.compile(r"(?<![a-z'])no\s+((?:[a-z'-]+\s+){0,2}[a-z'-]+)")
_UNTIL_RE = re.compile(r"(?<![a-z'])(?:not|never|[a-z]+n't)(?![a-z'])[^.!?;]*?\buntil\s+(?:about\s+|around\s+|after\s+)?\d{1,2}:\d{2}")
_CONTRAST_RE = re.compile(r",\s*(?:but\s+)?not\s+([^,.;!?]*)")
_QUESTION_EVENT = (re.compile(r"^\s*who was (.+?)[?.!\s]*$", re.IGNORECASE),      # T323: who
                   re.compile(r"^\s*when was someone (.+?)\?\s*give every time\b", re.IGNORECASE),      # T323: repeat
                   re.compile(r"\bbefore they started (.+?)[?.!\s]*$", re.IGNORECASE),
                   re.compile(r"\bafter they finished (.+?)[?.!\s]*$", re.IGNORECASE),
                   re.compile(r"^\s*(?:when|what) was someone (.+?)[?.!\s]*$", re.IGNORECASE))


def question_event(q: dict, names: dict[str, str]) -> tuple[str | None, set[str]]:
    """T310: the asked event's (head verb stem, object word stems), from the question's own words (planner-independent): the
    anchor of a before / after question, the action of a "when" or object question. An object question's asked object is the
    expected one (`expected.objects`). Falls back to the class name (the anchor's, else the asked class's) when the text has no
    known form."""
    from secondlook.watch import memory as M
    said = next((m.group(1) for r in _QUESTION_EVENT if (m := r.search(q.get("text") or ""))), None)
    e = q.get("expected") or {}
    if said is None:
        cls = e.get("anchor") if q.get("kind") in ("before", "after") else e.get("cls")
        said = phrase(names[cls]) if cls in names else ""
    words = re.findall(r"[a-z]+", said.lower())
    verb = M.stem(words[0]) if words else None
    objs = {M.stem(w) for w in words[1:] if w not in VAGUE and not w.endswith("ing")}
    if q.get("kind") == "object":
        objs |= {M.stem(w) for w in e.get("objects") or ()}
    return verb or None, {o for o in objs if o}


def not_seen(q: dict, answer: str, names: dict[str, str]) -> bool:
    """T310 (design A): True when a sentence of the answer (without "[used: ...]" and the asker's UNCERTAIN_NOTE, the T308 rule)
    holds a negation from NEGATIONS (case-insensitive, whole words; NOT_IDIOMS removed first) and the asked event's head verb or
    one of its object words (stems, `question_event`). T314: an n't contraction is a negation, and so is a bare "no" with an event
    word among the three words after it; a "not ... until <clock time>" clause is removed first (temporal); a contrast ", not Y"
    after a clause without a negation is removed (it denies Y only) and makes the answer a denial when Y holds an event word."""
    from secondlook.watch import memory as M
    verb, objs = question_event(q, names)
    keys = ({verb} if verb else set()) | objs
    if not keys:
        return False

    def stems(text: str) -> set[str]:
        return {M.stem(w) for w in re.findall(r"[a-z]+", text)}

    def negated(text: str) -> bool:
        return bool(_NEG_RE.search(text) or _CONTRACTION_RE.search(text)
                    or any(keys & stems(m.group(1)) for m in _BARE_NO_RE.finditer(text)))
    body = answer_body(answer).replace(UNCERTAIN_NOTE, " ").replace("’", "'").lower()
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        s = _UNTIL_RE.sub(" ", _IDIOM_RE.sub(" ", sentence))
        kept, pos = [], 0
        for m in _CONTRAST_RE.finditer(s):
            pre = s[pos:m.start()]
            if not pre.strip() or negated(" ".join([*kept, pre])):
                continue
            if keys & stems(m.group(1)):
                return True      # "holding a cup, not a shoe": the asked shoe is the one denied
            kept.append(pre)
            pos = m.end()
        s = " ".join([*kept, s[pos:]])
        if negated(s) and keys & stems(s):
            return True
    return False


def classify(text: str, names: dict[str, str], embed, exclude=(), top: int = SIM_TOP) -> list[tuple[str, float]]:
    """[(class id, cosine)] of the `top` classes nearest to `text` (embed(texts) -> unit rows), the `exclude` classes left out."""
    import numpy as np
    ids = sorted(names)
    key = (id(embed), tuple(ids))
    if key not in _CLASS_VECS:
        _CLASS_VECS[key] = np.asarray(embed([class_text(names[c]) for c in ids]), dtype=np.float32)
    mat = _CLASS_VECS[key]
    s = mat @ np.asarray(embed([text])[0], dtype=np.float32)
    order = sorted((i for i in range(len(ids)) if ids[i] not in set(exclude)), key=lambda i: (-float(s[i]), ids[i]))
    return [(ids[i], round(float(s[i]), 4)) for i in order[:top]]


GROUNDED_RULE = (
    "T314 (fixed before the rescore): pass_grounded = pass (the text-only score) AND the answer's [from_ms, to_ms] window or the "
    "verify moment it used (verify.spans[verify.used], status ok) overlaps the target interval within +-WHEN_TOL_T307_S (2 s): the "
    "asked class's labelled instance for when / object, the expected label span [expected.start, expected.end] for before / after. "
    "No wall0 or no window: not grounded. The summary headline and adopt2 use pass_grounded.")


def target_spans(q: dict, stream: list[dict]) -> list[tuple[float, float]]:
    """T314: the target interval(s) of GROUNDED_RULE in stream seconds."""
    e = q["expected"]
    if q["kind"] == "time_window":      # T323: the window asked about
        return [tuple(e["window_s"])]
    if q["kind"] == "negative":      # T323: no target (nothing happened)
        return []
    if q["kind"] in ("when", "object", "who", "repeat"):      # T323: who and repeat: every labelled instance of the class
        spans = instances(stream, e["cls"])
        if spans:
            return spans
    return [(e["start"], e["end"])] if "start" in e and "end" in e else []


def grounding(q: dict, res: dict, wall0_ms: int | None, stream: list[dict]) -> dict:
    """T314 (GROUNDED_RULE): {"grounded", "by" (the windows that overlap: "from_to", "verify_used"), "evidence_s", "target_s"}."""
    target = target_spans(q, stream)
    out = {"grounded": False, "by": [], "evidence_s": {}, "target_s": [[s, e] for s, e in target]}
    if wall0_ms is None:
        return out | {"why": "no_wall0"}
    wins = {}
    if res.get("from_ms") is not None and res.get("to_ms") is not None:
        wins["from_to"] = (res["from_ms"], res["to_ms"])
    v = res.get("verify") or {}
    used, spans = v.get("used"), v.get("spans") or []
    if v.get("status") == "ok" and isinstance(used, int) and 0 <= used < len(spans):
        wins["verify_used"] = tuple(spans[used])
    tol = WHEN_TOL_T307_S
    for k, (lo, hi) in wins.items():
        a, b = (min(lo, hi) - wall0_ms) / 1000.0, (max(lo, hi) - wall0_ms) / 1000.0
        out["evidence_s"][k] = [round(a, 2), round(b, 2)]
        if any(a <= e + tol and b >= s - tol for s, e in target):
            out["by"].append(k)
    out["grounded"] = bool(out["by"])
    return out if wins else out | {"why": "no_window"}


SCORE_RULE_T323 = (
    "T323 (fixed before any run on set D; the T314 rule for before / after / when / object is unchanged). Every kind fails on a "
    "not-seen answer (`not_seen`) except negative, where it is the right answer. who: the person named is the answer's first label "
    "(P<n>) in its text, else every label of the code-written '[used: ...]' part (`labels`); a label's video is the video holding "
    "most of the seconds of that label's rows (the run's rows, scene rows left out); pass = the named label's video (every used "
    "label's video) is the asked class's video; pass_grounded = pass AND the T314 grounding on the class's labelled instances; no "
    "label or no rows: fail; an answer that describes the person instead of naming a label is scored by DESC_RULE_T323. negative: pass = a not-seen answer (`not_seen` on the question's words, or the asker's 'Not observed' "
    "form); an answer that gives a time without a denial fails (how 'confident_time'); there is no target, so pass_grounded = pass. "
    "time-window: a denial (TW_DENIAL_RE at the start of the answer) fails; else pass = one of the SIM_TOP classes of the answer "
    "(as T307, clock times removed) is a class labelled inside the window (overlap >= TW_MIN_OVERLAP_S); pass_grounded = pass AND the "
    "T314 grounding on the window. repeat: the times of the answer (the asker's at_ms, then every clock time of the answer's text, "
    "duplicates within 1 s merged) against the class's instances +-WHEN_TOL_T307_S: recall = instances hit / instances, precision "
    "= times inside an instance / times given (0 without a time); pass = recall 1 and precision 1; pass_grounded = pass AND the T314 "
    "grounding on the instances. Recall and precision are reported per question and summed over the repeat questions.")
TW_DENIAL_RE = re.compile(r"^\s*(?:not observed|no record|nothing|no one|nobody|there (?:is|was|are|were) no|i (?:did not|didn't|"
                          r"could not|couldn't|cannot|can't) see|the (?:pictures|frames) do(?: not|n't) show)\b", re.IGNORECASE)
ANSWER_LABEL_RE = re.compile(r"\bP(\d+)\b")
DESC_MIN_T323 = 0.34        # a described person's least share of the description words (DESC_RULE_T323)
DESC_MARGIN_T323 = 0.25     # by how much the expected person's share must beat every other person's
DESC_STOP_T323 = frozenset({"was", "were", "is", "are", "be", "been", "being", "who", "that", "this", "these", "those", "with",
                            "wearing", "wears", "wore", "worn", "dressed", "one", "person", "people", "seen", "there", "then",
                            "and", "the", "which", "also", "had", "has", "have", "doing", "did", "does", "time", "observed"})
DESC_RULE_T323 = (
    "T323 who, answered by a description (send-back 1; fixed before any run on set D): when the answer's text names no P<n> label, "
    "its description is matched against each person's own appearance rows (rows of source 'appearance': the stream's stored "
    "appearance captions; a person is a label, its video by `label_videos`). A description may decide only when at least two people "
    "in the stream have appearance captions; with fewer it decides nothing (as for a tie) and the '[used: ...]' labels are scored. Description words: the lower-cased words of 3+ letters "
    "of the answer's text (the '[used: ...]' part and clock times removed), a trailing 's' dropped, minus DESC_STOP_T323, VAGUE and "
    "every word of the question's text; a word found in every person's captions is dropped "
    "(it singles no one out). A person's share = the share of the description words found in the words of that person's "
    "appearance captions. The expected people are the labels whose video is the question's video. Pass (how 'person_described') "
    "when the best expected person's share >= DESC_MIN_T323 (0.34) and beats every other person's share by >= DESC_MARGIN_T323 "
    "(0.25); fail (how 'person_described_other') when another person's share >= DESC_MIN_T323 and is above the best expected "
    "share; otherwise (a tie, or a lead under the margin) the description decides nothing and the '[used: ...]' labels are scored (else 'no_person'). "
    "pass_grounded = pass AND the T314 grounding, as for a named label.")
_WORD_RE = re.compile(r"[a-z]{3,}")


def _desc_words(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in _WORD_RE.findall(CLOCK_RE.sub(" ", text.lower()))}


def describe_person(q: dict, body: str, rows: list[dict] | None, lv: dict[str, str]) -> dict:
    """T323: a who answer's description against each person's appearance rows by DESC_RULE_T323. -> {"verdict": "expected" |
    "other" | None, "words", "shares" (label -> share), "expected" (labels)}."""
    looks: dict[str, set[str]] = {}
    for r in rows or []:
        if r.get("source") == "appearance" and r.get("person") and r.get("text"):
            looks.setdefault(r["person"], set()).update(_desc_words(r["text"]))
    words = _desc_words(body) - DESC_STOP_T323 - _desc_words(" ".join(VAGUE)) - _desc_words(q.get("text") or "")
    if len(looks) >= 2:
        words -= set.intersection(*looks.values())
    want = q["expected"]["video"]
    exp = sorted(lab for lab in looks if lv.get(lab) == want)
    out = {"verdict": None, "words": sorted(words), "shares": {}, "expected": exp}
    if not words or len(looks) < 2:      # a description decides only when two or more people have appearance captions
        return out
    out["shares"] = sh = {lab: round(len(words & w) / len(words), 4) for lab, w in sorted(looks.items())}
    best_exp = max((sh[x] for x in exp), default=0.0)
    best_other = max((v for k, v in sh.items() if k not in exp), default=0.0)
    if best_exp >= DESC_MIN_T323 and best_exp - best_other >= DESC_MARGIN_T323:
        out["verdict"] = "expected"
    elif best_other >= DESC_MIN_T323 and best_other > best_exp:
        out["verdict"] = "other"
    return out


def label_videos(rows: list[dict] | None, wall0_ms: int | None, stream: list[dict]) -> dict[str, str]:
    """T323: person label -> the video holding most of the seconds of its rows (scene rows and unassigned rows left out)."""
    if not rows or wall0_ms is None:
        return {}
    acc: dict[str, dict[str, float]] = {}
    for r in rows:
        lab = r.get("person")
        if r.get("source") == "scene" or not lab or lab in ("unassigned", "scene"):
            continue
        a, b = (int(r["start_ms"]) - wall0_ms) / 1000.0, (int(r["end_ms"]) - wall0_ms) / 1000.0
        for seg in stream:
            lo, hi = seg["offset_s"], seg["offset_s"] + seg["length_s"]
            ov = min(b, hi) - max(a, lo)
            if ov > 0 or (a == b and lo <= a < hi):
                d = acc.setdefault(lab, {})
                d[seg["video"]] = d.get(seg["video"], 0.0) + max(ov, 1e-3)
    return {lab: max(d, key=lambda v: (d[v], v)) for lab, d in acc.items()}


def answer_times_s(res: dict, wall0_ms: int, offset_min: int = 330) -> list[float]:
    """T323: the asker's at_ms, then every clock time of the answer's text (not the '[used: ...]' part), in stream seconds."""
    off = offset_min * 60_000
    day = ((wall0_ms + off) // 86_400_000) * 86_400_000 - off
    times = ([res["at_ms"]] if res.get("at_ms") is not None else []) + clock_times_ms(res.get("answer") or "", day, offset_min)
    return [(t - wall0_ms) / 1000.0 for t in times]


def _merge_times(ts: list[float], gap_s: float = 1.0) -> list[float]:
    out: list[float] = []
    for t in ts:
        if not any(abs(t - u) <= gap_s for u in out):
            out.append(t)
    return out


def score_t323(q: dict, res: dict, wall0_ms: int | None, stream: list[dict], names: dict[str, str], embed,
               offset_min: int = 330, rows: list[dict] | None = None) -> dict:
    """T323: one question of a new kind (who, negative, time_window, repeat) by SCORE_RULE_T323 -> the fields of `score_similar`
    ("pass", "pass_top1", "pass_grounded", "how", "right", "grounding") plus the kind's own."""
    ans = res.get("answer") or ""
    kind = q["kind"]
    right = sorted(right_classes(q, stream, names))
    body = answer_body(ans).replace(UNCERTAIN_NOTE, " ")
    no = {"pass": False, "pass_top1": False, "pass_grounded": False, "right": right}
    if kind == "negative":
        denial = not_seen(q, ans, names) or body.strip().lower().startswith("not observed")
        ts = [] if wall0_ms is None else answer_times_s(res, wall0_ms, offset_min)
        how = "not_seen" if denial else ("confident_time" if ts else "no_denial")
        return {"pass": denial, "pass_top1": denial, "pass_grounded": denial, "how": how, "right": right,
                "stream_s": [round(t, 2) for t in ts], "grounding": {"grounded": None, "why": "no_target"}}
    g = grounding(q, res, wall0_ms, stream)
    if kind == "time_window":
        if TW_DENIAL_RE.search(body):
            return no | {"how": "not_seen", "top": [], "grounding": g}
        text = answer_for_classes(q, ans, names)
        if not text:
            return no | {"how": "no_answer", "top": [], "grounding": g}
        top = classify(text, names, embed)
        ok = any(c in right for c, _ in top)
        return {"pass": ok, "pass_top1": bool(top) and top[0][0] in right, "pass_grounded": bool(ok and g["grounded"]),
                "how": "similar_top3", "right": right, "top": top, "grounding": g}
    if not_seen(q, ans, names) or body.strip().lower().startswith("not observed"):
        return no | {"how": "not_seen", "grounding": g}
    if wall0_ms is None:
        return no | {"how": "no_wall0", "grounding": g}
    if kind == "who":
        lv = label_videos(rows, wall0_ms, stream)
        said = [f"P{n}" for n in ANSWER_LABEL_RE.findall(body)]
        used = list(res.get("labels") or [f"P{n}" for n in ANSWER_LABEL_RE.findall((ans or "")[len(answer_body(ans)):])])
        want = q["expected"]["video"]
        if not lv:
            return no | {"how": "no_rows", "said": said, "used": used, "grounding": g}
        desc = None if said else describe_person(q, body, rows, lv)
        if said:
            by, named, ok = "answer", said[:1], lv.get(said[0]) == want
        elif desc["verdict"] is not None:      # T323 send-back 1: a description, by DESC_RULE_T323
            ok = desc["verdict"] == "expected"
            sh = desc["shares"]
            named = [max(sh, key=lambda k: (sh[k], k in desc["expected"]))]
            return {"pass": ok, "pass_top1": ok, "pass_grounded": bool(ok and g["grounded"]),
                    "how": "person_described" if ok else "person_described_other", "right": right, "named": named,
                    "named_videos": [lv.get(x) for x in named], "description": desc, "grounding": g}
        elif used:
            by, named, ok = "used", used, all(lv.get(x) == want for x in used)
        else:
            return no | {"how": "no_person", "said": said, "used": used, "description": desc, "grounding": g}
        return {"pass": ok, "pass_top1": ok, "pass_grounded": bool(ok and g["grounded"]), "how": f"person_{by}", "right": right,
                "named": named, "named_videos": [lv.get(x) for x in named], "grounding": g}
    # repeat
    inst = instances(stream, q["expected"]["cls"])
    ts = _merge_times(answer_times_s(res, wall0_ms, offset_min))
    tol = WHEN_TOL_T307_S
    hit = [any(s - tol <= t <= e + tol for t in ts) for s, e in inst]
    good = [any(s - tol <= t <= e + tol for s, e in inst) for t in ts]
    recall = sum(hit) / len(inst) if inst else 0.0
    precision = sum(good) / len(ts) if ts else 0.0
    ok = bool(inst) and all(hit) and bool(ts) and all(good)
    return {"pass": ok, "pass_top1": ok, "pass_grounded": bool(ok and g["grounded"]), "how": "times", "right": right,
            "stream_s": [round(t, 2) for t in ts], "instances_s": [list(x) for x in inst], "hit": sum(hit), "of": len(inst),
            "good_times": sum(good), "times": len(ts), "recall": round(recall, 4), "precision": round(precision, 4), "grounding": g}


def score_similar(q: dict, res: dict, wall0_ms: int | None, stream: list[dict], names: dict[str, str], embed,
                  offset_min: int = 330, not_seen_rule: bool = True, rows: list[dict] | None = None) -> dict:
    """T307: one question by the T307 rule -> {"pass", "how", "right", ("top" or "stream_s")}. `wall0_ms` None: a "when" answer
    cannot be placed and fails (how "no_wall0"). T310 (design A): with `not_seen_rule` (the default) a "not seen" answer
    (`not_seen`) fails first, every kind (how "not_seen"); False is the pre-T310 scorer (reported next to it). T314: also
    "pass_grounded" (GROUNDED_RULE) and "grounding" (`grounding`); "pass" stays the text-only score. T323: the new kinds (who,
    negative, time_window, repeat) by SCORE_RULE_T323 (`score_t323`; `rows`: the run's memory rows, for who)."""
    if q["kind"] in NEW_KINDS_T323:
        return score_t323(q, res, wall0_ms, stream, names, embed, offset_min, rows)
    out = _score_text(q, res, wall0_ms, stream, names, embed, offset_min, not_seen_rule)
    g = grounding(q, res, wall0_ms, stream)
    return out | {"pass_grounded": bool(out["pass"] and g["grounded"]), "grounding": g}


def _score_text(q: dict, res: dict, wall0_ms: int | None, stream: list[dict], names: dict[str, str], embed,
                offset_min: int, not_seen_rule: bool) -> dict:
    ans = res.get("answer") or ""
    right = right_classes(q, stream, names)
    if not_seen_rule and not_seen(q, ans, names):
        return {"pass": False, "pass_top1": False, "how": "not_seen", "right": sorted(right), "top": []}
    if q["kind"] == "when":
        if wall0_ms is None:
            return {"pass": False, "pass_top1": False, "how": "no_wall0", "right": sorted(right)}
        off = offset_min * 60_000
        day = ((wall0_ms + off) // 86_400_000) * 86_400_000 - off
        prose = clock_times_ms(ans, day, offset_min)
        times = ([res["at_ms"]] if res.get("at_ms") is not None else []) + prose
        ts = [(t - wall0_ms) / 1000.0 for t in times]
        spans = instances(stream, q["expected"]["cls"])
        # T314: the primary time only (at_ms, else the first clock time of the answer); the other listed times rescue nothing
        primary = ts[0] if ts else None
        ok = primary is not None and any(s - WHEN_TOL_T307_S <= primary <= e + WHEN_TOL_T307_S for s, e in spans)
        return {"pass": ok, "pass_top1": ok, "how": "time_primary", "right": sorted(right), "stream_s": [round(t, 2) for t in ts],
                "primary_s": None if primary is None else round(primary, 2),
                "primary_from": "at_ms" if res.get("at_ms") is not None else ("prose" if prose else None)}
    text = answer_for_classes(q, ans, names)
    if not text or answer_body(ans).strip().lower().startswith("not observed"):
        return {"pass": False, "pass_top1": False, "how": "no_answer", "right": sorted(right), "top": []}
    exclude = (q["expected"]["anchor"],) if q["kind"] in ("before", "after") and q["expected"].get("anchor") else ()
    top = classify(text, names, embed, exclude)
    return {"pass": any(c in right for c, _ in top), "pass_top1": bool(top) and top[0][0] in right, "how": "similar_top3",
            "right": sorted(right), "top": top}


def control_pass(qs: list[dict], results: list[dict], wall0_ms: int | None, stream: list[dict], names: dict[str, str],
                 embed, not_seen_rule: bool = True, rows: list[dict] | None = None) -> dict:
    """T307: the score's chance rate on these answers. Answer i is scored against the expected window and class of the next question
    of its group (before and after together, when, object; cyclic), question i's own anchor still removed. An errored answer fails.
    -> {"pass", "pass_top1", "pass_grounded"} counts. T310: the not-seen check reads question i's own text (the question that was
    asked). T314: "pass_grounded" grounds answer i on question j's target (GROUNDED_RULE). T323: who, time_window and repeat are
    groups of their own (`rows` for who); negative has no chance rate this way (its right answer, "not seen", is the same for every
    question) and is left out."""
    n = n1 = ng = 0
    for group in (("before", "after"), ("when",), ("object",), ("who",), ("time_window",), ("repeat",)):
        ids = [i for i, q in enumerate(qs) if q["kind"] in group]
        for k, i in enumerate(ids):
            j = ids[(k + 1) % len(ids)]
            if results[i].get("error"):
                continue
            q = dict(qs[i], expected=dict(qs[j]["expected"]))
            if "anchor" in qs[i]["expected"]:
                q["expected"]["anchor"] = qs[i]["expected"]["anchor"]
            s = score_similar(q, results[i], wall0_ms, stream, names, embed, not_seen_rule=not_seen_rule, rows=rows)
            n, n1, ng = n + s["pass"], n1 + s["pass_top1"], ng + s["pass_grounded"]
    return {"pass": n, "pass_top1": n1, "pass_grounded": ng}


ALPHA_T314 = 0.05


def sign_test_p(k: int, n: int) -> float:
    """T314: the two-sided exact sign-test p of `k` of `n` (non-tied) pairs going one way: min(1, 2 P(X >= max(k, n - k))),
    X ~ Binomial(n, 1/2). 1.0 for no pairs."""
    if n <= 0:
        return 1.0
    m = max(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m, n + 1)) / 2 ** n)


MIN_PAIRS_T314 = next(n for n in range(1, 64) if sign_test_p(n, n) < ALPHA_T314)      # 6: 5 pairs all one way give p = 0.0625
TICK_RULE_T314 = (f"T314: per counted pair, on is slower at a percentile (p50, p95) when its block value is above off's; each "
                  f"percentile is a paired sign test across pairs (ties left out, two-sided exact p). Fail when a percentile is slower in "
                  f"a majority of the pairs with p < {ALPHA_T314}, or with fewer than {MIN_PAIRS_T314} pairs (not measured). p95 of fewer "
                  f"than 20 ticks is the block maximum (p95_is_max).")
ADOPT_T314 = {"min_pass": ADOPT_T307["min_pass"], "ask_p95_s": ADOPT_T307["ask_p95_s"], "ticks": TICK_RULE_T314,
              "score": "pass_grounded: " + GROUNDED_RULE, "fixed": "T314"}


def tick_check(ticks: dict) -> dict:
    """T314: the tick rule (TICK_RULE_T314) on `tick_pairs` output -> {"pairs", "min_pairs", "alpha", "p50", "p95" (each {"slower",
    "faster", "ties", "missing", "p_two_sided", "slower_majority", "regressed"}), "p95_is_max", "measured", "pass", "per_pair",
    "slower_t307", "pass_t307" (the T307 both-percentiles rule, reported only)}. A pair without "p95_is_max" (stored before T314)
    gets it from its block tick counts."""
    per = []
    for p in ticks.get("per_pair", []):
        d = dict(p)
        for k in ("p50", "p95"):
            on, off = p.get(f"{k}_on"), p.get(f"{k}_off")
            d[f"{k}_sign"] = None if on is None or off is None else (on > off) - (on < off)
        d["on_slower_t307"] = d["p50_sign"] == 1 and d["p95_sign"] == 1
        if "p95_is_max" not in d:
            d["p95_is_max"] = bool(pctl_is_max(p.get("n_off") or 0) or pctl_is_max(p.get("n_on") or 0))
        per.append(d)
    n = len(per)
    tests = {}
    for k in ("p50", "p95"):
        signs = [d[f"{k}_sign"] for d in per]
        up, down = signs.count(1), signs.count(-1)
        pv = sign_test_p(up, up + down)
        tests[k] = {"slower": up, "faster": down, "ties": signs.count(0), "missing": signs.count(None), "p_two_sided": round(pv, 4),
                    "slower_majority": up > n / 2, "regressed": up > n / 2 and pv < ALPHA_T314}
    measured = n >= MIN_PAIRS_T314 and all(t["missing"] == 0 for t in tests.values())
    slower_t307 = sum(d["on_slower_t307"] for d in per)
    return {"pairs": n, "min_pairs": MIN_PAIRS_T314, "alpha": ALPHA_T314, **tests,
            "p95_is_max": all(d["p95_is_max"] for d in per) if per else None, "p95_is_max_pairs": sum(d["p95_is_max"] for d in per),
            "measured": measured, "pass": measured and not any(t["regressed"] for t in tests.values()), "rule": TICK_RULE_T314,
            "slower_t307": slower_t307, "pass_t307": n >= MIN_PAIRS_T307 and n - slower_t307 > n / 2,
            "pooled_p95_ratio_reported_only": ticks.get("p95_ratio"), "per_pair": per}


def adopt2(n_pass: int, ask_p95_s: float | None, ticks_ok: bool) -> dict:
    """T307 / T314: `n_pass` is the grounded count (T314), `ticks_ok` the T314 tick check's verdict."""
    checks = {"passes": n_pass >= ADOPT_T314["min_pass"], "ask_p95": ask_p95_s is not None and ask_p95_s <= ADOPT_T314["ask_p95_s"],
              "ticks": bool(ticks_ok)}
    return {**checks, "adopt": all(checks.values()), "rule": ADOPT_T314}


# T323 (fixed before any run on set D; Decision 53's paired rule, as for the alerts): no raw pass threshold. Each arm's grounded count
# carries its Wilson 95% interval; an arm is compared with the control (the configuration in use) on the same questions of the same set
SET_ROLES = {"t305": "dev", "t308": "dev", "t310": "dev (read in M198's miss analysis)", "t312": "held_out_with_overlap (unread)",
             "t323": "held_out_decision"}
ADOPT_RULE_T323 = (
    "T323 (fixed before any run on set D): the headline is pass_grounded with its Wilson 95% interval (k of n, n = the questions "
    "scored). Adoption of an arm against the control, both run on set D: paired by question id; discordant questions = grounded in "
    "one arm only. A quality gain needs more arm-only than control-only questions with an exact two-sided sign test p < 0.05 on the "
    "discordant questions (82 questions: at least 6 net with none against). A no-loss change (speed, memory, simplicity, input "
    "fidelity) needs at most 1 control-only question and at most 1 net loss. Both also need ask p95 <= 4 s and the T314 tick check. "
    "A run with no control is the baseline (no verdict); scorer fixes re-baseline the control and need no rule. The per-kind counts, "
    "the chance rate (`control_pass`) and repeat recall / precision are reported, not used.")


def wilson_pct(k: int, n: int) -> list[float] | None:
    """T323: the Wilson 95% interval of k of n in percent, one decimal (secondlook.eval.events.wilson); None for n = 0."""
    from secondlook.eval import events as EV
    lo, hi = EV.wilson(k, n)
    return None if lo is None else [round(100 * lo, 1), round(100 * hi, 1)]


def adopt_t323(arm: dict[str, bool], control: dict[str, bool] | None, ask_p95_s: float | None, ticks_ok: bool,
               claim: str = "gain") -> dict:
    """T323 (ADOPT_RULE_T323): `arm` / `control` = {question id: pass_grounded}; `claim` "gain" or "no_loss". -> the arm's count and
    interval, the paired comparison and the verdict ("baseline" without a control)."""
    from secondlook.eval import events as EV
    if claim not in ("gain", "no_loss"):
        raise ValueError(f"claim is 'gain' or 'no_loss', not {claim!r}")
    k, n = sum(bool(v) for v in arm.values()), len(arm)
    out = {"rule": ADOPT_RULE_T323, "claim": claim, "pass_grounded": k, "of": n, "wilson95_pct": wilson_pct(k, n),
           "ask_p95": ask_p95_s is not None and ask_p95_s <= ADOPT_T314["ask_p95_s"], "ticks": bool(ticks_ok)}
    if control is None:
        return out | {"paired": None, "verdict": "baseline", "adopt": None}
    if set(arm) != set(control):
        raise ValueError("the arm and the control must be scored on the same questions")
    pr = EV.paired({q: bool(v) for q, v in arm.items()}, {q: bool(v) for q, v in control.items()})
    paired = {"questions": pr["clips"], "arm": pr["a"], "control": pr["b"], "arm_only": pr["a_only"], "control_only": pr["b_only"],
              "discordant": pr["discordant"], "p_two_sided": round(pr["p"], 4), "arm_only_ids": pr["a_only_clips"],
              "control_only_ids": pr["b_only_clips"], "control_wilson95_pct": wilson_pct(pr["b"], pr["clips"])}
    if claim == "gain":
        quality = pr["a_only"] > pr["b_only"] and pr["p"] < ALPHA_T314
    else:
        quality = pr["b_only"] <= 1 and pr["b_only"] - pr["a_only"] <= 1
    ok = quality and out["ask_p95"] and out["ticks"]
    return out | {"paired": paired, "quality": quality, "adopt": ok, "verdict": "adopt" if ok else "reject"}


def grounded_by_id(answers: list[dict]) -> dict[str, bool]:
    """T323: {question id: pass_grounded} of a run's answers (an errored answer is a fail)."""
    return {a["id"]: bool(a.get("pass_grounded")) and not a.get("error") for a in answers}


def repeat_summary(answers: list[dict]) -> dict:
    """T323: the repeat questions' instances hit and times given, summed: recall = hit / instances, precision = good / times."""
    rs = [a for a in answers if a.get("kind") == "repeat"]
    hit, of = sum(a.get("hit", 0) for a in rs), sum(a.get("of", 0) for a in rs)
    good, times = sum(a.get("good_times", 0) for a in rs), sum(a.get("times", 0) for a in rs)
    return {"questions": len(rs), "instances": of, "hit": hit, "times": times, "good_times": good,
            "recall": round(hit / of, 4) if of else None, "precision": round(good / times, 4) if times else None}


def expected_spans(q: dict, stream: list[dict]) -> list[tuple[float, float]]:
    """T309: the stream-second intervals the verify step should find: the anchor's instances for before / after, the asked class's
    instances for when / object."""
    e = q["expected"]
    if q["kind"] == "time_window":      # T323
        return [tuple(e["window_s"])]
    return instances(stream, e["anchor"] if q["kind"] in ("before", "after") else e["cls"])


def verify_diag(q: dict, res: dict, wall0_ms: int | None, stream: list[dict]) -> dict:
    """T309 (design D; a diagnostic, not part of the score): the verify step's candidate count and moments, the rank and p(yes) of
    the moment used, and whether the expected window (`expected_spans` +-WHEN_TOL_T307_S) was among the moments checked (a moment
    whose span overlaps it), with the best rank of such a moment and whether the one used is in it. T314: "used_in_target", whether
    the moment used overlaps the target interval of GROUNDED_RULE (`target_spans`: for before / after the expected label span, not
    the anchor), +-WHEN_TOL_T307_S."""
    v = res.get("verify") or {}
    out = {"status": v.get("status"), "candidates": v.get("candidates"), "moments": v.get("moments"), "checked": v.get("checked"),
           "rank_used": v.get("used") if v.get("status") == "ok" else None, "p_used": v.get("p_used"), "uncertain": v.get("uncertain"),
           "expected_in_candidates": None, "expected_rank": None, "expected_p": None, "used_in_expected": None,
           "used_in_target": None}
    spans = v.get("spans")
    if wall0_ms is None or not spans:
        return out
    want = expected_spans(q, stream)
    tol = WHEN_TOL_T307_S

    def inside(lo_ms: int, hi_ms: int, want=want) -> bool:
        a, b = (lo_ms - wall0_ms) / 1000.0, (hi_ms - wall0_ms) / 1000.0
        return any(a <= e + tol and b >= s - tol for s, e in want)
    hit = [r for r, (lo, hi) in enumerate(spans) if inside(lo, hi)]
    ps = v.get("p") or []
    used = out["rank_used"]
    out |= {"expected_in_candidates": bool(hit), "expected_rank": hit[0] if hit else None,
            "expected_p": ps[hit[0]] if hit and hit[0] < len(ps) else None,
            "used_in_expected": None if used is None else used in hit,
            "used_in_target": None if used is None or not 0 <= used < len(spans) else inside(*spans[used], want=target_spans(q, stream))}
    return out


CHOOSER_RULES = ("earliest", "strongest", "strongest_run")


def chooser_diag(q: dict, res: dict, wall0_ms: int | None, stream: list[dict]) -> dict | None:
    """T310 (design B; an offline diagnostic, not a score): replay the stored per-moment p(yes) of one answer's verify step through
    three rules and say whether the moment each picks falls in the expected window (`expected_spans` +-WHEN_TOL_T307_S, as
    `verify_diag`). earliest: the earliest passing moment (T308 / T309; by the moment's span start, the stored rule sorted by its best
    candidate's start); strongest: the highest p(yes) (`memory.strongest_run`); strongest_run: the boundary of the run that holds it
    (its first moment; "after": the moment that ends it; an object question: the strongest moment itself, as the asker uses it).
    None when the answer has no checked moments. A rule picks nothing (None) when no moment passes."""
    from secondlook.watch import memory as M
    v = res.get("verify") or {}
    spans, ps = v.get("spans") or [], v.get("p") or []
    p_raw = v.get("p_raw") or ps
    if v.get("status") != "ok" or not spans or wall0_ms is None:
        return None
    ms = [{"rank": r, "lo": int(lo), "hi": int(hi), "session": "s",
           "p": ps[r] if r < len(ps) else None,
           "p_raw": p_raw[r] if r < len(p_raw) else (ps[r] if r < len(ps) else None),
           "span": (int(lo), int(hi))}
          for r, (lo, hi) in enumerate(spans)]
    if "images" in v:      # T311: every span is checked at a 2 s stride and a moment's event time is its best frame ("frame_ms")
        fm = v.get("frame_ms") or []
        for m in ms:
            t = fm[m["rank"]] if m["rank"] < len(fm) else None
            if t is not None:
                m["lo"] = m["hi"] = int(t)
    want = expected_spans(q, stream)
    tol = WHEN_TOL_T307_S

    def inside(m: dict, span: bool = False) -> bool:
        lo, hi = m["span"] if span else (m["lo"], m["hi"])
        a, b = (lo - wall0_ms) / 1000.0, (hi - wall0_ms) / 1000.0
        return any(a <= e + tol and b >= s - tol for s, e in want)

    def p_of(m: dict):
        return m["p_raw"]
    ok = sorted((m for m in ms if p_of(m) is not None and p_of(m) >= M.VERIFY_P), key=lambda m: (m["lo"], m["rank"]))
    top, run = M.strongest_run(ms, p_of, latest=q["kind"] == "last")
    if not run:
        edge = None
    elif q["kind"] == "after":
        edge = max(run, key=lambda m: (m["hi"], m["lo"]))
    elif q["kind"] == "object":
        edge = top
    else:
        edge = run[0]
    picks = {"earliest": ok[0] if ok else None, "strongest": top, "strongest_run": edge}
    out = {"expected_in_checked": any(inside(m, span=True) for m in ms), "passed": len(ok), "stored_used": v.get("used"),
           "earliest_matches_stored": None if not ok else ok[0]["rank"] == v.get("used")}
    for k, m in picks.items():
        out[k] = None if m is None else {"rank": m["rank"], "p": m["p"], "in_window": inside(m)}
    out["run"] = None if not run else {"ranks": [m["rank"] for m in run], "s": [round((run[0]["lo"] - wall0_ms) / 1000.0, 2),
                                                                             round((max(m["hi"] for m in run) - wall0_ms) / 1000.0, 2)],
                                       "any_in_window": any(inside(m) for m in run)}
    return out


def chooser_summary(diags: list[dict | None]) -> dict:
    """T310: per rule, how many answers it picks a moment in the expected window for (of the answers with checked moments)."""
    ds = [d for d in diags if d is not None]
    return {"answers": len(ds), "expected_in_checked": sum(d["expected_in_checked"] for d in ds),
            "none_passed": sum(d["passed"] == 0 for d in ds),
            **{k: sum(bool(d[k] and d[k]["in_window"]) for d in ds) for k in CHOOSER_RULES}}


# T312 (design C): the stream edges. A before / after anchor within EDGE_S of the stream's start or end is checked for what existed there;
# a checked moment covers it when their spans share at least COVER_MIN_S (keyframes are 1 s apart: less may hold no keyframe of it)
EDGE_S = 15.0
COVER_MIN_S = 1.0


def _ss(ms, wall0_ms: int) -> float | None:
    return None if ms is None else round((int(ms) - wall0_ms) / 1000.0, 2)


def edge_check(qs: list[dict], answers: list[dict], rows: list[dict], stream: list[dict], wall0_ms: int | None,
               keyframe_s: list[float] | None = None, edge_s: float = EDGE_S) -> dict:
    """T312 (design C; a diagnostic, not a score): for each before / after question whose anchor (its labelled instance) starts within
    `edge_s` of stream second 0 or ends within `edge_s` of the stream's end: the rows overlapping the anchor (count per source), the
    keyframes inside it (`keyframe_s`: the stored keyframe times in stream seconds; None for runs before T312, which did not store
    them), the checked moments of that answer and of every other answer whose span overlaps it (rank, span, frames checked, p), and
    the cause: "no_keyframes", "no_rows", "not_in_net" (no moment of that answer covers it), "checked_failed" (covered, every p below
    VERIFY_P) or "passed". Also the stream's first and last keyframe and row per source. Needs `wall0_ms`."""
    from secondlook.watch import memory as M
    if wall0_ms is None:
        return {"status": "no_wall0"}
    total = sum(s["length_s"] for s in stream)
    by_id = {a["id"]: a for a in answers}

    def moments(a: dict) -> list[tuple]:      # (rank, lo s, hi s, frames checked, p) of one answer's checked moments
        v = a.get("verify") or {}
        fr, ps = v.get("frames") or [], v.get("p") or []
        return [(r, _ss(lo, wall0_ms), _ss(hi, wall0_ms), fr[r] if r < len(fr) else None, ps[r] if r < len(ps) else None)
                for r, (lo, hi) in enumerate(v.get("spans") or [])]
    spans_of = {a["id"]: moments(a) for a in answers}
    rs = [(r["source"], _ss(r["start_ms"], wall0_ms), _ss(r["end_ms"], wall0_ms)) for r in rows]
    out_q = []
    for q in qs:
        if q["kind"] not in ("before", "after"):
            continue
        spans = instances(stream, q["expected"]["anchor"])
        if not spans:
            continue
        s, e = spans[0]
        edge = "start" if s < edge_s else "end" if e > total - edge_s else None
        if edge is None:
            continue
        a = by_id.get(q["id"]) or {}

        def covers(lo, hi, s=s, e=e) -> bool:
            return lo is not None and min(hi, e) - max(lo, s) >= COVER_MIN_S
        mine = [{"rank": r, "span_s": [lo, hi], "frames": n, "p": p} for r, lo, hi, n, p in spans_of.get(q["id"], []) if covers(lo, hi)]
        other = [{"q": qid, "rank": r, "span_s": [lo, hi], "frames": n, "p": p} for qid, sp in spans_of.items() if qid != q["id"]
                 for r, lo, hi, n, p in sp if covers(lo, hi)]
        n_rows: dict[str, int] = {}
        for src, lo, hi in rs:
            if lo <= e and hi >= s:
                n_rows[src] = n_rows.get(src, 0) + 1
        kfs = None if keyframe_s is None else [t for t in keyframe_s if s <= t <= e]
        if kfs is not None and not kfs:
            cause = "no_keyframes"
        elif not n_rows:
            cause = "no_rows"
        elif not mine:
            cause = "not_in_net"
        elif all(m["p"] is None or m["p"] < M.VERIFY_P for m in mine):
            cause = "checked_failed"
        else:
            cause = "passed"
        out_q.append({"id": q["id"], "kind": q["kind"], "edge": edge, "anchor_s": [s, e], "rows": n_rows, "keyframes_s": kfs,
                      "moments": mine, "other_answers_moments": other, "cause": cause, "pass": a.get("pass")})
    firsts = {}
    for src in sorted({x[0] for x in rs}):
        xs = [x for x in rs if x[0] == src]
        firsts[src] = {"first_s": min(x[1] for x in xs), "last_end_s": max(x[2] for x in xs)}
    return {"status": "ok", "stream_s": round(total, 2), "edge_s": edge_s,
            "keyframes": None if keyframe_s is None else {"n": len(keyframe_s), "first_s": min(keyframe_s, default=None),
                                                          "last_s": max(keyframe_s, default=None)},
            "rows": firsts, "questions": out_q}


def keyframe_times(store, wall0_ms: int, lo_s: float, hi_s: float) -> list[float] | None:
    """T312: the stream seconds of every keyframe the store holds in [lo_s, hi_s] (times only), or None without a store."""
    if store is None or not hasattr(store, "window"):
        return None
    from secondlook.watch import memory as M
    kfs = store.window(wall0_ms + int(lo_s * 1000), wall0_ms + int(hi_s * 1000), None, M.SPAN_ALL)
    return sorted(round((k.t_ms - wall0_ms) / 1000.0, 3) for k in kfs)


def verify_summary(answers: list[dict]) -> dict:
    """T312 (design A: report the added time): per kind the verify step's ms p50 / p95, the images and the items (pairs or single
    pictures) per question, over the answers whose verify ran."""
    out = {}
    for k in ("before", "after", "when", "object"):
        vs = [a.get("verify") or {} for a in answers if a["kind"] == k and (a.get("verify") or {}).get("status") == "ok"]
        out[k] = {"n": len(vs), "ms_p50": pctl([v.get("ms", 0) for v in vs], 0.5), "ms_p95": pctl([v.get("ms", 0) for v in vs], 0.95),
                  "images_mean": round(sum(v.get("images", 0) for v in vs) / len(vs), 1) if vs else None,
                  "items_mean": round(sum(v.get("items", v.get("images", 0)) for v in vs) / len(vs), 1) if vs else None,
                  "pairs": sum(bool(v.get("pairs")) for v in vs)}
    return out


def text_embedder():
    """The scorer's embed(texts) (recall.TextEmbedder, the meaning model of memory v2)."""
    from secondlook.watch import recall
    return recall.TextEmbedder().embed


def families_t323(qs: list[dict], names: dict[str, str]) -> dict:
    """T323 (send-back 1): how many distinct object families each kind draws on (a question of one class: the class's first object
    word, `object_words`, or "(no object)"; a time-window question: its video). Questions of one family are correlated, so the
    distinct count, not the question count, bounds what a kind shows. -> {kind: {"questions", "families", "names"}}."""
    out: dict[str, dict] = {}
    for q in qs:
        e = q["expected"]
        if "cls" in e:
            ow = object_words(names[e["cls"]])
            fam = ow[0] if ow else "(no object)"
        else:
            fam = f"video {e.get('video')}"
        d = out.setdefault(q["kind"], {"questions": 0, "names": set()})
        d["questions"] += 1
        d["names"].add(fam)
    return {k: {"questions": d["questions"], "families": len(d["names"]), "names": sorted(d["names"])} for k, d in out.items()}


RULE_REQUIRED = ("--rule is required (no default, so a run never takes set D by accident): t305 / t308 (dev), t310 (dev, read in "
                 "M198), t312 (held-out with overlap, unread) or t323 (set D, the held-out decision set)")


FIXED_SETS = {"t310": (QUESTIONS_T310, QUESTION_RULE_T310, "t310_set_b"), "t312": (QUESTIONS_T312, QUESTION_RULE_T312, "t312_set_c"),
              "t323": (QUESTIONS_T323, QUESTION_RULE_T323, "t323_set_d")}


def plan(seed: int = SEED, rows=None, names=None, rule: str = "t312") -> dict:
    """The bench's plan. `rule` "t312" (the default since T312: set C, QUESTION_RULE_T312, read from the committed list
    assets/eval/memory_t312_questions.json), "t310" (M196-M198: set B, QUESTION_RULE_T310, assets/eval/memory_t310_questions.json),
    "t308" (M194 and M195: QUESTION_RULE_T308, `videos_t308`) or "t305" (the first stored runs' videos and questions, for their
    offline replays). T323: "t323" (set D, QUESTION_RULE_T323, the committed assets/eval/memory_t323_questions.json: the held-out
    decision set); every plan names its set's role (SET_ROLES), the counts per kind and, for set D, the T323 score and adoption
    rules."""
    rows = read_rows() if rows is None else rows
    names = class_names() if names is None else names
    rule_text = {"t305": "T305: a before / after anchor is the first occurrence", "t308": QUESTION_RULE_T308,
                 "t310": QUESTION_RULE_T310, "t312": QUESTION_RULE_T312, "t323": QUESTION_RULE_T323}[rule]
    if rule == "t305":
        vids, qs, k = pick_videos(rows, names, seed, rule="t305")
        source = "t305_draw"
    elif rule in FIXED_SETS:      # the committed list, never re-drawn here (no question changes after it is written)
        path, rule_fixed, source = FIXED_SETS[rule]
        fixed = json.loads(path.read_text())
        if fixed["rule"] != rule_fixed:
            raise ValueError(f"{path.name} was written under another rule")
        by_id = {r["id"]: r for r in rows}
        vids, qs, k = [by_id[v["video"]] for v in fixed["videos"]], fixed["questions"], fixed["draw"]
        seed = fixed["seed"]
    else:
        vids, qs, k, source = videos_t308(rows, names, seed)
    stream = stream_of(vids)
    total = sum(s["length_s"] for s in stream)
    est_s = ASSUME_START_S + total + TAIL_S + len(qs) * ASSUME_ASK_S + 60.0
    kinds = [q["kind"] for q in qs]
    t323 = {"score_rule_t323": SCORE_RULE_T323, "desc_rule_t323": DESC_RULE_T323, "adoption_t323": ADOPT_RULE_T323,
            "families_t323": families_t323(qs, names),
            "adoption_t314_reported_only": "min_pass 12 of 20 is not used on set D"} if rule == "t323" else {}
    return {"ticket": "T305", "seed": seed, "draw": k, "question_rule": rule, "videos_from": source, "role": SET_ROLES[rule],
            "kinds": {x: kinds.count(x) for x in KINDS_T323 if x in kinds}, "n_questions": len(qs), **t323,
            "question_rule_text": rule_text,
            "stream_s": round(total, 1), "videos": [
                {"video": s["video"], "offset_s": s["offset_s"], "length_s": s["length_s"], "actions": len(s["actions"])} for s in stream],
            "questions": qs, "rules": list(RULES), "adoption": ADOPT_T314, "adoption_t307_reported": ADOPT_T307,
            "adoption_t305_reported": ADOPT,
            "score_rule": {"fixed": "T307", "top": SIM_TOP, "when_tol_s": WHEN_TOL_T307_S, "model": "recall.TEXT_MODEL",
                           "any_active_label": True, "keyword_score_kept_as": "pass_keyword",
                           "grounded": GROUNDED_RULE, "headline": "pass_grounded", "text_only_kept_as": "pass", "fixed_grounded": "T314",
                           "when": "the primary time only (at_ms, else the first clock time of the answer)",
                           "strip": "anchor phrase and an object question's verb phrase, on stems, determiners "
                                    f"{list(DETERMINERS)} optional"},
            "score_rule_t314_not_seen": {"fixed": "T314", "negations": list(NEGATIONS), "contractions": "n't",
                                         "bare_no": "no + up to three words holding the asked event's verb or object",
                                         "temporal": "not ... until <clock time> is removed first",
                                         "contrast": ", not Y after a clause without a negation denies Y only"},
            "score_rule_t310": {"fixed": "T310", "not_seen": "a negation in the same sentence as the asked event's head verb or "
                                "object fails first (every kind)", "negations": list(NEGATIONS), "not_idioms": list(NOT_IDIOMS),
                                "pre_t310_kept_as": "pass_pre_t310"},
            "ticks_rule": {"block_s": BLOCK_S, "first_block": "off", "warmup_s": WARMUP_S, "guard_s": GUARD_S,
                           "min_block_ticks": MIN_BLOCK_TICKS, "min_pairs": MIN_PAIRS, "fixed": "T306"},
            "ticks_rule_t307": {"min_pairs": MIN_PAIRS_T307, "slower": "on median and on p95 both above off, per pair",
                                "pass": "on not slower in more than half of the pairs", "pooled_ratio": "reported, not used",
                                "fixed": "T307"},
            "ticks_rule_t309": {"block_s": BLOCK_S_T309, "origin_s": WARMUP_S, "first_block": "off", "guard_s": GUARD_S,
                                "min_block_ticks": MIN_BLOCK_TICKS, "pairs_expected": int((total - WARMUP_S) // (2 * BLOCK_S_T309)),
                                "fixed": "T309", "rest": "ticks_rule_t307"},
            "ticks_rule_t314": {"rule": TICK_RULE_T314, "alpha": ALPHA_T314, "min_pairs": MIN_PAIRS_T314, "pctl": "nearest rank",
                                "fixed": "T314", "blocks": "ticks_rule_t309"},
            "cost": {"gpu": "L40S", "containers": 1, "assumed_start_s": ASSUME_START_S, "assumed_ask_s": ASSUME_ASK_S,
                     "container_s": round(est_s), "usd": round(est_s * RATE_PER_S, 2), "timeout_s": TIMEOUT_S_BY_SET[rule],
                     "worst_case_usd": round(TIMEOUT_S_BY_SET[rule] * RATE_PER_S, 2), "rate_usd_per_s": round(RATE_PER_S, 7),
                     "note": "assumptions, not measurements; container seconds x (L40S + 8 cores + 32 GiB) rates; "
                             "no run is started by the plan"}}


# ------------------------------------------------------------------ the run (in the container)

def stream_frames(stream: list[dict], src_dir: str, fps: float = 24.0) -> dict:
    """The videos concatenated into one list of (stream second, jpeg) at `fps`, as the file ingest would store them (ingest.to_jpeg:
    long side 448, quality 90): one JPEG generation from the 480p source, as a phone frame. Kept in memory (~6 min x 24 fps x ~21 KB)."""
    import cv2

    from secondlook.watch import ingest
    frames = []
    for seg in stream:
        cap = cv2.VideoCapture(f"{src_dir}/{seg['video']}.mp4")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        i, nxt = 0, 0.0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = i / src_fps
            i += 1
            if t + 1e-6 < nxt or t >= seg["length_s"]:
                continue
            nxt += 1.0 / fps
            frames.append((round(seg["offset_s"] + t, 4), ingest.to_jpeg(bgr[:, :, ::-1])))
        cap.release()
    return {"frames": frames, "n": len(frames), "fps": fps}


def run_bench(stamp: str, out_root: str, vol_root: str, reload, commit, say=print, rule: str = "t312") -> dict:
    """The live service with memory v2 on, the stream pushed at real time, scene captions toggled every minute, then the questions.
    T323: `rule` names the question set (`plan`); the run prints the set's role; a time-window question is asked with its clock
    times (`asked_text`); the rows are read before the questions (the who score maps labels to videos through them); set D's
    adoption is ADOPT_RULE_T323 (a run alone is the baseline)."""
    import dataclasses
    import secrets as pysecrets

    import modal_live as L
    from secondlook.watch.live_server import create_live_app, make_asker
    pl = plan(rule=rule)
    say(f"[bench] question set {pl['videos_from']} ({len(pl['questions'])} questions): role {pl['role']}", flush=True)
    out = pathlib.Path(out_root, stamp)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(pl, indent=1))
    vid_dir = pathlib.Path(f"{vol_root}{VIDEOS_REMOTE}")
    missing = [v["video"] for v in pl["videos"] if not (vid_dir / f"{v['video']}.mp4").is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)}/{len(pl['videos'])} Charades videos under {vid_dir}: {missing[:5]}")
    t_start = time.perf_counter()
    cfg = dataclasses.replace(L.CFG, stt=False, tts=False, memory_v2=True)
    if not cfg.inproc:
        raise RuntimeError("the bench needs LV_LIVE_CONFIRM=inproc (one GPU lock for every model call)")
    w, history = L.start_service(cfg, os.environ, commit_hf=commit, reload=reload, say=say)
    start_s = time.perf_counter() - t_start
    # the disk tier runs under live load with a throw-away key: the history root (/data) is not a mounted Volume here, so the
    # encrypted frames stay on the container's own disk and go with it (commit_data is a no-op in this run)
    import base64
    kf = L.make_keyframes(cfg, history, env={"LV_MEMORY_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()}, say=say)
    emb = L.make_embedders(cfg, say=say)      # T307: meaning and picture search (CPU)
    v2 = L.memory_v2_kwargs(cfg, w, kf, emb)
    app = create_live_app(w, pysecrets.token_urlsafe(24), history, **v2)
    labels = app.state.live.labels
    scene_on = {"on": scene_on_t309(0.0)}      # T309: 20 s blocks from the end of the warm-up
    captions = L.start_captions(cfg, w, history, labels, say=say)
    mv2 = L.start_memory_v2(cfg, w, history, labels, kf, say=say, scene_enabled=lambda: scene_on["on"], embedders=emb)
    if mv2 is not None and mv2.loader is not None:
        mv2.loader.join(300)      # T307: the models are loaded before the stream (in the live service they load beside it)
    asker = make_asker(w, history, v2["memory_v2"])
    by_id = {r["id"]: r for r in read_rows()}
    stream = stream_of([by_id[v["video"]] for v in pl["videos"]])      # the plan's order
    names = class_names()
    frames = stream_frames(stream, f"{vol_root}{VIDEOS_REMOTE}")["frames"]
    for sentence in RULES:
        w.loop.submit(f"tell me when someone {sentence}")
    windows: dict[float, dict] = {}
    stop = threading.Event()

    def sample() -> None:      # the loop keeps its newest windows only (live_server.MAX_WINDOWS): copy them as they come
        while not stop.wait(2.0):
            for x in list(w.loop.windows):
                windows.setdefault(float(x["end"]), {"end": x["end"], "seconds": x["seconds"]})
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    src = w.ingest.src
    # T306: stream second 0 in loop time (the clock of the window records and of the events), and its wall time through the memory's
    # own conversion. T305 used the loop clock's raw reading (`clock.now()` = loop time + loop.t0, ~161 s on the L40S run) here.
    t0_loop = w.loop._rel()
    wall0 = history.memory.wall_ms(t0_loop)
    m0 = time.monotonic()
    for seq, (ts, jpeg) in enumerate(frames):
        scene_on["on"] = scene_on_t309(ts)
        delay = m0 + ts - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        src.push(seq, time.time() * 1000.0, jpeg)
    time.sleep(TAIL_S)
    stop.set()
    sampler.join(5)
    for x in list(w.loop.windows):
        windows.setdefault(float(x["end"]), {"end": x["end"], "seconds": x["seconds"]})
    history.memory.flush(30)
    rows = history.memory.query(limit=500)      # T323: read before the questions (the who score's label -> video map)
    all_rows, cur = list(rows["rows"]), rows["next"]
    while cur:
        page = history.memory.query(limit=500, cursor=cur)
        all_rows += page["rows"]
        cur = page["next"]
    old_kinds = ("before", "after", "when", "object")
    answers = []
    for q in pl["questions"]:
        t = time.perf_counter()
        text = asked_text(q, wall0)      # T323: a time-window question's clock times
        try:
            res = asker.ask(text, tz="Asia/Kolkata")
            err = None
        except Exception as e:  # noqa: BLE001 - a failed question is a counted failure
            res, err = {"answer": ""}, f"{type(e).__name__}: {str(e)[:200]}"
        secs = time.perf_counter() - t
        if q["kind"] not in old_kinds:      # T323: the T305 keyword score has no rule for the new kinds
            sc = {"pass": None, "how": "no_rule"}
        else:
            sc = score(q, res, wall0) if err is None else {"pass": False, "how": "error"}
        sim = (score_similar(q, res, wall0, stream, names, emb.text.embed, rows=all_rows) if err is None
               else {"pass": False, "pass_top1": False, "pass_grounded": False, "how": "error"})      # T314: pass_grounded
        old = (score_similar(q, res, wall0, stream, names, emb.text.embed, not_seen_rule=False, rows=all_rows) if err is None
               else {"pass": False, "pass_top1": False, "how": "error"})      # T310 (design D): the pre-T310 scorer, reported
        answers.append({"id": q["id"], "kind": q["kind"], "text": q["text"], "asked": text, "labels": res.get("labels"),
                        "expected": q["expected"], "answer": res.get("answer"),
                        "plan": res.get("plan"), "time_note": res.get("time_note"), "found": res.get("found"),
                        "verify": res.get("verify"),      # T308: moments checked, p values, the one used, uncertain, ms
                        "pass_keyword": sc["pass"], "how_keyword": sc["how"], "wall0_ms": wall0,
                        "at_ms": res.get("at_ms"), "from_ms": res.get("from_ms"), "to_ms": res.get("to_ms"), "frames": res.get("frames"),
                        "relook": res.get("relook"), "path": res.get("path"), "timings_ms": res.get("timings_ms"), "seconds": round(secs, 3),
                        "error": err, **sim, "pass_pre_t310": old["pass"], "how_pre_t310": old["how"],
                        "verify_diag": verify_diag(q, res, wall0, stream) if err is None else None,
                        "chooser_diag": chooser_diag(q, res, wall0, stream) if err is None else None})      # T310
        say(f"[bench] {q['id']} {q['kind']}: pass {sim['pass']} (keyword {sc['pass']}) in {secs:.2f} s", flush=True)
    rows = history.memory.query(limit=500)
    all_rows, cur = list(rows["rows"]), rows["next"]
    while cur:
        page = history.memory.query(limit=500, cursor=cur)
        all_rows += page["rows"]
        cur = page["next"]
    # T312 (design C): the keyframe times (no pictures) from a minute before the stream to the end of the tail, for the edge check
    try:
        kf_s = keyframe_times(kf, wall0, -60.0, pl["stream_s"] + TAIL_S + 60.0)
    except Exception as e:  # noqa: BLE001 - a diagnostic; the run goes on
        kf_s = None
        say(f"[bench] keyframe times: {type(e).__name__}: {e}", flush=True)
    ticks = tick_pairs(list(windows.values()), t0_loop, pl["stream_s"], BLOCK_S_T309, WARMUP_S)      # T309
    tcheck = tick_check(ticks)
    ask_s = [a["seconds"] for a in answers if a["error"] is None]
    n_pass = sum(a["pass"] for a in answers)
    n_grounded = sum(a["pass_grounded"] for a in answers)      # T314: the headline (GROUNDED_RULE)
    chance = control_pass(pl["questions"], answers, wall0, stream, names, emb.text.embed, rows=all_rows)
    chance_old = control_pass(pl["questions"], answers, wall0, stream, names, emb.text.embed, not_seen_rule=False, rows=all_rows)
    kinds = [k for k in KINDS_T323 if any(a["kind"] == k for a in answers)]
    summary = {"question_set": pl["videos_from"], "role": pl["role"], "headline": "pass_grounded", "pass_grounded": n_grounded,
               "wilson95_pct": wilson_pct(n_grounded, len(answers)),      # T323
               "by_kind_grounded_t323": {k: [sum(a["pass_grounded"] for a in answers if a["kind"] == k), sum(a["kind"] == k for a in answers)]
                                         for k in kinds},
               "repeat": repeat_summary(answers),
               "control_pass_grounded": chance["pass_grounded"],
               "by_kind_grounded": {k: [sum(a["pass_grounded"] for a in answers if a["kind"] == k), sum(a["kind"] == k for a in answers)]
                                    for k in ("before", "after", "when", "object")},      # T314
               "pass": n_pass, "pass_top1": sum(a["pass_top1"] for a in answers),      # T314: text only, reported
               "control_pass": chance["pass"], "control_pass_top1": chance["pass_top1"],
               "pass_pre_t310": sum(a["pass_pre_t310"] for a in answers), "control_pass_pre_t310": chance_old["pass"],      # T310
               "not_seen": sum(a.get("how") == "not_seen" for a in answers),
               "not_seen_on_positive_t323": sum(a.get("how") == "not_seen" and a["kind"] != "negative" for a in answers),
               "chooser_diag": chooser_summary([a.get("chooser_diag") for a in answers]),
               "of": len(answers), "by_kind": {k: [sum(a["pass"] for a in answers if a["kind"] == k),
                                                                   sum(a["kind"] == k for a in answers)]
                                                               for k in ("before", "after", "when", "object")},
               "pass_keyword": sum(bool(a["pass_keyword"]) for a in answers),
               "verify_diag": {"expected_in_candidates": sum(bool((a.get("verify_diag") or {}).get("expected_in_candidates"))
                                                             for a in answers),
                               "used_in_expected": sum(bool((a.get("verify_diag") or {}).get("used_in_expected")) for a in answers),
                               "used_in_target": sum(bool((a.get("verify_diag") or {}).get("used_in_target")) for a in answers),
                               "verified": sum((a.get("verify_diag") or {}).get("status") == "ok" for a in answers)},      # T309
               "by_kind_keyword": {k: [sum(a["pass_keyword"] for a in answers if a["kind"] == k), sum(a["kind"] == k for a in answers)]
                                   for k in ("before", "after", "when", "object")}, "tick_check": tcheck,
               "ask_p50_s": pctl(ask_s, 0.5), "ask_p95_s": pctl(ask_s, 0.95), "ticks": {k: v for k, v in ticks.items() if k != "per_block"},
               "captions": captions.stats() if captions is not None else None, "memory_v2": mv2.stats() if mv2 is not None else None,
               "lock_waits": w.inproc.waits.summary(), "lock_holds": w.inproc.gate.holds.summary(),
               "memory": history.memory.stats(), "rows": len(all_rows), "start_s": round(start_s, 1),
               "container_s": round(time.perf_counter() - t_start, 1)}
    summary["verify"] = verify_summary(answers)      # T312 (design A): the verify time per kind, with the images and items
    summary["edge_check"] = edge_check(pl["questions"], answers, all_rows, stream, wall0, kf_s)      # T312 (design C)
    if rule == "t323":      # T323: the paired rule; a run alone is the baseline (bench_main --control compares two stored runs)
        summary["adoption"] = adopt_t323(grounded_by_id(answers), None, summary["ask_p95_s"], tcheck["pass"])
        summary["adoption_t314_reported_only"] = adopt2(n_grounded, summary["ask_p95_s"], tcheck["pass"])
    else:
        summary["adoption"] = adopt2(n_grounded, summary["ask_p95_s"], tcheck["pass"])      # T307; T314: the grounded count
    summary["adoption_t305_rule"] = adopt(summary["pass_keyword"], summary["ask_p95_s"], ticks["p95_ratio"])      # reported only
    (out / "answers.json").write_text(json.dumps(answers, indent=1))
    (out / "rows.json").write_text(json.dumps(all_rows, indent=1, default=str))
    (out / "ticks.json").write_text(json.dumps(ticks, indent=1))
    (out / "keyframes.json").write_text(json.dumps(kf_s))      # T312: stream seconds only
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    commit()
    for part in (lambda: captions.stop() if captions else None, lambda: mv2.stop_timers() if mv2 else None, lambda: w.stop(5.0),
                 lambda: L.close_inproc(w, say), lambda: kf.close() if kf else None, lambda: history.close()):
        try:
            part()
        except Exception as e:  # noqa: BLE001
            say(f"[bench] close: {type(e).__name__}: {e}", flush=True)
    return {"summary": summary, "answers": answers, "ticks": ticks, "rows": all_rows, "keyframes": kf_s, "stamp": stamp}


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-memory-t305")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench at /vol: weights, caches, the Charades videos
    RUNS_DIR = f"{L.BENCH}/runs/t305"
    _image = (L._image.add_local_file(str(HERE / "modal_live.py"), "/repo/scripts/modal_live.py")
              .add_local_file(str(HERE / "bench_memory_t305.py"), "/repo/scripts/bench_memory_t305.py")
              .add_local_file(str(CSV_PATH), "/repo/data/charades/Charades_v1_test.csv"))

    @app.function(image=_image, gpu="L40S", volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)], cpu=L.LIVE_CPU,
                  memory=32 * 1024, timeout=TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def bench_remote(gpu_ok: bool, stamp: str, rule: str) -> dict:
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        vol.reload()
        return run_bench(stamp, RUNS_DIR, L.BENCH, vol.reload, vol.commit, rule=rule)

    @app.local_entrypoint()
    def bench_main(dry_run: bool = False, rule: str = "", control: str = "", claim: str = "gain"):
        """The paid run (one L40S container). --dry-run: the plan only. Results: Volume lv-bench /runs/t305/<stamp>/ and logs/t305/<stamp>/.
        T323: `rule` the question set, required (no default; refused when absent; its role is printed); the container's cap is
        TIMEOUT_S_BY_SET[rule]; `control` a stored set-D run (logs/t305/<stamp>) to compare with by ADOPT_RULE_T323 (`claim` gain
        or no_loss)."""
        if rule not in TIMEOUT_S_BY_SET:
            raise SystemExit(RULE_REQUIRED if not rule else f"unknown --rule {rule!r}: {RULE_REQUIRED}")
        pl = plan(rule=rule)
        print(json.dumps({k: v for k, v in pl.items() if k != "questions"} | {"questions": len(pl["questions"])}, indent=1))
        print(f"question set {pl['videos_from']}: role {pl['role']}")
        if dry_run:
            return
        if not L.CFG.inproc or L.CFG.gpu != "L40S":
            raise SystemExit(f"the bench needs LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU=L40S (have {L.CFG.confirm}, {L.CFG.gpu})")
        if os.environ.get("LV_MODAL_GPU_OK") != "1":
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        rep = bench_remote.with_options(timeout=TIMEOUT_S_BY_SET[rule]).remote(True, stamp, rule)
        d = ROOT / "logs" / "t305" / stamp
        d.mkdir(parents=True, exist_ok=True)
        for name in ("summary", "answers", "ticks", "rows", "keyframes"):      # T307: rows too; T312: the keyframe times
            (d / f"{name}.json").write_text(json.dumps(rep[name], indent=1, default=str))
        print(json.dumps(rep["summary"], indent=1, default=str))
        if rule == "t323" and control:      # T323: the paired comparison with a stored control run of set D
            ctl = json.loads((ROOT / "logs" / "t305" / control / "answers.json").read_text())
            print(json.dumps(adopt_t323(grounded_by_id(rep["answers"]), grounded_by_id(ctl), rep["summary"]["ask_p95_s"],
                                        rep["summary"]["tick_check"]["pass"], claim), indent=1))
        print(f"run: {d}  est. ${rep['summary']['container_s'] * RATE_PER_S:.2f} ({datetime.date.today().isoformat()})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan (videos, questions, expected cost); nothing starts")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rule", default=None, choices=tuple(TIMEOUT_S_BY_SET),
                    help="the question set, required (T323: t323 is set D, the held-out decision set)")
    ap.add_argument("--brief", action="store_true", help="T323: the plan without the question list")
    ap.add_argument("--write-set-d", action="store_true", help="T323: write set D once (refused when the file exists)")
    a = ap.parse_args(argv)
    if a.write_set_d:
        print(f"written: {write_set_d()}")
        return
    if not a.dry_run:
        raise SystemExit("the run is `LV_MODAL_GPU_OK=1 modal run scripts/bench_memory_t305.py::bench_main --rule <set>` (after review); "
                         "here only --dry-run")
    if a.rule is None:
        raise SystemExit(RULE_REQUIRED)
    pl = plan(a.seed, rule=a.rule)
    print(json.dumps({k: v for k, v in pl.items() if k != "questions"} | {"questions": len(pl["questions"])} if a.brief else pl,
                     indent=1))
    c = pl["cost"]
    print(f"question set {pl['videos_from']}: role {pl['role']}; {pl['n_questions']} questions, kinds {pl['kinds']}; "
          f"cost estimate {c['container_s']} s on one {c['gpu']} = ${c['usd']:.2f} (cap {c['timeout_s']} s = ${c['worst_case_usd']:.2f})")
    if "families_t323" in pl:
        print("distinct object families per kind (questions of one family are correlated): "
              + "; ".join(f"{k} {v['families']} of {v['questions']}" for k, v in pl["families_t323"].items()))


if __name__ == "__main__":
    main()
