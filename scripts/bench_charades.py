"""T297: one fast, reproducible benchmark on real home video (Charades v1 validation, 300 (video, rule) pairs).

    python-ml scripts/bench_charades.py build                    (CPU: writes configs/bench_charades_v1.json once; refuses to change it)
    python-ml scripts/bench_charades.py plan [--limit N] [--containers K]          (CPU: shards and the cost formula, nothing started)
    python-ml scripts/bench_charades.py score logs/bench_charades/<config>/<stamp> [--append]     (CPU: prints the docs/BENCH.md row)
    python-ml scripts/bench_charades.py build-falls              (CPU: configs/bench_falls_v2.json from the original span CSVs in
                                                                 cache/t315/ref/; refuses without spans; never [0, length])
    python-ml scripts/bench_charades.py rescore <run dir> ...    (CPU, T315: stored runs through the fixed totals; cache/t315/ only)
    modal run scripts/bench_charades.py::falls_lengths_main     (CPU: decoded GMDCSA-24 lengths to cache/t315/falls_lengths.json)
    modal run scripts/bench_charades.py::download_main          (CPU: videos + label CSVs to Volume lv-bench /charades, /labels;
                                                                 restartable, skips what is there; M31 already fetched all 9,848)
    modal run scripts/bench_charades.py::verify_main            (CPU: file count and sizes on the Volume, the 300 set files, CSV hash)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config live [--limit 10] [--containers K] [--dry-run]
        latency study L2 (all off by default): [--step 1|0.5|auto] [--trigger-tick] [--keep-fps 8] [--step-min-s 0.25]
        [--proposer-duty 0.75] set the flags of secondlook.watch.tick in every container (meta.json records them)

The pipeline is the deterministic offline one of `scripts/ava_person_eval.py --deterministic` with the live configuration of
`scripts/modal_live.py` (LIVE_ARGV through run_watch's parser and `build.resolve_opts`; planner = the live vLLM proposer; tracker;
the in-process confirm stack: judge and confirmer; the alert logic of `watch.loop` with SECONDLOOK_DETERMINISTIC=1), one L40S per
container, many containers through `.map`. Charades has no person boxes, so every pair is a scene rule ("0 tell me when someone
<rule>", the scene mode of ava_person_eval.run_mode). Weights: whatever the live stack loads by default (FP8 once T296 is in).

Scoring (the set file's "scoring"): an alert at media time t catches a labelled interval [s, e] when s - 1 <= t <= e + 2; caught =
any alert catches any interval of the rule's classes; a false alert = an alert that catches none. Row: % of positive pairs caught
(Wilson 95%, secondlook.eval.events.wilson) and the tight [s, e] count next to it, false alerts per video-minute (scored pairs), % of
negative videos with any alert, per-tick (window) seconds p50 / p95, peak GPU memory. T315: a pair that ran no window is `unscored`,
named, and out of every count. `--limit N` draws a deterministic stratified subset (`select`); meta.json records its counts.

What a row does not measure: each pair is one whole Charades video (3.7-58.7 s, median 30.7) with one rule sent at second 0; the
file is fed in-process on the real-time clock with STT, TTS and captions off; no WebSocket, no network jitter, no phone frame rate,
no lock contention from the voice stages. Rows record the counters that exist (`transport`: source frames dropped, pusher drops, GPU
lock waits, skipped person checks and sentences) so a difference to live can be looked for, not ruled out.
Only stdlib (+ modal) at the top level; modal_live and the secondlook modules are imported where they are used.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import threading
import time

try:
    import modal
except ImportError:  # the tests and the CPU commands need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

SET_NAME = "bench_charades_v1"
SET_PATH = ROOT / "configs" / f"{SET_NAME}.json"
CSV_PATH = ROOT / "data" / "charades" / "Charades_v1_test.csv"     # the official validation split (1,863 videos)
BENCH_MD = ROOT / "docs" / "BENCH.md"
LOCAL_RUNS = ROOT / "logs" / "bench_charades"
SEED = 297
N_POS, N_NEG = 10, 5                      # per rule: 20 rules x 15 = 300 pairs, 200 positive, 100 negative
BEFORE_S, AFTER_S = 1.0, 2.0              # the catch window [start - 1 s, end + 2 s]

# The rules: id, the Charades classes whose intervals are the rule happening, the rule sentence ("tell me when someone <sentence>"),
# and the near classes: a video with one of them is not used as a negative (the action may be there unlabelled or half-labelled).
RULES_V1 = (
    ("sit_down", ("c151",), "sits down", ("c059", "c011", "c123", "c125", "c135", "c010")),
    ("stand_up", ("c154",), "stands up", ("c059", "c011", "c123", "c125", "c135", "c010", "c060")),
    ("lie_floor", ("c124",), "is lying on the floor", ("c125",)),
    ("lie_bed", ("c134",), "is lying on a bed", ("c133", "c135", "c146")),
    ("lie_sofa", ("c122",), "is lying on a sofa", ("c123", "c072", "c078")),
    ("drink", ("c106",), "drinks from a cup, glass or bottle", ("c107", "c108")),
    ("eat", ("c156", "c065"), "eats something", ("c061", "c063", "c067")),
    ("open_door", ("c008",), "opens a door", ("c006", "c097", "c140", "c141")),
    ("doorway", ("c097",), "walks through a doorway", ("c006", "c008", "c141")),
    ("medicine", ("c129",), "takes medicine", ("c128",)),
    ("hold_phone", ("c015",), "is holding a phone", ("c016", "c017", "c018", "c019")),
    ("talk_phone", ("c019",), "is talking on a phone", ("c015", "c016")),
    ("shoes_on", ("c055",), "puts on shoes", ("c053", "c054", "c056", "c057")),
    ("fridge", ("c143",), "opens a refrigerator", ("c142",)),
    ("wash_hands", ("c139",), "washes their hands", ("c111", "c121")),
    ("cook", ("c147",), "is cooking something", ("c066",)),
    ("wake_bed", ("c133",), "wakes up in bed", ("c134", "c135", "c146")),
    ("light_on", ("c104",), "turns on a light", ("c103", "c105")),
    ("dressing", ("c148",), "is getting dressed", ("c155",)),
    ("run", ("c150",), "is running", ()),
)

# ------------------------------------------------------------------ the set (tested)


def parse_actions(s: str) -> dict[str, list[list[float]]]:
    """Charades `actions` ("c092 11.90 21.20;c147 0.00 12.60") -> {class: [[start, end], ...]} with each list sorted."""
    out: dict[str, list[list[float]]] = {}
    for part in (s or "").split(";"):
        f = part.split()
        if len(f) != 3:
            continue
        out.setdefault(f[0], []).append([float(f[1]), float(f[2])])
    return {k: sorted(v) for k, v in out.items()}


def read_csv(path) -> list[dict]:
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def usable(row: dict) -> bool:
    """A video the set may use: verified by Charades, with at least one labelled action and a length."""
    try:
        length = float(row.get("length") or 0)
    except ValueError:
        return False
    return row.get("verified") == "Yes" and bool(parse_actions(row.get("actions", ""))) and length > 0


def interleave(pos: list, neg: list) -> list:
    """Per rule order: a negative at every third place from the second (p n p p n p p n ...), the rest kept in order."""
    out, pi, ni = [], 0, 0
    while pi < len(pos) or ni < len(neg):
        if (len(out) % 3 == 1 and ni < len(neg)) or pi >= len(pos):
            out.append(neg[ni])
            ni += 1
        else:
            out.append(pos[pi])
            pi += 1
    return out


def _pair(v: str, label: str, rid: str, classes, acts: dict, info: dict) -> dict:
    ivs = sorted(iv for c in classes for iv in acts[v].get(c, [])) if label == "pos" else []
    return {"video": v, "rule": rid, "label": label, "length_s": float(info[v]["length"]), "scene": info[v]["scene"],
            "intervals": ivs}


def build_set(rows: list[dict], rules=RULES_V1, seed: int = SEED, n_pos: int = N_POS, n_neg: int = N_NEG) -> list[dict]:
    """The (video, rule) pairs. Every video is used once. Rules with the fewest positive videos pick first; each rule has its own
    seeded generator. Positives: a video with an interval of one of the rule's classes. Negatives: no interval of the rule's
    classes or near classes, drawn scene by scene from the scenes of the rule's positives (in their order), any scene when none is
    left. Order: slot by slot over the rules in RULES order (the first 20 pairs are one per rule), inside a rule `interleave`."""
    vids = sorted((r for r in rows if usable(r)), key=lambda r: r["id"])
    acts = {r["id"]: parse_actions(r["actions"]) for r in vids}
    info = {r["id"]: r for r in vids}
    used: set[str] = set()
    picked: dict[str, list[dict]] = {}

    def n_cand(rule) -> int:
        return sum(any(c in acts[v] for c in rule[1]) for v in acts)
    order = sorted(range(len(rules)), key=lambda i: (n_cand(rules[i]), i))
    for i in order:
        rid, classes, _, near = rules[i]
        rng = random.Random(f"{seed}:{rid}")
        cand = [v for v in acts if v not in used and any(c in acts[v] for c in classes)]
        if len(cand) < n_pos:
            raise ValueError(f"rule {rid}: {len(cand)} positive videos left, {n_pos} needed")
        pos = rng.sample(cand, n_pos)
        used.update(pos)
        bad = set(classes) | set(near)
        negs: list[str] = []
        for j in range(n_neg):
            free = [v for v in acts if v not in used and not bad & set(acts[v])]
            scene = info[pos[j % len(pos)]]["scene"]
            same = [v for v in free if info[v]["scene"] == scene]
            pool = same or free
            if not pool:
                raise ValueError(f"rule {rid}: no negative video left")
            v = rng.choice(pool)
            negs.append(v)
            used.add(v)

        picked[rid] = interleave([_pair(v, "pos", rid, classes, acts, info) for v in pos],
                                 [_pair(v, "neg", rid, classes, acts, info) for v in negs])
    out = []
    for slot in range(n_pos + n_neg):
        out += [picked[r[0]][slot] for r in rules]
    return out


def sha256_file(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def set_doc(rows: list[dict], csv_sha: str, rules=RULES_V1, seed: int = SEED, n_pos: int = N_POS, n_neg: int = N_NEG) -> dict:
    """The committed set file: source, how it was drawn, the scoring window, the rules and the pairs."""
    names = {}
    tx = ROOT / "assets/eval/charades157_text.json"
    if tx.exists():
        d = json.loads(tx.read_text())
        names = dict(zip(d["ids"], d["texts"]))
    return {"name": SET_NAME,
            "source": {"dataset": "Charades v1 (Allen AI), CC BY-NC 4.0", "split": "official validation, Charades_v1_test.csv",
                       "csv_sha256": csv_sha, "volume": "lv-bench", "videos": "/charades/Charades_v1_480/<video>.mp4"},
            "draw": {"seed": seed, "positives_per_rule": n_pos, "negatives_per_rule": n_neg,
                     "filter": "verified == Yes, at least one labelled action, length > 0; each video used once",
                     "negatives": "no interval of the rule's classes or near classes; same scene as the rule's positives in turn"},
            "scoring": {"before_s": BEFORE_S, "after_s": AFTER_S},
            "rules": [{"id": rid, "classes": list(cl), "class_names": [names.get(c, "") for c in cl], "sentence": sent,
                       "near": list(near)} for rid, cl, sent, near in rules],
            "pairs": build_set(rows, rules, seed, n_pos, n_neg)}


def load_set(path=SET_PATH) -> dict:
    d = json.loads(pathlib.Path(path).read_text())
    unknown = set(d) - {"name", "source", "draw", "scoring", "rules", "pairs"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return d


def instruction_line(sentence: str) -> str:
    """The scene-mode instruction of ava_person_eval.run_mode, sent at media second 0."""
    return f"0 tell me when someone {sentence}\n"


def pair_path(pair: dict) -> str:
    """The video of a pair relative to the Volume root: the pair's own `path` (the fall set), else the Charades file."""
    return pair.get("path") or f"charades/Charades_v1_480/{pair['video']}.mp4"


def select(pairs: list[dict], limit: int = 0) -> list[dict]:
    """The pairs of a run. `limit` 0 (or >= the set): all. Else (T315) a deterministic stratified subset in set order: round(limit x
    the set's positive share) positives (within one pair of that share) and the rest negatives; each label taken round robin over
    the rules (in order of first appearance), the negatives' turn starting where the positives' stopped, so every rule is present
    once `limit` >= the number of rules. Inside a rule, its pairs in set order. (Before T315: the first `limit` pairs, which for
    bench_charades_v1 gave 10 positives and 0 negatives at --limit 10.)"""
    if not limit or limit >= len(pairs):
        return list(pairs)
    rules = list(dict.fromkeys(p["rule"] for p in pairs))
    by: dict = {}
    for i, p in enumerate(pairs):
        by.setdefault((p["label"], p["rule"]), []).append(i)
    n_pos_all = sum(p["label"] == "pos" for p in pairs)
    n_pos = min(n_pos_all, math.floor(limit * n_pos_all / len(pairs) + 0.5))
    n_neg = min(len(pairs) - n_pos_all, limit - n_pos)
    n_pos = limit - n_neg

    def take(label: str, n: int, start: int) -> tuple[list[int], int]:
        got, k = [], start
        queues = {r: list(by.get((label, r), [])) for r in rules}
        while len(got) < n and any(queues.values()):
            r = rules[k % len(rules)]
            if queues[r]:
                got.append(queues[r].pop(0))
            k += 1
        return got, k
    pos, k = take("pos", n_pos, 0)
    neg, _ = take("neg", n_neg, k)
    return [pairs[i] for i in sorted(pos + neg)]


def subset_counts(pairs: list[dict]) -> dict:
    """The class counts of a run's pairs (meta.json `subset`)."""
    return {"pairs": len(pairs), "pos": sum(p["label"] == "pos" for p in pairs), "neg": sum(p["label"] == "neg" for p in pairs),
            "rules": len({p["rule"] for p in pairs})}


def make_shards(pairs: list[dict], k: int) -> list[list[dict]]:
    """At most k shards with near-equal video seconds (longest first onto the lightest shard); set order kept inside a shard."""
    k = max(1, min(int(k), len(pairs)))
    load = [0.0] * k
    idx: list[list[int]] = [[] for _ in range(k)]
    for i in sorted(range(len(pairs)), key=lambda i: (-pairs[i]["length_s"], i)):
        j = min(range(k), key=lambda j: (load[j], j))
        idx[j].append(i)
        load[j] += pairs[i]["length_s"]
    return [[pairs[i] for i in sorted(s)] for s in idx if s]


# ------------------------------------------------------------------ the fall set (tested): GMDCSA-24, real home rooms

# GMDCSA-24 (Alam et al., Data in Brief; original github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos, MIT
# licence per that repository; Zenodo 10.5281/zenodo.12921216), the videos read from the Kaggle mirror (a GitHub archive at commit
# d3edb5d). Layout: `Subject N/{Fall,ADL}/NN.mp4` and `Subject N/{Fall,ADL}.csv`, one row per video. The mirror's CSVs have no Classes
# column (header `File Name,Length (seconds),Time of Recording,Attire,Description`; Subject 1: `File Name,Length,Description` with
# lengths such as `06 sec`). The original repository's CSVs carry a last column `Classes` = `Label (code)[start to end]; ...` in
# seconds; T315: those files, kept under cache/t315/ref/ (`Subject N/{Fall,ADL}.csv`), give the fall spans of bench_falls_v2. A fall
# row without a span is excluded and counted, never given the whole clip.
FALL_SET_NAME = "bench_falls_v1"                              # T297; kept for reading old runs (its fall intervals are [0, length])
FALL_SET_PATH = ROOT / "configs" / f"{FALL_SET_NAME}.json"
FALL_SET_V2 = "bench_falls_v2"                                # T315: real fall spans
FALL_SET_V2_PATH = ROOT / "configs" / f"{FALL_SET_V2}.json"
FALL_REF_URL = "https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos"
FALL_REF_DIR = ROOT / "cache" / "t315" / "ref"                # the original annotation CSVs (small text files)
FALL_REF_COMMIT = "5abac7693229900cf80f722e878fbb119211fc1c"   # the repository commit they were taken from (ref/SOURCE_COMMIT)
FALL_REF_SHA256 = {                                           # checked by every reader of them (read_checked_ref_dir)
    "Subject 1/ADL.csv": "9899703edb31776c5b837449f1a9c0efd9f1d84369f0b1443b63253abc38e3a2",
    "Subject 1/Fall.csv": "28e55e3fd60f791f02c821e91c2a64362a1dabdbd46a916279655eab83a49754",
    "Subject 2/ADL.csv": "c83c19c116e14d82f644040dc07bb14474486c501cb760275a7397837798ea04",
    "Subject 2/Fall.csv": "b6829461084e99183014ac72447ebd6879038e1093a23054f396de4426fbde60",
    "Subject 3/ADL.csv": "e98afe16fb80677a06b7dd19769611cfed13e59eb0f85a7668ae22baf15bc3c2",
    "Subject 3/Fall.csv": "02a9a5f5c5f0b178510f6e512cf200b8f8a626ecea5c61a1e713046d73046470",
    "Subject 4/ADL.csv": "9b9a4aef43725126d8f8d9cf04a393ba98dfea9f30554e6391cc0584ea661c2d",
    "Subject 4/Fall.csv": "d8cbc7f404dcf0cf674f18fa4c963a382aa64e7c93f2053194915bd0bdb5b4e5",
}
FALL_LENGTHS = ROOT / "cache" / "t315" / "falls_lengths.json"  # decoded clip lengths ({path: seconds}, falls_lengths_main)
FALL_KAGGLE = "ambatipallisahasra/gmdcsa24"
FALL_ROOT = "falls/gmdcsa24"                                  # on the Volume
FALL_CSV_DIR = ROOT / "data" / "falls" / "gmdcsa24"           # local copy of the label CSVs (written by falls_build_main)
FALL_FILES = ROOT / "data" / "falls" / "gmdcsa24_files.json"  # local copy of the Volume file list
N_FALL, N_ADL = 30, 30
FALL_RULE = ("fall", ("Falling",), "falls", ())
_SEG = re.compile(r"([A-Za-z][A-Za-z /-]*?)\s*(?:\(\s*([A-Za-z]+)\s*\)?)?\s*\[\s*([0-9.]+)(?:\s*to\s*|\s+)([0-9.]+)\s*\]")
_NUM = re.compile(r"^\s*([0-9]+(?:\.[0-9]*)?)\s*(?:s|sec|secs|second|seconds)?\.?\s*$", re.IGNORECASE)


def parse_segments(text: str) -> list[dict]:
    """`Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]` -> [{label, code, start, end}] in the order written. Tolerates the quirks of the
    original CSVs: a space before the bracket or inside it, a stray `:` after a segment, a code without its `)` (`Falling (BW[5.9 to
    10]`, Subject 2 11.mp4) and a span without `to` (`[2.3 6]`, Subject 4 09.mp4). A label with no bracket (`Falling (FW);`,
    Subject 4 15.mp4) gives no segment."""
    return [{"label": m.group(1).strip(), "code": m.group(2), "start": float(m.group(3)), "end": float(m.group(4))}
            for m in _SEG.finditer(text or "")]


def is_fall(label: str) -> bool:
    return label.lower().startswith("fall")


def parse_length(text: str) -> float | None:
    """A CSV length: `06`, `6.5`, `06 sec`, `8 seconds` -> seconds; anything else (empty, `n/a`) -> None. T315: Subject 1 writes
    `06 sec`, which float() refused, so all 32 Subject 1 rows were dropped as "no length"."""
    m = _NUM.match(text or "")
    return float(m.group(1)) if m else None


def _columns(header: list[str]) -> tuple[int, int | None]:
    """(length column, Classes column or None) from a header row (`Length`, ` Length`, `Length (seconds)`; `Classes`, ` Classes`)."""
    h = [c.strip().lower() for c in header]
    length = next((i for i, c in enumerate(h) if c.startswith("length")), 1)
    classes = next((i for i, c in enumerate(h) if c.startswith("classes")), None)
    return length, classes


def whole_clip(falls: list[list[float]], length: float) -> bool:
    """A fall span that covers the whole clip ([0, L] or wider): it says nothing about the onset, so an alert at any second would
    count as caught (the F09 defect). Such a row is excluded from a fall set and counted."""
    return any(s <= 0.0 and e >= length for s, e in falls)


def _subject_slug(subject: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", subject.lower()).replace("subject", "s")


def read_gmdcsa_csv(text: str, rel: str, spans: dict | None = None, segments: dict | None = None) -> tuple[list[dict], list[str]]:
    """One `Fall.csv` / `ADL.csv` (`rel`: its path relative to the Volume root) -> (videos, skipped reasons). The columns are found
    by the header (`Length...`, `Classes...`); Classes is the last field (a Description with unquoted commas spills into extra
    fields). The fall spans of a row: its own Classes, else `spans[(subject, kind, file name)]` (the original CSVs, `read_ref_dir`);
    `segments` (every class span of the row, same key) is kept in the row. Skipped with a reason: a row without a length, a Fall row
    without a fall span (T315: never the whole clip), a Fall row whose span is the whole clip, an ADL row with a fall span."""
    import csv
    kind = pathlib.PurePosixPath(rel).stem                     # Fall | ADL
    folder = pathlib.PurePosixPath(rel).parent
    subject = folder.name
    slug = _subject_slug(subject)
    out, skipped = [], []
    rows = [r for r in csv.reader(io.StringIO(text), skipinitialspace=True) if r]
    if not rows:
        return out, skipped
    has_header = rows[0][0].strip().lower() == "file name"
    li, ci = _columns(rows[0]) if has_header else (1, None)
    for r in rows[1:] if has_header else rows:
        name = r[0].strip()
        length = parse_length(r[li]) if li < len(r) else None
        if length is None:
            skipped.append(f"{rel} {name}: no length")
            continue
        if ci is not None:
            segs = parse_segments(r[-1].strip())
            falls = sorted([g["start"], g["end"]] for g in segs if is_fall(g["label"]))
        else:
            falls = [list(x) for x in (spans or {}).get((subject, kind, name), [])]
            segs = [dict(g) for g in (segments or {}).get((subject, kind, name), [])]
        if kind == "Fall" and not falls:
            skipped.append(f"{rel} {name}: no fall span")
            continue
        if kind == "Fall" and whole_clip(falls, length):
            skipped.append(f"{rel} {name}: fall span is the whole clip")
            continue
        if kind != "Fall" and falls:
            skipped.append(f"{rel} {name}: ADL row with a fall segment")
            continue
        out.append({"video": f"{slug}_{kind.lower()}_{pathlib.PurePosixPath(name).stem}", "path": f"{folder}/{kind}/{name}",
                    "subject": subject, "kind": kind, "length_s": length, "falls": falls, "segments": segs})
    return out, skipped


def read_ref_dir(d) -> tuple[dict, dict, dict]:
    """The original annotation CSVs under `d` (`Subject N/{Fall,ADL}.csv`, with Classes) -> ({(subject, kind, file name): fall spans},
    {path relative to `d`: sha256}, {same key: every class span [{label, code, start, end}]}). Rows of either kind are read (an ADL
    row with a fall span is then skipped by read_gmdcsa_csv)."""
    import csv
    d = pathlib.Path(d)
    spans: dict = {}
    sha: dict = {}
    segments: dict = {}
    for f in sorted(d.glob("Subject */*.csv")) if d.is_dir() else []:
        if f.name not in ("Fall.csv", "ADL.csv"):
            continue
        sha[f.relative_to(d).as_posix()] = sha256_file(f)
        rows = [r for r in csv.reader(io.StringIO(f.read_text(errors="replace")), skipinitialspace=True) if r]
        if not rows or _columns(rows[0])[1] is None:
            continue
        for r in rows[1:]:
            segs = parse_segments(r[-1].strip())
            key = (f.parent.name, f.stem, r[0].strip())
            spans[key] = sorted([g["start"], g["end"]] for g in segs if is_fall(g["label"]))
            segments[key] = segs
    return spans, sha, segments


def check_ref_sha(sha: dict, expected: dict = FALL_REF_SHA256) -> None:
    """Raises ValueError unless the span files read (`sha` from read_ref_dir) are exactly the recorded ones, byte for byte."""
    bad = [f"{k}: {'missing' if k not in sha else 'sha256 differs'}" for k in sorted(expected) if sha.get(k) != expected[k]]
    bad += [f"{k}: not recorded" for k in sorted(set(sha) - set(expected))]
    if bad:
        raise ValueError("span files do not match FALL_REF_SHA256: " + "; ".join(bad))


def read_checked_ref_dir(d) -> tuple[dict, dict, dict]:
    """read_ref_dir(d), refusing (ValueError from check_ref_sha) unless its span files are exactly FALL_REF_SHA256. Every reader of
    the span files (build-falls, rescore, falls_build_main) goes through this, so a changed, missing or extra file is never used."""
    spans, sha, segments = read_ref_dir(d)
    check_ref_sha(sha, FALL_REF_SHA256)
    return spans, sha, segments


def build_fall_set(videos: list[dict], seed: int = SEED, n_fall: int = N_FALL, n_adl: int = N_ADL) -> list[dict]:
    """`n_fall` fall and `n_adl` ADL videos, stratified by subject: round robin over the subjects (sorted), each subject's videos
    in an order seeded per (kind, subject). Order: fall, ADL, fall, ADL, ..."""
    def pick(kind: str, n: int) -> list[dict]:
        subj: dict[str, list[dict]] = {}
        for v in sorted((v for v in videos if v["kind"] == kind), key=lambda v: v["video"]):
            subj.setdefault(v["subject"], []).append(v)
        for k, vs in subj.items():
            random.Random(f"{seed}:{kind}:{k}").shuffle(vs)
        out: list[dict] = []
        while len(out) < n and any(subj.values()):
            for k in sorted(subj):
                if subj[k] and len(out) < n:
                    out.append(subj[k].pop(0))
        if len(out) < n:
            raise ValueError(f"{kind}: {len(out)} videos, {n} needed")
        return out

    def pair(v: dict, label: str) -> dict:
        return {"video": v["video"], "rule": FALL_RULE[0], "label": label, "length_s": v["length_s"], "scene": v["subject"],
                "path": v["path"], "intervals": v["falls"] if label == "pos" else [], "segments": v.get("segments", [])}
    pos = [pair(v, "pos") for v in pick("Fall", n_fall)]
    neg = [pair(v, "neg") for v in pick("ADL", n_adl)]
    out = []
    for i in range(max(len(pos), len(neg))):
        out += pos[i:i + 1] + neg[i:i + 1]
    return out


def fall_videos(csvs: dict[str, str], spans: dict | None = None, lengths: dict | None = None,
                segments: dict | None = None) -> tuple[list[dict], list[str]]:
    """All usable videos of the label CSVs ({path relative to the Volume root: text}) and the skipped reasons. `lengths` ({video path:
    decoded seconds}) replaces the CSV length (whole seconds) where it has the video."""
    videos, skipped = [], []
    for rel in sorted(csvs):
        v, sk = read_gmdcsa_csv(csvs[rel], rel, spans, segments)
        videos += v
        skipped += sk
    for v in videos:
        if lengths and v["path"] in lengths:
            v["length_s"] = round(float(lengths[v["path"]]), 3)
    return videos, skipped


def fall_doc(csvs: dict[str, str], files: dict | None = None, seed: int = SEED, n_fall: int = N_FALL, n_adl: int = N_ADL,
             spans: dict | None = None, ref_sha: dict | None = None, lengths: dict | None = None, name: str = FALL_SET_V2,
             segments: dict | None = None) -> dict:
    """The fall set file from the label CSVs, the original span CSVs (`spans`, `ref_sha` from read_ref_dir), the decoded lengths
    and the Volume file list summary. Raises ValueError when fewer than `n_fall` fall rows have a span."""
    videos, skipped = fall_videos(csvs, spans, lengths, segments)
    rid, cl, sent, near = FALL_RULE
    no_span = [x for x in skipped if x.endswith("no fall span")]
    whole = [x for x in skipped if x.endswith("fall span is the whole clip")]
    return {"name": name,
            "source": {"dataset": "GMDCSA-24 (real home rooms; MIT licence per the original repository "
                       "github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos)",
                       "mirror": f"kaggle {FALL_KAGGLE}", "volume": "lv-bench", "root": FALL_ROOT,
                       "csv_sha256": {rel: hashlib.sha256(csvs[rel].encode()).hexdigest() for rel in sorted(csvs)},
                       "spans": {"url": FALL_REF_URL, "commit": FALL_REF_COMMIT, "sha256": dict(sorted((ref_sha or {}).items()))},
                       "lengths": "decoded (falls_lengths_main)" if lengths else "CSV (whole seconds)",
                       "files": files or {}, "videos_listed": len(videos), "excluded_no_span": len(no_span),
                       "excluded_whole_clip": len(whole),
                       "rows_skipped": skipped},
            "draw": {"seed": seed, "fall_videos": n_fall, "adl_videos": n_adl,
                     "filter": "Fall rows with a Falling span (not the whole clip) from the original CSVs, ADL rows without "
                               "one, a length given",
                     "strata": "round robin over the subjects"},
            "scoring": {"before_s": BEFORE_S, "after_s": AFTER_S},
            "rules": [{"id": rid, "classes": list(cl), "class_names": ["Falling (any code)"], "sentence": sent, "near": list(near)}],
            "pairs": build_fall_set(videos, seed, n_fall, n_adl)}


def fall_counts(csvs: dict[str, str], spans: dict | None = None) -> dict:
    """What a fall-set build would have to draw from: usable Fall / ADL videos per subject and the skip reasons."""
    videos, skipped = fall_videos(csvs, spans)
    per: dict = {}
    for v in videos:
        per.setdefault(v["subject"], {"Fall": 0, "ADL": 0})[v["kind"]] += 1
    reasons: dict = {}
    for x in skipped:
        r = x.rsplit(": ", 1)[-1]
        reasons[r] = reasons.get(r, 0) + 1
    return {"usable": per, "fall": sum(v["kind"] == "Fall" for v in videos), "adl": sum(v["kind"] == "ADL" for v in videos),
            "skipped": reasons}


def read_csv_dir(d) -> dict[str, str]:
    """The local CSV copies under `d` as {path relative to the Volume root: text}."""
    d = pathlib.Path(d)
    return {f"{FALL_ROOT}/{f.relative_to(d).as_posix()}": f.read_text() for f in sorted(d.rglob("*.csv"))
            if f.name in ("Fall.csv", "ADL.csv")}


def write_set(doc: dict, out) -> str:
    """Write a set file once; the same content again is allowed, any change is refused (a set never changes)."""
    text = json.dumps(doc, indent=1) + "\n"
    out = pathlib.Path(out)
    if out.exists() and out.read_text() != text:
        raise SystemExit(f"{out} exists and differs: the set never changes (write a new name for a new set)")
    out.write_text(text)
    pos = sum(q["label"] == "pos" for q in doc["pairs"])
    return (f"wrote {out}: {len(doc['pairs'])} pairs ({pos} positive), {len({q['video'] for q in doc['pairs']})} videos, "
            f"{sum(q['length_s'] for q in doc['pairs']) / 60:.1f} video-min")


# ------------------------------------------------------------------ scoring (tested)


def score_pair(alerts: list[float], intervals: list[list[float]], before: float = BEFORE_S, after: float = AFTER_S) -> dict:
    """caught: an alert inside [s - before, e + after] of any interval (positives only); false: alerts inside none."""
    def hit(t: float) -> bool:
        return any(s - before <= t <= e + after for s, e in intervals)
    inside = [hit(float(t)) for t in alerts]
    return {"alerts": len(alerts), "caught": bool(intervals) and any(inside), "false": inside.count(False)}


def wilson(k: int, n: int) -> tuple:
    """Wilson score interval, 95% (secondlook.eval.events.wilson); (None, None) for n = 0."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from secondlook.eval.events import wilson as _wilson
    return _wilson(k, n)


def unscored(row: dict) -> bool:
    """T315: a row that ran no window (no tick, no last window end) was never scored: it is out of every count and minute total."""
    return not row.get("ticks_s") or row.get("last_end") is None


def pctl(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile; None for no values."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def totals(rows: list[dict], the_set: dict) -> dict:
    """The benchmark numbers of one run. Intervals, labels and lengths come from the set file, never from the rows. A pair without
    a row, or with `error`, is failed and left out of every rate. T315: a row that ran no window (`unscored`) is left out of every
    count and minute total and listed by name; `caught_tight` = positives caught by an alert inside [s, e] (no slack; the reported
    `caught` keeps the set's [s - before, e + after]); `pre_onset_alerts` / `pre_onset_pos` = alerts on scored positives before the
    first labelled onset s, and the positives with any (an alert in [s - before, s) still counts as caught); `short` = scored pairs whose last window ended more than one window before
    the video's end (the row's decoded length when it has one, else the set's)."""
    sc = the_set["scoring"]
    by_key = {(r["video"], r["rule"]): r for r in rows}
    ran, failed, short, ticks, per_rule, skipped = [], 0, 0, [], {}, []
    for p in the_set["pairs"]:
        r = by_key.get((p["video"], p["rule"]))
        if r is None:
            continue
        if r.get("error"):
            failed += 1
            continue
        if unscored(r):
            skipped.append({"video": p["video"], "rule": p["rule"], "label": p["label"]})
            continue
        s = score_pair(r.get("alerts", []), p["intervals"], sc["before_s"], sc["after_s"])
        s["caught_tight"] = score_pair(r.get("alerts", []), p["intervals"], 0.0, 0.0)["caught"]
        onset = min((float(iv[0]) for iv in p["intervals"]), default=None)
        s["pre_onset"] = sum(float(t) < onset for t in r.get("alerts", [])) if onset is not None else 0
        ran.append((p, s))
        ticks += [float(x) for x in r.get("ticks_s", [])]
        length = float(r.get("decoded_s") or p["length_s"])
        if r["last_end"] < length - SHORT_TOL_S:
            short += 1
        pr = per_rule.setdefault(p["rule"], {"pos": 0, "caught": 0, "neg": 0, "neg_alert": 0, "false": 0})
        if p["label"] == "pos":
            pr["pos"] += 1
            pr["caught"] += s["caught"]
        else:
            pr["neg"] += 1
            pr["neg_alert"] += s["alerts"] > 0
        pr["false"] += s["false"]
    pos = [s for p, s in ran if p["label"] == "pos"]
    neg = [s for p, s in ran if p["label"] == "neg"]
    minutes = sum(p["length_s"] for p, _ in ran) / 60.0
    caught = sum(s["caught"] for s in pos)
    tight = sum(s["caught_tight"] for s in pos)
    pre = [s["pre_onset"] for s in pos]
    neg_alert = sum(s["alerts"] > 0 for s in neg)
    false = sum(s["false"] for _, s in ran)
    mem = [r["gpu_mib_peak"] for r in rows if r.get("gpu_mib_peak") is not None]
    return {"pairs": len(the_set["pairs"]), "rows": len(rows), "ran": len(ran), "failed": failed,
            "missing": len(the_set["pairs"]) - len(ran) - failed - len(skipped), "short": short,
            "unscored": len(skipped), "unscored_pos": sum(x["label"] == "pos" for x in skipped), "unscored_pairs": skipped,
            "pos": len(pos), "caught": caught, "caught_ci95": wilson(caught, len(pos)),
            "caught_tight": tight, "caught_tight_ci95": wilson(tight, len(pos)),
            "pre_onset_alerts": sum(pre), "pre_onset_pos": sum(x > 0 for x in pre),
            "false": false, "minutes": minutes, "false_per_min": false / minutes if minutes else None,
            "neg": len(neg), "neg_alert": neg_alert, "neg_alert_ci95": wilson(neg_alert, len(neg)),
            "ticks": len(ticks), "tick_p50_s": pctl(ticks, 0.5), "tick_p95_s": pctl(ticks, 0.95),
            "gpu_mib_peak": max(mem) if mem else None, "per_rule": per_rule}


SHORT_TOL_S = 4.0       # a window is 4 s (the live window); a run whose last window ends earlier than this before the end is short

BENCH_HEADER = ("| date | commit | config | set | pairs ran / failed / short | caught (Wilson 95%) | false alerts / video-min "
                "| negatives with an alert | tick p50 / p95 s (n) | GPU MiB peak | wall min | cost $ (est.) |")
BENCH_RULE = "|---|---|---|---|---|---|---|---|---|---|---|---|"


def _pct(k: int, n: int, ci) -> str:
    if not n:
        return "-"
    lo, hi = ci
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.1f}-{100 * hi:.1f})"


def _f(v, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def bench_row(t: dict, meta: dict) -> str:
    """One docs/BENCH.md table row."""
    commit = meta.get("commit", "?")[:10] + ("+dirty" if meta.get("dirty") else "")
    lim = f" limit {meta['limit']}" if meta.get("limit") else ""
    wall = meta.get("wall_s")
    unsc = f" (+{t['unscored']} unscored)" if t.get("unscored") else ""            # T315: rows that ran no window
    tight = f" tight [s, e] {t['caught_tight']}" if t.get("pos") and "caught_tight" in t else ""
    lim += " class-skewed" if meta.get("limit") and "subset" not in meta else ""     # T315: before the stratified --limit
    return (f"| {meta.get('date', '?')} | {commit} | {meta.get('config', '?')}{lim} | {meta.get('set', SET_NAME)} | "
            f"{t['ran']} / {t['failed']} / {t['short']}{unsc} | {_pct(t['caught'], t['pos'], t['caught_ci95'])}{tight} | "
            f"{_f(t['false_per_min'], '.2f')} ({t['false']} in {t['minutes']:.1f} min) | "
            f"{_pct(t['neg_alert'], t['neg'], t['neg_alert_ci95'])} | {_f(t['tick_p50_s'], '.2f')} / {_f(t['tick_p95_s'], '.2f')} "
            f"({t['ticks']}) | {_f(t['gpu_mib_peak'], '.0f')} | {_f(None if wall is None else wall / 60, '.1f')} | "
            f"{_f(meta.get('cost_usd'), '.2f')} |")


def append_row(row: str, set_name: str = SET_NAME, path=BENCH_MD) -> None:
    """Append `row` at the end of the table under the line `## Results: <set_name>` of docs/BENCH.md (one table per set)."""
    p = pathlib.Path(path)
    lines = p.read_text().splitlines()
    try:
        i = lines.index(f"## Results: {set_name}")
        h = lines.index(BENCH_HEADER, i)
    except ValueError:
        raise ValueError(f"{p}: no '## Results: {set_name}' section with the table header") from None
    j = h + 1
    while j < len(lines) and lines[j].startswith("|"):
        j += 1
    p.write_text("\n".join(lines[:j] + [row] + lines[j:]) + "\n")


# ------------------------------------------------------------------ cost (the formula only; prices: docs/MODAL_COST_POLICY.md)

GPU = "L40S"
RATE = {"L40S": 0.000542, "cpu_core": 0.0000131, "mem_gib": 0.00000222}      # $ per second
CONTAINER_CPU, CONTAINER_MEM_GIB = 8, 32          # = modal_live.LIVE_CPU and the live class's memory
PAIRS_PER_CONTAINER, MAX_CONTAINERS = 25, 30      # --containers 0 (default) = ceil(pairs / 25): 300 -> 12, --limit 10 -> 1
AV_PIN = "av==19.0.2"                             # = requirements-shared.txt (falls_lengths_remote)
KAGGLE_PIN, KAGGLE_SECRET = "kaggle==1.6.17", os.environ.get("LV_KAGGLE_SECRET") or "lv-kaggle"     # the secret holds KAGGLE_USERNAME / KAGGLE_KEY (set by the coordinator)
SHARD_TIMEOUT_S = 1800                            # one container: stack start plus its shard; hard limit, no retries
VIDEO_TIMEOUT_S = 300.0                           # one video: the loop is stopped after this and the pair is failed
TAIL_S = 3.0                                      # seconds run past the video end (ava_person_eval --tail-s)
# Assumptions of the estimate only (not measurements): stack start ~214 s (T252: one service start, 24 Nov), video processed at 1x
# real time in deterministic mode (not measured on this pipeline; the first --limit 10 run gives the real figure).
ASSUME_START_S, ASSUME_SPEED = 214.0, 1.0


def usd(container_s: float) -> float:
    per_s = RATE[GPU] + CONTAINER_CPU * RATE["cpu_core"] + CONTAINER_MEM_GIB * RATE["mem_gib"]
    return container_s * per_s


def n_containers(n_pairs: int, k: int = 0) -> int:
    """k (0 = ceil(n_pairs / PAIRS_PER_CONTAINER)), at least 1, at most MAX_CONTAINERS and n_pairs."""
    k = k or math.ceil(n_pairs / PAIRS_PER_CONTAINER)
    return max(1, min(k, MAX_CONTAINERS, n_pairs or 1))


def plan(pairs: list[dict], k: int = 0) -> dict:
    shards = make_shards(pairs, n_containers(len(pairs), k))
    secs = [sum(p["length_s"] for p in s) for s in shards]
    est = [ASSUME_START_S + s / ASSUME_SPEED for s in secs]
    return {"pairs": len(pairs), "containers": len(shards), "video_s": round(sum(secs), 1),
            "largest_shard_video_s": round(max(secs), 1) if secs else 0.0,
            "estimate": {"assumed_start_s": ASSUME_START_S, "assumed_speed_x_real_time": ASSUME_SPEED,
                         "wall_min": round(max(est) / 60, 1) if est else 0.0, "container_s": round(sum(est)),
                         "usd": round(usd(sum(est)), 2), "worst_case_usd": round(usd(len(shards) * SHARD_TIMEOUT_S), 2)}}


# ------------------------------------------------------------------ runs (local side)


def git_commit() -> tuple[str, bool]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def read_run(run_dir) -> tuple[list[dict], dict]:
    d = pathlib.Path(run_dir)
    rows = [json.loads(ln) for ln in (d / "rows.jsonl").read_text().splitlines() if ln.strip()]
    return rows, json.loads((d / "meta.json").read_text())


def score_run(run_dir, set_path=SET_PATH, append: bool = False) -> str:
    rows, meta = read_run(run_dir)
    s = load_set(set_path)
    if meta.get("set_sha256") and meta["set_sha256"] != sha256_file(set_path):
        raise ValueError(f"{run_dir}: the run used another set file than {set_path}")
    t = totals(rows, s)
    (pathlib.Path(run_dir) / "totals.json").write_text(json.dumps(t, indent=1))
    row = bench_row(t, meta)
    if append:
        append_row(row, s["name"])
    return row


# ------------------------------------------------------------------ the container side (needs the live image; not run by the tests)


class GpuPeak:
    """Peak `memory.used` (MiB) of the container's GPU, read by nvidia-smi every `period_s` seconds in a thread."""

    def __init__(self, period_s: float = 1.0) -> None:
        self.period_s, self.peak, self.error = period_s, None, None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="gpu-peak", daemon=True)

    def read(self) -> float:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10, check=True).stdout
        return max(float(x) for x in out.split())

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                v = self.read()
                self.peak = v if self.peak is None else max(self.peak, v)
            except Exception as e:  # noqa: BLE001 - the peak is reported as missing, the run goes on
                self.error = f"{type(e).__name__}: {e}"
            self._stop.wait(self.period_s)

    def start(self) -> "GpuPeak":
        self._t.start()
        return self

    def stop(self) -> float | None:
        self._stop.set()
        self._t.join(5)
        return self.peak


# Pipeline configurations a run may name with --config: extra run_watch options after the live ones, and the live event gap.
# proposer_only: confirm and focus-sam off, so need_yes falls back to its no-confirm default (2; build.py).
# proposer_only_n1: the same with --need-yes 1 as in live, so confirm + focus-sam are the only change against live.
ARMS = {"live": {"argv": [], "event_gap_s": "live"},
        "proposer_only": {"argv": ["--confirm", "off", "--focus-sam", "off"], "event_gap_s": "live"},
        "proposer_only_n1": {"argv": ["--confirm", "off", "--focus-sam", "off", "--need-yes", "1"], "event_gap_s": "live"}}


def _src_on_path() -> None:
    """The local entrypoint runs without the package installed: src/ (next to scripts/, or /repo/src in the image) on sys.path."""
    for d in (ROOT / "src", pathlib.Path("/repo/src")):
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))


def latency_flags(step: str = "", trigger_tick: bool = False, keep_fps: float = 0.0, step_min_s: float = 0.0,
                  proposer_duty: float = 0.0) -> dict:
    """Latency study L2: the environment of the scheduling flags a run sets (secondlook.watch.tick.flags_env checks them); {} = none."""
    _src_on_path()
    from secondlook.watch import tick as TK
    return TK.flags_env(step, trigger_tick, keep_fps, step_min_s, proposer_duty)


def flags_suffix(flags: dict | None) -> str:
    """The run directory's suffix for a run with flags ("" without): "-step1-trig" and the like."""
    if not flags:
        return ""
    names = {"LV_STEP_S": "step", "LV_TRIGGER_TICK": "trig", "LV_KEEP_FPS": "fps", "LV_STEP_MIN_S": "min", "LV_PROPOSER_DUTY": "duty"}
    return "-" + "-".join(names[k] + ("" if k == "LV_TRIGGER_TICK" else str(v)) for k, v in sorted(flags.items()))


def apply_flags(flags: dict | None, env=None, arm: dict | None = None) -> dict:
    """Set the flags in the container's environment (before the watch system is built) and clear the ones not given. With `arm` (the
    run's arm switches, modal_live.arm_env at launch) every one of modal_live.ARM_SWITCHES is cleared first and `arm` set, so the
    container runs exactly the switches the run records (the image's environment carries the launching shell's). -> what is set."""
    _src_on_path()
    from secondlook.watch import tick as TK
    env = os.environ if env is None else env
    names = {TK.STEP_ENV, TK.STEP_MIN_ENV, TK.DUTY_ENV, TK.TRIGGER_ENV, TK.KEEP_FPS_ENV}
    if arm is not None:
        import modal_live as L
        names |= set(L.ARM_SWITCHES)
    for k in names:
        env.pop(k, None)
    got = {str(k): str(v) for k, v in {**(arm or {}), **(flags or {})}.items()}
    env.update(got)
    return got


def check_arm(name: str) -> dict:
    if name not in ARMS:
        raise SystemExit(f"--config {name!r}: choose from {', '.join(ARMS)}")
    return ARMS[name]


SETTING_ENV = ("LV_MEMORY_V2", "LV_BATCHED_PREFILL", "LV_ATTRIB_GIB", "LV_VJLM_GIB")


def settings_fields(cfg, env) -> dict:
    """The config switches a run used, for its record: the stack's cfg (memory v2, batched prefill, the confirm engines' budgets) and
    the environment values the confirm stack reads when it builds its engines (with lv-control's deploy switches exported for
    `modal run`, the image carries them)."""
    return {"memory_v2": getattr(cfg, "memory_v2", None), "batched_prefill": getattr(cfg, "batched_prefill", None),
            "attrib_gib": getattr(cfg, "attrib_gib", None), "vjlm_gib": getattr(cfg, "vjlm_gib", None),
            "env": {k: env.get(k) for k in SETTING_ENV}}


def start_stack(L, reload, commit, say=print):
    """The live in-process stack once per container, as `modal_live._start_service` builds it with LV_LIVE_CONFIRM=inproc: the
    memory plan, the GPU lock, the confirm stack (judge, confirmer, SAM 3), then the proposer, both inside `fixed_kv_cache`, then
    `cap_main_allocator`. No speech, voice or captions."""
    import dataclasses
    import types

    from secondlook.watch import confirm as C
    from secondlook.watch.vllm_backend import VllmScorer
    cfg = dataclasses.replace(L.CFG, stt=False, tts=False, caption_s=0.0)
    if not cfg.inproc:
        raise RuntimeError("the bench needs LV_LIVE_CONFIRM=inproc (the confirm stack in this container)")
    if L.WEIGHTS_FROM_VOLUME:
        L.link_weights(L.weights_root(cfg))
    L.check_plan(L.memory_plan(cfg), cfg)
    waits = C.GateWaits()
    gate = L.hold_timed_gate(C, waits)
    with L.fixed_kv_cache(cfg, None, say):     # T331: every engine gets KV_CACHE_BYTES (proposer 2.81 GiB), as the parallel start does
        stack = L.load_confirm_stack(gate, reload, commit, say)
        sc = VllmScorer(cfg.model, gpu_util=L.gpu_util(cfg.proposer_gib, cfg.gpu))
    L.cap_main_allocator(cfg, say)             # T331 (T236): after the engines' warm-up, a growth past the plan fails here
    return types.SimpleNamespace(cfg=cfg, gate=gate, stack=stack, sc=sc, waits=waits)


def probe_seconds(path: str, say=None, clip: str = "") -> float | None:
    """T315: the decoded duration of a video file from its container (PyAV stream duration x time base, else the container
    duration); no frame is decoded. None when neither is there or the file cannot be opened; then, when `say` is given (the paid
    run path), one warning line naming the clip and the reason is logged, so the fallback to the set's length is never silent."""
    why = "no stream or container duration"
    try:
        import av
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            if st.duration is not None and st.time_base is not None:
                return round(float(st.duration * st.time_base), 3)
            if c.duration is not None:
                return round(c.duration / 1_000_000, 3)
    except Exception as e:  # noqa: BLE001 - no probe: the set's length is used, with the warning below
        why = f"{type(e).__name__}: {e}"
    if say is not None:
        say(f"[bench] warning: {clip or path}: decoded length not read ({why}); --max-seconds from the set length, "
            f"row decoded_s=None")
    return None


def run_seconds(pair: dict, decoded_s: float | None, first_end_s: float = 4.0, step_s: float = 2.0) -> float:
    """--max-seconds of one pair: the decoded length (else the set's), at least the first window end, plus one step and TAIL_S, so
    the window after the last frame runs (`stream_done`)."""
    return max(float(decoded_s or pair["length_s"]), first_end_s) + step_s + TAIL_S


def stream_done(ingest_done: bool, queue_empty: bool, newest_s: float | None, last_end: float | None) -> bool:
    """T315: the loop's `finished` for a file. Before, it was `ingest done and queue empty`, which ends the loop at the last frame:
    a clip shorter than the first window end (4 s after its first frame) ran no window at all (the 7 zero-window clips of the M187
    fall run), and a longer one lost its last part. Now the file is done once a window has ended at or after its newest frame
    (loop seconds)."""
    if not (ingest_done and queue_empty):
        return False
    if last_end is None:
        return False
    return newest_s is None or last_end >= newest_s - 1e-6


def transport_fields(w, waits, waits_before: dict) -> dict:
    """T315: the transport and contention counters the run already keeps, per pair: source frames received / delivered / dropped
    (replaced by a newer one before they were read), the confirm pusher's dropped pushes, GPU lock waits during this pair (count
    and max per stage, from GateWaits), the watch loop's skipped person checks and late alert sentences."""
    out: dict = {}
    src = getattr(getattr(w, "ingest", None), "src", None)
    try:
        st = src.stats() if src is not None else {}
        out["frames"] = {k: st[k] for k in ("frames_received", "frames_delivered", "frames_replaced_dropped") if k in st}
    except Exception as e:  # noqa: BLE001
        out["frames"] = {"error": f"{type(e).__name__}: {e}"}
    pusher = getattr(getattr(w, "confirm", None), "pusher", None)
    out["pusher_dropped"] = getattr(pusher, "dropped", None)
    try:
        now = waits.summary() if waits is not None else {}
        out["gate_waits"] = {k: {"n": v["n"] - waits_before.get(k, {}).get("n", 0), "max_s": round(v["max"], 4)}
                             for k, v in now.items() if v["n"] - waits_before.get(k, {}).get("n", 0) > 0}
    except Exception as e:  # noqa: BLE001
        out["gate_waits"] = {"error": f"{type(e).__name__}: {e}"}
    loop = getattr(w, "loop", None)
    out["person_checks_skipped"] = (getattr(loop, "pc_stats", None) or {}).get("skipped")
    out["sentences_skipped"] = sum(1 for x in getattr(loop, "windows", []) if x.get("skipped"))
    return out


def run_video(L, sysm, pair: dict, sentence: str, arm: dict, work: pathlib.Path, vol_root: str, warm: bool, say=print) -> dict:
    """One (video, rule) pair through the watch system, as run_watch.main does for a file, with the live options and the stack of
    `start_stack`. -> the row: media-time alert times, per-window seconds, last window end; `error` when it did not finish."""
    from secondlook.slice import alerts as SA
    from secondlook.watch import build as WB
    from secondlook.watch import confirm as C
    from secondlook.watch import ingest as I
    from secondlook.watch.events import EventHub
    from secondlook.watch.loop import EVENT_GAP_S, FrameBuffer, RealClock
    from secondlook.watch.vllm_backend import VllmWatchBackend
    vid = pair["video"]
    instr, ev = work / f"{vid}.instr.txt", work / f"{vid}.events.jsonl"
    instr.write_text(instruction_line(sentence))
    ev.unlink(missing_ok=True)
    rw = L.run_watch_module()
    ap = rw.make_parser()
    src = f"{vol_root}/{pair_path(pair)}"
    decoded = probe_seconds(src, say, vid)  # T315: the clip's own length, not the CSV's whole seconds; a warning line when unread
    a = ap.parse_args([*L.live_argv(sysm.cfg), *arm["argv"], "--source", src, "--instructions", str(instr),
                       "--events", str(ev), "--no-web", "--max-seconds", f"{run_seconds(pair, decoded, SA.FIRST_END_S, SA.STEP_S):g}"])
    WB.resolve_opts(a, ap.error, say)
    entries = I.parse_instruction_file(instr.read_text())
    clock, buf, hub = RealClock(), FrameBuffer(), EventHub(None, str(ev))
    row: dict = {"video": vid, "rule": pair["rule"], "label": pair["label"], "decoded_s": decoded}
    w, timer, t0 = None, None, time.perf_counter()
    waits_before = sysm.waits.summary() if getattr(sysm, "waits", None) is not None else {}

    def make_backend():
        return C.GatedBackend(VllmWatchBackend(sysm.sc), sysm.gate)
    try:
        with L.inproc_confirmer(sysm.stack):
            w = WB.build_watch(a, I.make_source(a.source), make_backend, clock=clock, buffer=buf, hub=hub)
        if w.confirm is not None:     # --confirm off: no confirm stack to wait for
            L.wait_confirm(w.confirm)
        if warm:      # once per container, before the first measured video: warm-up excluded from the tick times
            row["warm"] = L.warm_models(w, say, sysm.gate)
        gap = arm["event_gap_s"]
        w.loop.event_gap_s = EVENT_GAP_S if gap == "live" else gap
        w.loop.record_p = True          # T299: per-window reads (p_yes, d) and the confirm outcomes, for the offline prior replay
        w.loop.prior_record = True      # T299: d0 of the rule for both null types (2 proposer calls per rule; alpha stays as configured)
        if w.loop.second.mode == "off":     # T303: the bench measures in shadow (both checks logged, alerts unchanged) unless LV_SECOND=on
            from secondlook.watch.plan import SecondCfg
            w.loop.second = SecondCfg("shadow", w.loop.second.arm)
        w.start()
        I.feed_file(entries, w.loop, clock, w.stop_event)
        timer = threading.Timer(VIDEO_TIMEOUT_S, w.loop.stop)
        timer.start()
        t_run = time.perf_counter()
        def finished() -> bool:
            last = buf.last_time()
            return stream_done(w.ingest.done.is_set(), w.loop.q.empty(), None if last is None else last - w.loop.t0,
                               max((float(x["end"]) for x in w.loop.windows), default=None))
        w.loop.run(until_s=a.max_seconds, finished=finished)
        if time.perf_counter() - t_run >= VIDEO_TIMEOUT_S:
            row["error"] = f"timeout {VIDEO_TIMEOUT_S:g} s"
    except Exception as e:  # noqa: BLE001 - one failed pair is a counted failure, the shard goes on
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if timer is not None:
            timer.cancel()
        if w is not None:
            try:
                w.stop_pipeline()
                w.close_confirm(a.confirm_drain_s)
            except Exception as e:  # noqa: BLE001
                row.setdefault("error", f"close: {type(e).__name__}: {str(e)[:300]}")
        hub.close()
    evs = [json.loads(ln) for ln in ev.read_text().splitlines() if ln.strip()] if ev.exists() else []
    row["alerts"] = sorted(float(e["t"]) for e in evs if e.get("type") == "alert")
    wins = list(w.loop.windows) if w is not None else []
    row["ticks_s"] = [round(float(x["seconds"]), 4) for x in wins]
    row["last_end"] = max((float(x["end"]) for x in wins), default=None)
    row["ingest_error"] = getattr(getattr(w, "ingest", None), "error", None)
    row["video_s"] = round(time.perf_counter() - t0, 2)
    if w is not None:
        first, last = getattr(buf, "first_t", None), buf.last_time()
        row["media_s"] = None if first is None or last is None else round(last - first, 3)     # first to newest stored frame
        row["transport"] = transport_fields(w, getattr(sysm, "waits", None), waits_before)
        row.update(replay_fields(w.loop, wins))
    return row


def replay_fields(loop, wins: list[dict]) -> dict:
    """T299: what scripts/replay_prior_t299.py needs of one pair (rows without these fields are scored as before and skipped by the
    replay): per scene window its end, p_yes and d = log(yes / no) per rule and the loop seconds of the gate and the hold; the confirm
    outcome of every held alert (`gate_log`); the prior d0 per rule and null type; the gate settings of the run."""
    held = getattr(loop, "held", None)
    return {
        # T303: `second` = the shadow checks of the window's would-fire scene alerts (scripts/replay_second_t303.py)
        "windows": [{"end": x["end"], "p_yes": x.get("p_yes", {}), "d": x["d"], "t_gate": x["t_gate"], "t_hold": x["t_hold"],
                     **({"second": x["second"]} if x.get("second") else {})}
                    for x in wins if x.get("d")],
        "lookalikes": loop.lookalikes.table(loop.items) if getattr(loop, "lookalikes", None) is not None else {},
        "second": loop.second_summary() if hasattr(loop, "second_summary") else None,
        "gate_log": list(getattr(loop, "gate_log", [])),
        "prior_d0": loop.priors.table(loop.items) if getattr(loop, "priors", None) is not None else {},
        "prior_errors": {f"{q} | {null}": e for (q, null), e in getattr(getattr(loop, "priors", None), "errors", {}).items()},
        "gate_cfg": {"need_yes": loop.cfg.need_yes, "policy": loop.policy, "confirm_scope": loop.scope,
                     "confirm": loop.confirm is not None, "event_gap_s": loop.event_gap_s, "on_error": loop.on_error,
                     "alpha": loop.prior.alpha, "null": loop.prior.null,
                     "second": getattr(getattr(loop, "second", None), "mode", "off"),
                     "second_arm": getattr(getattr(loop, "second", None), "arm", None),
                     "c6_quiet_s": getattr(held, "c6_quiet_s", 0.0), "c15_event_by_person": bool(getattr(held, "c15_event_by_person", False)),
                     "attrib": loop.attrib, "attrib_stats": dict(loop.attrib_stats)},
    }


def run_shard(pairs: list[dict], sentences: dict, config: str, stamp: str, out_root: str, vol_root: str, reload, commit,
              say=print, flags: dict | None = None, arm_switches: dict | None = None) -> dict:
    import modal_live as L
    from secondlook.watch.loop import DET_ENV
    arm = check_arm(config)
    os.environ[DET_ENV] = "1"       # ava_person_eval --deterministic: media-time grid, every check waited for, final checks
    # latency study L2: the scheduling flags of this run (none: the live defaults); with `arm_switches` every arm switch is set or cleared
    applied = apply_flags(flags, arm=arm_switches)
    t0 = time.perf_counter()
    peak = GpuPeak().start()
    rows_dir = pathlib.Path(out_root, config, stamp, "rows")
    work = pathlib.Path(out_root, config, stamp, "work")
    rows_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    reload()
    sysm = start_stack(L, reload, commit, say)
    start_s = time.perf_counter() - t0
    rows = []
    try:
        for i, p in enumerate(pairs):
            row = run_video(L, sysm, p, sentences[p["rule"]], arm, work, vol_root, warm=i == 0, say=say)
            row["gpu_mib_peak"] = peak.peak
            rows.append(row)
            (rows_dir / f"{p['video']}.{p['rule']}.json").write_text(json.dumps(row))
            say(f"[bench] {i + 1}/{len(pairs)} {p['video']} {p['rule']} {p['label']}: alerts {len(row['alerts'])} "
                f"windows {len(row['ticks_s'])} {row['video_s']} s {row.get('error') or ''}", flush=True)
            if (i + 1) % 5 == 0:
                commit()
    finally:
        with_peak = peak.stop()
        commit()
        try:
            sysm.stack.close()
        except Exception as e:  # noqa: BLE001
            say(f"[bench] stack close: {type(e).__name__}: {e}", flush=True)
    return {"rows": rows, "container_s": round(time.perf_counter() - t0, 1), "start_s": round(start_s, 1),
            "gpu_mib_peak": with_peak, "gpu_peak_error": peak.error, "memory_line": L.memory_line(),
            "settings": settings_fields(sysm.cfg, os.environ),
            "env_applied": applied, "arm_env": L.arm_env(os.environ)}


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_data as D
    import modal_live as L

    app = modal.App("lv-bench-charades")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench, mounted at /vol (= modal_live BENCH)
    VIDEOS_DIR = f"{L.BENCH}/charades/Charades_v1_480"
    RUNS_DIR = f"{L.BENCH}/runs/bench_charades"
    # This file is the entry module (mounted by Modal); what it imports at the top of this block goes into /repo/scripts of each image.
    _NEEDS = ("modal_attrib.py", "modal_bac_vllm.py", "modal_live.py", "modal_data.py")

    def _with_scripts(img, names=_NEEDS):
        for n in names:
            img = img.add_local_file(str(HERE / n), f"/repo/scripts/{n}")
        return img
    _small = _with_scripts(modal.Image.debian_slim(python_version="3.12"))
    _fetch_image = _with_scripts(D.image)
    _bench_image = _with_scripts(L._image, ("modal_live.py", "modal_data.py"))      # the live image has the other two

    @app.function(image=_fetch_image, volumes={L.BENCH: vol}, cpu=D.CPU, memory=D.MEM_GIB * 1024, timeout=D.TIMEOUT, retries=0,
                  max_containers=1)
    def download_remote() -> dict:
        vol.reload()
        return D.fetch_body("charades,labels", False, commit=vol.commit, root=L.BENCH)

    @app.local_entrypoint()
    def download_main():
        """The videos and the label CSVs straight to the Volume (scripts/modal_data.py's restartable per-file fetch)."""
        print(D.plan_text())
        t = time.time()
        print(json.dumps(download_remote.remote(), indent=1, default=str))
        print(f"done in {time.time() - t:.0f} s; rough cost <= ${D.worst_case_usd(time.time() - t):.3f}")

    @app.function(image=_small, volumes={L.BENCH: vol}, cpu=1, memory=1024, timeout=600, retries=0, max_containers=1)
    def verify_remote(set_name: str, paths: list, charades: bool) -> dict:
        vol.reload()
        rep: dict = {"set": {}}
        for rel in paths:
            f = pathlib.Path(L.BENCH, rel)
            rep["set"][rel] = f.stat().st_size if f.is_file() else None
        if charades:      # the whole Charades folder and the label CSV the set was drawn from
            files = sorted(pathlib.Path(VIDEOS_DIR).glob("*.mp4"))
            sizes = [f.stat().st_size for f in files]
            lab = pathlib.Path(L.BENCH, "labels/Charades_v1_test.csv")
            rep |= {"videos": len(files), "bytes": sum(sizes), "zero_bytes": sum(v == 0 for v in sizes),
                    "labels_csv_sha256": hashlib.sha256(lab.read_bytes()).hexdigest() if lab.exists() else None}
        pathlib.Path(L.BENCH, "runs", "bench_files").mkdir(parents=True, exist_ok=True)
        pathlib.Path(L.BENCH, "runs", "bench_files", f"{set_name}.json").write_text(json.dumps(rep, indent=1))
        vol.commit()
        return rep

    @app.local_entrypoint()
    def verify_main(set_path: str = str(SET_PATH)):
        """File count and sizes on the Volume, every set video present and non-empty, the label CSV the same as the set's source."""
        s = load_set(set_path)
        charades = s["name"] == SET_NAME
        rep = verify_remote.remote(s["name"], sorted({pair_path(p) for p in s["pairs"]}), charades)
        bad = sorted(n for n, b in rep["set"].items() if not b)
        ok = not bad
        out = {"set": s["name"], "set_videos": len(rep["set"]), "set_missing_or_empty": bad,
               "set_bytes": sum(b or 0 for b in rep["set"].values())}
        if charades:
            out |= {k: rep[k] for k in ("videos", "bytes", "zero_bytes")} | {"expected_videos": D.CHARADES_COUNT,
                    "csv_matches_set": rep["labels_csv_sha256"] == s["source"]["csv_sha256"]}
            ok = ok and rep["videos"] == D.CHARADES_COUNT and not rep["zero_bytes"] and out["csv_matches_set"]
        print(json.dumps(out | {"ok": ok}, indent=1))
        if not ok:
            raise SystemExit("verify failed")

    _kaggle_image = _with_scripts(modal.Image.debian_slim(python_version="3.12").pip_install(KAGGLE_PIN))

    @app.function(image=_kaggle_image, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(KAGGLE_SECRET)], cpu=2,
                  memory=4096, timeout=3600, retries=0, max_containers=1)
    def falls_fetch_remote(force: bool = False) -> dict:
        """GMDCSA-24 from Kaggle straight to the Volume (once; `force` downloads again), then its file list and the label CSVs."""
        vol.reload()
        root = pathlib.Path(L.BENCH, FALL_ROOT)
        t0 = time.time()
        fetched = False
        if force or not any(root.rglob("Fall.csv")):
            root.mkdir(parents=True, exist_ok=True)
            subprocess.run(["kaggle", "datasets", "download", "-d", FALL_KAGGLE, "-p", str(root), "--unzip"], check=True)
            fetched = True
        listing = sorted((f.relative_to(L.BENCH).as_posix(), f.stat().st_size) for f in root.rglob("*") if f.is_file())
        csvs = {rel: pathlib.Path(L.BENCH, rel).read_text(errors="replace") for rel, _ in listing
                if pathlib.PurePosixPath(rel).name in ("Fall.csv", "ADL.csv")}
        videos = [x for x in listing if x[0].lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
        summary = {"kaggle": FALL_KAGGLE, "files": len(listing), "bytes": sum(b for _, b in listing), "videos": len(videos),
                   "video_bytes": sum(b for _, b in videos), "zero_bytes": sum(b == 0 for _, b in listing)}
        doc = {"summary": summary, "files": listing}
        pathlib.Path(L.BENCH, f"{FALL_ROOT}_files.json").write_text(json.dumps(doc, indent=1))
        vol.commit()
        return {**doc, "csvs": csvs, "fetched": fetched, "seconds": round(time.time() - t0, 1)}

    @app.local_entrypoint()
    def falls_build_main(force: bool = False):
        """Fetch GMDCSA-24 to the Volume (CPU), keep its label CSVs and file list in data/falls/. T315: the set file is built on the
        CPU by `bench_charades.py build-falls` (it needs the original span CSVs under cache/t315/ref/); this prints what it would draw."""
        r = falls_fetch_remote.remote(force)
        print(json.dumps({**r["summary"], "fetched": r["fetched"], "seconds": r["seconds"], "csvs": sorted(r["csvs"])}, indent=1))
        for rel, text in r["csvs"].items():
            f = FALL_CSV_DIR / pathlib.PurePosixPath(rel).relative_to(FALL_ROOT)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        FALL_FILES.write_text(json.dumps({"summary": r["summary"], "files": r["files"]}, indent=1))
        try:
            spans = read_checked_ref_dir(FALL_REF_DIR)[0]
        except ValueError as e:
            raise SystemExit(f"falls_build_main: fall counts not printed ({e}; {FALL_REF_DIR})") from None
        print(json.dumps(fall_counts(r["csvs"], spans), indent=1))

    _probe_image = modal.Image.debian_slim(python_version="3.12").pip_install(AV_PIN)

    @app.function(image=_probe_image, volumes={L.BENCH: vol}, cpu=1, memory=1024, timeout=600, retries=0, max_containers=1)
    def falls_lengths_remote() -> dict:
        """T315: the decoded length of every GMDCSA-24 video on the Volume (container metadata only, no frame decoded)."""
        vol.reload()
        root = pathlib.Path(L.BENCH, FALL_ROOT)
        return {f.relative_to(L.BENCH).as_posix(): probe_seconds(str(f))
                for f in sorted(root.rglob("*.mp4"))}

    @app.local_entrypoint()
    def falls_lengths_main(out: str = str(FALL_LENGTHS)):
        """T315 (CPU, lengths only): writes {video path relative to the Volume root: seconds} for `build-falls --lengths`."""
        r = falls_lengths_remote.remote()
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(r, indent=1))
        print(f"wrote {out}: {len(r)} videos, {sum(v is None for v in r.values())} without a length")

    @app.function(image=_bench_image, gpu=GPU, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)],
                  cpu=CONTAINER_CPU, memory=CONTAINER_MEM_GIB * 1024, timeout=SHARD_TIMEOUT_S, retries=0, max_containers=MAX_CONTAINERS,
                  min_containers=0, scaledown_window=60)
    def bench_shard(gpu_ok: bool, config: str, stamp: str, pairs: list, sentences: dict, flags: dict | None = None,
                    arm_switches: dict | None = None) -> dict:
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        return run_shard(pairs, sentences, config, stamp, RUNS_DIR, L.BENCH, vol.reload, vol.commit, flags=flags, arm_switches=arm_switches)

    @app.local_entrypoint()
    def bench_main(config: str = "live", limit: int = 0, containers: int = 0, set_path: str = str(SET_PATH),
                   dry_run: bool = False, step: str = "", trigger_tick: bool = False, keep_fps: float = 0.0, step_min_s: float = 0.0,
                   proposer_duty: float = 0.0):
        """The benchmark: the set's pairs (first `limit`, 0 = all) on up to `containers` L40S containers; rows on the Volume
        (/runs/bench_charades/<config>/<stamp>/rows/) and in logs/bench_charades/<config>/<stamp>/; prints the BENCH.md row."""
        check_arm(config)
        flags = latency_flags(step, trigger_tick, keep_fps, step_min_s, proposer_duty)      # L2: checked before anything starts
        s = load_set(set_path)
        pairs = select(s["pairs"], limit)
        pl = plan(pairs, containers) | {"subset": subset_counts(pairs)}
        print(json.dumps({"config": config, "set": s["name"], "latency_flags": flags, **pl}, indent=1))
        if dry_run:
            return
        if not L.CFG.inproc or L.CFG.gpu != GPU:
            raise SystemExit(f"bench needs LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU={GPU} (have {L.CFG.confirm}, {L.CFG.gpu})")
        gpu_ok = os.environ.get("LV_MODAL_GPU_OK") == "1"
        if not gpu_ok:
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        commit_id, dirty = git_commit()
        sentences = {r["id"]: r["sentence"] for r in s["rules"]}
        shards = make_shards(pairs, n_containers(len(pairs), containers))
        n = len(shards)
        t0 = time.time()
        arm_switches = L.arm_env(os.environ)      # the arm switches of this run: set (and every other one cleared) in each container
        res = list(bench_shard.map([gpu_ok] * n, [config] * n, [stamp] * n, shards, [sentences] * n, [flags] * n, [arm_switches] * n,
                                   return_exceptions=True))
        wall = time.time() - t0
        rows, shard_meta = [], []
        for sh, r in zip(shards, res):
            if isinstance(r, BaseException):
                err = f"shard: {type(r).__name__}: {str(r)[:300]}"
                rows += [{"video": p["video"], "rule": p["rule"], "label": p["label"], "error": err} for p in sh]
                shard_meta.append({"pairs": len(sh), "error": err})
                continue
            rows += r["rows"]
            shard_meta.append({"pairs": len(sh), **{k: r.get(k) for k in ("container_s", "start_s", "gpu_mib_peak", "gpu_peak_error",
                                                                         "memory_line", "settings", "arm_env")}})
        cs = sum(m.get("container_s", 0) for m in shard_meta)
        meta = {"ticket": "T297", "config": config, "set": s["name"], "set_sha256": sha256_file(set_path), "limit": limit,
                "latency_flags": flags, "arm_env": arm_switches,
                "subset": subset_counts(pairs) | {"select": "stratified (T315)" if limit else "all"},
                "stamp": stamp, "date": datetime.date.today().isoformat(), "commit": commit_id, "dirty": dirty, "gpu": GPU,
                "containers": n, "wall_s": round(wall, 1), "container_s": round(cs, 1),
                "cost_usd": round(usd(cs), 3), "settings_local": settings_fields(L.CFG, os.environ), "cost_note": "container seconds x (L40S + 8 cores + 32 GiB) rates; no bill read; "
                "image pull and scheduling not counted", "shards": shard_meta}
        d = LOCAL_RUNS / config / (stamp + flags_suffix(flags))
        d.mkdir(parents=True, exist_ok=True)
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"run: {d}  wall {wall / 60:.1f} min  container {cs:.0f} s  est. ${usd(cs):.2f}")
        print(BENCH_HEADER)
        print(score_run(d, set_path))


# ------------------------------------------------------------------ CPU commands


# ------------------------------------------------------------------ T315: offline rescore of stored runs (CPU, tested)

RESCORE_OUT = ROOT / "cache" / "t315" / "rescore.json"


def respan(the_set: dict, spans: dict) -> tuple[dict, list[dict]]:
    """A fall set with its positives' intervals replaced by the original spans ({(subject, kind, file name): spans}, read_ref_dir),
    the rule bench_falls_v2 is built by. Excluded (and returned with the reason): a positive without a span, a positive whose span
    is the whole clip (`whole_clip` against the set's CSV length), a negative whose video has a fall span."""
    pairs, excluded = [], []
    for p in the_set["pairs"]:
        path = pathlib.PurePosixPath(p["path"])
        key = (path.parent.parent.name, path.parent.name, path.name)
        sp = spans.get(key)
        if p["label"] == "pos" and not sp:
            excluded.append({"video": p["video"], "label": "pos", "reason": "no fall span"})
        elif p["label"] == "pos" and whole_clip(sp, float(p["length_s"])):
            excluded.append({"video": p["video"], "label": "pos", "reason": "fall span is the whole clip"})
        elif p["label"] == "neg" and sp:
            excluded.append({"video": p["video"], "label": "neg", "reason": "ADL video with a fall span"})
        else:
            pairs.append({**p, "intervals": [list(x) for x in sp] if p["label"] == "pos" else []})
    return {**the_set, "pairs": pairs}, excluded


def rescore(run_dir, spans: dict | None = None, set_dir=ROOT / "configs") -> dict:
    """One stored run: the numbers it reported (its totals.json) and the T315 totals (unscored rows out, tight count). For a fall
    run (pairs with a `path`) also the totals with the original spans (`spans`; none given: every positive is excluded)."""
    rows, meta = read_run(run_dir)
    set_path = pathlib.Path(set_dir) / f"{meta['set']}.json"
    the_set = load_set(set_path)
    if meta.get("set_sha256") and meta["set_sha256"] != sha256_file(set_path):
        raise ValueError(f"{run_dir}: the run used another set file than {set_path}")
    rep_path = pathlib.Path(run_dir) / "totals.json"
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else totals_v1(rows, the_set)
    keep = ("ran", "pos", "caught", "caught_tight", "pre_onset_alerts", "pre_onset_pos", "unscored", "unscored_pos", "neg",
            "neg_alert", "false", "minutes", "short")
    fixed = totals(rows, the_set)
    out = {"run": str(run_dir), "set": meta["set"], "limit": meta.get("limit"),
           "reported": {k: rep.get(k) for k in ("ran", "pos", "caught", "false", "neg", "neg_alert", "minutes", "short")},
           "fixed": {k: fixed[k] for k in keep}, "unscored_pairs": fixed["unscored_pairs"]}
    if all("path" in p for p in the_set["pairs"]):
        s2, excluded = respan(the_set, spans or {})
        t2 = totals(rows, s2)
        out["spans"] = {"source": "original CSVs" if spans else "none (no span source)", "excluded": len(excluded),
                        "excluded_pos": sum(x["label"] == "pos" for x in excluded), "excluded_pairs": excluded,
                        "fixed": {k: t2[k] for k in keep}, "unscored_pairs": t2["unscored_pairs"]}
    return out


def totals_v1(rows: list[dict], the_set: dict) -> dict:
    """The pre-T315 counts (unscored rows kept in every denominator), for a run without a stored totals.json."""
    t = totals([{**r, "ticks_s": r.get("ticks_s") or [0.0], "last_end": r.get("last_end") or 0.0} for r in rows], the_set)
    return t


def rescore_line(r: dict) -> str:
    rep, fx = r["reported"], r["fixed"]
    names = ", ".join(f"{x['video']} ({x['label']})" for x in r["unscored_pairs"]) or "-"
    line = (f"{pathlib.Path(r['run']).name} {r['set']}: reported caught/pos {rep['caught']}/{rep['pos']} | fixed caught/scored-pos "
            f"{fx['caught']}/{fx['pos']} | unscored {fx['unscored']} ({fx['unscored_pos']} pos: {names}) | tight-window caught "
            f"{fx['caught_tight']} | false {fx['false']} (reported {rep['false']}) | negatives with an alert "
            f"{fx['neg_alert']}/{fx['neg']}")
    if "spans" in r:
        sp, f2 = r["spans"], r["spans"]["fixed"]
        ex = ", ".join(f"{x['video']} ({x['reason']})" for x in sp["excluded_pairs"]) or "-"
        line += (f"\n    with the original spans ({sp['source']}): excluded {sp['excluded']} ({sp['excluded_pos']} pos: {ex}) | "
                 f"caught/scored-pos {f2['caught']}/{f2['pos']} | tight-window caught {f2['caught_tight']} | alerts before the "
                 f"fall onset {f2['pre_onset_alerts']} (on {f2['pre_onset_pos']} positives) | unscored {f2['unscored']} "
                 f"({f2['unscored_pos']} pos) | false {f2['false']} | negatives with an alert {f2['neg_alert']}/{f2['neg']}")
    return line


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the set file once")
    b.add_argument("--csv", default=str(CSV_PATH))
    b.add_argument("--out", default=str(SET_PATH))
    f = sub.add_parser("build-falls", help="build the fall set from the local CSV copies and the original span CSVs")
    f.add_argument("--csv-dir", default=str(FALL_CSV_DIR))
    f.add_argument("--files", default=str(FALL_FILES))
    f.add_argument("--ref-dir", default=str(FALL_REF_DIR), help="the original annotation CSVs (Subject N/{Fall,ADL}.csv)")
    f.add_argument("--lengths", default=str(FALL_LENGTHS), help="decoded lengths (falls_lengths_main); absent: CSV lengths")
    f.add_argument("--out", default=str(FALL_SET_V2_PATH))
    p = sub.add_parser("plan", help="shards and the cost formula")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--containers", type=int, default=0)
    p.add_argument("--set", default=str(SET_PATH))
    s = sub.add_parser("score", help="print (and append) the BENCH.md row of a run directory")
    s.add_argument("run_dir")
    s.add_argument("--set", default=str(SET_PATH))
    s.add_argument("--append", action="store_true", help=f"append the row to {BENCH_MD.relative_to(ROOT)}")
    r = sub.add_parser("rescore", help="T315: stored runs through the fixed totals (writes only under cache/t315/)")
    r.add_argument("run_dirs", nargs="+")
    r.add_argument("--ref-dir", default=str(FALL_REF_DIR), help="the original span CSVs, sha256-checked as by build-falls")
    r.add_argument("--out", default=str(RESCORE_OUT))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(write_set(set_doc(read_csv(a.csv), sha256_file(a.csv)), a.out))
    elif a.cmd == "build-falls":
        files = json.loads(pathlib.Path(a.files).read_text()).get("summary") if pathlib.Path(a.files).exists() else None
        csvs = read_csv_dir(a.csv_dir)
        try:
            spans, ref_sha, segments = read_checked_ref_dir(a.ref_dir)
        except ValueError as e:
            raise SystemExit(f"build-falls: not written ({e})") from None
        lengths = json.loads(pathlib.Path(a.lengths).read_text()) if pathlib.Path(a.lengths).exists() else None
        print(json.dumps({"ref_dir": a.ref_dir, "ref_files": ref_sha, "lengths": a.lengths if lengths else None,
                          **fall_counts(csvs, spans)}, indent=1))
        try:
            doc = fall_doc(csvs, files, spans=spans, ref_sha=ref_sha, lengths=lengths, segments=segments)
        except ValueError as e:
            raise SystemExit(f"build-falls: not written ({e}); fall rows need a span from the original CSVs in {a.ref_dir}") from None
        print(write_set(doc, a.out))
        print(f"sha256 {sha256_file(a.out)}")
    elif a.cmd == "plan":
        pairs = select(load_set(a.set)["pairs"], a.limit)
        print(json.dumps(plan(pairs, a.containers) | {"subset": subset_counts(pairs)}, indent=1))
    elif a.cmd == "rescore":
        try:
            spans = read_checked_ref_dir(a.ref_dir)[0]
        except ValueError as e:
            raise SystemExit(f"rescore: nothing rescored ({e}; {a.ref_dir})") from None
        res = [rescore(d, spans) for d in a.run_dirs]
        out = pathlib.Path(a.out)
        if out.resolve().is_relative_to((ROOT / "cache").resolve()):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1))
            print(f"wrote {out}")
        for x in res:
            print(rescore_line(x))
    else:
        print(BENCH_HEADER)
        print(score_run(a.run_dir, a.set, a.append))


if __name__ == "__main__":
    main()
