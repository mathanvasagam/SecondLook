"""T95: 12 s multi-person clips from AVA v2.2 (VAL split) where ONE labelled person does a clear action. Modal CPU only.

    modal run scripts/modal_ava.py::prep_labels_main                       labels zip -> Volume lv-bench /ava/labels/
    modal volume get lv-bench /ava/labels logs/ava/labels                  (a local copy for `plan`)
    python-ml scripts/modal_ava.py plan --labels logs/ava/labels --out logs/ava/plan.json     (pure Python, no Modal)
    ... plan --split train --out logs/ava/dev_plan.json     (T98: the dev set, from the TRAIN csv; default --split val)
    modal run scripts/modal_ava.py::cut_main --plan logs/ava/plan.json     ffmpeg per segment -> /ava/clips/
    modal volume get lv-bench /ava/clips logs/ava/clips

AVA v2.2 labels: CC BY 4.0, academic use only. Films are read from the CVDF mirror with ffmpeg input seeking
(`-ss` before `-i` = HTTP range requests); a whole film is never downloaded. Keyframes are at 1 Hz, timestamps
902..1798 s of each film. Keyframe k of a segment starting at t0 is at clip time k; its label covers
[k - 0.5, k + 0.5], so the target interval is [first - 0.5, last + 0.5] clip seconds.
Selection rules (fixed before any run; the list is the acceptance set, do not tune on it): 12 keyframes of the segment,
2 to 4 labelled people at each, the target person at each, the target action on ONE run of 2 to 6 consecutive
keyframes starting at keyframe >= 4, nobody else with that action at any keyframe of the segment; at most 2 segments
per film (not overlapping), at most 4 per action, at most 40 in all; seeded shuffle.
"""
import argparse
import csv
import json
import pathlib
import random
import subprocess
import sys
import time
import zipfile
from collections import defaultdict

try:
    import modal
except ImportError:  # `plan` and the tests need no Modal
    modal = None

VOLUME = "lv-bench"
V = "/v"
BASE = "https://s3.amazonaws.com/ava-dataset"
LABELS_ZIP_URL = f"{BASE}/annotations/ava_v2.2.zip"
FILE_LIST_URL = f"{BASE}/annotations/ava_file_names_trainval_v2.1.txt"
FILE_LIST = "ava_file_names_trainval_v2.1.txt"
VIDEO_URL = f"{BASE}/trainval/"
SPLITS = ("val", "train")   # T98: train = the dev set (different films from val)
LABEL_FILES = ["ava_val_v2.2.csv", "ava_action_list_v2.2.pbtxt", "ava_val_excluded_timestamps_v2.2.csv",
               "ava_train_v2.2.csv", "ava_train_excluded_timestamps_v2.2.csv"]

SEG_S = 12
KF_FIRST, KF_LAST = 902, 1798
MIN_PEOPLE, MAX_PEOPLE = 2, 4
RUN_MIN, RUN_MAX = 2, 6
RUN_START_MIN = 4          # the tracker needs a few seconds to bind P1 before the action starts
MAX_PER_FILM, MAX_PER_ACTION, MAX_SEGMENTS = 2, 4, 40
SEED = 95
EXCLUDE_MODES = ("films", "segments")
SAMPLERS = ("eval", "train")
WIDTH, FPS, CRF = 640, 10, 28
EST_KBPS = 300             # ASSUMPTION (not measured): H.264 CRF 28, 640 px, 10 fps film content

# label-map name prefix -> phrase used after "tell me when someone "
ACTIONS = {
    "sit": "sits down", "stand": "stands up", "walk": "walks", "answer phone": "answers a phone",
    "drink": "drinks", "eat": "eats", "carry/hold": "carries or holds an object", "hand wave": "waves a hand",
    "hug": "hugs another person", "talk to": "talks to another person", "watch (a person)": "watches another person",
    "open": "opens something", "close": "closes something", "get up": "gets up", "fall down": "falls down",
    "lie/sleep": "lies down", "read": "reads", "write": "writes", "dance": "dances", "run/jog": "runs",
}

CPU, MEM_GIB, TIMEOUT, CLIP_TIMEOUT, THREADS = 4, 4, 1800, 240, 4
RATE_CPU_CORE, RATE_MEM_GIB = 0.0000131, 0.00000222  # docs/MODAL_COST_POLICY.md, per second


# ------------------------------------------------------------------ pure helpers (tested)

def parse_label_map(text: str) -> dict[int, str]:
    """ava_action_list pbtxt -> {label_id: name}."""
    import re
    out: dict[int, str] = {}
    for m in re.finditer(r'name:\s*"([^"]*)"\s*label_id:\s*(\d+)', text):
        out[int(m.group(2))] = m.group(1)
    for m in re.finditer(r'label_id:\s*(\d+)\s*name:\s*"([^"]*)"', text):
        out.setdefault(int(m.group(1)), m.group(2))
    return out


def target_actions(label_map: dict[int, str]) -> dict[int, str]:
    """{label_id: phrase} for the fixed ACTIONS list; every key must match exactly one label name."""
    out: dict[int, str] = {}
    for key, phrase in ACTIONS.items():
        hits = [i for i, n in label_map.items() if n.lower().startswith(key)]
        if len(hits) != 1:
            raise ValueError(f"action {key!r} matches {len(hits)} labels {[label_map[i] for i in hits]}")
        out[hits[0]] = phrase
    return out


def phrase_for(action_name: str, phrase_map: dict | None) -> str:
    """T119: phrase of an AVA label-map name. The phrase_map entry whose key is a prefix of the name (keys starting with `_` are
    notes and ignored), else the ACTIONS phrase by the same prefix rule. Raises ValueError when neither has a match."""
    name = action_name.lower()
    for table in (phrase_map or {}, ACTIONS):
        for key, phrase in table.items():
            if not key.startswith("_") and name.startswith(key.lower()):
                return phrase
    raise ValueError(f"no phrase for action {action_name!r}")


def load_rows(csv_text: str, excluded: set[tuple[str, int]] = frozenset()) -> dict:
    """AVA csv (video, timestamp, x1,y1,x2,y2, action_id, person_id) -> {film: {ts: {pid: {"box": [4], "acts": {ids}}}}}."""
    films: dict = defaultdict(lambda: defaultdict(dict))
    for r in csv.reader(csv_text.splitlines()):
        if len(r) < 8:
            continue
        film, ts = r[0], int(float(r[1]))
        if (film, ts) in excluded:
            continue
        pid = int(r[7])
        p = films[film][ts].setdefault(pid, {"box": [float(v) for v in r[2:6]], "acts": set()})
        p["acts"].add(int(r[6]))
    return {f: dict(t) for f, t in films.items()}


def find_segments(film: str, kf: dict, actions: dict[int, str]) -> list[dict]:
    """All candidate segments of one film: {film, t0, person, action, first, last}. kf = {ts: {pid: {box, acts}}}."""
    out = []
    for t0 in range(KF_FIRST, KF_LAST - SEG_S + 2):
        frames = [kf.get(t0 + k) for k in range(SEG_S)]
        if any(f is None or not MIN_PEOPLE <= len(f) <= MAX_PEOPLE for f in frames):
            continue
        for pid in set.intersection(*(set(f) for f in frames)):
            for aid in actions:
                idx = [k for k, f in enumerate(frames) if aid in f[pid]["acts"]]
                if not RUN_MIN <= len(idx) <= RUN_MAX or idx[-1] - idx[0] + 1 != len(idx) or idx[0] < RUN_START_MIN:
                    continue
                if any(aid in p["acts"] for f in frames for q, p in f.items() if q != pid):
                    continue
                out.append({"film": film, "t0": t0, "person": pid, "action": aid, "first": idx[0], "last": idx[-1]})
    return out


def find_segments_train(film: str, kf: dict, actions: dict[int, str], rng: random.Random) -> list[dict]:
    """T123: training candidates of one film, at most one per window. Windows of SEG_S s (step SEG_S) whose keyframes all have
    1..MAX_PEOPLE people; pairs = (person present in all frames, action in `actions` at some keyframe); one pair chosen uniformly
    by `rng`. first / last = first and last keyframe index of that action for that person. Other people may do it too."""
    out = []
    for t0 in range(KF_FIRST, KF_LAST - SEG_S + 2, SEG_S):
        frames = [kf.get(t0 + k) for k in range(SEG_S)]
        if any(f is None or not 1 <= len(f) <= MAX_PEOPLE for f in frames):
            continue
        pairs = []
        for pid in sorted(set.intersection(*(set(f) for f in frames))):
            for aid in sorted(actions):
                idx = [k for k, f in enumerate(frames) if aid in f[pid]["acts"]]
                if idx:
                    pairs.append((pid, aid, idx[0], idx[-1]))
        if pairs:
            pid, aid, first, last = rng.choice(pairs)
            out.append({"film": film, "t0": t0, "person": pid, "action": aid, "first": first, "last": last})
    return out


def select_segments(cands: list[dict], seed: int = SEED, exclude_films: frozenset | set = frozenset(),
                    max_total: int = MAX_SEGMENTS, max_per_action: int = MAX_PER_ACTION,
                    max_per_film: int = MAX_PER_FILM, exclude_segments: frozenset | set = frozenset()) -> list[dict]:
    """Seeded, deterministic: drop excluded films and segments (film, t0) overlapping an excluded one, shuffle,
    then greedy under the per-film (not overlapping), per-action and total caps."""
    ex_by_film: dict[str, list[int]] = defaultdict(list)
    for f, t in exclude_segments:
        ex_by_film[f].append(t)
    cands = sorted((c for c in cands if c["film"] not in exclude_films
                    and not any(abs(t - c["t0"]) < SEG_S for t in ex_by_film.get(c["film"], ()))),
                   key=lambda c: (c["film"], c["t0"], c["person"], c["action"]))
    random.Random(seed).shuffle(cands)
    chosen: list[dict] = []
    per_action: dict[int, int] = defaultdict(int)
    for c in cands:
        if len(chosen) >= max_total:
            break
        same = [x for x in chosen if x["film"] == c["film"]]
        if len(same) >= max_per_film or per_action[c["action"]] >= max_per_action:
            continue
        if any(abs(x["t0"] - c["t0"]) < SEG_S for x in same):
            continue
        chosen.append(c)
        per_action[c["action"]] += 1
    return sorted(chosen, key=lambda c: (c["film"], c["t0"]))


def clip_gt(seg: dict, kf: dict, label_map: dict[int, str], phrases: dict[int, str], w: int, h: int) -> dict:
    """Ground-truth JSON of one clip; boxes in clip pixels, times in clip seconds."""
    kfs = []
    for k in range(SEG_S):
        people = [{"id": pid, "box": [round(p["box"][0] * w, 1), round(p["box"][1] * h, 1),
                                      round(p["box"][2] * w, 1), round(p["box"][3] * h, 1)],
                   "actions": sorted(label_map.get(a, str(a)) for a in p["acts"])}
                  for pid, p in sorted(kf[seg["t0"] + k].items())]
        kfs.append({"t": k, "persons": people})
    return {"film": seg["film"], "t0": seg["t0"], "duration": SEG_S, "width": w, "height": h, "fps": FPS,
            "target": {"person": seg["person"], "action": label_map.get(seg["action"], str(seg["action"])),
                       "phrase": phrases[seg["action"]], "start": seg["first"] - 0.5, "end": seg["last"] + 0.5},
            "keyframes": kfs}


def clip_name(seg: dict) -> str:
    return f"{seg['film']}_{seg['t0']}"


def est_clip_bytes(n: int, seconds: float = SEG_S, kbps: float = EST_KBPS) -> int:
    return int(n * seconds * kbps * 1000 / 8)


def worst_case_usd(seconds: float = TIMEOUT, cores: float = CPU, mem_gib: float = MEM_GIB) -> float:
    return seconds * (cores * RATE_CPU_CORE + mem_gib * RATE_MEM_GIB)


def plan_segments(labels_dir: pathlib.Path, seed: int = SEED, exclude_films: frozenset | set = frozenset(),
                  split: str = "val", max_total: int = MAX_SEGMENTS, max_per_action: int = MAX_PER_ACTION,
                  max_per_film: int = MAX_PER_FILM, exclude_segments: frozenset | set = frozenset(), sampler: str = "eval"
                  ) -> tuple[list[dict], dict, dict]:
    """(segments with video file names, label_map, phrases). split = 'val' (test set) or 'train' (dev set).
    sampler = 'eval' (find_segments) or 'train' (find_segments_train, T123; seeded by `seed`)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
    label_map = parse_label_map((labels_dir / "ava_action_list_v2.2.pbtxt").read_text())
    phrases = target_actions(label_map)
    ex_f = labels_dir / f"ava_{split}_excluded_timestamps_v2.2.csv"
    excluded = {(r[0], int(float(r[1]))) for r in csv.reader(ex_f.read_text().splitlines()) if len(r) >= 2} if ex_f.exists() else set()
    films = load_rows((labels_dir / f"ava_{split}_v2.2.csv").read_text(), excluded)
    if sampler == "train":
        rng = random.Random(seed)
        cands = [c for f in sorted(films) for c in find_segments_train(f, films[f], phrases, rng)]
    else:
        cands = [c for f in sorted(films) for c in find_segments(f, films[f], phrases)]
    segs = select_segments(cands, seed, exclude_films, max_total, max_per_action, max_per_film, exclude_segments)
    names = {pathlib.PurePosixPath(n).stem: n for n in (labels_dir / FILE_LIST).read_text().split()}
    for s in segs:
        if s["film"] not in names:
            raise SystemExit(f"film {s['film']} is not in {FILE_LIST}")
        s["file"], s["url"] = names[s["film"]], VIDEO_URL + names[s["film"]]
        kf = films[s["film"]]
        s["gt_keyframes"] = {str(s["t0"] + k): {str(pid): p for pid, p in kf[s["t0"] + k].items()} for k in range(SEG_S)}
        for k in s["gt_keyframes"].values():
            for p in k.values():
                p["acts"] = sorted(p["acts"])
    return segs, label_map, phrases


def read_exclusions(paths: str | None, mode: str = "films") -> tuple[set, set]:
    """Comma-separated plan paths -> (excluded films, excluded (film, t0) segments); only the one named by mode is filled."""
    if mode not in EXCLUDE_MODES:
        raise ValueError(f"exclude mode must be one of {EXCLUDE_MODES}, got {mode!r}")
    segs = [s for p in (paths or "").split(",") if p.strip()
            for s in json.loads(pathlib.Path(p.strip()).read_text())["segments"]]
    if mode == "films":
        return {s["film"] for s in segs}, set()
    return set(), {(s["film"], s["t0"]) for s in segs}


def build_plan(labels_dir: pathlib.Path, seed: int = SEED, split: str = "val", max_total: int = MAX_SEGMENTS,
               max_per_action: int = MAX_PER_ACTION, max_per_film: int = MAX_PER_FILM,
               exclude_films: frozenset | set = frozenset(), exclude_segments: frozenset | set = frozenset(),
               sampler: str = "eval") -> tuple[dict, str]:
    """(plan dict as written to JSON, printable text)."""
    segs, label_map, phrases = plan_segments(labels_dir, seed, exclude_films, split, max_total, max_per_action,
                                             max_per_film, exclude_segments, sampler)
    text = f"split: {split}\nsampler: {sampler}\n" + plan_text(segs, label_map, seed=seed, cap=max_total)
    return {"split": split, "segments": segs, "label_map": label_map, "phrases": phrases}, text


def pending_segments(segs: list[dict], out_dir: pathlib.Path) -> list[dict]:
    """Segments without a finished clip (mp4 > 0 bytes and JSON) in out_dir."""
    def done(s: dict) -> bool:
        mp4, js = out_dir / f"{clip_name(s)}.mp4", out_dir / f"{clip_name(s)}.json"
        return mp4.exists() and js.exists() and mp4.stat().st_size > 0
    return [s for s in segs if not done(s)]


def plan_text(segs: list[dict], label_map: dict, n_cands: int | None = None, seed: int = SEED,
              cap: int = MAX_SEGMENTS) -> str:
    cost = worst_case_usd()
    lines = [f"AVA segments: {len(segs)} (cap {cap}),{len({s['film'] for s in segs})} films, seed {seed}"]
    for s in segs:
        lines.append(f"  {clip_name(s)}  person {s['person']}  {label_map.get(s['action'], s['action'])}  "
                     f"clip s {s['first'] - 0.5:.1f}..{s['last'] + 0.5:.1f}")
    lines.append(f"expected clip bytes: {est_clip_bytes(len(segs)):,} total, {est_clip_bytes(1):,} per clip "
                 f"(ASSUMES {EST_KBPS} kbps, not measured)")
    lines.append(f"cut: 1 CPU function, {CPU} cores, {MEM_GIB} GiB, timeout {TIMEOUT} s, retries=0; worst case ${cost:.3f} "
                 f"(rates of docs/MODAL_COST_POLICY.md); prep_labels is a few seconds, < $0.01")
    return "\n".join(lines)


# ------------------------------------------------------------------ Modal side

def _download(url: str, dest: str) -> None:
    import shutil
    import urllib.request
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "secondlook-ava"}), timeout=120) as r, \
            open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def prep_labels_body(root: str = V, commit=None) -> dict:
    d = pathlib.Path(root) / "ava" / "labels"
    d.mkdir(parents=True, exist_ok=True)
    _download(LABELS_ZIP_URL, "/tmp/ava_v2.2.zip")
    got = []
    with zipfile.ZipFile("/tmp/ava_v2.2.zip") as z:
        by_base = {pathlib.PurePosixPath(n).name: n for n in z.namelist() if not n.endswith("/")}
        for f in LABEL_FILES:
            if f in by_base:
                (d / f).write_bytes(z.read(by_base[f]))
                got.append(f)
    _download(FILE_LIST_URL, str(d / FILE_LIST))
    got.append(FILE_LIST)
    missing = [f for f in LABEL_FILES if f not in got]
    if commit:
        commit()
    if missing:
        raise RuntimeError(f"not in the archive: {missing}")
    return {"files": got}


def _ffprobe_size(path: str) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")
    return int(w), int(h)


def cut_one(seg: dict, out_dir: pathlib.Path, label_map: dict, phrases: dict) -> dict:
    name = clip_name(seg)
    mp4, js = out_dir / f"{name}.mp4", out_dir / f"{name}.json"
    if mp4.exists() and js.exists() and mp4.stat().st_size > 0:
        return {"clip": name, "already": True, "bytes": mp4.stat().st_size}
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(seg["t0"]), "-t", str(SEG_S), "-i", seg["url"],
           "-an", "-vf", f"scale={WIDTH}:-2,fps={FPS}", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
           "-pix_fmt", "yuv420p", str(mp4)]
    try:
        r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=CLIP_TIMEOUT)
        if r.returncode != 0 or not mp4.exists():
            return {"clip": name, "error": f"ffmpeg rc {r.returncode}: {r.stderr[-300:]}"}
        w, h = _ffprobe_size(str(mp4))
    except Exception as e:  # noqa: BLE001
        mp4.unlink(missing_ok=True)
        return {"clip": name, "error": f"{type(e).__name__}: {e}"}
    kf = {int(t): {int(pid): {"box": p["box"], "acts": set(p["acts"])} for pid, p in people.items()}
          for t, people in seg["gt_keyframes"].items()}
    js.write_text(json.dumps(clip_gt(seg, kf, label_map, phrases, w, h), indent=1))
    return {"clip": name, "bytes": mp4.stat().st_size, "size": [w, h]}


def cut_body(segs: list[dict], label_map: dict, phrases: dict, root: str = V, commit=None) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    out_dir = pathlib.Path(root) / "ava" / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = pending_segments(segs, out_dir)
    print(f"{len(segs) - len(todo)} of {len(segs)} segments already cut, cutting {len(todo)}", flush=True)
    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(lambda s: cut_one(s, out_dir, label_map, phrases), todo))
    if commit:
        commit()
    errors = [r for r in res if r.get("error")]
    summary = {"clips": len(res) - len(errors), "errors": errors, "bytes": sum(r.get("bytes", 0) for r in res),
               "seconds": round(time.time() - t0, 1)}
    print(json.dumps(summary, indent=1), flush=True)
    if res and len(errors) == len(res):
        raise RuntimeError("every clip failed")
    return summary


if modal is not None:
    app = modal.App("lv-ava")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg")

    @app.function(image=image, volumes={V: vol}, cpu=1, memory=1024, timeout=300, retries=0, max_containers=1)
    def prep_labels() -> dict:
        vol.reload()
        return prep_labels_body(commit=vol.commit)

    @app.function(image=image, volumes={V: vol}, cpu=CPU, memory=MEM_GIB * 1024, timeout=TIMEOUT, retries=0, max_containers=1)
    def cut(segs: list, label_map: dict, phrases: dict) -> dict:
        vol.reload()
        return cut_body(segs, label_map, phrases, commit=vol.commit)

    @app.function(image=image, volumes={V: vol}, cpu=1, memory=1024, timeout=600, retries=0, max_containers=1)
    def plan_remote(name: str, split: str = "val", seed: int = SEED, max_total: int = MAX_SEGMENTS,
                    max_per_action: int = MAX_PER_ACTION, max_per_film: int = MAX_PER_FILM,
                    exclude_films: list | None = None, exclude_segments: list | None = None, sampler: str = "eval") -> str:
        """`plan` against the labels on the Volume; writes /ava/plans/<name>.json and prints it (CPU only)."""
        vol.reload()
        plan, text = build_plan(pathlib.Path(V) / "ava" / "labels", seed, split, max_total, max_per_action, max_per_film,
                                set(exclude_films or ()), {tuple(x) for x in exclude_segments or ()}, sampler)
        out = pathlib.Path(V) / "ava" / "plans" / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=1))
        vol.commit()
        print(text, flush=True)
        print(f"wrote {VOLUME}:/ava/plans/{name}.json", flush=True)
        return text

    @app.function(image=image, volumes={V: vol}, cpu=CPU, memory=MEM_GIB * 1024, timeout=TIMEOUT, retries=0, max_containers=1)
    def cut_volume(plan_path: str) -> dict:
        vol.reload()
        p = json.loads((pathlib.Path(V) / plan_path.lstrip("/")).read_text())
        return cut_body(p["segments"], {int(k): v for k, v in p["label_map"].items()},
                        {int(k): v for k, v in p["phrases"].items()}, commit=vol.commit)

    @app.local_entrypoint()
    def prep_labels_main():
        print(prep_labels.remote())

    @app.local_entrypoint()
    def plan_remote_main(name: str, split: str = "val", seed: int = SEED, max_total: int = MAX_SEGMENTS,
                         max_per_action: int = MAX_PER_ACTION, max_per_film: int = MAX_PER_FILM,
                         exclude_plan: str = "", exclude_mode: str = "films", sampler: str = "eval"):
        films, segs = read_exclusions(exclude_plan, exclude_mode)
        plan_remote.remote(name, split, seed, max_total, max_per_action, max_per_film, sorted(films), sorted(segs), sampler)

    @app.local_entrypoint()
    def cut_main(plan: str = "logs/ava/plan.json", plan_volume: str = ""):
        t = time.time()
        if plan_volume:
            print(json.dumps(cut_volume.remote(plan_volume), indent=1))
            print(f"done in {time.time() - t:.0f} s; rough cost <= ${worst_case_usd(time.time() - t):.3f}")
            return
        p = json.loads(pathlib.Path(plan).read_text())
        label_map = {int(k): v for k, v in p["label_map"].items()}
        phrases = {int(k): v for k, v in p["phrases"].items()}
        print(plan_text(p["segments"], label_map))
        print(json.dumps(cut.remote(p["segments"], label_map, phrases), indent=1))
        print(f"done in {time.time() - t:.0f} s; rough cost <= ${worst_case_usd(time.time() - t):.3f}")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan"])
    ap.add_argument("--labels", default="logs/ava/labels")
    ap.add_argument("--out", default="logs/ava/plan.json")
    ap.add_argument("--exclude-plan", default=None, help="plan.json paths (comma-separated) not used again")
    ap.add_argument("--exclude-mode", choices=EXCLUDE_MODES, default="films",
                    help="films: drop whole films of the excluded plans; segments: drop only overlapping segments")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--split", choices=SPLITS, default="val", help="val = test set (default), train = dev set (T98)")
    ap.add_argument("--max-total", type=int, default=MAX_SEGMENTS)
    ap.add_argument("--max-per-action", type=int, default=MAX_PER_ACTION)
    ap.add_argument("--max-per-film", type=int, default=MAX_PER_FILM)
    ap.add_argument("--sampler", choices=SAMPLERS, default="eval", help="eval = evaluation rules (default), train = T123")
    a = ap.parse_args(argv)
    films, ex_segs = read_exclusions(a.exclude_plan, a.exclude_mode)
    plan, text = build_plan(pathlib.Path(a.labels), a.seed, a.split, a.max_total, a.max_per_action, a.max_per_film,
                            films, ex_segs, a.sampler)
    print(text)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"]:
        main(sys.argv[1:])
    else:
        raise SystemExit(__doc__)
