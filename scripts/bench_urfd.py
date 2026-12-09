"""URFD fall benchmark set (UR Fall Detection Dataset, Kepski and Kwolek): 30 Fall clips and 40 ADL clips, clip-level labels.

    modal run scripts/bench_urfd.py::fetch_main        (CPU: the camera .mp4 files to Volume lv-bench /falls/urfd, restartable;
                                                       data/falls/urfd_manifest.json locally, metadata only, no video)
    python-ml scripts/bench_urfd.py build              (CPU: configs/bench_urfd_v1.json from data/falls/urfd_manifest.json)

The set file has the schema of `bench_charades.load_set`, so `bench_charades.py::bench_main` runs it as any other set.
Only stdlib (+ modal) at the top level.
"""
import argparse
import json
import pathlib
import re
import sys
import urllib.parse

try:
    import modal
except ImportError:  # the tests and the build command need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

SET_NAME = "bench_urfd_v1"
SET_PATH = ROOT / "configs" / f"{SET_NAME}.json"
MANIFEST_PATH = ROOT / "data" / "falls" / "urfd_manifest.json"
URFD_URL = "https://fenix.ur.edu.pl/mkepski/ds/uf.html"
URFD_DIR = "falls/urfd"
N_FALL, N_ADL = 30, 40
BEFORE_S, AFTER_S = 1.0, 2.0              # the catch window [start - 1 s, end + 2 s], as bench_charades
RULE_ID = "fall"

_HREF = re.compile(r"""href\s*=\s*["']([^"']+\.mp4)["']""", re.IGNORECASE)
_NAME = re.compile(r"^(fall|adl)-(\d+)-cam(\d+)\.mp4$", re.IGNORECASE)

# ------------------------------------------------------------------ the set (tested)


def parse_urfd_links(html: str, base_url: str = URFD_URL) -> list[dict]:
    """The URFD page's .mp4 links named fall-NN-camK.mp4 or adl-NN-camK.mp4 -> one dict per file (kind "Fall" or "ADL", video
    stem, absolute url, Volume path), deduplicated by file name, Fall first, then ADL, each by sequence and camera number."""
    seen: dict[str, dict] = {}
    for href in _HREF.findall(html):
        name = urllib.parse.urlparse(href).path.rsplit("/", 1)[-1]
        m = _NAME.match(name)
        if not m or name in seen:
            continue
        seen[name] = {"kind": "Fall" if m.group(1).lower() == "fall" else "ADL", "video": name[:-len(".mp4")],
                      "url": urllib.parse.urljoin(base_url, href), "path": f"{URFD_DIR}/{name}",
                      "_key": (0 if m.group(1).lower() == "fall" else 1, int(m.group(2)), int(m.group(3)))}
    out = sorted(seen.values(), key=lambda d: d["_key"])
    for d in out:
        del d["_key"]
    return out


def _pair(entry: dict) -> dict:
    pos = entry["kind"] == "Fall"
    length = float(entry["length_s"])
    return {"video": entry["video"], "rule": RULE_ID, "label": "pos" if pos else "neg", "length_s": length, "scene": "urfd",
            "path": entry["path"], "intervals": [[0.0, length]] if pos else []}


def build_urfd_doc(manifest: list[dict]) -> dict:
    """The set file from the fetch manifest (entries of `parse_urfd_links` plus `length_s`): N_FALL positive and N_ADL negative
    pairs of one rule, alternating pos, neg, pos, neg ... with the remaining negatives at the end. A Fall clip's interval is the
    whole clip [0, length_s]: URFD labels Fall / ADL per clip, the usual URFD evaluation. ValueError on an empty manifest, on
    other counts, or on a clip without a positive length."""
    if not manifest:
        raise ValueError("empty URFD manifest")
    falls = [e for e in manifest if e.get("kind") == "Fall" and "-cam0" in str(e.get("video", ""))]
    adls = [e for e in manifest if e.get("kind") == "ADL" and "-cam0" in str(e.get("video", ""))]
    if not falls and not adls:
        falls = [e for e in manifest if e.get("kind") == "Fall"]
        adls = [e for e in manifest if e.get("kind") == "ADL"]
    if len(falls) != N_FALL or len(adls) != N_ADL:
        raise ValueError(f"URFD manifest: {len(falls)} Fall and {len(adls)} ADL clips, {N_FALL} and {N_ADL} needed")
    bad = [e.get("video") for e in falls + adls if not e.get("length_s") or float(e["length_s"]) <= 0]
    if bad:
        raise ValueError(f"URFD manifest: no positive length_s for {bad}")
    pos, neg = [_pair(e) for e in falls], [_pair(e) for e in adls]
    pairs = []
    for i in range(max(len(pos), len(neg))):
        pairs += pos[i:i + 1] + neg[i:i + 1]
    return {"name": SET_NAME,
            "source": {"dataset": "UR Fall Detection Dataset (URFD), Kepski and Kwolek, University of Rzeszow",
                       "page": URFD_URL, "volume": "lv-bench", "videos": f"/{URFD_DIR}/<video>.mp4",
                       "labels": "clip-level Fall / ADL as URFD provides them: a Fall clip's interval is [0.0, length_s], an ADL "
                                 "clip has none; this matches the standard URFD evaluation in the literature"},
            "draw": {"positives": f"all {N_FALL} Fall clips", "negatives": f"all {N_ADL} ADL clips",
                     "order": "pos, neg alternating, the remaining negatives at the end",
                     "filter": "files named fall-NN-camK.mp4 or adl-NN-camK.mp4 on the URFD page, deduplicated by name"},
            "scoring": {"before_s": BEFORE_S, "after_s": AFTER_S},
            "rules": [{"id": RULE_ID, "classes": ["Falling"], "class_names": ["Falling (clip-level)"], "sentence": "falls",
                       "near": []}],
            "pairs": pairs}


def build_main(manifest_path=MANIFEST_PATH, out=SET_PATH) -> dict:
    doc = build_urfd_doc(json.loads(pathlib.Path(manifest_path).read_text()))
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{out}: {len(doc['pairs'])} pairs ({sum(p['label'] == 'pos' for p in doc['pairs'])} pos)")
    return doc


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-urfd")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench, mounted at /vol (= modal_live BENCH)
    _NEEDS = ("modal_attrib.py", "modal_bac_vllm.py", "modal_live.py")
    _fetch_image = modal.Image.debian_slim(python_version="3.12").pip_install("av==19.0.2")
    for _n in _NEEDS:
        _fetch_image = _fetch_image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")

    @app.function(image=_fetch_image, volumes={L.BENCH: vol}, cpu=2, memory=4096, timeout=1800, retries=0, max_containers=1)
    def fetch_remote() -> list[dict]:
        """The URFD page, its camera .mp4 files to /vol/falls/urfd (a file over 1000 bytes is kept), each clip's decoded length,
        and manifest.json beside them; the Volume is committed once at the end."""
        import shutil
        import urllib.request

        import av

        def get(url: str):
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lv-bench-urfd"}), timeout=120)
        vol.reload()
        with get(URFD_URL) as r:
            html = r.read().decode("utf-8", errors="replace")
        manifest = parse_urfd_links(html, URFD_URL)
        root = pathlib.Path(L.BENCH, URFD_DIR)
        root.mkdir(parents=True, exist_ok=True)
        for e in manifest:
            dst = pathlib.Path(L.BENCH, e["path"])
            if not (dst.is_file() and dst.stat().st_size > 1000):
                tmp = dst.with_suffix(".part")
                with get(e["url"]) as r, open(tmp, "wb") as fh:
                    shutil.copyfileobj(r, fh)
                tmp.replace(dst)
            e["bytes"] = dst.stat().st_size
            with av.open(str(dst)) as c:
                st = c.streams.video[0]
                if st.duration is not None and st.time_base is not None:
                    e["length_s"] = round(float(st.duration * st.time_base), 3)
                elif c.duration is not None:
                    e["length_s"] = round(c.duration / 1_000_000, 3)
                else:
                    e["length_s"] = None
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        vol.commit()
        return manifest

    @app.local_entrypoint()
    def fetch_main():
        """The fetch on Modal; the manifest (metadata only) to data/falls/urfd_manifest.json."""
        manifest = fetch_remote.remote()
        summary = {"files": len(manifest), "Fall": sum(e["kind"] == "Fall" for e in manifest),
                   "ADL": sum(e["kind"] == "ADL" for e in manifest),
                   "no_length": [e["video"] for e in manifest if not e.get("length_s")],
                   "bytes": sum(e.get("bytes", 0) for e in manifest)}
        print(json.dumps(summary, indent=1))
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"{MANIFEST_PATH}: {len(manifest)} entries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="configs/bench_urfd_v1.json from data/falls/urfd_manifest.json")
    b.add_argument("--manifest", default=str(MANIFEST_PATH))
    b.add_argument("--out", default=str(SET_PATH))
    args = ap.parse_args()
    if args.cmd == "build":
        build_main(args.manifest, args.out)
