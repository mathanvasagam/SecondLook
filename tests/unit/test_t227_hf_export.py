"""T227: scripts/modal_hf_export.py: the secret scan, the code archive, the plan and the upload with a fake Hugging Face hub. No Modal, no network."""
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_hf_export as M
from secondlook.control import recovery
from secondlook.control import restore as R

LIVE_KEY = "live-key-" + "k" * 24          # made up; the real key is never in a test
HF_TOKEN = "hf_" + "A" * 34


def SHA(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def scanner():
    return M.Scanner([LIVE_KEY, "confirm-" + "c" * 20])


# ---------------------------------------------------------------- scan

@pytest.mark.parametrize("name,rule", [(".env", "env file"), ("a/b/.env.local", "env file"), ("phone/camapp/release.keystore", "keystore"),
                                       ("x/app.jks", "keystore"), ("k/server.pem", "pem file"), ("dir/live_key", "key file"),
                                       ("lvapp.keystore.pass", "keystore password file")])
def test_hf_export_scan_names(name, rule):
    assert rule in [r for _, r in scanner().scan_name(name)]


def test_hf_export_scan_clean_names():
    for n in ("src/secondlook/live.py", "docs/key_points.md", "models/Qwen/Qwen3-VL-4B-Instruct/config.json", "tests/unit/test_env.py"):
        assert scanner().scan_name(n) == []


def test_hf_export_scan_content_rules():
    s = scanner()
    assert ("f", "Hugging Face token") in s.scan_bytes(b"token = " + HF_TOKEN.encode(), "f")
    assert ("f", "Modal token id") in s.scan_bytes(b"MODAL_TOKEN_ID=ak-" + b"x" * 22, "f")
    assert ("f", "Modal token secret") in s.scan_bytes(b"s: as-" + b"y" * 22, "f")
    assert ("f", "private key block") in s.scan_bytes(b"-----BEGIN RSA " + b"PRIVATE KEY-----\nabc", "f")
    assert ("f", "value of a live secret") in s.scan_bytes(b"x " + LIVE_KEY.encode() + b" y", "f")
    assert s.scan_bytes(b"has-" + b"z" * 30 + b" class-" + b"w" * 30 + b" hf_short", "f") == []      # no word boundary, too short


def test_hf_export_scan_finds_value_across_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "CHUNK", 64)
    s = scanner()
    for cut in range(1, len(LIVE_KEY)):
        data = b"a" * (64 - cut) + LIVE_KEY.encode() + b"b" * 100
        assert ("f", "value of a live secret") in s.scan_stream(io.BytesIO(data), "f"), cut
    h = hashlib.sha256()
    s.scan_stream(io.BytesIO(b"q" * 1000), "f", h)
    assert h.hexdigest() == SHA(b"q" * 1000)


def test_hf_export_scan_short_values_are_not_used():
    assert M.Scanner(["abc", "", None]).values == []


def test_hf_export_check_scan_aborts_without_printing_content(capsys):
    logged = []
    found = scanner().scan_bytes(b"k=" + LIVE_KEY.encode(), "src/a.py")
    with pytest.raises(M.ExportError) as e:
        M.check_scan(found, logged.append)
    text = " ".join(logged) + str(e.value)
    assert "src/a.py" in text and LIVE_KEY not in text and "live secret" in text
    M.check_scan([], logged.append)       # nothing found: no error


def test_hf_export_secret_values_from_env():
    env = {"HF_TOKEN": " " + HF_TOKEN + "\n", "LV_LIVE_KEY": LIVE_KEY, "OTHER": "x"}
    assert M.secret_values(env) == [HF_TOKEN, LIVE_KEY]


# ---------------------------------------------------------------- code archive

def make_tar(files: dict, links=()) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in files.items():
            i = tarfile.TarInfo(name)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
        for name, target in links:
            i = tarfile.TarInfo(name)
            i.type, i.linkname = tarfile.SYMTYPE, target
            t.addfile(i)
    return buf.getvalue()


@pytest.mark.parametrize("path,out", [("src/a.py", False), ("data/x.csv", True), ("shards/s0.tar", True), ("logs/run.log", True),
                                      ("logs/m8_REPORT.md", False), ("logs/sub/m8_REPORT.md", True), ("logs/.gitkeep", True),
                                      ("phone/camapp/release.keystore", True), (".env", True), ("cfg/.env.prod", True),
                                      ("keys/live_key", True), ("models/yoloe/x.pt", True), ("tests/unit/test_a.py", False),
                                      ("docs/x.md", False)])
def test_hf_export_code_excluded(path, out):
    assert M.code_excluded(path) is out


def test_hf_export_filter_code_tar():
    raw = make_tar({"src/a.py": b"x = 1\n", "data/big.bin": b"1", "logs/m1_REPORT.md": b"r", "logs/x.log": b"l", ".env": b"A=1",
                    "phone/app.keystore": b"k"}, links=[("link", "src/a.py")])
    blob, info = M.filter_code_tar(raw, scanner())
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        names = [m.name for m in t]
    assert names == ["src/a.py", "logs/m1_REPORT.md"]
    assert info["files"] == 2 and info["excluded"] == 4
    assert M.filter_code_tar(raw, scanner())[0] == blob      # deterministic: the same sha256 the next time


def test_hf_export_filter_code_tar_secret_aborts():
    raw = make_tar({"src/a.py": b"x = 1\n", "docs/n.md": b"key " + LIVE_KEY.encode()})
    with pytest.raises(M.ExportError) as e:
        M.filter_code_tar(raw, scanner())
    assert LIVE_KEY not in str(e.value)


def test_hf_export_repo_code_is_clean():
    """The code that would be uploaded (git archive HEAD of this repository) has no match."""
    try:
        raw = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"git archive not available: {e}")
    _blob, info = M.filter_code_tar(raw, M.Scanner([]))
    assert info["files"] > 100 and info["bytes"] < 200e6


# ---------------------------------------------------------------- the fake hub

class FakeHub:
    def __init__(self, sources=None, private=None, files=None, volume_text=None):
        self.sources = sources or {}       # repo -> {name: bytes}
        self.private = private             # None = the dataset does not exist
        self.files = dict(files or {})     # dataset path -> bytes
        self.commits, self.created, self.downloaded = [], 0, []
        self.flip_after = None             # make the dataset public after this many commits
        self.card = {}
        self.configs = {}

    def dataset_private(self, repo):
        return self.private

    def create_dataset(self, repo):
        self.created += 1
        self.private = True

    def remote_files(self, repo):
        return {p: (len(b), SHA(b)) for p, b in self.files.items()}

    def read_text(self, repo, rel):
        return self.files[rel].decode() if rel in self.files else None

    def commit(self, repo, items, message):
        assert self.private is True
        self.commits.append((message, [rel for _, rel in items]))
        for local, rel in items:
            self.files[rel] = pathlib.Path(local).read_bytes()
        if self.flip_after is not None and len(self.commits) >= self.flip_after:
            self.private = False

    def put_text(self, repo, rel, text):
        assert self.private is True
        self.files[rel] = text.encode()

    def head_sha(self, repo):
        return "h" * 40

    def card_licence(self, repo):
        return self.card.get(repo)

    def source_files(self, repo, revision):
        return [(n, len(b), SHA(b) if len(b) > 4 else None) for n, b in self.sources[repo].items()]

    def source_json(self, repo, revision, name):
        return self.configs[repo]

    def download(self, repo, revision, names, dest):
        self.downloaded.append((repo, list(names)))
        out = {}
        for n in names:
            p = pathlib.Path(dest, n)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.sources[repo][n])
            out[n] = p
        return out


MODELS = (M.ModelSrc("org/base", licence="MIT"),
          M.ModelSrc("org/adapter", patterns=("4b/*",)),
          M.ModelSrc("org/tts", gated=True, volume=False, derive="parler_text_encoder", revision="r" * 40))
SOURCES = {"org/base": {"config.json": b"{}", "model.safetensors": b"W" * 100},
           "org/adapter": {"4b/a.bin": b"A" * 50, "8b/a.bin": b"B" * 50},
           "org/tts": {"config.json": b"{}", "model.bin": b"T" * 60},
           "org/enc": {"spiece.model": b"S" * 20, "weights.bin": b"no"}}


def volume(tmp_path):
    v = tmp_path / "vol"
    (v / "models/bac4b_merged").mkdir(parents=True)
    (v / "models/bac4b_merged/m.safetensors").write_bytes(b"M" * 200)
    (v / "models/sam3_trt/l40s").mkdir(parents=True)
    (v / "models/sam3_trt/l40s/e.pt2").write_bytes(b"E" * 300)
    (v / "models/sam3_trt/l40s/e.lock").write_bytes(b"x")
    (v / "hf/hub/models--org--base/refs").mkdir(parents=True)
    (v / "hf/hub/models--org--base/refs/main").write_text("b" * 40 + "\n")
    return v


def weights(tmp_path):
    w = tmp_path / "w"
    for rel, _ in M.LOCAL_WEIGHTS:
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        (w / rel).write_bytes(rel.encode() * 3)
    return w


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MODELS", MODELS)
    monkeypatch.setattr(M, "ENGINE_PATHS", ("models/bac4b_merged", "models/sam3_trt", "models/missing"))
    hub = FakeHub({r: dict(f) for r, f in SOURCES.items()}, private=True)
    hub.configs["org/tts"] = {"text_encoder": {"_name_or_path": "org/enc"}}
    hub.card["org/adapter"] = "apache-2.0"
    logs = []
    kw = {"hub": hub, "scanner": scanner(), "log": logs.append, "volume_root": volume(tmp_path), "weights_root": weights(tmp_path),
          "stage_root": tmp_path / "stage", "code_tar": make_tar({"src/a.py": b"x = 1\n", "data/x": b"1"}), "commit": "c" * 40,
          "now": "2026-11-23T00:00:00Z"}
    return hub, kw, logs


def test_hf_export_dry_run_sizes_and_no_upload(env):
    hub, kw, logs = env
    res = M.run_export("all", True, **kw)
    p = res["parts"]
    assert hub.commits == [] and hub.downloaded == [] and hub.created == 0
    assert p["models"]["files"] == 2 + 1 + 2 + 1 and p["models"]["bytes"] == 2 + 100 + 50 + 2 + 60 + 20     # pattern-filtered; org/enc: *.model only
    assert p["engines"] == {"files": 2, "bytes": 500, "to_upload_bytes": 500}      # the .lock file and the missing folder are not counted
    assert p["code"]["files"] == 1 + len(M.LOCAL_WEIGHTS)      # the archive, and the local weights (T229: five, with the two face models)
    assert "GB to upload" in res["text"] and "total" in res["text"]
    assert any("models/missing is not on the Volume" in line for line in logs)


def test_hf_export_dry_run_without_dataset_creates_nothing(env):
    hub, kw, _ = env
    hub.private = None
    res = M.run_export("models", True, **kw)
    assert hub.created == 0 and "absent" in res["text"]


def test_hf_export_creates_private_dataset_when_absent(env):
    hub, kw, _ = env
    hub.private = None
    M.run_export("models", False, **kw)
    assert hub.created == 1 and hub.private is True


def test_hf_export_refuses_public_dataset(env):
    hub, kw, _ = env
    hub.private = False
    for dry in (True, False):
        with pytest.raises(M.ExportError, match="not private"):
            M.run_export("all", dry, **kw)
    assert hub.commits == [] and hub.created == 0


def test_hf_export_private_checked_before_every_upload(env):
    hub, kw, _ = env
    hub.flip_after = 1                   # the dataset turns public after the first commit
    with pytest.raises(M.ExportError, match="not private"):
        M.run_export("models", False, **kw)
    assert len(hub.commits) == 1


def test_hf_export_full_run_and_manifest(env):
    hub, kw, _ = env
    M.run_export("all", False, **kw)
    m = json.loads(hub.files["manifest.json"])
    assert m["format"] == 1 and m["git_commit"] == "c" * 40 and m["dataset"] == M.DATASET
    by = {e["path"]: e for e in m["files"]}
    assert set(by) == {"code/secondlook-code.tar.gz", *(f"weights/{r}" for r, _ in M.LOCAL_WEIGHTS),
                       "models/org/base/config.json", "models/org/base/model.safetensors", "models/org/adapter/4b/a.bin",
                       "models/org/tts/config.json", "models/org/tts/model.bin", "models/org/enc/spiece.model",
                       "volumes/lv-bench/models/bac4b_merged/m.safetensors", "volumes/lv-bench/models/sam3_trt/l40s/e.pt2"}
    for e in m["files"]:
        assert e["sha256"] == SHA(hub.files[e["path"]]) and e["size"] == len(hub.files[e["path"]])
        assert e["licence"] and "source" in e
    base = by["models/org/base/model.safetensors"]
    assert base["source"] == {"repo": "org/base", "revision": "b" * 40, "revision_from": "refs/main of the Volume's HF cache",
                              "file": "model.safetensors"}
    assert base["restore"] == {"volume": "lv-bench", "path": f"hf/hub/models--org--base/snapshots/{'b' * 40}/model.safetensors"}
    assert by["models/org/adapter/4b/a.bin"]["licence"] == "apache-2.0" and by["models/org/adapter/4b/a.bin"]["licence_source"] == "repo card"
    assert by["models/org/base/config.json"]["licence_source"] == "static, unverified"
    assert by["models/org/tts/model.bin"]["gated"] is True and "restore" not in by["models/org/tts/model.bin"]
    assert by["models/org/tts/model.bin"]["source"]["revision"] == "r" * 40
    assert by["models/org/adapter/4b/a.bin"]["source"]["revision_from"].startswith("head of the hub")
    assert by["volumes/lv-bench/models/sam3_trt/l40s/e.pt2"]["restore"] == {"volume": "lv-bench", "path": "models/sam3_trt/l40s/e.pt2"}
    assert m["models"]["org/base"]["revision"] == "b" * 40 and m["models"]["org/tts"]["pinned"] is True
    assert "org/enc" in m["models"]
    assert not any(p.startswith("data/") for p in hub.files)
    R.parse_manifest(hub.files["manifest.json"].decode())      # restore reads what export writes


def test_hf_export_second_run_skips_what_is_there(env):
    hub, kw, _ = env
    M.run_export("all", False, **kw)
    n = len(hub.commits)
    hub.downloaded.clear()
    M.run_export("all", False, **kw)
    # LFS files (metadata sha256, here: more than 4 bytes) are neither downloaded nor uploaded again
    assert [d for d in hub.downloaded if "model.safetensors" in d[1] or "model.bin" in d[1]] == []
    uploaded = [rel for _, rels in hub.commits[n:] for rel in rels]
    assert not any(x.endswith(("model.safetensors", "e.pt2", "m.safetensors", "code.tar.gz")) for x in uploaded)


def test_hf_export_what_keeps_other_parts_in_the_manifest(env):
    hub, kw, _ = env
    M.run_export("all", False, **kw)
    first = {e["path"] for e in json.loads(hub.files["manifest.json"])["files"]}
    M.run_export("engines", False, **kw)
    assert {e["path"] for e in json.loads(hub.files["manifest.json"])["files"]} == first


def test_hf_export_what_is_checked(env):
    _hub, kw, _ = env
    with pytest.raises(M.ExportError, match="choose from"):
        M.run_export("weights", True, **kw)


def test_hf_export_scan_hit_in_an_engine_file_uploads_nothing_more(env, tmp_path):
    hub, kw, logs = env
    (kw["volume_root"] / "models/bac4b_merged/leak.json").write_text('{"k": "' + LIVE_KEY + '"}')
    with pytest.raises(M.ExportError, match="secret scan"):
        M.run_export("engines", False, **kw)
    assert hub.commits == [] and "manifest.json" not in hub.files
    assert not any(LIVE_KEY in str(x) for x in logs)


def test_hf_export_scan_hit_in_code_stops_before_any_upload(env):
    hub, kw, _ = env
    kw["code_tar"] = make_tar({"docs/a.md": b"token " + HF_TOKEN.encode()})
    with pytest.raises(M.ExportError, match="secret scan"):
        M.run_export("all", False, **kw)
    assert hub.commits == [] and hub.downloaded == []


def test_hf_export_scan_hit_in_a_model_file(env):
    hub, kw, _ = env
    hub.sources["org/base"]["model.safetensors"] = b"x" * 10 + LIVE_KEY.encode()
    with pytest.raises(M.ExportError, match="secret scan"):
        M.run_export("models", False, **kw)
    assert hub.commits == []


def test_hf_export_downloaded_file_must_match_the_hub_sha(env):
    hub, kw, _ = env
    real = hub.download

    def corrupt(repo, rev, names, dest):
        out = real(repo, rev, names, dest)
        for p in out.values():
            p.write_bytes(p.read_bytes() + b"!")
        return out
    hub.download = corrupt
    with pytest.raises(M.ExportError, match="sha256 differs"):
        M.run_export("models", False, **kw)


def test_hf_export_batches(env, monkeypatch):
    hub, kw, _ = env
    monkeypatch.setattr(M, "BATCH_FILES", 2)
    M.run_export("engines", False, **kw)
    assert [len(c[1]) for c in hub.commits] == [2]
    hub.files.clear()
    monkeypatch.setattr(M, "BATCH_BYTES", 250)
    hub.commits.clear()
    M.run_export("engines", False, **kw)
    assert [len(c[1]) for c in hub.commits] == [1, 1]


# ---------------------------------------------------------------- constants and files

def test_hf_export_constants_agree_with_the_live_app():
    import modal_live as L
    import modal_vjlm_vllm as V
    assert M.DATASET == R.DATASET and M.MANIFEST == R.MANIFEST and M.FORMAT == R.FORMAT
    assert M.VOLUME == R.VOL_BENCH == L.BENCH_VOLUME and M.MOUNT == L.BENCH
    assert M.PARLER_VENV == L.PARLER_VENV
    by = {m.repo: m for m in M.MODELS}
    assert set(by) >= {L.DEFAULT_MODEL, L.PARLER_REPO, L.KOKORO_REPO, "facebook/sam3", "openai/whisper-large-v3-turbo", V.MODEL_ID}
    assert by[V.MODEL_ID].revision == V.REVISION
    assert set(by[L.KOKORO_REPO].patterns) == set(L.KOKORO_FILES)
    assert by["facebook/sam3"].gated and by[L.PARLER_REPO].gated
    assert [r for r, _ in M.LOCAL_WEIGHTS] == list(L.WEIGHTS)
    assert M.SECRETS[:3] == (L.SECRET_HF, L.SECRET_KEY, L.SECRET_CONFIRM) and L.SECRET_FACE in M.SECRETS     # T326: all six of Setup
    assert dict(zip(M.SECRETS, M.SECRET_ENV)) == recovery.SECRETS
    assert R.SECRET_HF == L.SECRET_HF and R.VOL_DATA == L.DATA_VOLUME


def test_hf_export_engine_paths_are_volume_paths_of_the_live_app():
    """The folders read from the source text (these scripts refuse to be imported without a GPU flag): ENGINE_DIR / MERGED_PATH = f"{V}/<path>"."""
    import re
    for fn, name in (("modal_vjlm_confirm.py", "MERGED_PATH"), ("modal_sam3_trt.py", "ENGINE_DIR"), ("modal_vjepa_trt.py", "ENGINE_DIR"),
                     ):
        text = (ROOT / "scripts" / fn).read_text()
        m = re.search(rf'^{name} *= *f"\{{V\}}/([^"]+)"', text, re.MULTILINE)
        if m is None:
            pytest.fail(f"{name} not found in {fn}")
        assert m.group(1) in M.ENGINE_PATHS, (fn, m.group(1))
    lm = re.search(r'^LM_DIR *= *"/([^"]+)"', (ROOT / "scripts" / "modal_vjlm_vllm.py").read_text(), re.MULTILINE)
    assert lm and lm.group(1) in M.ENGINE_PATHS
    assert "cache/vllm" in M.ENGINE_PATHS and "cache/parler" in M.ENGINE_PATHS


def test_hf_export_requirements_hold_every_pin_of_the_image():
    import modal_live as L
    text = (ROOT / "requirements.txt").read_text()
    import re

    def norm(pin):        # PEP 503 names: pip freeze writes torch_tensorrt for torch-tensorrt
        name, _, ver = pin.strip().partition("==")
        return re.sub(r"[-_.]+", "-", name).lower() + "==" + ver

    lines = {norm(x) for x in text.splitlines() if x.strip() and not x.startswith("#")}
    exact = [p for p in (*L.IMAGE_PIP, *L.IMAGE_PIP_INPROC) if "==" in p]
    assert exact and all(norm(p) in lines for p in exact), [p for p in exact if norm(p) not in lines]
    parler = (ROOT / "requirements-parler.txt").read_text()
    for p in L.PARLER_PIP:
        if "==" in p or p.startswith("git+"):
            assert p in parler
    assert "huggingface_hub" in (ROOT / "requirements-dev.txt").read_text()
    for p in L.IMAGE_PIP_NODEPS:
        assert p.split("==")[-1] in text         # named in the comment with its version / URL


def test_hf_export_split_freeze():
    out = "### venv: main\nvllm==0.34.0\nnumpy==2.0.0\n\n### venv: parler\ntransformers==4.46.1\n"
    assert M.split_freeze(out) == {"main": "vllm==0.34.0\nnumpy==2.0.0\n", "parler": "transformers==4.46.1\n"}
    assert M.freeze_header("main", "23 Nov 2026").startswith("# `pip freeze` of the main venv")


def test_hf_export_container_import_check(tmp_path):
    """The script alone in an empty folder (as in a container: stdlib + modal, no repo): imports, `check` prints `check ok`, exit 0."""
    d = tmp_path / "box"
    d.mkdir()
    (d / "modal_hf_export.py").write_text((ROOT / "scripts" / "modal_hf_export.py").read_text())
    env = {**os.environ, M.SECRETS_VAR: json.dumps(M._SETUP_SECRETS)}      # T326: the images carry the Secret list the laptop derived
    p = subprocess.run([sys.executable, "-I", str(d / "modal_hf_export.py"), "check"], cwd=d, check=False, capture_output=True, text=True, timeout=120,
                       env=env)
    assert p.returncode == 0, p.stderr[-800:]
    assert p.stdout.strip().endswith("check ok")
    q = subprocess.run([sys.executable, "-c", "import modal_hf_export; print(len(modal_hf_export.SECRETS))"], cwd=d, check=False,
                       capture_output=True, text=True, timeout=120, env=env)
    assert q.returncode == 0, q.stderr[-800:]
    assert q.stdout.split()[-1] == str(len(M.SECRETS)) == "6"      # T326: the container mounts the same six as the laptop
