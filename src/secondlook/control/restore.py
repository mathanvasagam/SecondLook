"""Restore a new Modal account from a private Hugging Face dataset (`LV_HF_DATASET`).

`restore_from_hf(account_env, log)` is called by T225's Setup job. On the target account (its token pair is in `account_env`, handed to the
child processes only) it creates the Volumes, creates the Secrets from the values passed in, and copies the files of the dataset's
`manifest.json` into the Volumes in a Modal container (cloud to cloud, size checked: no file is hashed, so a re-run does not read back
the 55 GB already there). It can be run again: a file of the manifest's size is reused.

Only the standard library is imported at the top level (the export script loads this file in a container). The Hugging Face API and the Modal
account are reached through two small objects (`HfHub`, `CliModalOps`) that the tests replace with fakes.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

DATASET_ENV = "LV_HF_DATASET"
DATASET = os.environ.get(DATASET_ENV, "").strip()   # dataset repo (private); = scripts/modal_hf_export.DATASET (a test compares them)
MANIFEST = "manifest.json"                     # at the root of the dataset
FORMAT = 1
VOL_BENCH, VOL_DATA = "lv-bench", "lv-live-data"      # = modal_live.BENCH_VOLUME / DATA_VOLUME
SECRET_HF = "lv-hf"                            # holds HF_TOKEN
RESULT_PREFIX = "LV_RESTORE_RESULT "           # the copy step's last stdout line: JSON {copied, skipped, bytes}
CHUNK = 8 * 1024 * 1024
SCRIPT = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "modal_hf_export.py"
REQUIRED_ENV = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN")
ENV_VAR = "MODAL_ENVIRONMENT"                  # T302: the target environment of the Modal client (unset: the workspace's default one)
# T302: the public models the live load path opens from the HF cache of lv-bench (/vol/hf), fetched BY ID at these revisions when the
# dataset's manifest does not hold them at the same revision (= the pinned MODELS of scripts/modal_hf_export.py; a test compares them):
# the FP8 proposer (T296), the FP8 speech-to-text (T296) and V-JEPA-LM (its encoder and processor; the language model is on the Volume).
# SAM 3 (facebook/sam3) is gated: it comes from the dataset only.
HUB_MODELS = (("Qwen/Qwen3-VL-4B-Instruct-FP8", "fefbb44cbcce8d1bb7e20b920b94f77432b3446d"),
              ("RedHatAI/whisper-large-v3-turbo-FP8-dynamic", "e72a6dca29d039a5c9ea13e622e496ca61e85c34"),
              ("kkt94/Llama-V-JEPA-LM-Qwen3-1.7B", "46acea21e14fa86b67d2b5787db1d77fea01699a"))


class RestoreError(RuntimeError):
    pass


def require_dataset(repo: str = "") -> str:
    """Resolve the private HF dataset repo (`owner/name`) or raise a clear RestoreError."""
    ds = (repo or os.environ.get(DATASET_ENV, "") or DATASET).strip()
    if not ds or ds.count("/") != 1:
        raise RestoreError(f"Set {DATASET_ENV}=<hf-user>/<dataset-name> to point to your private Hugging Face dataset.")
    return ds


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def safe_rel(p: str) -> str:
    """A relative path without `..`, a drive or a leading slash (manifest paths become file names on a Volume)."""
    parts = p.replace("\\", "/").split("/")
    if not p or p.startswith("/") or ":" in parts[0] or any(x in ("", ".", "..") for x in parts):
        raise RestoreError(f"unsafe path in the manifest: {p!r}")
    return "/".join(parts)


def hub_cache_dir(repo: str) -> str:
    """The Hugging Face cache folder of a model repo under the Volume's `hf/hub` (HF_HOME=/vol/hf, HF_HUB_CACHE=/vol/hf/hub)."""
    return "hf/hub/models--" + repo.replace("/", "--")


def snapshot_path(repo: str, revision: str, filename: str) -> str:
    return f"{hub_cache_dir(repo)}/snapshots/{revision}/{filename}"


def parse_manifest(text: str) -> dict:
    """Validate `manifest.json`: format, every file has path, size, sha256 (64 hex), and every restore target is a safe relative path."""
    m = json.loads(text)
    if m.get("format") != FORMAT:
        raise RestoreError(f"manifest format {m.get('format')!r}, expected {FORMAT}")
    seen = set()
    for e in m.get("files", []):
        for k in ("path", "size", "sha256", "part"):
            if k not in e:
                raise RestoreError(f"manifest entry without {k!r}: {e.get('path')!r}")
        safe_rel(e["path"])
        s = e["sha256"]
        if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
            raise RestoreError(f"bad sha256 for {e['path']!r}")
        if e["path"] in seen:
            raise RestoreError(f"duplicate path {e['path']!r}")
        seen.add(e["path"])
        r = e.get("restore")
        if r is not None:
            safe_rel(r["path"])
            if not r.get("volume"):
                raise RestoreError(f"restore target without a volume: {e['path']!r}")
    return m


def restore_entries(manifest: dict) -> dict[str, list[dict]]:
    """The files that go to a Volume, grouped by Volume name."""
    out: dict[str, list[dict]] = {}
    for e in manifest.get("files", []):
        r = e.get("restore")
        if r:
            out.setdefault(r["volume"], []).append(e)
    return out


def hub_refs(manifest: dict, volume: str) -> dict[str, str]:
    """`refs/main` of each model repo that has files on `volume`: {cache path of refs/main: revision}."""
    out = {}
    for repo, info in manifest.get("models", {}).items():
        if info.get("volume") == volume and info.get("revision"):
            out[f"{hub_cache_dir(repo)}/refs/main"] = info["revision"]
    return out


def hub_plan(manifest: dict, volume: str = VOL_BENCH, models=HUB_MODELS) -> list[dict]:
    """T302: the public live models to fetch by id into `volume`'s HF cache: those the manifest does not list for `volume` at the same
    revision. -> [{"repo", "revision"}]."""
    if volume != VOL_BENCH:
        return []
    have = manifest.get("models", {})
    return [{"repo": r, "revision": rev} for r, rev in models
            if not (have.get(r, {}).get("volume") == volume and have.get(r, {}).get("revision") == rev)]


def hub_plan_refs(plan: list[dict]) -> dict[str, str]:
    """`refs/main` of each model fetched by id (as `hub_refs` does for the dataset's models)."""
    return {f"{hub_cache_dir(m['repo'])}/refs/main": m["revision"] for m in plan}


def make_redactor(values):
    """A function that blanks every secret value in a text (values shorter than 4 characters are not secrets)."""
    vals = sorted({str(v) for v in values if v is not None and len(str(v)) >= 4}, key=len, reverse=True)

    def redact(text: str) -> str:
        for v in vals:
            text = text.replace(v, "***")
        return text
    return redact


# ------------------------------------------------------------------ the copy, run inside a container of the target account

def copy_into_volume(root, entries, refs, fetch, log=print, commit=None, hub=(), hub_fetch=None) -> dict:
    """Copy `entries` (manifest dicts with `restore.path`) under `root` (the Volume mount). `fetch(path_in_dataset, dest_file)` downloads
    one file. A file of the manifest's size is skipped (nothing is hashed: reading back tens of GB made a Setup slow); a downloaded file of
    another size (a cut transfer) is deleted and is an error.
    T302: `hub` [{repo, revision}] are fetched by id with `hub_fetch(repo, revision)` (the HF cache skips the files it has).
    `refs` {relative path: text} are written when different. `commit()` publishes the Volume. -> {copied, skipped, bytes, hub}."""
    if hub and hub_fetch is None:
        raise RestoreError("models to fetch by id, but no hub_fetch")
    root = pathlib.Path(root)
    copied = skipped = nbytes = 0
    for e in entries:
        dest = root / safe_rel(e["restore"]["path"])
        if dest.is_file() and dest.stat().st_size == e["size"]:
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        fetch(e["path"], tmp)
        got = tmp.stat().st_size if tmp.is_file() else -1
        if got != e["size"]:
            tmp.unlink(missing_ok=True)
            raise RestoreError(f"size mismatch after download: {e['path']} ({got} bytes, manifest {e['size']})")
        os.replace(tmp, dest)
        copied += 1
        nbytes += e["size"]
        log(f"restored {e['restore']['path']} ({e['size']} bytes)")
    for m in hub:
        hub_fetch(m["repo"], m["revision"])
        log(f"fetched by id: {m['repo']} @ {m['revision'][:12]}")
    for rel, text in refs.items():
        p = root / safe_rel(rel)
        if not p.is_file() or p.read_text() != text:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    if commit is not None:
        commit()
    return {"copied": copied, "skipped": skipped, "bytes": nbytes, **({"hub": len(hub)} if hub else {})}


# ------------------------------------------------------------------ the two outside worlds

class HfHub:
    """The dataset on Hugging Face (needs `huggingface_hub`, imported when first used)."""

    def __init__(self, token: str, repo: str = DATASET) -> None:
        self.token, self.repo = token, repo

    def dataset_private(self, repo: str):
        """True / False, or None when the dataset does not exist."""
        from huggingface_hub import HfApi
        try:
            return bool(HfApi(token=self.token).dataset_info(repo).private)
        except Exception as e:  # not found; any other error is raised
            if type(e).__name__ in ("RepositoryNotFoundError", "RepoNotFoundError", "GatedRepoError") or "404" in str(e):
                return None
            raise

    def read_manifest(self, repo: str) -> str:
        from huggingface_hub import hf_hub_download
        with tempfile.TemporaryDirectory() as d:
            p = hf_hub_download(repo, MANIFEST, repo_type="dataset", token=self.token, local_dir=d)
            return pathlib.Path(p).read_text()

    def download(self, repo: str, path: str, dest) -> None:
        """One dataset file to `dest` (fetched into a temporary folder next to it first, so a half download never has the final name)."""
        import shutil

        from huggingface_hub import hf_hub_download
        dest = pathlib.Path(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as d:
            shutil.move(hf_hub_download(repo, path, repo_type="dataset", token=self.token, local_dir=d), dest)


class CliModalOps:
    """The target Modal account, reached through child processes of `scripts/modal_hf_export.py` that get the token pair in their
    environment (never in argv, never logged). Secret values go to the child's stdin."""

    def __init__(self, account_env, log=print, run=subprocess.run, python: str | None = None, script=SCRIPT, redact=None) -> None:
        self.env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", DATASET_ENV) if k in os.environ}
        self.env["MODAL_TOKEN_ID"] = account_env["MODAL_TOKEN_ID"]
        self.env["MODAL_TOKEN_SECRET"] = account_env["MODAL_TOKEN_SECRET"]
        if account_env.get(ENV_VAR):      # T302: the target environment (Volumes, Secrets and apps are per environment)
            self.env[ENV_VAR] = account_env[ENV_VAR]
        from secondlook.control.runner import (
            image_builder_version,  # a new workspace's newer default is refused by this client
        )
        self.env["MODAL_IMAGE_BUILDER_VERSION"] = os.environ.get("MODAL_IMAGE_BUILDER_VERSION") or image_builder_version()
        self.log, self.run, self.python, self.script = log, run, python or sys.executable, str(script)
        self.redact = redact or make_redactor([account_env["MODAL_TOKEN_ID"], account_env["MODAL_TOKEN_SECRET"]])

    def _call(self, args: list[str], stdin: str | None = None) -> str:
        p = self.run([self.python, *args], input=stdin, env=self.env, capture_output=True, text=True, check=False)
        if p.returncode != 0:
            tail = self.redact("\n".join((p.stderr or "").strip().splitlines()[-5:]))
            raise RestoreError(f"{' '.join(args[1:3])} failed (exit {p.returncode}): {tail}")
        return p.stdout

    def volumes(self) -> set[str]:
        return set(json.loads(self._call([self.script, "list-volumes"])))

    def create_volume(self, name: str) -> None:
        self._call([self.script, "create-volume", name])

    def put_secret(self, name: str, values: dict) -> None:
        self._call([self.script, "put-secret", name], stdin=json.dumps(dict(values)))

    def copy(self, volume: str, entries: list, refs: dict, hub: list | None = None) -> dict:
        """Run the copy in a container of the target account (`modal run scripts/modal_hf_export.py::restore_copy`). T302: `hub`, the
        models fetched by id there."""
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d, "plan.json")
            f.write_text(json.dumps({"volume": volume, "entries": entries, "refs": refs, "hub": list(hub or [])}))
            out = self._call(["-m", "modal", "run", f"{self.script}::restore_copy", "--plan-file", str(f)])
        for line in reversed(out.splitlines()):
            if line.startswith(RESULT_PREFIX):
                return json.loads(line[len(RESULT_PREFIX):])
        raise RestoreError(f"the copy into {volume} printed no result line")


# ------------------------------------------------------------------ the entry point

def restore_from_hf(account_env, log=print, *, secrets=None, hf=None, ops=None, dataset: str = DATASET, hub_models=HUB_MODELS,
                    script=SCRIPT) -> dict:
    """Set up the Modal account whose token pair is in `account_env` (MODAL_TOKEN_ID, MODAL_TOKEN_SECRET) from the private dataset.
    `account_env` also holds HF_TOKEN (read access to the dataset). `secrets` {name: {KEY: value}} are created on the account (default:
    `lv-hf` with HF_TOKEN); every value is blanked in `log`. Aborts when the dataset is missing or not private. Idempotent.
    T302: MODAL_ENVIRONMENT in `account_env` selects the target environment (CliModalOps passes it on); the public live models the
    manifest lacks (`hub_plan` of `hub_models`) are fetched by id in the copy container of lv-bench.
    -> {"volumes": [...], "secrets": [names], "files": {volume: {copied, skipped, bytes, hub}}, "hub": [repos fetched by id]}"""
    dataset = require_dataset(dataset)
    missing = [k for k in REQUIRED_ENV if not account_env.get(k)]
    if missing:
        raise ValueError(f"account_env lacks {', '.join(missing)}")
    secrets = {k: dict(v) for k, v in (secrets or {}).items()}
    secrets.setdefault(SECRET_HF, {"HF_TOKEN": account_env["HF_TOKEN"]})
    redact = make_redactor([account_env[k] for k in REQUIRED_ENV] + [v for d in secrets.values() for v in d.values()])
    def say(s) -> None:
        log(redact(str(s)))

    hf = hf if hf is not None else HfHub(account_env["HF_TOKEN"], dataset)
    # `script`: the modal_hf_export.py of the code being deployed (Setup's code dir, where fetch_weights put the weights its images
    # add), not necessarily the copy next to this file (lv-control's baked code has no weights)
    ops = ops if ops is not None else CliModalOps(account_env, say, redact=redact, script=script)

    private = hf.dataset_private(dataset)
    if private is None:
        raise RestoreError(f"dataset {dataset} not found")
    if private is not True:
        raise RestoreError(f"dataset {dataset} is not private: nothing is restored")
    manifest = parse_manifest(hf.read_manifest(dataset))
    groups = restore_entries(manifest)
    hub = hub_plan(manifest, VOL_BENCH, hub_models)
    if hub:
        groups.setdefault(VOL_BENCH, [])
    where = f" (environment {account_env[ENV_VAR]})" if account_env.get(ENV_VAR) else ""
    say(f"manifest: {len(manifest.get('files', []))} files, {sum(len(v) for v in groups.values())} for Volumes; "
        f"{len(hub)} public model(s) fetched by id{where}")

    have = set(ops.volumes())
    wanted = sorted({VOL_BENCH, VOL_DATA, *groups})
    for name in wanted:
        if name in have:
            say(f"volume {name}: exists")
        else:
            ops.create_volume(name)
            say(f"volume {name}: created")
    for name in sorted(secrets):      # the keys are the names; the values stay out of every message
        ops.put_secret(name, secrets[name])
        say(f"secret {name}: set ({len(secrets[name])} keys)")
    files = {}
    for vol in sorted(groups):
        if vol == VOL_BENCH and hub:
            files[vol] = ops.copy(vol, groups[vol], {**hub_refs(manifest, vol), **hub_plan_refs(hub)}, hub)
        else:
            files[vol] = ops.copy(vol, groups[vol], hub_refs(manifest, vol))
        by_id = f", {len(hub)} model(s) by id" if vol == VOL_BENCH and hub else ""
        say(f"volume {vol}: {files[vol]['copied']} copied, {files[vol]['skipped']} already there{by_id}")
    return {"volumes": wanted, "secrets": sorted(secrets), "files": files, "hub": [m["repo"] for m in hub]}
