"""T41: full-dataset fetch on the Volume: move-and-link, restartable download, count check, index, plan (no Modal)."""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import modal_data as md


def test_move_legacy_moves_links_and_keeps_paths_readable(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "clips").mkdir()
    (tmp_path / "videos/a.mp4").write_bytes(b"aaaa")
    (tmp_path / "clips/b.mp4").write_bytes(b"bb")
    (tmp_path / "videos/empty.mp4").write_bytes(b"")
    r = md.move_legacy(tmp_path)
    assert r["moved"] == 2
    dest = tmp_path / "charades/Charades_v1_480"
    assert (dest / "a.mp4").read_bytes() == b"aaaa" and not (dest / "a.mp4").is_symlink()
    link = tmp_path / "videos/a.mp4"
    assert link.is_symlink() and not pathlib.Path(link.readlink()).is_absolute()
    assert link.read_bytes() == b"aaaa" and (tmp_path / "clips/b.mp4").read_bytes() == b"bb"
    assert not (dest / "empty.mp4").exists()
    again = md.move_legacy(tmp_path)  # idempotent
    assert again["moved"] == 0 and again["linked_already"] == 2


def test_move_legacy_existing_destination(tmp_path):
    dest = tmp_path / "charades/Charades_v1_480"
    dest.mkdir(parents=True)
    (tmp_path / "videos").mkdir()
    (dest / "same.mp4").write_bytes(b"12")
    (dest / "diff.mp4").write_bytes(b"123")
    (tmp_path / "videos/same.mp4").write_bytes(b"12")
    (tmp_path / "videos/diff.mp4").write_bytes(b"1")
    r = md.move_legacy(tmp_path)
    assert r["deduplicated"] == 1 and r["kept"] == 1 and r["moved"] == 0
    assert (tmp_path / "videos/same.mp4").is_symlink()
    assert not (tmp_path / "videos/diff.mp4").is_symlink() and (dest / "diff.mp4").read_bytes() == b"123"


def test_fetch_all_skips_existing_retries_and_commits(tmp_path):
    (tmp_path / "have.mp4").write_bytes(b"x")
    (tmp_path / "zero.mp4").write_bytes(b"")  # zero size = not there
    calls, commits = [], []
    flaky = {"n": 0}

    def fetch(n, tmp):
        calls.append(n)
        if n == "flaky":
            flaky["n"] += 1
            if flaky["n"] == 1:
                raise OSError("boom")
        if n == "dead":
            raise OSError("always")
        tmp.write_bytes(b"data")

    names = ["have", "zero", "flaky", "dead", "n1", "n2"]
    r = md.fetch_all(names, tmp_path, fetch, threads=3, retries=1, every=2, commit=lambda: commits.append(1))
    assert "have" not in calls
    assert r["already"] == 1 and r["downloaded"] == 4 and list(r["failed"]) == ["dead"]
    assert (tmp_path / "flaky.mp4").read_bytes() == b"data" and not list(tmp_path.glob(".*.part"))
    assert len(commits) >= 3  # every 2 of 5, plus the end


def test_fetch_all_deadline_stops_new_downloads(tmp_path):
    r = md.fetch_all(["a", "b"], tmp_path, lambda n, t: t.write_bytes(b"x"), deadline=0.0)
    assert r["downloaded"] == 0 and len(r["failed"]) == 2


def test_zip_fetch_uses_member_name_with_stand_in(tmp_path):
    seen = []

    class Z:
        def read(self, name):
            seen.append(name)
            return b"v"
    f = md.make_zip_fetch(opener=Z)
    f("abc", tmp_path / "t")
    assert seen == ["Charades_v1_480/abc.mp4"] and (tmp_path / "t").read_bytes() == b"v"


def test_video_ids_and_count_check(tmp_path):
    names = ["Charades_v1_480/", "Charades_v1_480/B.mp4", "Charades_v1_480/A.mp4", "Charades_v1_480/x/C.mp4", "other.mp4",
             "Charades_v1_480/readme.txt"]
    assert md.video_ids(names) == ["A", "B"]
    (tmp_path / "A.mp4").write_bytes(b"12")
    (tmp_path / "B.mp4").write_bytes(b"")
    assert md.count_videos(tmp_path) == (1, 2)
    assert md.count_videos(tmp_path / "nope") == (0, 0)
    assert not md.too_many_missing(9848 - 49, 9848)  # 0.4975 % missing
    assert md.too_many_missing(9848 - 50, 9848)  # 0.5077 %
    assert not md.too_many_missing(0, 0)


def test_idle_index_and_safe_member():
    names = ["a/", "a/x.mp4", "a/y.MP4", "a/notes.txt", "no_action/1.avi", "top.mp4"]
    assert md.idle_index(names) == {".": 1, "a": 2, "no_action": 1}
    assert md.safe_member("a/b.mp4") and not md.safe_member("../b.mp4") and not md.safe_member("/b.mp4")


def test_fetch_body_runs_parts_writes_index_and_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "_fetch_labels", lambda v, force: {"already": [], "fetched": ["x"], "error": None})
    monkeypatch.setattr(md, "_fetch_idle", lambda v, force: {"folders": 2, "clips": 5, "bytes": 9, "error": None})
    commits = []
    res = md.fetch_body("labels,idle", commit=lambda: commits.append(1), root=str(tmp_path))
    idx = json.loads((tmp_path / "data_index.json").read_text())
    assert idx["datasets"]["idle"]["clips"] == 5 and "date" in idx and idx["sources"]["charades"] == md.CHARADES_ZIP_URL
    assert res["errors"] == {} and commits
    monkeypatch.setattr(md, "_fetch_idle", lambda v, force: {"error": "no network"})
    with pytest.raises(RuntimeError, match="no network"):
        md.fetch_body("idle", root=str(tmp_path))
    with pytest.raises(ValueError):
        md.fetch_body("bogus", root=str(tmp_path))


def test_plan_and_cost_arithmetic():
    assert md.worst_case_usd() == pytest.approx(5400 * (4 * 0.0000131 + 8 * 0.00000222))
    assert md.worst_case_usd() < 1.0
    text = md.plan_text()
    assert "9848 videos" in text and "/charades/Charades_v1_480" in text and "/idle_full" in text and "$0.379" in text
    assert (md.CPU, md.MEM_GIB, md.TIMEOUT, md.THREADS, md.COMMIT_EVERY) == (4, 8, 5400, 32, 500)
