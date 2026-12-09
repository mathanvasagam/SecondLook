"""T230: the face-decision log (one line per re-entry decision, a minute summary) and GET /api/faces/summary."""
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
import test_t229_face as TF
import test_t229_routes as TR

LINE = re.compile(r"^\[lv-live\] face decision: track (\d+) -> (P\d+|new|unsure) face (none|-?\d+\.\d{3}) body (none|-?\d+\.\d{3}) "
                  r"faces_in_gallery (\d+) ms \d+\.\d$")


def decisions(out: str) -> list[str]:
    return [ln for ln in out.splitlines() if "face decision:" in ln]


def test_a_match_logs_the_label_with_both_scores_and_the_gallery_size(capsys):
    w = TF.World(window_s=300.0)
    w.run(4.0, {1: TF.BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})
    w.run(5.0, {9: TF.BOX1}, {9: 2}, {9: 1})
    lines = decisions(capsys.readouterr().out)
    assert lines and all(LINE.match(ln) for ln in lines)
    last = LINE.match(lines[-1])
    assert last.group(1) == "9" and last.group(2) == "P1" and last.group(3) != "none" and int(last.group(5)) >= 1
    assert w.fm.decision_summary()["total"]["matches"] >= 1


def test_a_disagreeing_face_logs_unsure_and_the_first_person_logs_new(capsys):
    w = TF.World(window_s=300.0)
    w.run(4.0, {1: TF.BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})
    w.run(5.0, {9: TF.BOX1}, {9: 5}, {9: 1})                  # the clothes of P1, another face
    lines = decisions(capsys.readouterr().out)
    assert " track 9 -> unsure " in lines[-1] and LINE.match(lines[-1])
    s = w.fm.decision_summary()["total"]
    assert s["unsure"] == 1 and s["matches"] == 0 and s["new"] >= 1
    assert any(" track 1 -> new " in ln for ln in lines)


def test_lines_carry_no_image_or_embedding(capsys):
    w = TF.World(window_s=300.0)
    w.run(4.0, {1: TF.BOX1}, {1: 2}, {1: 1})
    out = "\n".join(decisions(capsys.readouterr().out)).replace("[lv-live]", "")
    assert out and not re.search(r"[A-Za-z0-9+/=]{40,}|\[|array|emb", out)


def test_without_faces_no_decision_line(capsys):
    w = TF.World(faces=False, window_s=300.0)
    w.run(4.0, {1: TF.BOX1}, {1: 2}, {1: 1})
    assert not decisions(capsys.readouterr().out)


def test_minute_summary_gives_the_change_since_the_last_one(tmp_path, capsys):
    fm = TF.memory(tmp_path, TF.Clock())
    fm.process((1, TF.crop(2), 0.0))
    fm.bind(1, "P1")
    fm.process((1, TF.crop(2), 1.0))
    fm.save()
    fm.log_decision(3, "match", "P1", 0.61234, None, 2.0)
    fm.log_decision(4, "new", "P2", None, 0.2, 4.0)
    fm.log_decision(5, "unsure", "P3", 0.1, 0.9, 6.0)
    line = fm.minute_summary()
    assert "faces seen 2 crops kept 2 matches 1 new 1 unsure 1 cpu_ms p50 4.0 p95 6.0 gallery_bytes " in line
    size = fm.gallery_bytes()
    assert size > 0 and line.endswith(f"gallery_bytes {size}")
    assert "face 0.612 body none" in capsys.readouterr().out
    fm.log_decision(6, "match", "P1", 0.7, 0.7, 1.0)
    fm.minute_summary()
    assert fm.last_minute["matches"] == 1 and fm.last_minute["new"] == 0 and fm.last_minute["cpu_ms_p50"] == 1.0
    assert fm.decision_summary()["total"]["matches"] == 2


def test_summary_route_needs_the_key_and_returns_counters_only():
    fm = TF.memory(None, TF.Clock())
    fm.process((1, TF.crop(2), 0.0))
    fm.log_decision(1, "new", "P1", None, None, 3.0)
    client, key = TR.served_with_faces(fm)
    with client as c:
        assert c.get("/api/faces/summary").status_code == 401
        j = c.get("/api/faces/summary", headers=key).json()
        assert j["total"]["new"] == 1 and j["total"]["faces_seen"] == 1 and j["last_minute"] is None
        assert set(j) == {"total", "last_minute", "people", "faces_in_gallery", "gallery_bytes"}
    off, key = TR.served_with_faces(None)
    with off as c:
        assert c.get("/api/faces/summary", headers=key).status_code == 503


def test_housekeeping_prints_the_summary_every_interval(capsys):
    fm = TF.memory(None, TF.Clock())
    fm.cfg["log"]["summary_every_s"] = 0.0
    fm.start()
    seen = False
    try:
        t0 = time.time()
        while not seen and time.time() - t0 < 5:
            seen = "face summary" in capsys.readouterr().out
            time.sleep(0.1)
    finally:
        fm.stop()
    assert seen
