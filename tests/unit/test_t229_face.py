"""T229: passive face memory. Pure rules (retention, pose bins, gallery, combine), the encrypted store, the memory with a stand-in detector
and embedder (no model file), the stable labels with faces, and the settings routes. Model-dependent checks are skipped when the ONNX files
are not in models/face (reason given)."""
import copy
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from secondlook.watch import face as FC
from secondlook.watch import reid as R

DIM = FC.EMBED_DIM


def cfg(**capture):
    c = copy.deepcopy(FC.load_cfg())
    c["capture"].update({"min_quality": 0.0, "min_face_px": 10, "stable_s": 1.0, **capture})
    return c


def unit(i, noise=0.0, seed=0):
    v = np.zeros(DIM, np.float32)
    v[i] = 1.0
    v += np.random.default_rng(seed).normal(0, noise, DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def sample(i, q=0.8, b="frontal", wall=0.0, seed=0, noise=0.0):
    return FC.FaceSample(unit(i, noise, seed), q, b, 0.0, wall)


class XorCipher:
    """A stand-in with the Fernet interface; the file must not contain the plain text."""

    def encrypt(self, b):
        return bytes(x ^ 0x5A for x in b)

    decrypt = encrypt


class FakeDetector:
    def detect(self, bgr):
        h, w = bgr.shape[:2]
        kps = np.array([[w * .35, h * .4], [w * .65, h * .4], [w * .5, h * .55], [w * .38, h * .7], [w * .62, h * .7]], np.float32)
        return [FC.Face((w * .2, h * .2, w * .8, h * .8), 0.95, kps)]


class FakeEmbedder:
    def embed_aligned(self, crops):
        out = np.stack([unit(int(c.mean()) // 10) for c in crops])
        return out.astype(np.float32)


# ------------------------------------------------------------------ config, retention, pose
def test_config_loads_and_rejects_unknown_keys(tmp_path):
    c = FC.load_cfg()
    assert c["gallery"]["quota"].keys() == set(FC.BINS)
    assert FC.parse_retention(c["retention"]["default"]) == 86400.0
    p = tmp_path / "face.yaml"
    p.write_text((ROOT / "configs" / "face.yaml").read_text() + "bogus: 1\n")
    with pytest.raises(ValueError, match="unknown key bogus"):
        FC.load_cfg(p)


@pytest.mark.parametrize("v,secs", [("1h", 3600.0), ("24h", 86400.0), ("1d", 86400.0), ("6d", 6 * 86400.0), ("week", 604800.0),
                                    ("always", None), ({"mode": "hours", "value": 6}, 21600.0), ({"mode": "always"}, None)])
def test_retention_choices(v, secs):
    assert FC.parse_retention(v) == secs


@pytest.mark.parametrize("v", ["0h", "25h", "7d", "0d", "month", "", {"mode": "days", "value": 7}, {"mode": "hours", "value": True},
                               {"mode": "hours"}])
def test_retention_rejects_others(v):
    with pytest.raises(ValueError):
        FC.parse_retention(v)


def test_pose_bins_from_landmarks():
    def kps(nose_dx):
        return np.array([[40, 50], [80, 50], [60 + nose_dx, 70], [45, 90], [75, 90]], np.float32)
    assert FC.pose_bin(kps(0)) == "frontal"
    assert FC.pose_bin(kps(12)) == "right34"
    assert FC.pose_bin(kps(-12)) == "left34"
    assert FC.pose_bin(kps(30)) == "profile" and FC.pose_bin(kps(-30)) == "profile"


# ------------------------------------------------------------------ gallery
def test_gallery_keeps_best_per_bin_and_spreads():
    g = FC.FaceGallery({"frontal": 2, "left34": 1, "right34": 1, "profile": 1}, 0.97)
    assert g.add(sample(1, 0.5)) and g.add(sample(2, 0.6)) and len(g) == 2
    assert not g.add(sample(3, 0.4))                         # full bin, worse than the worst
    assert g.add(sample(3, 0.9))                             # replaces the worst (0.5)
    assert sorted(round(s.quality, 1) for s in g.items["frontal"]) == [0.6, 0.9]
    assert g.add(sample(4, 0.3, "profile")) and len(g) == 3
    assert not g.add(sample(3, 0.5))                         # a near duplicate of a better one is dropped
    assert g.add(sample(3, 0.95))                            # ... and replaces its twin when better
    assert len(g.items["frontal"]) == 2


def test_face_score_is_median_of_best_cosines():
    gal = np.stack([unit(1), unit(2)])
    assert FC.face_score(np.stack([unit(1), unit(2)]), gal) == pytest.approx(1.0)
    assert FC.face_score(np.stack([unit(1), unit(5), unit(6)]), gal) == pytest.approx(0.0)
    assert FC.face_score(np.zeros((0, DIM)), gal) == -1.0


# ------------------------------------------------------------------ the rule
def test_combine_prefers_abstaining():
    assert FC.combine("P1", "P1") == ("match", "P1")
    assert FC.combine("P1", "P2") == ("abstain", None)       # two signals, two people: not a guess
    assert FC.combine(None, "P2") == ("match", "P2")         # clothes changed: the face bar decides
    assert FC.combine("P1", None) == ("match", "P1")
    assert FC.combine("P1", None, body_vetoed=True) == ("abstain", None)
    assert FC.combine(None, None) == ("wait", None)


def test_face_verdict_needs_tau_and_margin():
    assert FC.face_verdict([("a", 0.9), ("b", 0.2)], 0.4, 0.08) == ("a", 0.9)
    assert FC.face_verdict([("a", 0.9), ("b", 0.88)], 0.4, 0.08)[0] is None
    assert FC.face_verdict([("a", 0.3)], 0.4, 0.08)[0] is None
    assert FC.face_verdict([], 0.4, 0.08) == (None, -1.0)


# ------------------------------------------------------------------ the store
def test_store_roundtrip_is_not_plain_text(tmp_path):
    st = FC.FaceStore(tmp_path / "faces.enc", XorCipher())
    people = {"f1": {"label": "P1", "s": [{"b": "frontal", "q": 0.5, "t": 1.0, "e": FC._enc(unit(3))}]}}
    assert st.save(people)
    raw = (tmp_path / "faces.enc").read_bytes()
    assert b"frontal" not in raw and b"P1" not in raw
    assert st.load() == people
    assert FC.FaceStore(tmp_path / "faces.enc", None).load() == {}      # no key: nothing is read or written
    assert not FC.FaceStore(tmp_path / "x.enc", None).save(people) and not (tmp_path / "x.enc").exists()


def test_store_with_the_wrong_key_starts_empty(tmp_path):
    cryptography = pytest.importorskip("cryptography.fernet", reason="cryptography is not installed in this environment")
    k1, k2 = cryptography.Fernet.generate_key(), cryptography.Fernet.generate_key()
    FC.FaceStore(tmp_path / "f.enc", cryptography.Fernet(k1)).save({"a": {"s": []}})
    assert FC.FaceStore(tmp_path / "f.enc", cryptography.Fernet(k1)).load() == {"a": {"s": []}}
    assert FC.FaceStore(tmp_path / "f.enc", cryptography.Fernet(k2)).load() == {}
    assert FC.cipher_from_env({FC.KEY_ENV: k1.decode()}) is not None
    assert FC.cipher_from_env({}) is None


# ------------------------------------------------------------------ the memory
class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def memory(tmp_path=None, clock=None, **kw):
    store = FC.FaceStore(tmp_path / "faces.enc", XorCipher()) if tmp_path is not None else None
    return FC.FaceMemory(FakeDetector(), FakeEmbedder(), store, cfg(), clock or Clock(), **kw)


def crop(identity):
    return np.full((80, 60, 3), identity * 10, np.uint8)


def test_capture_is_rate_limited_per_person():
    m = memory()
    assert m.due(1, 0.0) and not m.due(1, 0.3) and m.due(1, 0.5) and m.due(2, 0.1)
    for _ in range(4):
        assert m.submit(1, crop(1), 0.0)
    assert not m.submit(1, crop(1), 0.0) and m.n_dropped == 1      # the queue is bounded: the live loop never waits


def test_bind_moves_pending_faces_to_a_person_and_ranks(tmp_path):
    m = memory(tmp_path)
    m.process((7, crop(3), 0.0))
    m.process((7, crop(3), 0.5))
    assert m.n_samples(7) == 2 and not m.people              # no person until the track has a label
    m.bind(7, "P1")
    assert len(m.people) == 1 and m.counts() == {"P1": 1}    # two identical faces: one near-duplicate sample kept
    m.process((8, crop(3), 1.0))
    m.process((8, crop(3), 1.5))
    r = m.rank_track(8)
    assert r[0][1] == pytest.approx(1.0, abs=1e-3)
    assert m.rank_track(8, exclude_labels={"P1"}) == []      # a person in view elsewhere is not a candidate
    m.process((9, crop(5), 1.0))
    assert m.rank_track(9) == []                            # one face is not enough (min_faces 2)
    m.process((9, crop(5), 1.5))
    assert m.rank_track(9)[0][1] < 0.1


def test_persistence_purge_and_forget(tmp_path):
    clock = Clock()
    m = memory(tmp_path, clock)
    for i, who in enumerate((3, 4)):
        m.process((i, crop(who), 0.0))
        m.bind(i, f"P{i + 1}")
        m.process((i, crop(who), 1.0))
        m.process((i, crop(who + 10), 2.0))
    m.save()
    again = memory(tmp_path, clock)
    assert len(again.people) == 2 and all(len(p.gallery) for p in again.people.values())
    assert not any(p.live for p in again.people.values())
    clock.t += 3 * 3600                                       # retention is 1 day: nothing goes yet
    assert again.purge() == 0
    again.set_retention("1h")                                 # applied at once
    assert not again.people
    assert memory(tmp_path, clock).people == {}               # and persisted
    clock.t += 1
    m2 = memory(None, clock)
    m2.set_retention("always")
    clock.t += 400 * 86400
    assert m2.purge() == 0


def test_forget_one_and_all_and_export_has_no_embeddings(tmp_path):
    m = memory(tmp_path)
    for i in (0, 1):
        m.process((i, crop(2 + i), 0.0))
        m.bind(i, f"P{i + 1}")
        m.process((i, crop(2 + i), 1.0))
    ex = m.export()
    assert ex["n_people"] == 2 and ex["images_stored"] == 0
    assert "emb" not in json.dumps(ex) and '"e"' not in json.dumps(ex)
    assert m.forget("P1") and len(m.people) == 1
    m.process((0, crop(2), 2.0))                              # the forgotten person's track is not captured again
    assert m.counts().get("P1") is None
    assert m.forget_all() == 1 and not m.people
    m.save()
    assert not (tmp_path / "faces.enc").exists()


def test_t242_a_face_that_is_not_the_persons_does_not_join_their_gallery():
    m = memory()
    m.process((1, crop(3), 0.0))
    m.bind(1, "P1")
    m.process((1, crop(3), 0.5))
    n = len(m.people[m.pid_of_label("P1")].gallery)
    m.process((1, crop(7), 1.0))                              # the tracker gave track 1 to someone else (C-3)
    assert len(m.people[m.pid_of_label("P1")].gallery) == n and m.n_rejected_samples == 1
    m.unbind(1)
    m.process((1, crop(7), 1.5))
    assert m.n_samples(1) == 1                                # unbound: the faces wait for the next decision


def test_t242_forget_touches_only_the_person_of_this_session(tmp_path):
    clock = Clock()
    m = memory(tmp_path, clock)
    m.process((1, crop(3), 0.0))
    m.bind(1, "P1")
    m.process((1, crop(3), 1.0))
    m.save()
    old = m.pid_of_label("P1")
    m2 = memory(tmp_path, clock)                             # a later session: the stored P1 is not live
    m2.process((5, crop(6), 0.0))
    m2.bind(5, "P1")                                         # a new person of this session got the number P1
    assert len(m2.people) == 2
    assert m2.forget("P1") and list(m2.people) == [old]      # C-17: the earlier session's person stays
    assert not m2.people[old].live


def test_t242_an_unreadable_file_is_set_aside_before_any_save(tmp_path):
    p = tmp_path / "faces.enc"
    p.write_bytes(b"\x00not a gallery")                      # a wrong key or a damaged file
    st = FC.FaceStore(p, XorCipher())
    assert st.load() == {}
    assert not p.exists() and (tmp_path / "faces.enc.bad").read_bytes() == b"\x00not a gallery"
    st.save({"f1": {"s": []}})                               # the next save writes a new file; the old one is kept
    assert (tmp_path / "faces.enc.bad").exists() and p.exists()


def test_live_people_are_not_purged_while_in_view():
    clock = Clock()
    m = memory(None, clock)
    m.process((1, crop(2), 0.0))
    m.bind(1, "P1")
    m.process((1, crop(2), 1.0))
    m.set_retention("1h")
    clock.t += 5 * 3600
    assert m.purge() == 0                                     # still bound to a label of this session
    m.release("P1")
    assert m.purge() == 1


def test_retention_survives_a_restart(tmp_path):
    m = FC.FaceMemory(FakeDetector(), FakeEmbedder(), None, cfg(), Clock(), settings_path=tmp_path / "s.json")
    assert m.retention == "1d"
    assert m.set_retention({"mode": "days", "value": 3}) == "3d"
    assert FC.FaceMemory(FakeDetector(), FakeEmbedder(), None, cfg(), Clock(), settings_path=tmp_path / "s.json").retention == "3d"
    with pytest.raises(ValueError):
        m.set_retention("9d")


# ------------------------------------------------------------------ stable labels with faces
DT = 0.25


class OsnetEmbedder:
    """Body embeddings: the clothes (pixel value) decide, so a person who changes clothes looks like somebody else."""

    def embed(self, crops):
        out = np.zeros((len(crops), 8), np.float32)
        for k, c in enumerate(crops):
            out[k, int(c[-1, 0, 0]) // 10 % 8] = 1.0          # the bottom rows: the clothes (the top rows are the face)
        return out


class World:
    def __init__(self, window_s=3.0, faces=True, **kw):
        self.fm = memory(None, Clock()) if faces else None
        if self.fm is not None:
            self.fm.submit = lambda tid, crop_, t: (self.fm.process((tid, crop_, t)), True)[1]       # no worker thread in a test
        self.sl = R.StableLabels(None, OsnetEmbedder(), window_s=window_s, faces=self.fm, **kw)
        self.t = 0.0

    def run(self, seconds, tracks, face_id, clothes):
        """`tracks`: track id -> box. The frame inside a box is the person's face identity in the top rows, the clothes below."""
        for _ in range(round(seconds / DT)):
            persons = [{"id": i, "box": b} for i, b in tracks.items()]
            f = np.zeros((400, 700, 3), np.uint8)
            for p in persons:
                x1, y1, x2, y2 = (int(v) for v in p["box"])
                f[y1:y2, x1:x2] = clothes[p["id"]] * 10
                f[y1:y1 + (y2 - y1) * 45 // 100, x1:x2] = face_id[p["id"]] * 10
            self.sl.update(self.t, persons, f)
            self.t += DT


BOX1, BOX2 = (50, 50, 150, 350), (300, 50, 400, 350)


def test_face_brings_a_person_back_after_clothes_change_and_a_long_absence():
    w = World()
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    assert w.sl.label_of(1) == "P1" and w.fm.counts() == {"P1": 1}
    w.run(12.0, {}, {}, {})                                   # gone for longer than the window: body memory and label are released
    assert not w.sl.memory.people()
    w.run(5.0, {9: BOX1}, {9: 2}, {9: 3})                     # same face, other clothes
    assert w.sl.label_of(9) == "P1"
    d = w.sl.decisions[-1]
    assert d["face"] is not None and d["face"] > 0.9 and not d["abstained"]


def test_a_stranger_does_not_get_a_remembered_label():
    w = World()
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(12.0, {}, {}, {})
    w.run(7.0, {9: BOX1}, {9: 4}, {9: 5})                     # another face, other clothes
    assert w.sl.decisions[-1]["new"] is True                  # a new person (their number is free again after the window)
    assert w.sl.decisions[-1]["face_person"] is None and len(w.fm.people) == 2


def test_body_match_with_a_different_face_is_a_new_person():
    """The clothes look like P1's (the body signal accepts), the face is somebody else's (the faces veto): a new number, not a guess."""
    w = World(window_s=300.0)
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})                                    # P1 left, within the window
    w.run(5.0, {9: BOX1}, {9: 5}, {9: 1})                     # same clothes, another face
    assert w.sl.label_of(9) == "P2"
    assert w.sl.decisions[-1]["abstained"] is True


def test_body_and_face_agree_gives_the_old_label():
    w = World(window_s=300.0)
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})
    w.run(5.0, {9: BOX1}, {9: 2}, {9: 1})
    assert w.sl.label_of(9) == "P1"


def test_without_faces_nothing_changes():
    w = World(faces=False, window_s=300.0)
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})
    w.run(5.0, {9: BOX1}, {9: 5}, {9: 1})
    assert w.sl.label_of(9) == "P1"                            # OSNet alone, as before T229
    assert "face" not in w.sl.decisions[-1]


def test_build_is_on_by_default_off_by_switch_and_without_models(tmp_path):
    assert FC.DEFAULT_ON is True                              # on for the demo (project owner, 23 Nov); measured on the cloud run
    assert FC.build({"LV_FACE": "0", "LV_FACE_DIR": str(tmp_path)}) is None      # LV_FACE=0 turns it off
    assert FC.build({"LV_FACE_DIR": str(tmp_path)}) is None   # on by default, but models missing: off, no error


@pytest.mark.skipif(not (ROOT / "models/face/yunet_2023mar.onnx").exists(), reason="models/face/yunet_2023mar.onnx not downloaded "
                                                                                    "(python-ml scripts/face_models_t229.py)")
def test_yunet_runs_on_a_blank_image_and_finds_nothing():
    c = FC.load_cfg()
    det = FC.FaceDetector(ROOT / "models/face" / c["detector"]["model"], c["detector"]["size"], c["detector"]["score"], c["detector"]["nms"], 2)
    assert det.detect(np.zeros((120, 160, 3), np.uint8)) == []


# ------------------------------------------------------------------ T333 (audit F03 C4, C6d, C6e face side)
def mixed(i, j, cos):
    """A unit vector with cosine `cos` to unit(i), the rest along unit(j)."""
    v = cos * unit(i) + np.sqrt(1 - cos ** 2) * unit(j)
    return (v / np.linalg.norm(v)).astype(np.float32)


def fsample(emb, wall=0.0):
    return FC.FaceSample(np.asarray(emb, np.float32), 0.8, "frontal", 0.0, wall)


def test_defect_c4_score_vs_works_on_a_labelled_track():
    """A labelled track that keeps showing the label's face has a face score against its label (F03 C4: on main `bind` cleared the
    samples and `add_sample` appended only while unlabelled, so `score_vs` was None on every labelled track)."""
    m = memory()
    m.add_sample(1, fsample(unit(2)))
    m.add_sample(1, fsample(unit(2)))
    m.bind(1, "P1")
    for _ in range(3):
        m.add_sample(1, fsample(unit(2)))
    v = m.score_vs(1, "P1")
    assert m.n_samples(1) == 0                                 # bind still empties the unlabelled list
    assert v is not None and v >= m.cfg["match"]["tau"]


def test_defect_c4_clothes_change_keeps_the_label_when_the_face_matches():
    """P1 changes clothes (body crops fall below tau against P1's gallery) while the same face is seen: the label stays (F03 C4: on main
    the doubtful crops took the label off, a `switched` decision, because the face guard in `_own_check` never fired)."""
    w = World(window_s=300.0)
    w.run(6.0, {1: BOX1}, {1: 2}, {1: 1})
    assert w.sl.label_of(1) == "P1" and w.sl.memory.count("P1") >= w.sl.n
    w.run(3.0, {1: BOX1}, {1: 2}, {1: 3})                     # same face, other clothes
    assert not [d for d in w.sl.decisions if d.get("switched")]
    assert w.sl.label_of(1) == "P1"


def test_t333_recent_faces_are_bounded_and_cleared():
    m = memory()
    n = m.cfg["match"]["recent"]
    m.bind(1, "P1")
    for _ in range(n + 5):
        m.add_sample(1, fsample(unit(2)))
    assert len(m.tracks[1].recent) == n
    m.unbind(1)
    assert len(m.tracks[1].recent) == 0 and m.score_vs(1, "P1") is None
    m.add_sample(1, fsample(unit(2)))
    m.forget_track(1)
    assert 1 not in m.tracks and m.score_vs(1, "P1") is None


def test_t333_score_vs_is_none_without_recent_faces_or_gallery():
    m = memory()
    m.bind(1, "P1")
    assert m.score_vs(1, "P1") is None                        # no recent faces, no person
    m.add_sample(1, fsample(unit(2)))
    assert m.score_vs(1, "P1") is None                        # one face: fewer than min_faces
    m.add_sample(2, fsample(unit(4)))
    m.add_sample(2, fsample(unit(4)))
    assert m.score_vs(2, "P9") is None                        # the label has no person / gallery


def test_t333_impostor_faces_lower_score_vs_of_a_labelled_track():
    m = memory()
    m.bind(1, "P1")
    for _ in range(2):
        m.add_sample(1, fsample(unit(2)))
    for _ in range(m.cfg["match"]["recent"]):
        m.add_sample(1, fsample(unit(7)))                     # another face on the track: not stored, but seen by score_vs
    assert m.score_vs(1, "P1") < m.cfg["match"]["reject"]
    assert len(m.people[m.pid_of_label("P1")].gallery) == 1


def test_defect_c6_add_sample_rejects_faces_below_the_calibrated_bar():
    """A face scoring 0.20 against the label's gallery is not stored in it: the floor is the calibrated 0.26 (buffalo_l,
    docs/FACE_MEMORY_T229.md), not the 0.15 veto value (F03 C6d: on main it was stored)."""
    m = memory()
    m.bind(1, "P1")
    m.add_sample(1, fsample(unit(2)))
    p = m.people[m.pid_of_label("P1")]
    before = len(p.gallery)
    m.add_sample(1, fsample(mixed(2, 7, 0.20)))
    assert len(p.gallery) == before and m.n_rejected_samples == 1
    m.add_sample(1, fsample(mixed(2, 8, 0.30)))               # above the floor: stored
    assert len(p.gallery) == before + 1


def test_t333_store_floor_follows_the_embedder_and_reject_is_unchanged():
    c = FC.load_cfg()
    assert c["match"]["reject"] == 0.15
    assert FC.store_floor(c) == 0.26                          # the configured embedder: buffalo_l
    assert FC.store_floor(c, "buffalo_l_w600k_r50.onnx") == 0.26
    assert FC.store_floor(c, "auraface_glintr100.onnx") == 0.32
    assert FC.store_floor(c, "other.onnx") == 0.32            # not calibrated here: the highest floor listed
    doc_path = ROOT / "docs/FACE_MEMORY_T229.md"
    if doc_path.is_file():
        doc = doc_path.read_text()
        assert "| buffalo_l w600k_r50 | 99.5 % (212/213) | 0.66 % (2/305) | 0.26 |" in doc
        assert "| AuraFace glintr100 | 98.1 % (209/213) | 0.98 % (3/305) | 0.32 |" in doc
    m = FC.FaceMemory(FakeDetector(), FakeEmbedder(), None, cfg(), Clock(), embedder_name="auraface_glintr100.onnx")
    m.bind(1, "P1")
    m.add_sample(1, fsample(unit(2)))
    m.add_sample(1, fsample(mixed(2, 7, 0.30)))               # stored with buffalo_l (0.26), not with AuraFace (0.32)
    assert m.store_floor == 0.32 and len(m.people[m.pid_of_label("P1")].gallery) == 1


def test_t333_config_rejects_a_store_floor_below_reject(tmp_path):
    import yaml
    data = yaml.safe_load(FC.CFG_PATH.read_text())
    data["match"]["store_floor"]["auraface_glintr100.onnx"] = 0.1
    p = tmp_path / "face.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="store_floor"):
        FC.load_cfg(p)


def test_t333_store_floor_follows_a_reject_override_and_is_off_when_rejection_is():
    """Send-back 1: the floor is read from the matcher config at each call. `reject` = -1.0 (nothing scores below it) turns
    rejection off and the floor with it, so an orthogonal face is stored (test_t229_routes relies on this); a raised `reject`
    raises the floor; the default stays 0.26."""
    m = memory()
    assert m.store_floor == 0.26
    m.cfg["match"]["reject"] = 0.40
    assert m.store_floor == 0.40
    m.cfg["match"]["reject"] = -1.0
    assert m.store_floor == -1.0
    m.bind(1, "P1")
    m.add_sample(1, fsample(unit(2)))
    m.add_sample(1, fsample(unit(6)))                         # orthogonal (score 0.0): stored while rejection is off
    assert len(m.people[m.pid_of_label("P1")].gallery) == 2 and m.n_rejected_samples == 0


def test_t333_store_floor_warns_once_for_an_unlisted_embedder(capsys):
    c = FC.load_cfg()
    FC._UNLISTED_WARNED.discard("unlisted_t333.onnx")
    assert FC.store_floor(c, "unlisted_t333.onnx") == 0.32
    assert FC.store_floor(c, "unlisted_t333.onnx") == 0.32
    out = capsys.readouterr().out
    assert out.count("warning: embedder unlisted_t333.onnx has no match.store_floor entry") == 1
    FC.store_floor(c, "buffalo_l_w600k_r50.onnx")
    assert "warning" not in capsys.readouterr().out


def test_defect_c6_queued_face_of_a_forgotten_track_is_dropped():
    """A face crop queued before StableLabels.reset (camera switch: every face track forgotten) is not filed under the new run's track
    with the same id (F03 C6e: on main the new person's gallery got the old person's face)."""
    m = memory()
    assert m.submit(1, crop(2), 10.0)                         # old camera, track 1 = the person with face 2 (still queued)
    sl = R.StableLabels(None, OsnetEmbedder(), faces=m)
    sl.reset()                                                # forget_track for every face track
    assert m.process(m._q.get_nowait()) is None and m.n_stale == 1
    m.add_sample(1, fsample(unit(5)))                         # new camera, new track 1 = the person with face 5
    m.bind(1, "P1")
    g = m.people[m.pid_of_label("P1")].gallery.matrix()
    assert [int(np.argmax(e)) for e in g] == [5]


def test_defect_c6_queued_face_before_unlabel_is_dropped():
    """After `unbind` (StableLabels._unlabel, a tracker id switch) a crop queued before the switch is not one of the track's pending
    faces (F03 C6e: on main it landed in the unbound track's samples)."""
    m = memory()
    m.bind(1, "P1")
    m.submit(1, crop(2), 10.0)                                # taken while the track was P1
    m.unbind(1)
    m.process(m._q.get_nowait())
    assert m.n_samples(1) == 0 and m.n_stale == 1 and m.summary()["stale"] == 1


def test_t333_current_epoch_items_are_filed_and_stale_add_sample_is_dropped():
    m = memory()
    m.submit(1, crop(2), 0.0)
    item = m._q.get_nowait()
    assert len(item) == 4 and m.process(item) is not None and m.n_samples(1) == 1 and m.n_stale == 0
    e = m.tracks[1].epoch
    m.unbind(1)
    m.add_sample(1, fsample(unit(2)), e)                      # embedded before the unbind, filed after it: dropped
    assert m.n_samples(1) == 0 and m.n_stale == 1
    m.forget_track(1)
    m.submit(1, crop(3), 1.0)                                 # a new track with the same id: a fresh epoch
    assert m.tracks[1].epoch != e and m.process(m._q.get_nowait()) is not None and m.n_samples(1) == 1
