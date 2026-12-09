"""T229: download the pretrained face models into models/face/ (git-ignored) and print each file's size and sha256.

    python-ml scripts/face_models_t229.py [--only yunet,auraface,sface,buffalo_l]

Detector: YuNet (OpenCV Zoo, MIT). Embedders: AuraFace glintr100 (fal, Apache-2.0), SFace (OpenCV Zoo, Apache-2.0),
buffalo_l w600k_r50 (InsightFace, non-commercial research only; mirrored by immich-app). Licences: docs/FACE_MEMORY_T229.md.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import urllib.request

import _path  # noqa: F401

FILES = {
    "yunet": ("yunet_2023mar.onnx",
              "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"),
    "auraface": ("auraface_glintr100.onnx", "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"),
    "sface": ("sface_2021dec.onnx",
              "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"),
    "buffalo_l": ("buffalo_l_w600k_r50.onnx",
                  "https://huggingface.co/immich-app/buffalo_l/resolve/main/recognition/model.onnx"),
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(FILES))
    ap.add_argument("--dest", default=str(pathlib.Path(__file__).resolve().parents[1] / "models" / "face"))
    a = ap.parse_args()
    dest = pathlib.Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for key in a.only.split(","):
        name, url = FILES[key]
        p = dest / name
        if not p.exists():
            urllib.request.urlretrieve(url, p)
        print(f"{name} {p.stat().st_size} {sha256(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
