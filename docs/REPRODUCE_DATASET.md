# Reproducing the Private Hugging Face Dataset

SecondLook uses a **private** Hugging Face dataset (configured via `LV_HF_DATASET=<your-hf-user>/<dataset-name>`) to store your code archive, local weights, and compiled TensorRT engines so `lv-control` can restore a Modal account cloud-to-cloud.

This repository does **not** redistribute any model weights, TensorRT engines, or personal results. Follow this guide to rebuild every part (`code`, `models`, `engines`) under your own Hugging Face and Modal accounts.

---

## 1. Set Your Dataset Name

```bash
export LV_HF_DATASET="<your-hf-username>/<your-private-dataset>"
```

`scripts/modal_hf_export.py` automatically creates the dataset as `private=True` if absent and refuses to upload if an existing dataset is not private.

---

## 2. Request Access to Gated Models & Accept Licences

Before running the export, sign in to Hugging Face and accept the licence on each gated model card. Every model in `scripts/modal_hf_export.py::MODELS`:

| Model Repo | Revision | Volume Cache | Gated | Licence / Model Card |
|---|---|---|---|---|
| `Qwen/Qwen3-VL-4B-Instruct` | Hub head / Volume ref | Yes | No | Apache-2.0 — https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct |
| `momentslab/beyond-anonymous-captions` (`4b/*`) | Hub head / Volume ref | Yes | No | See card — https://huggingface.co/momentslab/beyond-anonymous-captions |
| `kkt94/Llama-V-JEPA-LM-Qwen3-1.7B` | `46acea21e14fa86b67d2b5787db1d77fea01699a` | Yes | No | See card — https://huggingface.co/kkt94/Llama-V-JEPA-LM-Qwen3-1.7B |
| `facebook/sam3` | Hub head / Volume ref | Yes | **Yes** | Meta SAM 3 Licence — https://huggingface.co/facebook/sam3 |
| `openai/whisper-large-v3-turbo` | Hub head / Volume ref | Yes | No | MIT — https://huggingface.co/openai/whisper-large-v3-turbo |
| `Qwen/Qwen3-VL-4B-Instruct-FP8` | `fefbb44cbcce8d1bb7e20b920b94f77432b3446d` | Yes | No | Apache-2.0 — https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8 |
| `RedHatAI/whisper-large-v3-turbo-FP8-dynamic` | `e72a6dca29d039a5c9ea13e622e496ca61e85c34` | Yes | No | MIT — https://huggingface.co/RedHatAI/whisper-large-v3-turbo-FP8-dynamic |
| `ai4bharat/indic-parler-tts` (+ derived text encoder tokenizer) | Hub head | No (baked in image) | **Yes** | Apache-2.0 — https://huggingface.co/ai4bharat/indic-parler-tts |
| `hexgrad/Kokoro-82M` (`config.json`, `kokoro-v1_0.pth`, 6 voices) | Hub head | No (baked in image) | No | Apache-2.0 — https://huggingface.co/hexgrad/Kokoro-82M |

---

## 3. Download Local Weights (`LOCAL_WEIGHTS`)

Five git-ignored weight files (~290 MB total) are uploaded from your machine into `weights/<path>` alongside the `code` part:

| Repo-Relative Path | Source | Licence |
|---|---|---|
| `models/yoloe/yoloe-26s-seg.pt` | Ultralytics YOLOE release | **AGPL-3.0 (Ultralytics)** |
| `models/yoloe/mobileclip2_b.ts` | [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip) | Apple MobileCLIP2 Licence |
| `models/reid/osnet_ain_x1_0_msmt17.pth` | [torchreid](https://github.com/KaiyangZhou/deep-person-reid) | MIT |
| `models/face/yunet_2023mar.onnx` | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo) (`python scripts/face_models_t229.py`) | MIT |
| `models/face/buffalo_l_w600k_r50.onnx` | [InsightFace](https://github.com/deepinsight/insightface) (`python scripts/face_models_t229.py`) | **InsightFace non-commercial research licence** |

Place these 5 files under `models/` in your local clone (they are git-ignored and never committed).

---

## 4. Build Derived Weights & TensorRT Engines (`ENGINE_PATHS`)

The `engines` part exports 7 directories from the Modal Volume `lv-bench` (`/vol`):

- `models/bac4b_merged` — Merged Qwen3-VL-4B + BAC-4B adapter (`LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_confirm.py::merge_main` — **paid GPU**, ~$0.15–$0.30).
- `models/vjlm_lm_qwen3` — Extracted V-JEPA-LM Qwen3 language model (`LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_vllm.py::extract_main` — **paid GPU**, ~$0.10–$0.20).
- `models/vjepa_trt` — V-JEPA 2 TensorRT engine per GPU tag (`LV_TRT_GPU=L40S LV_MODAL_GPU_OK=1 modal run scripts/modal_vjepa_trt.py::build_main` — **paid GPU**, ~$0.25–$0.50).
- `models/sam3_trt` — SAM 3 TensorRT engine per GPU tag (`LV_TRT_GPU=L40S LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::build_main` — **paid GPU**, ~$0.25–$0.50).
- `models/yoloe_trt` — YOLOE TensorRT engine (`LV_MODAL_GPU_OK=1 modal run scripts/modal_live.py::yolo_engine` — **paid GPU**, ~$0.15–$0.30).
- `cache/vllm` and `cache/parler` — Populated automatically on first warm start of `lv-live`.

> **Determinism note:** Hugging Face model weights and `code/secondlook-code.tar.gz` have deterministic SHA-256 checksums recorded in `manifest.json`. Compiled TensorRT engines (`vjepa_trt`, `sam3_trt`, `yoloe_trt`) and vLLM/Inductor compile caches are **not** bitwise deterministic across different GPU architectures, CUDA versions, or TensorRT driver versions — always build them on the same GPU type (`L40S`) you deploy on.

---

## 5. Export to Your Private Hugging Face Dataset (CPU Only)

All export commands run in a Modal CPU container (no GPU cost; a secret scan runs on every file before upload):

```bash
export LV_HF_DATASET="<your-hf-username>/<your-private-dataset>"

# Verify container imports & settings
modal run scripts/modal_hf_export.py::check

# Dry-run: print file counts and sizes per part (nothing uploaded)
modal run scripts/modal_hf_export.py::export --what all --dry-run

# Upload code, models, and engines (skips files whose sha256 already matches)
modal run scripts/modal_hf_export.py::export --what all
```

---

## 6. Note on the `backup` Part (`scripts/modal_hf_backup.py`)

`scripts/modal_hf_backup.py` backs up user-generated benchmark outputs and live session data (`runs`, `items`, `labels`, `lv-live-data`) into part `"backup"` of `LV_HF_DATASET`. Those files are not downloadable from upstream — they are created when you run benchmarks ([BENCHMARKS.md](BENCHMARKS.md)) or use the live service.
