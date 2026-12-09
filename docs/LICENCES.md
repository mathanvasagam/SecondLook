# Licences

## SecondLook Source Code

The source code in this repository is licensed under the **MIT License** (see [LICENSE](../LICENSE)).

## Third-Party Models & Weights

SecondLook does **not** redistribute model weights or TensorRT engines. Users download models directly from their official sources and are responsible for accepting and complying with each model's licence.

| Model / Weight | Source | Gated | Licence |
|---|---|---|---|
| `Qwen/Qwen3-VL-4B-Instruct` | [Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | No | Apache-2.0 |
| `Qwen/Qwen3-VL-4B-Instruct-FP8` | [Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8) | No | Apache-2.0 |
| `momentslab/beyond-anonymous-captions` (`4b/*`) | [Hugging Face](https://huggingface.co/momentslab/beyond-anonymous-captions) | No | See model card |
| `kkt94/Llama-V-JEPA-LM-Qwen3-1.7B` | [Hugging Face](https://huggingface.co/kkt94/Llama-V-JEPA-LM-Qwen3-1.7B) | No | See model card |
| `facebook/sam3` | [Hugging Face](https://huggingface.co/facebook/sam3) | **Yes** | Meta SAM 3 Licence (request access on HF) |
| `openai/whisper-large-v3-turbo` | [Hugging Face](https://huggingface.co/openai/whisper-large-v3-turbo) | No | MIT |
| `RedHatAI/whisper-large-v3-turbo-FP8-dynamic` | [Hugging Face](https://huggingface.co/RedHatAI/whisper-large-v3-turbo-FP8-dynamic) | No | MIT (see model card) |
| `ai4bharat/indic-parler-tts` | [Hugging Face](https://huggingface.co/ai4bharat/indic-parler-tts) | **Yes** | Apache-2.0 (gated on HF) |
| `hexgrad/Kokoro-82M` | [Hugging Face](https://huggingface.co/hexgrad/Kokoro-82M) | No | Apache-2.0 |
| `yoloe-26s-seg.pt` | Ultralytics | No | **AGPL-3.0** (commercial licence available from Ultralytics) |
| `mobileclip2_b.ts` | [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip) | No | Apple MobileCLIP2 Licence |
| `osnet_ain_x1_0_msmt17.pth` | [torchreid](https://github.com/KaiyangZhou/deep-person-reid) | No | MIT |
| `yunet_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | No | MIT |
| `buffalo_l_w600k_r50.onnx` | [InsightFace](https://github.com/deepinsight/insightface) | No | **Non-commercial research licence only** |

> **Important:** `yoloe-26s-seg.pt` (AGPL-3.0) and `buffalo_l_w600k_r50.onnx` (InsightFace non-commercial research licence) carry restrictions beyond MIT. Review their licences before any commercial or redistributed deployment.

## Benchmark Datasets

Benchmark datasets are **not** redistributed in this repository. Fetch them from their official sources:

| Dataset | Source | Licence / Access |
|---|---|---|
| **UR Fall Detection (URFD)** | [fenix.ur.edu.pl/mkepski/ds/uf.html](https://fenix.ur.edu.pl/mkepski/ds/uf.html) | Academic / research use (University of Rzeszów) |
| **GMDCSA-24** | Kaggle (`gmdcsa-24`) | See Kaggle dataset page |
| **IndoorActionDataset** | [Zenodo 14551902](https://zenodo.org/records/14551902) | See Zenodo record licence |
| **PaSBench-Video** | [beingbetter11643/PaSBench-Video](https://huggingface.co/datasets/beingbetter11643/PaSBench-Video) | See HF dataset card (arXiv:2606.02443) |
| **OVO-Bench** | [JoeLeelyf/OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) | See HF dataset card (CVPR 2025, arXiv:2501.05510) |
| **Charades** | [prior.allenai.org/projects/charades](https://prior.allenai.org/projects/charades) | Non-commercial research licence (AI2) |
