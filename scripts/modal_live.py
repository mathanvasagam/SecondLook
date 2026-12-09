"""T160: `lv-live`, the cloud live app on Modal (docs/LIVE_CLOUD_DESIGN.md, "Run" section).

    modal deploy scripts/modal_live.py                       # one class `Live`, one ASGI app: /cam, /dash, /api/*, /ws/*
    modal run scripts/modal_live.py::urls                    # the phone and dashboard links (no key in them: T245)
    modal run scripts/modal_live.py::warm --minutes 30       # one container up for 30 minutes, then back to 0
    modal run scripts/modal_live.py::stop                    # min_containers back to 0 and the running containers stopped (T235)
    modal run scripts/modal_live.py::check                   # T164: CPU-only start-up check in the same image; prints `check ok`
    LV_MODAL_GPU_OK=1 modal run scripts/modal_live.py::engine_bench [--arms current,warm,video0,kernels] [--dry-run]   # T233 A4, L40S
    LV_MODAL_GPU_OK=1 modal run scripts/modal_live.py::yolo_bench [--rebuild] [--dry-run]                             # T233 A5, L40S
    LV_MODAL_GPU_OK=1 modal run scripts/modal_live.py::yolo_engine [--rebuild] [--dry-run]                            # T234: tracker engine

Environment read on the local side at deploy time and copied into the image (so the container sees the same values):
LV_LIVE_APP (lv-live), LV_LIVE_GPU (L40S; A10, A100-40GB, RTX-PRO-6000), LV_PROPOSER_MODEL (Qwen/Qwen3-VL-4B-Instruct),
LV_PROPOSER_GIB (14), LV_CONFIRM_APP (lv-vjlm-confirm-l40s; `remote` only), LV_LIVE_CONFIRM (T171: `inproc`, the default, loads the confirm
stack in this container; `remote` calls the confirm service `LV_CONFIRM_APP` over a WebSocket, as before), LV_ATTRIB_GIB (11.3) and
LV_VJLM_GIB (5.65), the vLLM memory of BAC-4B and V-JEPA-LM with `inproc`. T187: LV_STT (1; 0 turns speech-to-text off) and
LV_STT_GIB (3), the vLLM memory of Whisper large-v3-turbo. T234: LV_YOLO_ENGINE (1; 0 keeps the tracker on the .pt): the container
gets the engine path (`yolo_engine_path`) and the tracker loads it when it and its .json match the GPU and the prompts; the engine is
built once with `yolo_engine` (bench image, ModelOpt), never at the live start. Secrets: lv-hf, lv-confirm-token (LV_CONFIRM_TOKEN),
lv-live-key (LV_LIVE_KEY). Volumes: `remote`: lv-hf-cache (weights, /hf); `inproc`: lv-bench (/vol: weights in /vol/hf, the BAC-4B and
V-JEPA-LM checkpoints, the TensorRT engines, the compile caches, as in the confirm service); both: lv-live-data (history, /data).
T317: the switches that change a definition at import (DEPLOY_SWITCHES: LV_MEMORY_SECRET, LV_NOTIFY_SECRET, LV_GPU_SNAPSHOT, LV_MEMORY_SNAPSHOT,
LV_WEIGHTS_VOLUME, LV_PARALLEL_START, LV_LIVE_REGION; T322: LV_BATCHED_PREFILL) are copied into the image as set at deploy, so the container
declares the same objects and engines.

Only stdlib (+ modal) at the top level; vllm, torch, ultralytics and the secondlook modules are imported inside functions.
"""
import contextlib
import dataclasses
import importlib
import inspect
import json
import os
import pathlib
import re
import shlex
import sys
import threading
import time
import types
import urllib.parse

try:
    import modal
except ImportError:  # the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _d in (str(pathlib.Path(__file__).resolve().parent), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)
import modal_attrib as A  # stdlib + modal only at top level
import modal_bac_vllm as B  # the vLLM / transformers pins

HF = A.HF                                  # "/hf", Volume lv-hf-cache (A.HF_VOLUME)
DATA = "/data"                             # Volume lv-live-data: history.sqlite and clips/
DATA_VOLUME = os.environ.get("LV_LIVE_DATA_VOLUME") or "lv-live-data"      # a test deploy keeps its own history (deploy switch)
SECRET_HF, SECRET_CONFIRM, SECRET_KEY = "lv-hf", "lv-confirm-token", "lv-live-key"
SECRET_FACE = "lv-face-key"      # LV_FACE_KEY: the Fernet key of the stored face galleries (separate, so a key rotation never drops it)
CODE = "/repo"

DEFAULT_APP, DEFAULT_GPU = "lv-live", "L40S"
# T185: Decision 31; 10 GiB fails for the 4B bf16 engine (no KV cache blocks). T236: 14 -> 12.8 from the engine's real need (24 Nov log, the
# proposer engine pid 347): weights + non-torch 8.65 GiB, transient activations 1.0, CUDA graphs 0.10, plus the KV cache of its real batch:
# max_num_seqs 8 x max_model_len 2,560 (vllm_backend) = 20,480 tokens x 144 KiB (36 layers x 8 KV heads x 128 x K,V x bf16) = 2.81 GiB;
# 12.56 + 0.24 margin. The old 14 GiB held 4.36 GiB of KV (31,744 tokens) for at most 8 short sequences.
# T296: the proposer loads FP8 weights: Qwen's own block-FP8 checkpoint (card: "fine-grained fp8 quantization with block size of 128";
# config quant_method fp8, e4m3, weight_block_size [128, 128], dynamic activations; vision tower and lm_head BF16; Hub sha fefbb44c). Same
# processor, chat template and generation config as the BF16 repo (read 26 Nov 2026).
# T357 (F30-C2): recomputed for the FP8 checkpoint with the T236 method: FP8 load 5.84 GiB (logs/t311_bench.out) + 0.20 non-torch
# (8.65 - 8.45 from BF16 log) = 6.04 GiB + 1.0 activations + 0.10 CUDA graphs + 2.81 fixed KV (KV_CACHE_BYTES) = 9.95 + 0.25 margin = 10.2 GiB
# (pending one measured startup confirmation; BF16_MODEL keeps 12.8 GiB). With fixed KV, the start-up free-memory check still uses this budget.
DEFAULT_MODEL, DEFAULT_GIB = "Qwen/Qwen3-VL-4B-Instruct-FP8", 10.2
BF16_MODEL = "Qwen/Qwen3-VL-4B-Instruct"            # T296: the opt-out (LV_PROPOSER_MODEL=... LV_PROPOSER_QUANT=none)
BF16_DEFAULT_GIB = 12.8
DEFAULT_CONFIRM_APP = "lv-vjlm-confirm-l40s"                      # T185: Decision 38
# T185: weight size in GiB of the proposer models; the vLLM budget must cover the weights plus PROPOSER_HEADROOM_GIB (KV cache, activations).
# T296: the FP8 rows are the Hub's usedStorage in GiB (4B-FP8 6,021,235,456 bytes; 8B-FP8 10,590,299,512 bytes; Hub API 26 Nov 2026).
MODEL_WEIGHTS_GIB = {"Qwen/Qwen3-VL-4B-Instruct": 8.9, "Qwen/Qwen3-VL-8B-Instruct": 17.5,
                     "Qwen/Qwen3-VL-4B-Instruct-FP8": 5.61, "Qwen/Qwen3-VL-8B-Instruct-FP8": 9.86}
# T296: LV_PROPOSER_QUANT: "auto" (default) = the checkpoint's own FP8 for an "-FP8" model, else vLLM's online FP8 (quantization="fp8");
# "none" = BF16, only with a BF16 model (the explicit opt-out). The weight-precision switches of the other engines (read where they are used:
# modal_vjlm_confirm, secondlook.watch.speech) are copied into the container when set at deploy; unset = FP8.
PROPOSER_QUANTS = ("auto", "none", "fp8")
QUANT_SWITCHES = ("LV_PROPOSER_QUANT", "LV_ATTRIB_QUANT", "LV_VJLM_QUANT", "LV_TRT_PRECISION", "LV_STT_QUANT")
PROPOSER_HEADROOM_GIB = 3.0
CONFIRM_MODES = ("inproc", "remote")       # T171: LV_LIVE_CONFIRM
DEFAULT_CONFIRM = "inproc"
# Memory of the card as vLLM sees it, in GiB: the nominal size less the ECC / driver reserve (conservative; not measured here).
# RTX-PRO-6000: Modal's name (https://modal.com/docs/guide/gpu lists it); 96 GB nominal, 94 here; not measured.
# T236: L40S 44.42, MEASURED (24 Nov log: "GPU 0 has a total capacity of 44.42 GiB", 47,695,921,152 bytes): with 44 every vLLM share came out
# 1 % above its GiB (14 GiB -> 0.3182 -> 14.13 GiB) and the plan did not add up to what the card held.
GPU_GIB = {"A10": 22.0, "L40S": 44.42, "A100-40GB": 39.0, "RTX-PRO-6000": 94.0}
OTHER_MODELS_GIB = 3.0                     # kept free for YOLOE, CUDA contexts and the activations of the tracker
# T171: the GPUs the confirm stack has TensorRT engines for (= modal_vjlm_confirm.GPU_TAGS) and the engine folder tags (the compile caches).
ENGINE_TAGS = {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}
FREE_GIB = 3.0                             # T171: the plan must leave this much of the card free (T236: 2 -> 3, the headroom at peak)
# T171: the vLLM budgets of BAC-4B and V-JEPA-LM (`inproc`; the confirm service keeps modal_vjlm_confirm.BAC_DEFAULT_GIB / VJLM_DEFAULT_GIB
# on its own card). T236: from their real need (24 Nov log):
#   BAC-4B 11.3 -> 10.7: weights + non-torch 8.49, activations 0.47, graphs 0.06, KV max_num_seqs 4 x max_model_len 2,560 = 10,240 tokens
#     x 144 KiB = 1.41 GiB (it held 2.25); 10.43 + 0.27 margin.
#   V-JEPA-LM 5.65 -> 4.95: weights + non-torch 3.3, activations 0.35, graphs 0.06, KV max_num_seqs 8 x max_model_len 1,136 = 9,088 tokens
#     x 113 KiB (1.91 GiB / 17,671 tokens in the log) = 0.98 GiB (it held 1.91); 4.69 + 0.26 margin.
# T322 (audit F15), OPT-IN with LV_BATCHED_PREFILL=1 (default off: today's token values and today's budgets above): max_num_batched_tokens
# BAC-4B 1,709 -> 6,836 (4 full requests, modal_vjlm_confirm.bac_batched_tokens) and V-JEPA-LM 1,136 -> 8,192 (8 prompts = 9,088, capped at
# 8192 as BAC-4B; modal_vjlm_vllm.batched_tokens). vLLM 0.34.0 sizes the profile run by it (vllm/v1/worker/gpu/model_runner.py
# `profile_run`: the LM dummy run of max_num_batched_tokens tokens, after an encoder run of min(budget // 196, 4 x 8) = 32 images instead of 8,
# vllm/multimodal/encoder_budget.py `_get_max_items`), and the KV cache gets the budget less that peak (vllm/v1/worker/gpu_worker.py
# `determine_available_memory`). Extra activation memory, an ESTIMATE from the engine sizes (bf16), NOT MEASURED:
#   BAC-4B (Qwen3-VL-4B): vision 31,744 B a patch (MLP 2 x 4,096 + 2 x 1,024, fp32 pixels 1,536, 4 x 2,560 output features per 4 patches) x
#     784 patches x 32 images = 0.742 GiB, against 8 images = 0.185 GiB (logged peak 0.18); the LM pass (68,608 B a token x 6,836 + the
#     32 images' cached features = 0.556 GiB) stays below it. Extra 0.742 - 0.185 = 0.556 -> 0.56.
#   V-JEPA-LM (Qwen3-1.7B): 45,056 B a token (MLP 3 x 6,144 + 2 x 2,048) + the prompt-embeds buffer 4,096 B a token, 8,192 tokens = 0.375 GiB
#     against 1,136 = 0.052 (logged peak 0.05). Extra 0.323 -> 0.33.
# With the switch each budget grows by its extra (BATCHED_BAC_GIB, BATCHED_VJLM_GIB), so the KV cache and margin above are kept. The confirm
# service's own budgets (modal_vjlm_confirm 11.3 and 5.65) already hold them (10.43 + 0.56 and 4.69 + 0.33). Plan on the L40S, everything on:
# 40.40 (default) -> 41.29 with the switch, of 41.42 (card 44.42 less FREE_GIB); measure the engines' profile peaks before making it a default.
BATCHED_PREFILL_ENV = "LV_BATCHED_PREFILL"      # = modal_vjlm_confirm.BATCHED_PREFILL_ENV = modal_vjlm_vllm.BATCHED_PREFILL_ENV
BAC_BATCH_EXTRA_GIB, VJLM_BATCH_EXTRA_GIB = 0.56, 0.33
BAC_GIB, VJLM_GIB = 10.7, 4.95                  # the default budgets (LV_BATCHED_PREFILL off)
BATCHED_BAC_GIB, BATCHED_VJLM_GIB = round(BAC_GIB + BAC_BATCH_EXTRA_GIB, 2), round(VJLM_GIB + VJLM_BATCH_EXTRA_GIB, 2)      # 11.26, 5.28


def batched_prefill(env) -> bool:
    """T322: LV_BATCHED_PREFILL in `env` -> on ("1") or off (unset, empty or "0", the default); anything else is an error
    (= modal_vjlm_confirm.batched_prefill)."""
    v = (env.get(BATCHED_PREFILL_ENV) or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"{BATCHED_PREFILL_ENV} {v!r}: 1 (on) or 0 / unset (off)")
    return v == "1"


def engine_gib(batched: bool) -> tuple[float, float]:
    """T322: the default (BAC-4B, V-JEPA-LM) vLLM budgets in GiB: with LV_BATCHED_PREFILL=1 each holds its estimated prefill extra."""
    return (BATCHED_BAC_GIB, BATCHED_VJLM_GIB) if batched else (BAC_GIB, VJLM_GIB)
# T187: Whisper large-v3-turbo on vLLM (= secondlook.watch.speech.STT_GIB; this file imports no secondlook module at the top level). A
# budget, not a measurement: weights 1.6 GiB (809 M parameters, half precision) plus encoder cache, activations and CUDA graphs.
# T236: kept: weights + non-torch 1.68, activations 0.04, graphs 0.04 (24 Nov log); KV of max_num_seqs 4 (speech.ENGINE_MAX_NUM_SEQS) =
# 4 / 9.67 (the logged concurrency) x 0.46 GiB = 0.19 GiB; 1.95 + 0.25 margin.
STT_GIB = 2.2
STT_ROW = "Whisper large-v3-turbo (STT)"
# T208: Kokoro-82M (= secondlook.watch.tts) is a PyTorch model of 82 M parameters (about 0.3 GiB of weights in fp32) on the same GPU, outside
# vLLM and outside the GPU lock. NOT MEASURED (the container has not run it): the row counts 0 GiB because the plan keeps FREE_GIB
# (2 GiB) free; measure its `nvidia-smi` growth on the first deploy and put the number here.
TTS_ROW = "Kokoro-82M (TTS)"
TTS_GIB = 0.4      # T236: a number in the plan, NOT MEASURED: 82 M parameters in fp32 = 0.31 GiB in the main process, plus its activations
# T210: Indic Parler-TTS (ai4bharat/indic-parler-tts, 0.9 B, bf16) runs as a process of its own venv (PARLER_VENV) and takes 2.0 GiB: MEASURED in
# the probe on one L40S, peak 1.98 GiB (torch's allocator, one sentence at a time; no CUDA context, no static-cache or CUDA-graph memory of the
# compiled run, no streaming): `tts_bench` measures those and the number here is replaced by its `nvidia-smi` figure. Kokoro stays loaded as the
# fallback voice (the TTS_ROW above, inside the free margin).
# T216: M140 measured 4,594 MiB (4.49 GiB) held after ready by the compiled server of T210, over the 3.55 GiB that the live plan leaves; the T216
# changes (fewer buckets, smaller static cache, allocator trimmed after warm-up) target at most 3.0 GiB. NOT MEASURED since: the row below still
# says 2.0 and must be set to the `gpu_used_mib_after_ready` of the next `tts_bench` (the plan tests that pin 40.45 GiB move with it).
# T218: M142 measured config e (the defaults now) at 4,960 MiB (4.84 GiB) after the passes; that would put the plan at 43.29 GiB, over its 42 GiB limit
# (`check_plan` refuses it), so the row stays 2.0 until the next `tts_matrix --only e` gives `gpu_used_mib_after_ready` for the T218 build (one bucket,
# allocator trimmed after warm-up and after each request). The row is that figure in GiB, and the plan (3.55 GiB free) must still hold.
PARLER_ROW = "Indic Parler-TTS"
PARLER_GIB = 4.3                          # M144: 4,397 MiB after passes (config e, CUDA graphs), L40S
TTS_ENGINES = ("parler", "kokoro")         # = secondlook.watch.tts.PARLER_ENGINES
DEFAULT_TTS_ENGINE = "kokoro"              # T282 amendment (Decision 51): the live default is Kokoro-82M only (Psi, hm_psi); LV_TTS_ENGINE=parler brings Parler back
PARLER_VENV = "/opt/parler"                # = secondlook.watch.tts.PARLER_PY's venv: parler-tts pins transformers==4.46.1 (the main image has 5.20.2 for vLLM)
PARLER_HF = "/opt/parler-hf"               # the weights, fetched when the image is built (the Parler process runs with HF_HUB_OFFLINE=1)
PARLER_REPO = "ai4bharat/indic-parler-tts"
PARLER_PIP = ("git+https://github.com/huggingface/parler-tts.git@d108732cd57788ec86bc857d99a6cabd66663d68", "transformers==4.46.1", "sentencepiece")      # parler-tts pinned (m14); protobuf upgraded in a second step (descript-audiotools pins <5, sentencepiece needs >=5.29)
TTS_STAGE = "tts"                          # T210: the GPU-lock stage of a Parler call: below every other stage (as the captions)
PARLER_HOLD_S = 30.0                       # pre-synthesis waits this long for the lock to be free right now (T218: was 2 s; the engine asks again until tts.PRESYNTH_LOCK_S)
KOKORO_DIR = "/opt/kokoro"                 # T208: the weights, fetched when the image is built (the HF cache of the container is a Volume)
KOKORO_REPO = "hexgrad/Kokoro-82M"         # = secondlook.watch.tts.KOKORO_REPO / KOKORO_DIR (this file imports no secondlook module at the top level)
KOKORO_FILES = ("config.json", "kokoro-v1_0.pth", "voices/hm_psi.pt", "voices/hf_alpha.pt", "voices/af_heart.pt", "voices/am_michael.pt", "voices/bf_emma.pt", "voices/bm_george.pt")
# T171: planning allowances (GiB) of the engines that are not vLLM budgets, NOT measurements. The two TensorRT ones together are 3.5:
# 44.4 GiB usable less the 24 GiB that the T158 selftests left free less the two vLLM budgets (16.95) = 3.45 for the encoder, SAM 3
# and the CUDA contexts of that stack. YOLOE-26s is small and has no measurement of its own; OSNet runs on the CPU (build.py).
# T236: the encoder + SAM 3 + the main process's CUDA context MEASURED together at 3.95 GiB (24 Nov log: 32.14 GiB free when V-JEPA-LM's engine
# started, 22.54 when the proposer's did, less V-JEPA-LM's 5.65 budget), not 3.5: the encoder row carries the 0.45 more. YOLOE (T234, a TensorRT
# FP16 engine of yoloe-26s-seg, about 12 M parameters = 0.02 GiB, plus its execution context at 640 px and ultralytics' buffers): 0.5, an estimate
# (the proposer and YOLOE together took 13.67 GiB of the 14.13 the proposer was given).
ALLOWANCE_GIB = (("V-JEPA-LM encoder (TensorRT) + contexts", 1.45), ("SAM 3 (TensorRT)", 2.5), ("YOLOE", 0.5), ("OSNet (CPU)", 0.0))
# T236: SAM 3's per-person state grew with every tracked frame (the session kept all of them on the GPU; the first OOM came 5 minutes after
# ready on 24 Nov), and T236 restarted the session every 120 steps. T239: the bounded size. After every step `confirm.prune_sam_session`
# keeps, per person, the seed (conditioning) frame with all its outputs and the newest SAM_KEEP_FRAMES non-conditioning frames with only the
# keys a later step reads (logs/T239_sam3_reads.md); the frame pixels (CPU) and the vision features cache go. Sizes in bf16:
#   kept frame: maskmem_features + maskmem_pos_enc [64, 72, 72] (2 x 0.633 MiB) + object_pointer [256]          = 1.27 MiB
#   seed frame: the same + pred_masks [288, 288] (0.16 MiB) + high_res_masks [1008, 1008] (1.94 MiB)            = 3.36 MiB
#   per person: SAM_KEEP_FRAMES 18 x 1.27 + 3.36 = 26.2 MiB; SAM_MAX_PEOPLE 4 x 26.2 = 105 MiB = 0.10 GiB, however long the session runs.
# (T236's 1.6 MiB a frame left out high_res_masks: an unpruned frame is 3.36 MiB.) The shapes and SAM_KEEP_FRAMES (= max(num_maskmem 7,
# max_object_pointers_in_encoder 16) + 2) are those of the transformers config defaults; the gated facebook/sam3 config.json was not read.
SAM_MAX_PEOPLE = 4                    # = confirm.SAM_MAX_PEOPLE
SAM_KEEP_FRAMES = 18                  # = confirm.sam_keep_frames(the default config)
SAM_KEPT_MIB = (2 * 64 * 72 * 72 * 2 + 256 * 2) / 2**20
SAM_SEED_MIB = SAM_KEPT_MIB + (288 * 288 + 1008 * 1008) * 2 / 2**20
SAM_PERSON_MIB = SAM_KEEP_FRAMES * SAM_KEPT_MIB + SAM_SEED_MIB
SAM_STATE_ROW = "SAM 3 per-person state"
SAM_STATE_GIB = round(SAM_MAX_PEOPLE * SAM_PERSON_MIB / 1024, 2)      # 0.10
# T236: the main process's torch caching allocator beyond what it holds at ready (the pre-encoder's evidence, fragmentation); `cap_main_allocator`
# holds it to what it reserved at ready plus this plus the SAM state.
MAIN_GROWTH_ROW = "main process torch growth"
MAIN_GROWTH_GIB = 0.5
ALLOC_CONF = "expandable_segments:True"     # T236: PYTORCH_CUDA_ALLOC_CONF of the container (freed segments go back to the driver)
BENCH_VOLUME, BENCH = "lv-bench", "/vol"   # T171: the confirm service's Volume (= modal_vjlm_confirm.VOLUME / V), mounted with `inproc`
PARLER_CACHE = f"{BENCH}/cache/parler"     # T216: the compile caches of the Parler server (inductor + FX graph, triton) on the lv-bench Volume (`inproc`)
# T217: one server's folder is PARLER_CACHE/<hash of its speed settings> (`parler_cache_dir`): fixed, so a second start with the same settings reuses it
# T171: the confirm stack's settings of Decision 28, as the environment modal_vjlm_confirm reads at import (LV_GPU and the GiB are added).
INPROC_ENV = {"LV_CONFIRM_INPROC": "1", "LV_ATTRIB": "bac_vllm", "LV_VJLM": "vllm", "LV_VJLM_ENC": "trt", "LV_VJLM_PREP": "gpu_resize",
              "LV_SAM": "1", "LV_SAM_ENC": "trt", "LV_SAM_PREP": "gpu"}
WAITS_PERIOD_S = 60.0                      # T171: the GPU lock's queue waits are printed this often (when they changed)
MAX_CONTAINERS, MIN_CONTAINERS, SCALEDOWN_S = 1, 0, 300
LIVE_CPU = 8                               # T215 (B-A15): was 4, for four vLLM engines plus the tracker, OSNet and the frame decoding (cgroup throttling in the logs)
OMP_THREADS = 2                            # T215 (B-A15): OMP_NUM_THREADS of each engine process (the vLLM start-up logged 4 against 4 CPUs, four times)
PARALLEL_START = os.environ.get("LV_PARALLEL_START", "1").lower() not in ("0", "off", "false", "no")   # T215 (B-A2); T266 (Decision 50, M164): on by default (ready 154.4 / 150.9 s against 319.5 s, 0 "No available memory" lines); LV_PARALLEL_START=0 restores the sequential start
GPU_SNAPSHOT = os.environ.get("LV_GPU_SNAPSHOT", "0").lower() in ("1", "on", "true", "yes")   # T215 (B-A2): Modal's GPU memory snapshot (experimental), read at deploy
# CPU memory snapshot, read at deploy; off by default: with it on and the parallel start, the deployed proposer failed twice at start-up
# (PermissionError on the HF cache Volume), while the same start without a snapshot (ephemeral held_bench) was ready in 125 s (M166).
MEMORY_SNAPSHOT = os.environ.get("LV_MEMORY_SNAPSHOT", "0").lower() in ("1", "on", "true", "yes")
MAX_INPUTS = 200                           # concurrent HTTP requests and WebSockets on the one container
TIMEOUT_S = 24 * 3600
CONFIRM_WARM_S = 300.0                     # wait for the confirm service's warm-up call this long at start
MAX_WARM_MINUTES = 720
CAPTION_S = 6.0                            # T199: LV_CAPTION_S default
YOLO_ENGINE_NAME = "yoloe-26s-seg.engine"   # T234: the tracker's TensorRT engine (yolo_engine_path)
TRACKER_KEEP = 500                          # T234: tracker steps in the p50 / p95 of the hold-times line (as GateWaits keeps)
CAPTION_STAGE = "caption"                 # T199: the GPU-lock stage of the captions (memory.STAGE): below every other stage
# T305: memory v2 (appearance and scene captions, keyframes, asker v2), off by switch until the adoption rule of tickets/T305.md passes.
# LV_MEMORY_V2=1 turns it on; LV_SCENE_CAPTION_S (4; 0 = no scene captions), LV_KEYFRAME_S (1; 0 = no keyframes), LV_KEYFRAME_MB (300, the
# RAM ring). The disk tier of the keyframes needs LV_MEMORY_KEY from the Secret `lv-memory-key`, attached only when LV_MEMORY_SECRET=1 at
# deploy (a deploy must not fail before Setup has created that Secret); without the key the keyframes stay in RAM.
SCENE_STAGE = "scene_caption"             # T305: = memory.SCENE_STAGE, the scene captions' GPU-lock stage (lowest, with the captions)
CAPTION_STAGES = (CAPTION_STAGE, SCENE_STAGE)
SCENE_CAPTION_S, KEYFRAME_S, KEYFRAME_MB = 4.0, 1.0, 300.0
SECRET_MEMORY = "lv-memory-key"           # LV_MEMORY_KEY: the AES-GCM key of the stored keyframes (keyframes.load_key)
MEMORY_SECRET = os.environ.get("LV_MEMORY_SECRET", "0").lower() in ("1", "on", "true", "yes")      # T305, read at deploy
# Item 4 (watch/notify.py): the notification channels' tokens (LV_NTFY_*, LV_TELEGRAM_*, LV_SLACK_WEBHOOK, LV_DISCORD_WEBHOOK, LV_WEBHOOK_URL,
# LV_SMTP_*, LV_TWILIO_*, LV_PUBLIC_URL) come from the Secret `lv-notify`, attached only when LV_NOTIFY_SECRET=1 at deploy (a deploy must not
# fail before the operator has created that Secret); without it the notifier has no channel and pushes nothing.
SECRET_NOTIFY = "lv-notify"
NOTIFY_SECRET = os.environ.get("LV_NOTIFY_SECRET", "0").lower() in ("1", "on", "true", "yes")
RELOOK_STAGE = "proposer"                 # T305: the asker's re-look takes the lock as the proposer does (the user waits for it)

# The live defaults of scripts/run_watch.py (Decisions 21, 22, 26-28), as its command line. --memory stays unset: on when the
# OSNet weights exist (resolve_opts); --no-web stays unset: a person can be selected on the page.
LIVE_ARGV = ("--track", "--confirm", "modal", "--confirm-transport", "ws", "--focus-sam", "auto", "--person-check", "periodic",
             "--attrib", "bac", "--attrib-thr", "0.8", "--rearm-s", "4", "--sentence", "after", "--attrib-on-error", "hold",
             # T238: the tracker on every camera frame (16 fps, M153); a lost track is kept 7.5 s as ByteTrack's 30 frames were at 4/s
             "--frames-all", "--track-rate", "16", "--track-forget-s", "7.5",
             # latency study L1: every stored frame wakes the in-process pusher, so the ring holds the window's newest frame when its
             # alert asks (the 0.25 s push period could leave it behind: a ring_miss, then up to ATTRIB_RETRY_WAIT_S 1.5 s of wait).
             # Same frames, same ring: no model input changes.
             "--push-on-frame", "on")
# T321 (F06 1a): what the switch LV_DECODE_PUSH=1 adds to LIVE_ARGV (`live_argv`): the stored JPEG goes to the in-process confirmer as it
# is (C-45) and every stored frame wakes the pusher (C-46). Off by default: turning it on is the adoption decision of a paired GPU run
# (Decision 53), not made here.
DECODE_PUSH_ARGV = ("--decode-once", "on")      # (--push-on-frame on is in LIVE_ARGV since the latency study)
WEIGHTS = ("models/yoloe/yoloe-26s-seg.pt", "models/yoloe/mobileclip2_b.ts", "models/reid/osnet_ain_x1_0_msmt17.pth",
           # T229: the face detector and embedder of the passive face memory (CPU ONNX Runtime; fetch with scripts/face_models_t229.py).
           # LV_FACE_DIR points face.py at them; LV_FACE=0 turns the memory off, LV_FACE_THREADS sets its CPU threads.
           "models/face/yunet_2023mar.onnx", "models/face/buffalo_l_w600k_r50.onnx")
FACE_THREADS = 6                            # T229: ONNX Runtime threads of the face worker (the container has 24 CPUs; LIVE_CPU is the reservation)
SCRIPT_FILES = ("modal_attrib.py", "modal_bac_vllm.py", "modal_ava.py", "ava_person_eval.py", "focus_id_eval.py", "_path.py",
                "run_watch.py",
                # T171, the confirm stack of the in-process path (modal_vjlm_confirm and the three modules it loads):
                "modal_vjlm_confirm.py", "modal_vjlm_vllm.py", "modal_vjepa_trt.py", "modal_sam3_trt.py")
# Local modules imported at the top level of this file: every image that loads it (the GPU class, `check`, the CPU functions
# used by `urls`) needs them in CODE/scripts (the first deploy failed in `urls`: "No module named 'modal_attrib'").
TOP_LEVEL_LOCAL = ("modal_attrib.py", "modal_bac_vllm.py")

# T164: the image's packages. vLLM brings torch and torchvision; ultralytics, torchreid and CLIP go in without their
# dependencies (see the comment at the image). CLIP is ultralytics' fork (YOLOE's text model does `import clip` at import time),
# pinned to a commit, as an archive URL (debian_slim has no git); its own requirements are ftfy, regex, tqdm.
CLIP_PIN = "https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip"
FLASHINFER_VERSION = "0.7.3"      # T232: the flashinfer-python that vLLM brings; without flashinfer-cubin of the same version vLLM says
# "FlashInfer kernels are disabled: flashinfer-cubin is not installed" (23 Nov log)
IMAGE_PIP = (B.VLLM_PIN, B.TRANSFORMERS_VLLM, "pillow", "opencv-python-headless", "av", "numpy", "pydantic", "pyyaml", "httpx",
             "tqdm", "fastapi", "uvicorn", "websockets", "scipy", "matplotlib", "requests", "psutil", "polars", "ultralytics-thop",
             "yacs", "six", "future", "ftfy", "regex", "lap", "gdown", "tensorboard", "h5py", "imageio", "Cython",
             "librosa", "soundfile", "kokoro",      # T208: Kokoro-82M (misaki G2P; espeak-ng is an apt package of the image)
             "onnxruntime", "cryptography",      # T229: the face models (CPU ONNX Runtime) and the Fernet encryption of the stored face embeddings
             "langgraph-checkpoint-sqlite==3.1.3")      # flashinfer-cubin: no 0.7.x on PyPI (latest 0.6.13, 23 Nov), so not pinned here; a benchmark arm. T199: the person memory's store (MIT; brings langgraph-checkpoint and sqlite-vec). T187: vLLM's audio extras (`vllm[audio]`), for Whisper; lap: ultralytics' ByteTrack (else it pip-installs at run time)
IMAGE_PIP_NODEPS = ("ultralytics==8.4.215", "torchreid==0.2.5", CLIP_PIN)
# T171: what the confirm stack adds (= modal_vjlm_confirm.PIP_VLLM_KEPT without av / PyYAML, and PIP_TRT; vLLM 0.34.0 and
# transformers 5.20.2 are the same pins as above). Installed with the first block, so the torch of vLLM is not replaced.
IMAGE_PIP_INPROC = ("accelerate==1.12.0", "eva-decord==0.6.1", "torch-tensorrt==2.14.0", "tensorrt==11.1.0.106")

# What `check` imports in the container: "module" or "module:name". The third-party ones are the imports reached by the GPU class
# (build_watch with the live defaults, the live server, the history store, the vLLM backend).
CHECK_IMPORTS = ("cv2", "numpy", "PIL", "av", "yaml", "pydantic", "httpx", "fastapi", "uvicorn", "websockets", "scipy",
                 "matplotlib", "requests", "psutil", "polars", "modal", "torch", "torchvision", "transformers:AutoProcessor",
                 "vllm:LLM", "vllm:SamplingParams", "vllm.sampling_params:StructuredOutputsParams",
                 "clip", "ftfy", "regex", "lap", "ultralytics:YOLOE", "ultralytics.nn.text_model", "torchreid",
                 "onnxruntime", "cryptography.fernet:Fernet", "secondlook.watch.face",      # T229
                 "cryptography.hazmat.primitives.ciphers.aead:AESGCM", "secondlook.watch.keyframes",      # T305
                 "transformers:CLIPModel", "secondlook.watch.recall",      # T307: meaning and picture search
                 "secondlook.watch.build", "secondlook.watch.ingest", "secondlook.watch.confirm", "secondlook.watch.track",
                 "secondlook.watch.focus", "secondlook.watch.reid", "secondlook.watch.web", "secondlook.watch.loop",
                 "secondlook.watch.history", "secondlook.watch.live_server", "secondlook.watch.vllm_backend",
                 "secondlook.watch.plan", "secondlook.watch.speech", "secondlook.watch.memory", "librosa", "soundfile",
                 "secondlook.watch.tts", "secondlook.watch.parler_server", "kokoro:KPipeline", "langgraph.store.sqlite:SqliteStore",
                 "flashinfer")      # T232
# Import name -> a key of IMAGE_PIP / IMAGE_PIP_NODEPS that provides it (see spec_key); `modal` is added by Modal itself.
IMPORT_PIP = {"cv2": "opencv-python-headless", "numpy": "numpy", "PIL": "pillow", "av": "av", "yaml": "pyyaml",
              "pydantic": "pydantic", "httpx": "httpx", "fastapi": "fastapi", "uvicorn": "uvicorn", "websockets": "websockets",
              "scipy": "scipy", "matplotlib": "matplotlib", "requests": "requests", "psutil": "psutil", "polars": "polars",
              "onnxruntime": "onnxruntime", "cryptography": "cryptography",      # T229
              "torch": "vllm", "torchvision": "vllm", "transformers": "transformers", "vllm": "vllm", "clip": "ultralytics/clip",
              "ftfy": "ftfy", "regex": "regex", "lap": "lap", "ultralytics": "ultralytics", "torchreid": "torchreid",
              "librosa": "librosa", "soundfile": "soundfile", "kokoro": "kokoro", "parler_tts": None,      # T210: parler_server.py imports it in its own venv (parler_build_commands)
               "flashinfer": "vllm",      # T232: flashinfer-python comes with vLLM
               "langgraph": "langgraph-checkpoint-sqlite", "tqdm": "tqdm", "yacs": "yacs", "six": "six", "starlette": "fastapi", "modal": None,
               "sqlite_vec": "langgraph-checkpoint-sqlite"}      # T307: recall.micro_bench only; sqlite-vec 0.1.9 comes with it
CHECK_FRAMES = 10


# ------------------------------------------------------------------ pure helpers (tested)

@dataclasses.dataclass(frozen=True)
class LiveCfg:
    app: str
    gpu: str
    model: str
    proposer_gib: float
    confirm_app: str
    confirm: str = DEFAULT_CONFIRM          # T171: "inproc" | "remote"
    attrib_gib: float = BAC_GIB             # T171: BAC-4B's vLLM memory (`inproc`)
    vjlm_gib: float = VJLM_GIB              # T171: V-JEPA-LM's vLLM memory (`inproc`)
    stt: bool = False                       # T187: speech-to-text for the push-to-talk of the pages; T282 (Decision 51): off by default, LV_STT=1 turns it on
    stt_gib: float = STT_GIB                # T187: the speech engine's vLLM memory (LV_STT_GIB)
    caption_s: float = CAPTION_S            # T199: seconds between the person captions of the history memory (LV_CAPTION_S; 0 = off)
    tts: bool = True                        # T208: the server voice (LV_TTS=0 turns it off: the pages use the browser's voice); T282 amendment: on, Kokoro
    tts_engine: str = DEFAULT_TTS_ENGINE    # T210: LV_TTS_ENGINE: parler (Indic Parler-TTS, Kokoro as the fallback) | kokoro (Kokoro only; T282: the default)
    yolo_engine: bool = True                # T234: the tracker loads its TensorRT engine (yolo_engine_path) when there; LV_YOLO_ENGINE=0 at deploy: the .pt
    control_url: str = ""                   # T245 (C-57): LV_CONTROL_URL, the control app's https address (the live pages' "stopped" link and QR code)
    region: str = ""                        # T245 (C-70): LV_LIVE_REGION, Modal's `region=` of the live class; empty = Modal chooses (today's behaviour)
    memory_v2: bool = False                 # T305: LV_MEMORY_V2 (off until the adoption rule passes)
    scene_caption_s: float = SCENE_CAPTION_S      # T305: LV_SCENE_CAPTION_S (with memory v2; 0 = no scene captions)
    keyframe_s: float = KEYFRAME_S          # T305: LV_KEYFRAME_S (with memory v2; 0 = no keyframes)
    keyframe_mb: float = KEYFRAME_MB        # T305: LV_KEYFRAME_MB, the keyframes' RAM ring
    batched_prefill: bool = False           # T322: LV_BATCHED_PREFILL=1 (the larger prefill budgets of the confirm engines; off by default)
    multi_cam: int = 1                      # LV_MULTI_CAM: cameras watched on the one GPU (1-4; docs/MULTICAM_DESIGN.md)

    @property
    def inproc(self) -> bool:
        return self.confirm == "inproc"


def check_gpu(gpu: str) -> str:
    if gpu not in GPU_GIB:
        raise ValueError(f"LV_LIVE_GPU {gpu!r}: choose from {', '.join(GPU_GIB)}")
    return gpu


def gpu_util(gib: float, gpu: str) -> float:
    """vLLM `gpu_memory_utilization` for `gib` GiB on `gpu`. The tracker and the CUDA contexts need OTHER_MODELS_GIB more."""
    check_gpu(gpu)
    if not gib > 0:
        raise ValueError(f"LV_PROPOSER_GIB {gib!r} must be > 0")
    if gib > GPU_GIB[gpu] - OTHER_MODELS_GIB:
        raise ValueError(f"LV_PROPOSER_GIB {gib:g} does not fit {gpu} ({GPU_GIB[gpu]:g} GiB, {OTHER_MODELS_GIB:g} GiB kept for the "
                         f"tracker): at most {GPU_GIB[gpu] - OTHER_MODELS_GIB:g}")
    return round(gib / GPU_GIB[gpu], 4)


def proposer_quantization(model: str, env) -> str | None:
    """T296: vLLM's `quantization` argument of the proposer engine: None for a prequantised "-FP8" checkpoint (vLLM reads its
    quantization_config) and, by default ("auto"), None (BF16) for a model with no FP8 checkpoint: project rule, no
    self-quantisation. "fp8" = vLLM online FP8, opt-in only. "none" = BF16 opt-out. Bad values are errors."""
    q = (env.get("LV_PROPOSER_QUANT") or "").strip().lower() or "auto"
    if q not in PROPOSER_QUANTS:
        raise ValueError(f"LV_PROPOSER_QUANT {q!r}: choose from {', '.join(PROPOSER_QUANTS)}")
    prequantised = str(model).upper().endswith("-FP8")
    if q == "none":
        if prequantised:
            raise ValueError(f"LV_PROPOSER_QUANT=none with {model}: the opt-out needs a BF16 model (LV_PROPOSER_MODEL={BF16_MODEL})")
        return None
    if q == "fp8":
        return None if prequantised else "fp8"
    return None


def quant_env(env) -> dict:
    """T296: {name: value} of the QUANT_SWITCHES set (non-empty) in `env`."""
    return {k: str(env[k]) for k in QUANT_SWITCHES if env.get(k)}


def check_proposer_budget(model: str, gib: float) -> None:
    """T185: refuse a proposer budget below the weights of a known model plus PROPOSER_HEADROOM_GIB (vLLM would fail to start)."""
    w = MODEL_WEIGHTS_GIB.get(model)
    if w is not None and gib < w + PROPOSER_HEADROOM_GIB:
        raise ValueError(f"LV_PROPOSER_GIB {gib:g} is too small for {model}: its weights are {w:g} GiB and the KV cache needs "
                         f"{PROPOSER_HEADROOM_GIB:g} more, so at least {w + PROPOSER_HEADROOM_GIB:g}")


def config_from_env(env) -> LiveCfg:
    """Settings from the environment (a mapping); unset or empty means the default. Bad values are errors."""
    def get(name: str, default: str) -> str:
        return (env.get(name) or "").strip() or default
    def number(name: str, default: float) -> float:
        try:
            return float(get(name, str(default)))
        except ValueError as e:
            raise ValueError(f"{name} {env.get(name)!r} is not a number") from e
    gpu = check_gpu(get("LV_LIVE_GPU", DEFAULT_GPU))
    mode = get("LV_LIVE_CONFIRM", DEFAULT_CONFIRM)
    if mode not in CONFIRM_MODES:
        raise ValueError(f"LV_LIVE_CONFIRM {mode!r}: choose from {', '.join(CONFIRM_MODES)}")
    if mode == "inproc" and gpu not in ENGINE_TAGS:
        raise ValueError(f"LV_LIVE_CONFIRM=inproc on {gpu}: the confirm stack has TensorRT engines for {', '.join(ENGINE_TAGS)} only "
                         f"(build them for {gpu} first, or use LV_LIVE_CONFIRM=remote)")
    model = get("LV_PROPOSER_MODEL", DEFAULT_MODEL)
    gib = number("LV_PROPOSER_GIB", BF16_DEFAULT_GIB if model == BF16_MODEL else DEFAULT_GIB)
    batched = batched_prefill(env)
    bac_default, vjlm_default = engine_gib(batched)      # T322: the budgets that hold the larger prefill when it is on
    attrib_gib, vjlm_gib = number("LV_ATTRIB_GIB", bac_default), number("LV_VJLM_GIB", vjlm_default)
    for name, v in (("LV_ATTRIB_GIB", attrib_gib), ("LV_VJLM_GIB", vjlm_gib)):
        if not v > 0:
            raise ValueError(f"{name} {v!r} must be > 0")
    stt_gib = number("LV_STT_GIB", STT_GIB)
    if not stt_gib > 0:
        raise ValueError(f"LV_STT_GIB {stt_gib!r} must be > 0")
    gpu_util(gib, gpu)      # fits the card, or an error now rather than in the container
    check_proposer_budget(model, gib)
    proposer_quantization(model, env)       # T296: a bad LV_PROPOSER_QUANT is an error at deploy
    tts_engine = get("LV_TTS_ENGINE", DEFAULT_TTS_ENGINE).lower()
    if tts_engine not in TTS_ENGINES:
        raise ValueError(f"LV_TTS_ENGINE {tts_engine!r}: choose from {', '.join(TTS_ENGINES)}")
    caption_s = number("LV_CAPTION_S", CAPTION_S)
    if not 0 <= caption_s <= 3600:
        raise ValueError(f"LV_CAPTION_S {caption_s!r} must be 0 (off) or at most 3600 seconds")
    scene_s, kf_s, kf_mb = number("LV_SCENE_CAPTION_S", SCENE_CAPTION_S), number("LV_KEYFRAME_S", KEYFRAME_S), number("LV_KEYFRAME_MB", KEYFRAME_MB)
    if not 0 <= scene_s <= 3600:
        raise ValueError(f"LV_SCENE_CAPTION_S {scene_s!r} must be 0 (off) or at most 3600 seconds")
    if not 0 <= kf_s <= 60:
        raise ValueError(f"LV_KEYFRAME_S {kf_s!r} must be 0 (off) or at most 60 seconds")
    if not 1 <= kf_mb <= 8192:
        raise ValueError(f"LV_KEYFRAME_MB {kf_mb!r} must be between 1 and 8192")
    multi_cam = check_multi_cam(get("LV_MULTI_CAM", "1"))
    if multi_cam > 1 and mode != "inproc":      # the cameras' confirm sessions share the in-process stack (build_other_cameras)
        raise ValueError(f"LV_MULTI_CAM={multi_cam} needs LV_LIVE_CONFIRM=inproc (the remote confirm service serves one camera)")
    cfg = LiveCfg(get("LV_LIVE_APP", DEFAULT_APP), gpu, model, gib,
                  get("LV_CONFIRM_APP", DEFAULT_CONFIRM_APP), mode, attrib_gib, vjlm_gib,
                  get("LV_STT", "0").lower() not in ("0", "off", "false", "no"), stt_gib, caption_s,
                  get("LV_TTS", "1").lower() not in ("0", "off", "false", "no"), tts_engine,
                  get("LV_YOLO_ENGINE", "1").lower() not in ("0", "off", "false", "no"),
                  check_control_url(get("LV_CONTROL_URL", "")), check_region(get("LV_LIVE_REGION", "")),
                  get("LV_MEMORY_V2", "0").lower() in ("1", "on", "true", "yes"), scene_s, kf_s, kf_mb, batched, multi_cam)
    check_plan(memory_plan(cfg), cfg)
    return cfg


MAX_MULTI_CAM = 4      # docs/MULTICAM_DESIGN.md: at most 4 cameras on the one GPU
STOP_CAMERA_S = 30.0      # stop_cameras: the longest wait for the other cameras' systems (they stop together)


def check_multi_cam(v: str) -> int:
    """LV_MULTI_CAM: the number of cameras, an integer in 1..MAX_MULTI_CAM."""
    try:
        n = int(str(v).strip())
    except ValueError as e:
        raise ValueError(f"LV_MULTI_CAM {v!r}: an integer in 1..{MAX_MULTI_CAM}") from e
    if not 1 <= n <= MAX_MULTI_CAM:
        raise ValueError(f"LV_MULTI_CAM {v!r}: an integer in 1..{MAX_MULTI_CAM}")
    return n


def check_control_url(url: str) -> str:
    """T245 (C-57): the control app's address as the live pages may show it: empty (not set), or https:// with a host and no query, fragment or
    user part (a key never travels in it)."""
    url = (url or "").strip().rstrip("/")
    if not url:
        return ""
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.query or p.fragment or p.username or p.password:
        raise ValueError(f"LV_CONTROL_URL {url!r}: expected https://<host>[/path] without a query")
    return url


def check_region(region: str) -> str:
    """T245 (C-70): a Modal region name (letters, digits, dashes; "ap-south", "ap-south-1", "asia-south1"), or empty."""
    region = (region or "").strip().lower()
    if region and not re.fullmatch(r"[a-z]{2,}(-[a-z0-9]+)*", region):
        raise ValueError(f"LV_LIVE_REGION {region!r}: not a region name")
    return region


def region_options(cfg: LiveCfg) -> dict:
    """T245 (C-70): the `@app.cls` argument of the region; {} when LV_LIVE_REGION is not set (Modal places the container, as before)."""
    return {"region": cfg.region} if cfg.region else {}


def control_url_kwargs(factory, env) -> dict:
    """T245 (C-57): {"control_url": LV_CONTROL_URL} for `create_live_app` when it takes that argument and the address is set; else {} (the
    server can read LV_CONTROL_URL from the environment itself)."""
    url = check_control_url(env.get("LV_CONTROL_URL") or "")
    try:
        takes = "control_url" in inspect.signature(factory).parameters
    except (TypeError, ValueError):
        takes = False
    return {"control_url": url} if url and takes else {}


def dict_progress(d):
    """T245 (C-58): `progress(state)` that writes the keys step, index, of, failed, error of `state` into the Modal Dict `d` (lv-live-start, read by
    the control service's Start job; it clears the Dict before a start)."""
    def put(state: dict) -> None:
        for k in ("step", "index", "of", "failed", "error"):
            d[k] = state.get(k)
    return put


def shutdown(system, history, captions=None, say=print, memory_v2=None, labels=None) -> list[str]:
    """T245 (C-74): the container's exit, in order: the caption timer, the watch loop (it writes into the history store until it stops) and the confirm
    stack's threads, the speech and voice engines, then the history store (its last Volume commit). Each part that fails is printed and the rest
    still runs. -> the parts closed, in order (for the tests). T305: with `memory_v2` (`start_memory_v2`) its timers stop after the captions and
    the keyframe store (its queue, its last Volume commit) closes before the history store."""
    done = []
    parts = [("captions", lambda: captions.stop() if captions is not None else None),
             ("loop", lambda: stop_cameras(system, say) if system is not None else None),
             ("confirm stack", lambda: close_inproc(system, say) if system is not None else None),
             ("speech", lambda: system.stt.close() if getattr(system, "stt", None) is not None else None),
             ("voice", lambda: system.tts.close() if getattr(system, "tts", None) is not None else None),
             ("history", lambda: history.close() if history is not None else None)]
    if memory_v2 is not None:
        parts.insert(1, ("memory v2 timers", memory_v2.stop_timers))
        parts.insert(len(parts) - 1, ("keyframes", memory_v2.close_store))
    labels = getattr(getattr(system, "loop", None), "labels", None) if labels is None else labels
    if labels is not None:
        parts.insert(len(parts) - 1, ("labels", labels.stop))
    for name, fn in parts:
        try:
            fn()
            done.append(name)
        except Exception as e:  # noqa: BLE001 - the rest must still close
            say(f"[lv-live] shutdown: {name}: {type(e).__name__}: {e}", flush=True)
    return done


def stop_cameras(system, say=print) -> None:
    """docs/MULTICAM_DESIGN.md step 5: the other cameras' systems (`system.others`, with their live labels) stop first, together (one
    thread each: a stop may wait seconds for its loop), then the primary camera's. One camera: `system.stop(5.0)`, as before."""
    def stop_one(o) -> None:
        try:
            o.stop(5.0)
            labels = getattr(getattr(o, "loop", None), "labels", None)
            if labels is not None:
                labels.stop()
        except Exception as e:  # noqa: BLE001 - the primary and the rest still stop
            say(f"[lv-live] shutdown: camera {getattr(o, 'cam_key', '?')}: {type(e).__name__}: {e}", flush=True)
    threads = [threading.Thread(target=stop_one, args=(o,), name="stop-camera", daemon=True)
               for o in list(getattr(system, "others", None) or [])]
    for th in threads:
        th.start()
    for th in threads:
        th.join(STOP_CAMERA_S)
    system.stop(5.0)


def memory_plan(cfg: LiveCfg) -> dict:
    """T171: the GPU memory of every engine, in GiB, against the card: {"card_gib", "limit_gib" (card less FREE_GIB), "rows": [(engine,
    GiB, what it is)], "total_gib"}. The vLLM engines are budgets (`gpu_memory_utilization` x card); the rest are allowances
    (ALLOWANCE_GIB), not measurements. With `remote` the confirm engines are on the confirm service's GPU and count 0 here."""
    here = cfg.inproc
    batch_note = "; LV_BATCHED_PREFILL=1: + estimated prefill activations, not measured" if cfg.batched_prefill else ""      # T322
    rows = [(f"proposer {cfg.model}", cfg.proposer_gib, "vLLM budget (LV_PROPOSER_GIB)"),
            ("BAC-4B", cfg.attrib_gib if here else 0.0, f"vLLM budget (LV_ATTRIB_GIB){batch_note}" if here else f"remote ({cfg.confirm_app})"),
            ("V-JEPA-LM LM", cfg.vjlm_gib if here else 0.0, f"vLLM budget (LV_VJLM_GIB){batch_note}" if here else f"remote ({cfg.confirm_app})")]
    rows.append((STT_ROW, cfg.stt_gib if cfg.stt else 0.0, "vLLM budget (LV_STT_GIB)" if cfg.stt else "off (LV_STT=0)"))
    rows.append((TTS_ROW, TTS_GIB if cfg.tts else 0.0,
                 "allowance, not measured (0.31 GiB of fp32 weights + activations)" if cfg.tts else "off (LV_TTS=0)"))
    parler = cfg.tts and cfg.tts_engine == "parler"
    rows.append((PARLER_ROW, PARLER_GIB if parler else 0.0,
                 "measured (M144: 4,397 MiB after the passes, L40S)" if parler else "off (LV_TTS=0)" if not cfg.tts else "off (LV_TTS_ENGINE=kokoro)"))
    for name, gib in ALLOWANCE_GIB:
        confirm_side = name.startswith(("V-JEPA", "SAM 3"))
        if name == "YOLOE" and cfg.multi_cam > 1:      # docs/MULTICAM_DESIGN.md step 5: one tracker engine per camera
            rows.append((name, round(gib * cfg.multi_cam, 3), f"allowance x {cfg.multi_cam} cameras (LV_MULTI_CAM)"))
            continue
        rows.append((name, gib if here or not confirm_side else 0.0,
                     "allowance" if here or not confirm_side else f"remote ({cfg.confirm_app})"))
    rows.append((SAM_STATE_ROW, SAM_STATE_GIB if here else 0.0,
                 f"bounded: {SAM_MAX_PEOPLE} people x ({SAM_KEEP_FRAMES} kept frames x {SAM_KEPT_MIB:.2f} MiB + seed {SAM_SEED_MIB:.2f} MiB), "
                 "from the tensor shapes" if here else f"remote ({cfg.confirm_app})"))
    rows.append((MAIN_GROWTH_ROW, MAIN_GROWTH_GIB, "allowance (the main process allocator is capped to it)"))
    return {"card_gib": GPU_GIB[cfg.gpu], "limit_gib": GPU_GIB[cfg.gpu] - FREE_GIB, "rows": rows,
            "total_gib": round(sum(g for _, g, _ in rows), 3)}


def check_plan(plan: dict, cfg: LiveCfg) -> None:
    """T171: refuse to start when the engines together need more than the card minus FREE_GIB."""
    if plan["total_gib"] > plan["limit_gib"]:
        raise ValueError(f"GPU memory plan {plan['total_gib']:g} GiB exceeds {cfg.gpu} {plan['card_gib']:g} GiB less {FREE_GIB:g} GiB "
                         f"({plan['limit_gib']:g}): lower LV_PROPOSER_GIB / LV_ATTRIB_GIB / LV_VJLM_GIB / LV_STT_GIB\n" + "\n".join(plan_lines(plan, cfg)))


def main_cap_gib(cfg: LiveCfg) -> float:
    """T236: what the main process's torch allocator may add after ready: the SAM state (with `inproc`) and MAIN_GROWTH_GIB."""
    return round((SAM_STATE_GIB if cfg.inproc else 0.0) + MAIN_GROWTH_GIB, 2)


MAIN_PROCESS_ROWS = (TTS_ROW, "V-JEPA-LM encoder (TensorRT) + contexts", "SAM 3 (TensorRT)", "YOLOE")      # T245 (C-71): what this process holds


def main_plan_gib(cfg: LiveCfg) -> float:
    """T245 (C-71): the plan's rows of the engines that live in this process (Kokoro, the V-JEPA encoder, SAM 3, YOLOE), without the SAM state and
    the growth rows (`main_cap_gib` adds those): what the plan already gives this process before any growth."""
    return round(sum(g for n, g, _ in memory_plan(cfg)["rows"] if n in MAIN_PROCESS_ROWS), 2)


def cap_main_allocator(cfg: LiveCfg, say=print, torch_mod=None, env=None) -> float | None:
    """T236: caps this process's torch caching allocator (`torch.cuda.set_per_process_memory_fraction`) at what it reserved at ready plus
    `main_cap_gib`: SAM 3, the V-JEPA encoder, Kokoro and the pre-encoder live here, the vLLM engines and Parler in processes of their own. A
    growth past the plan then fails here (a SAM step or a pre-encode is skipped and reported) instead of taking the memory a vLLM engine needs
    for its next activation (24 Nov: the proposer's EngineCore died on 32 MiB). -> the fraction set, or None (LV_MAIN_GPU_CAP=0, no CUDA, no
    CUDA context in this process yet).
    T245 (C-71): the warm-up before ready runs no SAM tracking step and no pre-encode batch, so "reserved at ready" can be far below what those
    need, and every SAM step would then fail for the whole session. The base is the larger of "reserved at ready" and the plan's rows of this
    process (`main_plan_gib`): memory the plan already counts is never denied, a growth past the plan still is."""
    env = os.environ if env is None else env
    if (env.get("LV_MAIN_GPU_CAP") or "1").strip().lower() in ("0", "off", "false", "no"):
        say("[lv-live] main process allocator: not capped (LV_MAIN_GPU_CAP=0)", flush=True)
        return None
    try:
        torch = torch_mod or importlib.import_module("torch")
        cuda = torch.cuda
        if not cuda.is_available() or not cuda.is_initialized():
            return None
        total = cuda.get_device_properties(0).total_memory
        reserved = cuda.memory_reserved()
        planned = main_plan_gib(cfg) * 2**30
        base = max(reserved, planned)
        cap = base + main_cap_gib(cfg) * 2**30
        frac = round(min(1.0, cap / total), 4)
        cuda.set_per_process_memory_fraction(frac)
    except Exception as e:  # noqa: BLE001 - the cap is a guard; the service runs without it
        say(f"[lv-live] main process allocator: cap not set: {type(e).__name__}: {e}", flush=True)
        return None
    which = "reserved at ready" if reserved >= planned else "the plan's rows of this process"
    say(f"[lv-live] main process allocator capped at {cap / 2**30:.2f} GiB (fraction {frac}): {base / 2**30:.2f} ({which}; reserved at ready "
        f"{reserved / 2**30:.2f}, plan {planned / 2**30:.2f}) + {main_cap_gib(cfg):g} (SAM state + growth)", flush=True)
    return frac


SPEECH_ROWS = (STT_ROW, TTS_ROW, PARLER_ROW)      # T282: rows of the speech engines (off by default, Decision 51)


def speech_row_off(name: str, gib: float) -> bool:
    """T282: a speech engine's row that is switched off (0 GiB): `plan_lines` leaves it out (the plan keeps it at 0 for the sums)."""
    return name in SPEECH_ROWS and gib == 0.0


def plan_lines(plan: dict, cfg: LiveCfg) -> list[str]:
    out = [f"[lv-live] GPU memory plan on {cfg.gpu} (confirm: {cfg.confirm}), GiB:"]
    out += [f"[lv-live]   {name:<42} {gib:>6.2f}  {what}" for name, gib, what in plan["rows"] if not speech_row_off(name, gib)]
    out.append(f"[lv-live]   {'total':<42} {plan['total_gib']:>6.2f}  of {plan['card_gib']:g} less {FREE_GIB:g} = {plan['limit_gib']:g}; "
               f"free after the plan {plan['card_gib'] - plan['total_gib']:.2f}")
    return out


def clean_key(key) -> str:
    """The access key as read from the secret: stripped, not empty, no whitespace inside."""
    key = (key or "").strip()
    if not key:
        raise ValueError(f"secret {SECRET_KEY} has no LV_LIVE_KEY (create it: see docs/LIVE_CLOUD_DESIGN.md, Run)")
    if any(c.isspace() for c in key):
        raise ValueError("LV_LIVE_KEY must not contain whitespace")
    return key


def build_urls(base: str) -> dict:
    """{"cam": ..., "dash": ...}: the phone page and the dashboard. T245 (C-74): no key in them (the server reads none from a link; the pages
    ask for it in their sign-in form), so no key lands in a terminal or a browser history."""
    base = (base or "").strip().rstrip("/")
    if not base.startswith("https://"):
        raise ValueError(f"web URL {base!r}: expected https:// (the phone camera needs HTTPS)")
    return {"cam": f"{base}/cam", "dash": f"{base}/dash"}


def check_minutes(minutes) -> int:
    if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= MAX_WARM_MINUTES:
        raise ValueError(f"--minutes must be an integer in 1..{MAX_WARM_MINUTES}")
    return minutes


def is_not_deployed(e: BaseException) -> bool:
    """T215 (A-A21): is `e` Modal's "this app / class was not found" error (`modal.exception.NotFoundError`, a lookup of an app that is not
    deployed)? Judged by the class name and the message, so this file imports no Modal exception at the top level."""
    text = f"{type(e).__name__} {e}".lower()
    return type(e).__name__ == "NotFoundError" or "not found" in text or "not deployed" in text


def stop_live_containers(app: str, api=None, say=None) -> dict:
    """T235: the running containers of `app` stopped and waited for (secondlook.control.live_stop, the same code as the control service's
    Stop). Imported here, on the laptop: this file's top level stays stdlib + modal."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from secondlook.control.live_stop import stop_containers
    return stop_containers(app, api=api, say=say or (lambda m: print(m, flush=True)))


def not_deployed_message(app: str) -> str:
    return f"warm: the app {app!r} is not deployed. Deploy it first:\n    modal deploy scripts/modal_live.py\nthen run warm again."


SNAPSHOT_IMPORTS =("numpy", "cv2", "PIL.Image")      # T215: CPU-only imports done before the memory snapshot


def snapshot_options() -> dict:
    """T215 (B-A2): the `@app.cls` arguments of the memory snapshot: `enable_memory_snapshot=True` (a CPU snapshot: the imports of
    `SNAPSHOT_IMPORTS` are restored, the engines still start in `load`); with `LV_GPU_SNAPSHOT=1` also Modal's experimental GPU snapshot
    option. Neither is measured: a start with and without is compared by the first-line-to-ready wall time."""
    out: dict = {"enable_memory_snapshot": True} if MEMORY_SNAPSHOT or GPU_SNAPSHOT else {}
    if GPU_SNAPSHOT:
        out["experimental_options"] = {"enable_gpu_snapshot": True}
    return out


# T252: the switches of the held arms (docs/HELD_ARMS_T252.md), copied from the deploy's environment into the container when set; each is
# read and checked where it is used (secondlook.watch.held, modal_vjlm_confirm, run_watch.py). Unset = off, the default.
# T321: + DECODE_PUSH_SWITCH (`live_argv`), copied the same way.
DECODE_PUSH_SWITCH = "LV_DECODE_PUSH"
ARM_SWITCHES = ("LV_ATTRIB_GAP_CROPS", "LV_DECODE_ONCE", "LV_STACK_PARALLEL", "LV_C2_UNNAMED", "LV_C6_QUIET_S", "LV_C9_GAP_REARM",
                "LV_C14_TWO_CHECKS", "LV_C15_EVENT_BY_PERSON", "LV_C44_ADAPTIVE", "LV_C47_SAM_NO_LOCK", "LV_C49_SEP_WAIT_S",
                DECODE_PUSH_SWITCH,
                # latency study: the scheduling flags (secondlook.watch.tick) and the video credit (live_server), off / default when unset
                "LV_STEP_S", "LV_STEP_MIN_S", "LV_PROPOSER_DUTY", "LV_TRIGGER_TICK", "LV_KEEP_FPS", "LV_VIDEO_CREDIT_S",
                # alert path audit: the default-on items' off switches, and item 8 (per-engine locks, off by default)
                "LV_CONFIRM_RESERVE", "LV_ALERT_FINISHER", "LV_SUPPRESS_PREFETCH", "LV_ALERT_ATTRIB_RANK", "LV_SECOND_SHADOW_AFTER",
                "LV_VJLM_PROMPT_CACHE", "LV_ENGINE_LOCKS", "LV_PROPOSER_LONG_SIDE", "LV_FRAME_SYNC",
                # speculative confirm (off by default) and its threshold
                "LV_SPEC_CONFIRM", "LV_SPEC_P",
                # feature switches (unset = module default, unchanged image when unset)
                "LV_ACI", "LV_SUPPRESS", "LV_GROUND", "LV_GROUND_GATE", "LV_GROUND_FRAMES", "LV_GROUND_IOU",
                "LV_SECOND", "LV_SECOND_ARM", "LV_PRIOR_ALPHA", "LV_PRIOR_NULL", "LV_EVENT_GAP_S", "LV_NOTIFY", "LV_STREAM_PRIO",
                "LV_AUTO_SELECT", "LV_AUTO_SELECT_P")      # auto-select (on by default): LV_AUTO_SELECT=0 at deploy turns it off


def arm_env(env) -> dict:
    """T252: {name: value} of the ARM_SWITCHES set (non-empty) in `env`."""
    return {k: str(env[k]) for k in ARM_SWITCHES if env.get(k)}


# T317: the switches read from the environment at import that change a function's or class's definition and are not already carried by
# `container_env` from CFG (LV_LIVE_APP, LV_LIVE_GPU, LV_LIVE_CONFIRM: the app name, `gpu=`, the Volumes and the image's pip steps): the
# Live class's Secrets (LV_MEMORY_SECRET), its snapshot options and `@modal.enter(snap=...)` (LV_GPU_SNAPSHOT, LV_MEMORY_SNAPSHOT), the
# image's weight files (LV_WEIGHTS_VOLUME), the start mode (LV_PARALLEL_START) and `region=` (LV_LIVE_REGION). Each is copied from the deploy's
# environment into the image when set (non-empty), so the container's import declares the same objects (28 Nov: LV_MEMORY_SECRET=1 deployed 8
# objects and the container declared 7). Only the switch is copied, never a secret value; unset = not copied (the image is unchanged).
# T322: LV_BATCHED_PREFILL (BATCHED_PREFILL_ENV): the confirm engines' max_num_batched_tokens (modal_vjlm_confirm.make_engine,
# modal_vjlm_vllm.make_engine) as the deploy's plan counted them.
DEPLOY_SWITCHES = ("LV_MEMORY_SECRET", "LV_NOTIFY_SECRET", "LV_GPU_SNAPSHOT", "LV_MEMORY_SNAPSHOT", "LV_WEIGHTS_VOLUME", "LV_PARALLEL_START", "LV_LIVE_REGION",
                   BATCHED_PREFILL_ENV, "LV_LIVE_DATA_VOLUME", "LV_PROPOSER_ASYNC")      # LV_PROPOSER_ASYNC: vllm_backend.ASYNC_ENV


def deploy_switch_env(env) -> dict:
    """T317: {name: value} of the DEPLOY_SWITCHES set (non-empty) in `env`, as the deploy read them."""
    return {k: str(env[k]) for k in DEPLOY_SWITCHES if env.get(k)}


def container_env(cfg: LiveCfg) -> dict:
    """Environment of the image: the container reads the same settings as the deploy."""
    hf = hf_root(cfg)
    env = {"HF_HOME": hf, "HF_HUB_CACHE": f"{hf}/hub", "TOKENIZERS_PARALLELISM": "false",
           "PYTHONPATH": f"{CODE}/src:{CODE}/scripts", "LV_LIVE_APP": cfg.app, "LV_LIVE_GPU": cfg.gpu,
           "LV_PROPOSER_MODEL": cfg.model, "LV_PROPOSER_GIB": f"{cfg.proposer_gib:g}", "LV_CONFIRM_APP": cfg.confirm_app,
           "LV_LIVE_CONFIRM": cfg.confirm, "LV_ATTRIB_GIB": f"{cfg.attrib_gib:g}", "LV_VJLM_GIB": f"{cfg.vjlm_gib:g}",
           "LV_STT": "1" if cfg.stt else "0", "LV_STT_GIB": f"{cfg.stt_gib:g}", "LV_CAPTION_S": f"{cfg.caption_s:g}",
           "LV_TTS": "1" if cfg.tts else "0", "LV_TTS_ENGINE": cfg.tts_engine, "LV_PARLER_CACHE_DIR": PARLER_CACHE if cfg.inproc else f"{hf}/parler-cache",
           "OMP_NUM_THREADS": str(OMP_THREADS), "LV_PARALLEL_START": "1" if PARALLEL_START else "0",
           "LV_YOLO_ENGINE": yolo_engine_path(cfg) if cfg.yolo_engine else "0",      # T234: read by track.PersonTracker
           "PYTORCH_CUDA_ALLOC_CONF": ALLOC_CONF}      # T236: the main process and the vLLM engines (tts.parler_env keeps Parler's measured default)
    if cfg.memory_v2:      # T305: only when on (the image of the default deploy is unchanged)
        env |= {"LV_MEMORY_V2": "1", "LV_SCENE_CAPTION_S": f"{cfg.scene_caption_s:g}", "LV_KEYFRAME_S": f"{cfg.keyframe_s:g}",
                "LV_KEYFRAME_MB": f"{cfg.keyframe_mb:g}"}
    env |= arm_env(os.environ)      # T252: a held arm's switches (none set = nothing added)
    env |= quant_env(os.environ)    # T296: a weight-precision opt-out set at deploy (none set = FP8 everywhere)
    env |= deploy_switch_env(os.environ)      # T317: the definition switches as set at deploy (none set = nothing added); T245 (C-73): with
                                              # LV_WEIGHTS_VOLUME=1 the container links the weights from the Volume (the image has none)
    if cfg.multi_cam > 1:      # only when on: the image of a one-camera deploy is unchanged
        env["LV_MULTI_CAM"] = str(cfg.multi_cam)
    if cfg.control_url:
        env["LV_CONTROL_URL"] = cfg.control_url      # T245 (C-57): read by the live server (state field control_url)
    if cfg.inproc:       # what modal_vjlm_confirm reads at import: Decision 28, this card, and the compile caches on the Volume (T163)
        cache = f"{BENCH}/cache/vllm/{ENGINE_TAGS[cfg.gpu]}"
        env |= INPROC_ENV | {"LV_GPU": cfg.gpu, "VLLM_CACHE_ROOT": cache, "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor",
                             "TRITON_CACHE_DIR": f"{cache}/triton"}
    return env


def deploy_environment(env) -> dict:
    """T302: {"MODAL_ENVIRONMENT": name} when the deploy runs in a named Modal environment (lv-control's Setup and Start pass the target's),
    else {}. Baked into the image so that the container's own lookups by name (the Dict lv-live-start) stay in that environment."""
    v = (env.get("MODAL_ENVIRONMENT") or "").strip()
    return {"MODAL_ENVIRONMENT": v} if v else {}


WEIGHTS_VOLUME_DIR = "live-weights"      # T245 (C-73): the folder of WEIGHTS on the weights Volume (lv-bench with `inproc`, lv-hf-cache with `remote`)
WEIGHTS_FROM_VOLUME = os.environ.get("LV_WEIGHTS_VOLUME", "0").lower() in ("1", "on", "true", "yes")      # T245 (C-73), read at deploy; off by default


def weights_root(cfg: LiveCfg) -> str:
    """T245 (C-73): where the container finds WEIGHTS with LV_WEIGHTS_VOLUME=1 (put there once by `upload_weights`)."""
    return f"{BENCH if cfg.inproc else HF}/{WEIGHTS_VOLUME_DIR}"


def link_weights(root: str, code: str = CODE, names=WEIGHTS) -> list[str]:
    """T245 (C-73): with LV_WEIGHTS_VOLUME=1 the image holds no weight files: each of `names` is linked from `<root>/<rel>` (the Volume) to
    `<code>/<rel>`, where the live code reads it. A file missing on the Volume is an error that names `upload_weights`. -> the links made."""
    missing = [rel for rel in names if not pathlib.Path(root, rel).is_file()]
    if missing:
        raise FileNotFoundError(f"weights not on the Volume ({root}): {', '.join(missing)}; put them there once with "
                                "`modal run scripts/modal_live.py::upload_weights`")
    made = []
    for rel in names:
        dst = pathlib.Path(code, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(pathlib.Path(root, rel))
        made.append(str(dst))
    return made


def yolo_engine_path(cfg: LiveCfg) -> str:
    """T234: the tracker's TensorRT engine on the weights Volume of this mode (`inproc`: lv-bench at /vol; `remote`: lv-hf-cache at /hf),
    one folder per GPU; `yolo_engine` builds it there, with its `.json` (track.engine_meta) next to it."""
    return f"{BENCH if cfg.inproc else HF}/models/yoloe_trt/{ENGINE_TAGS.get(cfg.gpu, cfg.gpu.lower())}/{YOLO_ENGINE_NAME}"


def hf_root(cfg: LiveCfg) -> str:
    """The Hugging Face cache: `remote` keeps the lv-hf-cache Volume (/hf); `inproc` uses the confirm service's (/vol/hf), where V-JEPA-LM
    and SAM 3 are already cached."""
    return f"{BENCH}/hf" if cfg.inproc else HF


def run_watch_module():
    """scripts/run_watch.py as a module (its parser is the single definition of the options)."""
    for d in (str(ROOT / "scripts"), f"{CODE}/scripts"):
        if pathlib.Path(d, "run_watch.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    import run_watch
    return run_watch


def decode_push(env) -> bool:
    """T321 (F06 1a): DECODE_PUSH_SWITCH ("1" / "on" / "true" / "yes" = on; unset, empty, "0" / "off" / "false" / "no" = off, the
    default); anything else is an error."""
    v = str(env.get(DECODE_PUSH_SWITCH) or "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"{DECODE_PUSH_SWITCH} {v!r}: use 1 or 0")


def live_argv(cfg: LiveCfg, env=None) -> list[str]:
    """The options of `run_watch`. `inproc` keeps `--confirm modal --confirm-transport ws`: `inproc_confirmer` puts the in-process
    confirmer where the WebSocket client would be built, so every decision made for a WebSocket confirmer stays the same.
    T321: with DECODE_PUSH_SWITCH on (`env`, default os.environ) `--decode-once on` is added (push on frame is live); off (the default)
    the options are LIVE_ARGV as before (run_watch's own defaults for the two, LV_DECODE_ONCE / LV_PUSH_ON_FRAME or off)."""
    argv = list(LIVE_ARGV)
    if not cfg.inproc:      # T185: always passed; run_watch's own default is still the a10 app
        argv += ["--confirm-app", cfg.confirm_app]
    if decode_push(os.environ if env is None else env):
        argv += list(DECODE_PUSH_ARGV)
    return argv


def live_opts(cfg: LiveCfg, say=print):
    """The watch options of the live system: run_watch's parser with the live defaults, then the same resolve_opts."""
    from secondlook.watch import build as WB
    ap = run_watch_module().make_parser()
    a = ap.parse_args(live_argv(cfg))
    a.source = "push"
    WB.resolve_opts(a, ap.error, say)
    return a


def write_confirm_token(env, path=None) -> pathlib.Path:
    """WsConfirmer reads the token from a file (confirm.TOKEN_PATH); the container has it in LV_CONFIRM_TOKEN."""
    tok = (env.get("LV_CONFIRM_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError(f"LV_CONFIRM_TOKEN is not set (secret {SECRET_CONFIRM})")
    if path is None:
        from secondlook.watch import confirm as C
        path = C.TOKEN_PATH
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(tok + "\n")
    p.chmod(0o600)
    return p


class Steps:
    """One timing line per start step: `[lv-live] <name>: <s> s`; a failing step prints its error line and re-raises."""

    def __init__(self, say=print, clock=time.perf_counter, progress=None, of: int = 0) -> None:
        self.say, self.clock = say, clock
        self.rows: list[tuple[str, float]] = []
        self.progress, self.of, self.started = progress, of, 0      # T245 (C-58): `progress(dict)` gets every step's start and a failure
        self.failed_any = False
        self.lock = threading.Lock()

    def report(self, step: str, failed: bool = False, error: str | None = None, index: int | None = None) -> None:
        """T245 (C-58): {step, index, of, failed, error} to `progress` (the Modal Dict lv-live-start); a failing write is printed, never raised."""
        if self.progress is None:
            return
        with self.lock:
            i = self.started if index is None else index
        try:
            self.progress({"step": step, "index": min(i, self.of) if self.of else i, "of": self.of, "failed": failed, "error": error})
        except Exception as e:  # noqa: BLE001 - progress is for the app's screen; the start goes on
            self.say(f"[lv-live] start progress not written: {type(e).__name__}: {e}", flush=True)

    def __call__(self, name: str):
        steps = self

        class _Step:
            def __enter__(self_):
                self_.t0 = steps.clock()
                with steps.lock:
                    steps.started += 1
                steps.report(short_step(name))

            def __exit__(self_, et, ev, tb):
                dt = steps.clock() - self_.t0
                steps.rows.append((name, dt))
                if et is None:
                    steps.say(f"[lv-live] {name}: {dt:.1f} s", flush=True)
                else:
                    steps.say(f"[lv-live] {name}: FAILED after {dt:.1f} s: {et.__name__}: {ev}", flush=True)
                    steps.failed_any = True
                    steps.report(short_step(name), True, f"{short_step(name)}: {et.__name__}: {str(ev)[:200]}")
                return False
        return _Step()


def short_step(name: str) -> str:
    """T245 (C-58): the label of a start step for the app ("proposer", "confirm stack"): the name before its first "(" or "[", stripped;
    "proposer Qwen/..." -> "proposer"."""
    label = re.split(r"[(\[]", name, maxsplit=1)[0].strip()
    return "proposer" if label.startswith("proposer ") else label


# T245 (C-58): the steps `start_service` times, in either order (`of` of the progress): confirm stack (or token), options, proposer, hf cache
# commit, watch system, confirm warm-up, speech-to-text, model warm-up, text-to-speech, history store, start. A test counts them.
START_STEPS = 11
START_DICT = "lv-live-start"     # = secondlook.control.runner.START_DICT (T241): keys step, index, of, failed, error


def make_history(root, commit):
    """T159 HistoryStore(root); the Volume commit is passed as `commit` when the constructor takes it, else set as an attribute.
    T199: with the person memory (`memory=True`) when the constructor has it."""
    from secondlook.watch.history import HistoryStore
    params = inspect.signature(HistoryStore).parameters
    if "commit" in params:
        return HistoryStore(root, commit=commit, **({"memory": True} if "memory" in params else {}))
    store = HistoryStore(root)
    store.commit = commit
    return store


def wait_confirm(svc, timeout_s: float = CONFIRM_WARM_S, sleep=time.sleep, clock=time.monotonic) -> None:
    """Block until the confirm service's warm-up call has answered; a warm-up that failed or timed out is an error."""
    t0 = clock()
    while svc.warming and clock() - t0 < timeout_s:
        sleep(0.5)
    if svc.warming:
        raise RuntimeError(f"confirm service not warm after {timeout_s:g} s")
    if svc.warm_error:
        raise RuntimeError(f"confirm service warm-up failed: {svc.warm_error}")


@contextlib.contextmanager
def inproc_confirmer(stack, attach_focus: bool = True):
    """T171: while the watch system is built, `confirm.WsConfirmer` builds an `InprocConfirmer` on `stack` (build.py makes its confirmer
    from `--confirm modal --confirm-transport ws`; it has no other hook) and `ModalConfirmer` (the `.remote()` fallback) is nothing.
    `attach_focus` False (a non-primary camera, docs/MULTICAM_DESIGN.md): that confirmer leaves the SAM focus keeper alone."""
    from secondlook.watch import confirm as C
    saved = C.WsConfirmer, C.ModalConfirmer
    C.ModalConfirmer = lambda *a, **k: None
    C.WsConfirmer = lambda fallback=None, **kw: C.InprocConfirmer(stack, attach_focus=attach_focus, **kw)
    try:
        yield
    finally:
        C.WsConfirmer, C.ModalConfirmer = saved


def register_caption_priority(C) -> int:
    """T199: the captions' stage gets the lowest priority of the GPU lock (one level below the pre-encoder). -> its number."""
    return C.GATE_PRIORITY.setdefault(CAPTION_STAGE, max(C.GATE_PRIORITY.values()) + 1)


def register_tts_priority(C) -> int:
    """T210: the Parler calls' stage gets the lowest priority of the GPU lock (with the captions' stage). -> its number."""
    return C.GATE_PRIORITY.setdefault(TTS_STAGE, max(C.GATE_PRIORITY.values()) + 1)


def parler_hold(C, gate, sleep=time.sleep, clock=time.perf_counter):
    """T210: `hold(budget_s)` of tts.HybridEngine: a context manager that yields True with the GPU lock held around one Parler call, at the
    lowest priority (stage TTS_STAGE). A spoken request (`budget_s` seconds) queues for it and gives up after its budget (then Psi speaks); the
    pre-synthesis (`budget_s` None) takes it only when it is free right now and nobody waits (tried for PARLER_HOLD_S). False = not taken."""
    register_tts_priority(C)

    @contextlib.contextmanager
    def hold(budget_s):
        got = False
        t0 = clock()
        with gate.stage(TTS_STAGE):
            if budget_s is None:
                while not got and clock() - t0 < PARLER_HOLD_S:
                    got = gate.try_speculative()
                    if not got:
                        sleep(0.02)
            else:
                got = gate.acquire_speculative(threading.Event(), superseded=lambda: clock() - t0 > budget_s)
        try:
            yield got
        finally:
            if got:
                gate.release_speculative()
    return hold


BOX_PAIR_MAX_S = 0.5      # T320: a tracker result farther than this from a frame's time gives that frame no boxes


def pair_counts() -> dict:
    """T320: the counters of one frame / box pairing (`boxes_at_frame`): frames looked at, frames with no tracker result within
    BOX_PAIR_MAX_S of their time, people skipped for a tick (no box from the frame's time), frames whose boxes were scaled."""
    return {"frames": 0, "no_result": 0, "skipped_people": 0, "scaled": 0}


def jpeg_size(jpeg: bytes) -> tuple[int, int] | None:
    """T320: (width, height) of a JPEG from its header, or None."""
    import io

    from PIL import Image
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001 - no size: the frame is not paired with boxes
        return None


def boxes_at_frame(tracks, t: float, jpeg: bytes, counts: dict | None = None, max_gap_s: float = BOX_PAIR_MAX_S) -> dict:
    """T320 (F12): {track id: box} of the tracker result nearest to the frame time `t` (the tracker's trail, `trail_since`), only when
    it is within `max_gap_s` of `t`, else {} (never boxes of another time). The boxes are scaled to the frame's size when the tracker
    result was computed on a frame of another size; when that result's size is unknown and differs from the frame's, {}. A tracker
    without a trail gives its newest result alone, under the same time check."""
    if counts is not None:
        counts["frames"] += 1
    latest = tracks.latest() if hasattr(tracks, "latest") else {}
    if hasattr(tracks, "trail_since"):
        trail = [(e[0], e[1]) for e in tracks.trail_since(t - max_gap_s - 0.01)]
    else:
        trail = [(latest["t"], latest.get("persons", []))] if latest.get("t") is not None else []
    near = min(((tt, pp) for tt, pp in trail if tt is not None and abs(tt - t) <= max_gap_s), key=lambda e: abs(e[0] - t), default=None)
    if near is None:
        if counts is not None:
            counts["no_result"] += 1
        return {}
    tt, persons = near
    size = jpeg_size(jpeg)
    if size is None:
        if counts is not None:
            counts["no_result"] += 1
        return {}
    src = None
    if latest.get("t") == tt and latest.get("w") and latest.get("h"):
        src = (int(latest["w"]), int(latest["h"]))
    elif hasattr(tracks, "recent_frames"):
        src = next(((int(f.shape[1]), int(f.shape[0])) for ft, f in tracks.recent_frames() if ft == tt and hasattr(f, "shape")), None)
    if src is None:
        known = (int(latest["w"]), int(latest["h"])) if latest.get("w") and latest.get("h") else None
        if known is not None and known != size:      # the size of that result is unknown and the tracker's differs: no scaling guess
            if counts is not None:
                counts["no_result"] += 1
            return {}
        src = size
    sx, sy = size[0] / src[0], size[1] / src[1]
    if (sx, sy) != (1.0, 1.0) and counts is not None:
        counts["scaled"] += 1
    return {p["id"]: [float(p["box"][0]) * sx, float(p["box"][1]) * sy, float(p["box"][2]) * sx, float(p["box"][3]) * sy]
            for p in persons}


def caption_people(loop, buffer, labels, max_age_s: float = 1.5):
    """T199: `people()` of the caption timer: [(label, track id, crop jpeg, frame time)] of the labelled people, cut from the newest
    frame; nothing when the stream stopped (the newest frame is older than `max_age_s`). T320 (F12): the boxes are the tracker's at the
    frame's time (`boxes_at_frame`: within BOX_PAIR_MAX_S, scaled to the frame); a person with no box from that time is skipped for the
    tick and counted in `people.counts`. The frame time (loop clock) goes with each crop, so the rows carry the capture time."""
    from secondlook.watch.focus import crop_jpegs
    counts = pair_counts()

    def people():
        # T215 (B-A18): the time and the frame of ONE stored frame; T238: the newest of every kind, the frame the tracker boxes are from
        got = buffer.newest_frame() if hasattr(buffer, "newest_frame") else buffer.newest() if hasattr(buffer, "newest") else None
        newest, jpeg = got if got is not None else (buffer.last_time(), buffer.latest())
        if jpeg is None or loop.tracks is None or newest is None or loop.clock.now() - newest > max_age_s:
            return []
        boxes = boxes_at_frame(loop.tracks, newest, jpeg, counts)
        out = []
        for label, tid in labels.visible().items():
            if tid not in boxes:
                counts["skipped_people"] += 1
                continue
            crop = crop_jpegs([jpeg], [boxes[tid]])
            if crop:
                out.append((label, tid, crop[0], newest))
        return out
    people.counts = counts
    return people


def make_captioner(loop, gate):
    """T199: `caption(jpeg)` -> one short phrase from the resident proposer, or None when the GPU lock is not free at once (the
    caption is skipped, nothing queues); a stage of its own, so the hold times show it."""
    from secondlook.watch import memory as MEM
    be = loop.be
    scorer = getattr(be, "inner", be).sc

    def prepare_json(jpeg: bytes):
        """T202: the request of one call with the answer constrained to `MEM.CAPTION_SCHEMA` (vLLM structured output), at most
        `MEM.CAPTION_JSON_MAX_TOKENS` tokens. T215 (B-A3, B-A10): built BEFORE the lock is taken (decode, resize, chat template).
        T321 (F06 4a): `plain_requests`, the crop then the question alone: no "frames from the last 4 seconds" note on one picture."""
        sp = scorer._sp(max_tokens=MEM.CAPTION_JSON_MAX_TOKENS, temperature=0.0, structured_outputs=scorer._structured(MEM.CAPTION_SCHEMA))
        return plain_requests(scorer, [jpeg], MEM.CAPTION_JSON_Q), sp

    def caption(jpeg: bytes, wait_s: float = 0.0):
        structured = hasattr(scorer, "_structured")
        prepared = prepare_json(jpeg) if structured else None
        if getattr(scorer, "async_mode", False):
            # LV_PROPOSER_ASYNC: no lock (a check never waits for a whole caption); vLLM runs it at the lowest priority (stage caption)
            with gate.stage(CAPTION_STAGE):
                if prepared is not None:
                    return str(scorer._generate(*prepared)[0].outputs[0].text).strip()
                return scorer.describe([jpeg], MEM.CAPTION_Q, MEM.CAPTION_MAX_TOKENS)
        with gate.stage(CAPTION_STAGE):
            got = gate.try_speculative()
            deadline = time.perf_counter() + wait_s
            while not got and time.perf_counter() < deadline:      # T202: a person skipped twice in a row waits this long
                time.sleep(0.01)
                got = gate.try_speculative()
        if not got:
            return None
        try:
            # T215 (B-A10): this thread holds the lock for the generate call only; the scorer must not queue for it again
            with scorer.ungated() if hasattr(scorer, "ungated") else contextlib.nullcontext():
                if prepared is not None:
                    out = scorer._generate(*prepared)[0]
                    return str(out.outputs[0].text).strip()
                return scorer.describe([jpeg], MEM.CAPTION_Q, MEM.CAPTION_MAX_TOKENS)
        finally:
            gate.release_speculative()
    return caption


def proposer_scorer(loop):
    """T305: the VllmScorer behind the loop's backend (FastPlanner / GatedBackend / VllmWatchBackend wrappers unwrapped)."""
    be = loop.be
    for _ in range(4):
        if hasattr(be, "sc"):
            return be.sc
        be = getattr(be, "inner", None)
        if be is None:
            break
    raise RuntimeError("no proposer scorer behind the loop's backend")


def take_lock(gate, stage: str, wait_s: float = 0.0) -> bool:
    """T305 (as the caption path of T199 / T202): the GPU lock only when it is free and nobody waits, tried for up to `wait_s`."""
    with gate.stage(stage):
        got = gate.try_speculative()
        deadline = time.perf_counter() + wait_s
        while not got and time.perf_counter() < deadline:
            time.sleep(0.01)
            got = gate.try_speculative()
    return got


def plain_requests(scorer, frames: list[bytes], text: str) -> list[dict]:
    """T305: one request of the images then the text alone, as the T301 grounding call (`VllmScorer.ground`): no "frames from the last
    4 seconds" note (wrong for one picture, and for keyframes from the past); frames at the scorer's long side (LONG_SIDE 448)."""
    from secondlook.watch.vllm_backend import decode_frames
    imgs = decode_frames(frames, scorer.long_side)
    return [{"prompt": scorer._chat(len(imgs), text), "multi_modal_data": {"image": imgs}}]


def make_describer(loop, gate, stage: str, max_tokens: int, question: str | None = None):
    """T305: `describe(jpeg, question=None, wait_s=0.0)` -> plain text from the resident proposer about one picture, or None when the
    GPU lock is not free (skipped, nothing queues); the appearance captions (stage `caption`) and the scene captions (`scene_caption`).
    The request is built before the lock is taken; only the generate call holds it."""
    scorer = proposer_scorer(loop)

    def describe(jpeg: bytes, question_text: str | None = None, wait_s: float = 0.0):
        reqs = plain_requests(scorer, [jpeg], question_text or question)
        sp = scorer._sp(max_tokens=max_tokens, temperature=0.0)
        if getattr(scorer, "async_mode", False):      # LV_PROPOSER_ASYNC: no lock, the lowest vLLM priority (the stage's)
            with gate.stage(stage):
                return str(scorer._generate(reqs, sp)[0].outputs[0].text).strip()
        if not take_lock(gate, stage, wait_s):
            return None
        try:
            with gate.stage(stage), (scorer.ungated() if hasattr(scorer, "ungated") else contextlib.nullcontext()):
                return str(scorer._generate(reqs, sp)[0].outputs[0].text).strip()
        finally:
            gate.release_speculative()
    return describe


def make_relook(loop, gate):
    """T305: `relook(frames, prompt, span_s)` -> the proposer's answer about several keyframes (memory.PastAsker). It queues for the
    GPU lock as the proposer does (the user is waiting), so it is not skipped like a caption. The prompt names each frame's time
    (`memory.RELOOK_Q`), so no span note is added (`span_s` is kept for the interface)."""
    from secondlook.watch import memory as MEM
    scorer = proposer_scorer(loop)

    def relook(frames: list[bytes], prompt: str, span_s: float):
        reqs = plain_requests(scorer, frames, prompt)
        sp = scorer._sp(max_tokens=MEM.RELOOK_MAX_TOKENS, temperature=0.0)
        stage = getattr(gate, "stage", None) if gate is not None else None
        # LV_PROPOSER_ASYNC: a memory answer ranks below the live checks in vLLM (no effect on the offline engine)
        prio = scorer.priority(1) if hasattr(scorer, "priority") else contextlib.nullcontext()
        with stage(RELOOK_STAGE) if stage is not None else contextlib.nullcontext(), prio:
            return str(scorer._generate(reqs, sp)[0].outputs[0].text).strip()      # `_generate` takes the scorer's gate itself
    return relook


VERIFY_STAGE = "background"               # T308: the GPU-lock stage of the asker's verify call (below the proposer; it queues)


def verify_requests(scorer, items: list[dict]) -> tuple[list[dict], object]:
    """T308: one request per item (its own 1-2 keyframes, then its yes / no question; `plain_requests`, no frames note) and the
    sampling of the rule checks' read: one token, temperature 0, the yes / no ids exactly (`exact_yes_no`) or the top `logprobs`."""
    reqs = [plain_requests(scorer, it["frames"], it["question"])[0] for it in items]
    if getattr(scorer, "exact_yes_no", False):
        sp = scorer._sp(max_tokens=1, temperature=0.0, logprob_token_ids=list(scorer.yes_ids + scorer.no_ids))
    else:
        sp = scorer._sp(max_tokens=1, temperature=0.0, logprobs=scorer.logprobs)
    return reqs, sp


VERIFY_CHUNK_SIZE = 16


def make_verifier(loop, gate):
    """T308, T342: `verify(items)` -> p(yes) per item (memory.PastAsker.choose): requests are sent in chunks of at most
    min(VERIFY_CHUNK_SIZE, max_num_seqs) per `_generate` call under the GPU-lock stage VERIFY_STAGE, releasing the lock between
    chunks so a waiting confirm or person check goes first. p(yes) = yes mass / (yes + no mass) of the first token, as the rule
    checks read theirs (VllmScorer.yes_no_batch, slice.alerts.token_masses); None when neither has mass."""
    from secondlook.slice.alerts import token_masses
    from secondlook.watch import confirm as C
    from secondlook.watch.vllm_backend import first_token_probs
    scorer = proposer_scorer(loop)
    step = min(VERIFY_CHUNK_SIZE, max(1, int(getattr(scorer, "max_num_seqs", VERIFY_CHUNK_SIZE) or VERIFY_CHUNK_SIZE)))

    def verify(items: list[dict]) -> list[float | None]:
        if not items:
            return []
        reqs, sp = verify_requests(scorer, items)
        stage = getattr(gate, "stage", None) if gate is not None else None
        # per-engine locks (LV_ENGINE_LOCKS=1): VERIFY_STAGE ("background") names no engine: the proposer's lock only, not every engine's
        with stage(VERIFY_STAGE) if stage is not None else contextlib.nullcontext(), \
                C.engine_of(gate, "proposer") if gate is not None else contextlib.nullcontext():
            outs = [o for i in range(0, len(reqs), step) for o in scorer._generate(reqs[i:i + step], sp)]
        out = []
        for o in outs:
            y, n, miss = token_masses(first_token_probs(o), scorer.yes_ids, scorer.no_ids)
            scorer.missing_tokens += miss
            out.append(y / (y + n) if y + n > 0 else None)
        return out
    return verify


def newest_view(loop, buffer, labels, max_age_s: float = 1.5, counts: dict | None = None):
    """T305: (loop clock time, jpeg, [{"label", "id", "box"}]) of the newest frame and its labelled tracks; None when the stream stopped
    (the frame is older than `max_age_s`). T320 (F12): the tracks are the tracker's at the frame's time (`boxes_at_frame`: within
    BOX_PAIR_MAX_S, scaled to the frame); a labelled person with no box from that time is left out and counted in `counts`."""
    got = buffer.newest_frame() if hasattr(buffer, "newest_frame") else buffer.newest() if hasattr(buffer, "newest") else None
    t, jpeg = got if got is not None else (buffer.last_time(), buffer.latest())
    if jpeg is None or t is None or loop.clock.now() - t > max_age_s:
        return None
    tracks = []
    if loop.tracks is not None:
        boxes = boxes_at_frame(loop.tracks, t, jpeg, counts)
        visible = sorted(labels.visible().items())
        tracks = [{"label": lab, "id": tid, "box": [round(float(v), 1) for v in boxes[tid]]} for lab, tid in visible if tid in boxes]
        if counts is not None:
            counts["skipped_people"] += len(visible) - len(tracks)
    return t, jpeg, tracks


def scene_frame(loop, buffer, labels):
    """T305: `frame()` of the scene timer: (jpeg, [(label, box)], width, frame time) of the newest frame, or None. T320: the frame
    time (loop clock) is the scene row's time; the pairing counters are `frame.counts`."""
    counts = pair_counts()

    def frame():
        got = newest_view(loop, buffer, labels, counts=counts)
        if got is None:
            return None
        t, jpeg, tracks = got
        return jpeg, [(x["label"], x["box"]) for x in tracks], jpeg_width(jpeg), t
    frame.counts = counts
    return frame


def keyframe_frame(loop, buffer, labels, memory):
    """T305: `frame()` of the keyframe timer: (wall ms, jpeg, tracks) of the newest frame, or None. T306: the frame's time is a reading
    of the loop clock (not loop time), so it goes through `memory.clock_ms`, the time base of the memory rows. T320: the pairing
    counters are `frame.counts`."""
    counts = pair_counts()

    def frame():
        got = newest_view(loop, buffer, labels, counts=counts)
        if got is None:
            return None
        t, jpeg, tracks = got
        return memory.clock_ms(t), jpeg, tracks
    frame.counts = counts
    return frame


def jpeg_width(jpeg: bytes) -> int | None:
    import io

    from PIL import Image
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            return im.size[0]
    except Exception:  # noqa: BLE001 - no width: the scene question names the people without their place
        return None


PURGE_INTERVAL_S = 3600.0                 # T351 (F24-5a): hourly retention purge for keyframes and memory_v2


def _start_purge_timer(target, keep_days, label: str, say=print, interval_s: float = PURGE_INTERVAL_S) -> threading.Event:
    """T351 (F24-5a): run `target.purge(keep_days)` every `interval_s` seconds on a daemon thread until the returned Event is set.
    `keep_days` may be a callable read at each pass (the Settings page's retention, `history.keep_days`, as it is now)."""
    stop = threading.Event()

    def run() -> None:
        while not stop.wait(interval_s):
            try:
                keep = keep_days() if callable(keep_days) else keep_days
                n = target.purge(keep)
                if n:
                    say(f"[lv-live] {label}: hourly retention {keep} days: {n} old row(s) removed", flush=True)
            except Exception as ex:  # noqa: BLE001
                say(f"[lv-live] {label}: hourly retention failed ({type(ex).__name__}: {ex})", flush=True)

    threading.Thread(target=run, name=f"purge-{label}", daemon=True).start()
    return stop


def make_keyframes(cfg: LiveCfg, history, env=None, say=print):
    """T305: the keyframe store of memory v2 on the history root, or None (memory v2 off, LV_KEYFRAME_S=0, no memory). The disk tier
    needs LV_MEMORY_KEY (Secret lv-memory-key); without it the store is RAM only. Retention (configs/history.yaml keep_days, read by
    history.py) runs at start-up and hourly."""
    if not cfg.memory_v2 or cfg.keyframe_s <= 0 or getattr(history, "memory", None) is None:
        say("[lv-live] keyframes: off", flush=True)
        return None
    from secondlook.watch.keyframes import KeyframeStore, load_key
    env = os.environ if env is None else env
    key = load_key(env)
    commit = getattr(history, "commit", None)
    store = KeyframeStore(getattr(history, "root", None) if key is not None else None, key, ram_mb=cfg.keyframe_mb,
                          commit=commit if callable(commit) else None, index_load="background")      # T308: the start does not wait
    keep = getattr(history, "keep_days", None)
    if keep:
        purged = store.purge(keep)
        say(f"[lv-live] keyframes: retention {keep} days: {purged} old frame(s) removed", flush=True)
        store._purge_stop = _start_purge_timer(store, lambda: getattr(history, "keep_days", None) or keep, "keyframes", say)
    tier = "on (AES-GCM)" if store.disk else "off (no LV_MEMORY_KEY)"
    say(f"[lv-live] keyframes: every {cfg.keyframe_s:g} s, RAM ring {cfg.keyframe_mb:g} MB, disk tier {tier}", flush=True)
    return store


def make_embedders(cfg: LiveCfg, say=print):
    """T307: the two embedding models of memory v2's search, or None (memory v2 off): `text` (recall.TextEmbedder, MiniLM-L6, the
    meaning of the rows and of the question) and `clip` (recall.ClipEmbedder, CLIP ViT-B/32, the keyframes and the question's look).
    Both run on the CPU (no GPU lock) and are loaded by `start_memory_v2` in a background thread; nothing waits for them."""
    if not cfg.memory_v2:
        return None
    from secondlook.watch import recall
    say(f"[lv-live] memory v2 search: words (FTS5) + meaning ({recall.TEXT_MODEL}) + pictures ({recall.CLIP_MODEL}), CPU, "
        f"RRF k={recall.RRF_K}", flush=True)
    return types.SimpleNamespace(text=recall.TextEmbedder(), clip=recall.ClipEmbedder())


def load_embedders(embedders, memory, say=print) -> threading.Thread | None:
    """T307: load the text model, then hand it to the memory (`set_embedder`: rows from now on get vectors, older ones are
    backfilled), then CLIP; in a daemon thread. A model that fails to load is reported and its search stays off."""
    if embedders is None:
        return None

    def run() -> None:
        for name, e in (("text", embedders.text), ("clip", embedders.clip)):
            try:
                e.load()
                if name == "text" and memory is not None:
                    memory.set_embedder(e)
                say(f"[lv-live] memory v2 search: {name} model loaded in {e.load_s} s", flush=True)
            except Exception as ex:  # noqa: BLE001
                say(f"[lv-live] memory v2 search: {name} model not loaded ({type(ex).__name__}); that search is off", flush=True)
    t = threading.Thread(target=run, name="embedders-load", daemon=True)
    t.start()
    return t


def clip_embed(clip):
    """T307: the keyframe timer's `embed(jpeg)` -> the frame's CLIP vector (keyframes.VEC_DTYPE bytes), None until CLIP is loaded."""
    from secondlook.watch.keyframes import vec_bytes

    def embed(jpeg: bytes):
        if clip is None or not clip.ready:
            return None
        return vec_bytes(clip.embed_images([jpeg])[0])
    return embed


def memory_v2_kwargs(cfg: LiveCfg, w, keyframes, embedders=None) -> dict:
    """T305: {"memory_v2": {"keyframes", "relook"}} for `create_live_app` with memory v2 on, else {} (the T199 asker). The re-look
    needs the in-process GPU lock (`w.inproc.gate`); without it the asker answers from text. T307: plus "clip" (picture search)."""
    if not cfg.memory_v2:
        return {}
    inproc = getattr(w, "inproc", None)
    return {"memory_v2": {"keyframes": keyframes, "relook": make_relook(w.loop, inproc.gate) if inproc is not None else None,
                          "clip": getattr(embedders, "clip", None),
                          "verify": make_verifier(w.loop, inproc.gate) if inproc is not None else None}}      # T308


def start_memory_v2(cfg: LiveCfg, w, history, labels, keyframes=None, say=print, scene_enabled=None, embedders=None):
    """T305: memory v2's timers, started: the scene captions (every LV_SCENE_CAPTION_S s, lowest GPU-lock priority, skipped when the lock
    is busy; `scene_enabled()` False skips a period, for the benchmark's on / off minutes) and the keyframes (every LV_KEYFRAME_S s into
    `keyframes`). The scene and appearance rows past retention are removed once. T307: `embedders` (make_embedders) are loaded in the
    background; the keyframe timer embeds each keyframe with CLIP once it is loaded (CPU, the timer's thread).
    -> a namespace with `scene`, `keyframe_timer`, `keyframes`, `stop_timers()`, `close_store()`, `stats()`; None when memory v2 is off."""
    mem = getattr(history, "memory", None)
    if not cfg.memory_v2 or mem is None:
        say("[lv-live] memory v2: off", flush=True)
        return None
    from secondlook.watch.keyframes import KeyframeTimer
    from secondlook.watch.loop import CAPTION_DUE_S
    from secondlook.watch.memory import SCENE_MAX_TOKENS, SceneTimer
    keep = getattr(history, "keep_days", None)
    purge_stop = None
    if keep:
        n = mem.purge(keep)
        say(f"[lv-live] memory v2: retention {keep} days: {n} old scene / appearance row(s) removed", flush=True)
        purge_stop = _start_purge_timer(mem, lambda: getattr(history, "keep_days", None) or keep, "memory v2", say)
    inproc = getattr(w, "inproc", None)
    scene = None
    if cfg.scene_caption_s > 0 and inproc is not None:
        scene = SceneTimer(mem, scene_frame(w.loop, w.buffer, labels), make_describer(w.loop, inproc.gate, SCENE_STAGE, SCENE_MAX_TOKENS),
                           lambda: history.session_id, cfg.scene_caption_s, ready=lambda: w.loop.due_in() >= CAPTION_DUE_S,
                           enabled=scene_enabled)
        scene.start()
    how = f"every {cfg.scene_caption_s:g} s, lowest GPU-lock priority, skipped when the lock is busy" if scene else "off"
    say(f"[lv-live] scene captions: {how}", flush=True)
    loader = load_embedders(embedders, mem, say)      # T307
    timer = None
    if keyframes is not None:
        timer = KeyframeTimer(keyframes, keyframe_frame(w.loop, w.buffer, labels, mem), lambda: history.session_id, cfg.keyframe_s,
                              embed=clip_embed(embedders.clip) if embedders is not None else None)
        timer.start()

    def stop_timers() -> None:
        for ev in (purge_stop, getattr(keyframes, "_purge_stop", None)):
            if ev is not None:
                ev.set()
        for t in (scene, timer):
            if t is not None:
                t.stop()

    def close_store() -> None:
        if keyframes is not None:
            keyframes.close()

    def stats() -> dict:
        return {"scene": scene.stats() if scene else None, "keyframe_timer": timer.stats() if timer else None,
                "keyframes": keyframes.stats() if keyframes is not None else None,
                "embedders": None if embedders is None else {"text": embedders.text.stats(), "clip": embedders.clip.stats()}}
    return types.SimpleNamespace(scene=scene, keyframe_timer=timer, keyframes=keyframes, stop_timers=stop_timers, close_store=close_store,
                                 stats=stats, embedders=embedders, loader=loader)


def start_captions(cfg: LiveCfg, w, history, labels, say=print):
    """T199: the caption timer of the history memory (every `LV_CAPTION_S` seconds, one caption per tracked person), started; None when
    it is off (`LV_CAPTION_S=0`), there is no memory, or the container has no shared GPU lock (`remote` confirm). T305: with memory v2 the
    timer also makes each person's appearance caption (after their first caption, then at most once a minute)."""
    if cfg.caption_s <= 0 or getattr(history, "memory", None) is None:
        say("[lv-live] person captions: off", flush=True)
        return None
    inproc = getattr(w, "inproc", None)
    if inproc is None:
        say("[lv-live] person captions: off (they need LV_LIVE_CONFIRM=inproc: one GPU lock for every model call)", flush=True)
        return None
    from secondlook.watch.loop import CAPTION_DUE_S
    from secondlook.watch.memory import APPEARANCE_MAX_TOKENS, APPEARANCE_Q, CaptionTimer
    extra = {}
    if cfg.memory_v2:
        extra["appearance"] = make_describer(w.loop, inproc.gate, CAPTION_STAGE, APPEARANCE_MAX_TOKENS, APPEARANCE_Q)
    timer = CaptionTimer(history.memory, caption_people(w.loop, w.buffer, labels), make_captioner(w.loop, inproc.gate),
                         lambda: history.session_id, cfg.caption_s,
                         ready=lambda: w.loop.due_in() >= CAPTION_DUE_S, **extra)      # T215 (B-A3): not while a window or a person check is about to run
    timer.start()
    say(f"[lv-live] person captions: every {cfg.caption_s:g} s, lowest GPU-lock priority, skipped when the lock is busy"
        f"{'; appearance captions on' if extra else ''}", flush=True)
    return timer


def hold_timed_gate(C, waits):
    """T186: a `ModelGate` that also records how long each caller HOLDS the lock, per stage, in `gate.holds` (a `GateWaits`). The queue
    waits say how long a caller waited; the holds say who it waited for. Stages are the gate's own (`proposer`, `confirm`,
    `person_check` while a `stage()` block is open); a caller without one is `confirm` for `with gate:`, `background` for
    `acquire_speculative` (the pre-encoder) and `sam` for `try_speculative`."""

    class HoldTimedGate(C.ModelGate):
        def __init__(self) -> None:
            super().__init__(waits)
            self.holds = C.GateWaits()
            self.held_stage: str | None = None      # T305: the stage holding the lock now, as `_took` named it (any thread)

        def _took(self, default: str) -> None:
            self._tls.held = (time.perf_counter(), getattr(self._tls, "stage", None) or default)
            self.held_stage = self._tls.held[1]

        def _gave(self) -> None:
            held, self._tls.held = getattr(self._tls, "held", None), None
            self.held_stage = None
            if held is not None:
                self.holds.record(held[1], time.perf_counter() - held[0])

        def _behind_caption(self, t0: float, default: str) -> None:
            """T305: a caller that found a caption (person, appearance or scene) holding the lock: its whole wait is recorded again
            as `<stage>_behind_caption` (as T220's `confirm_behind_tts`), so the per-minute waits line shows what captions cost."""
            if waits is not None:
                waits.record(f"{getattr(self._tls, 'stage', None) or default}_behind_caption", time.perf_counter() - t0)

        def __enter__(self):
            behind, t0 = self.held_stage in CAPTION_STAGES, time.perf_counter()
            super().__enter__()
            if behind:
                self._behind_caption(t0, "confirm")
            self._took("confirm")
            return self

        def __exit__(self, *exc) -> None:
            self._gave()
            super().__exit__(*exc)

        def acquire_speculative(self, stop, superseded=None, since=None) -> bool:
            behind, t0 = self.held_stage in CAPTION_STAGES, time.perf_counter()
            got = super().acquire_speculative(stop, superseded, since)
            if got:
                if behind:
                    self._behind_caption(t0, "background")
                self._took("background")
            return got

        def try_speculative(self) -> bool:
            got = super().try_speculative()
            if got:
                self._took("sam")
            return got

        def release_speculative(self) -> None:
            self._gave()
            super().release_speculative()

    return HoldTimedGate()


def tracker_part(runner, keep: int = TRACKER_KEEP) -> str | None:
    """T234: the tracker's step times (`TrackRunner.ms`: decode + YOLOE track call, ms) in the format of `GateWaits.line`, over the newest
    `keep` steps, with its backend; the tracker takes no GPU lock. None without a tracker or before its first step."""
    ms = list(getattr(runner, "ms", None) or ())
    if not ms:
        return None
    s = sorted(ms[-keep:])
    backend = getattr(getattr(runner, "tracker", None), "backend", "?")
    return (f"tracker ({backend}, no lock) n={len(ms)} p50={s[len(s) // 2]:.1f} ms p95={s[min(len(s) - 1, int(0.95 * len(s)))]:.1f} ms "
            f"max={s[-1]:.1f} ms")


def holds_line(holds, tracker=None) -> str:
    """The hold times of `hold_timed_gate`, in the format of `GateWaits.line`. T234: then the tracker's step times (`tracker_part`)."""
    parts = [f"{k} n={d['n']} p50={d['p50'] * 1000:.0f} ms p95={d['p95'] * 1000:.0f} ms max={d['max'] * 1000:.0f} ms"
             for k, d in holds.summary().items()]
    tp = tracker_part(tracker)
    return "[lv-live] GPU lock hold times: " + ("; ".join(parts) if parts else "none yet") + (f" | {tp}" if tp else "")


def cgroup_cpus(path: str = "/sys/fs/cgroup/cpu.max") -> float | None:
    """T222: the CPU quota of the container's cgroup (v2 `cpu.max`: "<quota> <period>" or "max <period>") in cores; None when unlimited or unreadable."""
    try:
        quota, period = pathlib.Path(path).read_text().split()[:2]
        return None if quota == "max" else round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        return None


def cpu_line(loadavg=os.getloadavg, cpus=os.cpu_count, quota=cgroup_cpus) -> str:
    """T222: the container's CPU count (what the processes see), its cgroup quota and the 1 / 5 / 15 minute load average; printed every minute
    next to the GPU lock lines and once at ready (a load above the quota = the processes wait for the CPU)."""
    try:
        la = "/".join(f"{x:.2f}" for x in loadavg())
    except OSError:
        la = "n/a"
    q = quota()
    return f"[lv-live] cpu: {cpus()} cpus visible, cgroup quota {'none' if q is None else q}, load average {la}"


def process_cpu(proc: str = "/proc") -> list[dict]:
    """T222: every process of the container -> {"pid", "name", "cpu_s", "nice", "threads"} (cumulative CPU seconds from /proc/<pid>/stat), the busiest
    first. A process that leaves while it is read is skipped."""
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    out = []
    for d in pathlib.Path(proc).iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            f = stat[stat.rindex(")") + 2:].split()      # the fields after "(comm)": state is f[0]; utime f[11], stime f[12], nice f[16], threads f[17]
            name = stat[stat.index("(") + 1:stat.rindex(")")]
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if "parler_server" in cmd:
                name = "parler"
            out.append({"pid": int(d.name), "name": name, "cpu_s": round((int(f[11]) + int(f[12])) / tick, 1), "nice": int(f[16]), "threads": int(f[17])})
        except (OSError, ValueError, IndexError):
            continue
    return sorted(out, key=lambda r: -r["cpu_s"])


class CpuUse:
    """T245 (C-74): on Modal the load average and the cgroup quota say nothing (24 Nov: "load average 0.00/0.00/0.00" every minute). This reads
    the CPU seconds the processes themselves used (`process_cpu`, /proc) and gives, per call, what each used since the last call, as cores."""

    def __init__(self, read=None, clock=time.monotonic, pid: int | None = None) -> None:
        self.read, self.clock, self.pid = read or process_cpu, clock, os.getpid() if pid is None else pid
        self.last: tuple[float, dict] | None = None

    def line(self, top: int = 4) -> str:
        now, rows = self.clock(), {r["pid"]: r for r in self.read()}
        prev, self.last = self.last, (now, rows)
        if prev is None or now <= prev[0]:
            return "[lv-live] cpu use: first reading (the next line gives the cores used since)"
        dt = now - prev[0]
        used = {pid: max(0.0, r["cpu_s"] - prev[1].get(pid, {"cpu_s": 0.0})["cpu_s"]) for pid, r in rows.items()}
        total = sum(used.values())
        main = used.get(self.pid, 0.0)
        busiest = sorted(((s, rows[p]["name"], p) for p, s in used.items() if p != self.pid and s > 0), reverse=True)[:top]
        rest = "; ".join(f"{n}[{p}] {s / dt:.2f}" for s, n, p in busiest)
        return (f"[lv-live] cpu use over the last {dt:.0f} s, in cores: all processes {total / dt:.2f}, main process {main / dt:.2f}"
                + (f" | {rest}" if rest else ""))


def process_cpu_line(top: int = 8, rows=None) -> str:
    """T222: the CPU seconds each process has used so far (with its niceness and thread count), the `top` busiest; printed at ready."""
    rows = process_cpu() if rows is None else rows
    parts = [f"{r['name']}[{r['pid']}] {r['cpu_s']} s nice {r['nice']} threads {r['threads']}" for r in rows[:top]]
    return "[lv-live] cpu use per process at ready (cumulative): " + ("; ".join(parts) if parts else "none readable")


def _run_smi(args: list[str], run=None) -> list[str] | None:
    """T236: the non-empty output lines of `nvidia-smi <args>`, or None when it cannot run."""
    import subprocess
    run = run or subprocess.run
    try:
        out = run(["nvidia-smi", *args], capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return [ln.strip() for ln in str(out).splitlines() if ln.strip()]


def card_memory(run=None) -> dict | None:
    """T236: {"used_mib", "total_mib"} of the first GPU (`nvidia-smi --query-gpu`), or None."""
    lines = _run_smi(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], run)
    try:
        used, total = (int(float(x)) for x in lines[0].split(",")[:2])
    except (TypeError, IndexError, ValueError):
        return None
    return {"used_mib": used, "total_mib": total}


def proc_name(pid: int, proc: str = "/proc") -> str:
    """T236: a short name of process `pid`: "parler" (the Parler server), "EngineCore" (a vLLM engine), else its `comm`; "?" when gone."""
    d = pathlib.Path(proc, str(pid))
    try:
        cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        comm = (d / "comm").read_text().strip()
    except OSError:
        return "?"
    if "parler_server" in cmd:
        return "parler"
    return "EngineCore" if "EngineCor" in comm or "EngineCore" in cmd else comm


def compute_apps(run=None, name=proc_name) -> list[dict] | None:
    """T236: the processes that hold GPU memory (`nvidia-smi --query-compute-apps=pid,used_memory`) -> [{"pid", "name", "mib"}], the largest
    first; None when nvidia-smi cannot run. Inside a container the list can be empty (the driver does not map the container's PIDs)."""
    lines = _run_smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], run)
    if lines is None:
        return None
    out = []
    for ln in lines:
        try:
            pid, mib = (int(float(x)) for x in ln.split(",")[:2])
        except ValueError:
            continue
        out.append({"pid": pid, "name": name(pid), "mib": mib})
    return sorted(out, key=lambda r: -r["mib"])


def torch_memory(torch_mod=None) -> dict | None:
    """T236: this process's torch caching allocator in GiB: {"allocated", "reserved", "peak"}; None without torch, without CUDA or before
    this process has a CUDA context (asking would create one)."""
    try:
        torch = torch_mod or importlib.import_module("torch")
        cuda = torch.cuda
        if not cuda.is_available() or not cuda.is_initialized():
            return None
        return {"allocated": cuda.memory_allocated() / 2**30, "reserved": cuda.memory_reserved() / 2**30,
                "peak": cuda.max_memory_allocated() / 2**30}
    except Exception:  # noqa: BLE001 - a report line must never fail
        return None


def parler_memory(w) -> dict | None:
    """T236: the Parler process's own torch allocator in GiB ({"allocated", "reserved", "peak"}), from the /health answer its client polls
    (`w.tts` -> Synth -> HybridEngine -> ParlerEngine); None without Parler or before its first answer."""
    parler = getattr(getattr(getattr(w, "tts", None), "engine", None), "parler", None)
    health = getattr(parler, "health", None)
    try:
        h = health() if callable(health) else None
    except Exception:  # noqa: BLE001
        h = None
    if not isinstance(h, dict) or "reserved_gib" not in h:
        return None
    return {"allocated": h.get("allocated_gib"), "reserved": h.get("reserved_gib"), "peak": h.get("peak_gib")}


def _gib_part(d: dict | None) -> str:
    if not d:
        return "n/a"
    return " ".join(f"{k} {v:.2f}" for k, v in d.items() if isinstance(v, int | float)) + " GiB"


def sam_state(w) -> dict | None:
    """T239: the SAM 3 sessions of this process (`inproc`: `w.inproc.stack.focus`, a FocusKeeper): {"mib": the tensor bytes they hold in
    MiB, "people": people tracked}; None without SAM here or when the reading fails."""
    focus = getattr(getattr(getattr(w, "inproc", None), "stack", None), "focus", None)
    if focus is None or not hasattr(focus, "state_bytes"):
        return None
    try:
        n = focus.state_bytes()
        return None if n < 0 else {"mib": n / 2**20, "people": len(focus.active())}
    except Exception:  # noqa: BLE001 - a report line must never fail
        return None


def gpu_memory_line(main=None, parler=None, apps=None, card=None, sam=None) -> str:
    """T236: one line of who holds the GPU memory: the card (nvidia-smi used / total, free), the torch allocator of this process (the main
    process: SAM 3, the V-JEPA encoder, Kokoro, the pre-encoder) and of the Parler process (from its /health), and every process that
    nvidia-smi lists. The arguments are the readings (dicts / lists, None = not available); the reporter passes fresh ones every minute.
    T239: `sam` (`sam_state`): the bytes of the tensors the SAM 3 sessions hold (bounded: SAM_STATE_GIB at SAM_MAX_PEOPLE)."""
    c = card
    head = "card n/a" if not c else (f"card used {c['used_mib'] / 1024:.2f} of {c['total_mib'] / 1024:.2f} GiB, "
                                      f"free {(c['total_mib'] - c['used_mib']) / 1024:.2f}")
    procs = ("not readable" if apps is None else "none listed" if not apps else
             "; ".join(f"{a['name']}[{a['pid']}] {a['mib']} MiB" for a in apps))
    sam_part = "n/a" if not sam else f"{sam['mib']:.1f} MiB for {sam['people']} {'person' if sam['people'] == 1 else 'people'}"
    return (f"[lv-live] gpu memory: {head} | main torch {_gib_part(main)} | parler torch {_gib_part(parler)} | SAM state {sam_part} | "
            f"per process (nvidia-smi): {procs}")


def memory_line(w=None, run=None) -> str:
    """T236: `gpu_memory_line` with fresh readings (the per-minute line of `WaitsReporter`, and one at ready); never raises."""
    try:
        return gpu_memory_line(torch_memory(), parler_memory(w), compute_apps(run), card_memory(run), sam_state(w))
    except Exception as e:  # noqa: BLE001
        return f"[lv-live] gpu memory: reading failed: {type(e).__name__}: {e}"


class WaitsReporter(threading.Thread):
    """T171: prints the GPU lock's queue waits per stage (`GateWaits.line`) every `period_s` seconds when a wait was recorded since the
    last line, and once more when stopped. T186: with `holds` (`hold_timed_gate(...).holds`) the hold times follow on a line of their own.
    T234: with `tracker` (the `TrackRunner`) its step times end the hold-times line, and a new tracker step also counts as a change.
    T236: with `memory` (a callable -> the line of `gpu_memory_line`) the memory line is printed every period too."""

    def __init__(self, waits, say=print, period_s: float = WAITS_PERIOD_S, holds=None, tracker=None, memory=None,
                 async_stats=None) -> None:
        super().__init__(name="gate-waits", daemon=True)
        self.waits, self.say, self.period_s, self.holds, self.tracker = waits, say, period_s, holds, tracker
        self.memory = memory
        self.async_stats = async_stats      # LV_PROPOSER_ASYNC: the proposer's per-stage first-token / finish seconds (`AsyncStats`)
        self.stopped = threading.Event()
        self.seen = -1

    def total(self) -> int:
        steps = len(getattr(self.tracker, "ms", None) or ()) if self.holds is not None else 0
        n_async = self.async_stats.total() if self.async_stats is not None else 0
        return sum(d["n"] for d in self.waits.summary().values()) + steps + n_async

    def report(self) -> None:
        n = self.total()
        if n != self.seen:
            self.seen = n
            self.say(self.waits.line(), flush=True)
            if self.holds is not None:
                self.say(holds_line(self.holds, self.tracker), flush=True)
            if self.async_stats is not None:
                self.say(self.async_stats.line(), flush=True)

    def run(self) -> None:
        cpu = CpuUse()
        with contextlib.suppress(Exception):
            cpu.line()      # the first reading: the first period's line has a difference
        while not self.stopped.wait(self.period_s):
            self.report()
            self.say(cpu_line(), flush=True)      # T222: every period, whether or not a wait was recorded
            try:
                self.say(cpu.line(), flush=True)      # T245 (C-74): what the processes used, the line that says something on Modal
            except Exception as e:  # noqa: BLE001 - a report line must never fail
                self.say(f"[lv-live] cpu use: reading failed: {type(e).__name__}: {e}", flush=True)
            self.report_memory()

    def report_memory(self) -> None:
        """T236: the GPU memory line (every period); a failing reading is reported, never raised."""
        if self.memory is None:
            return
        try:
            self.say(self.memory(), flush=True)
        except Exception as e:  # noqa: BLE001
            self.say(f"[lv-live] gpu memory: reading failed: {type(e).__name__}: {e}", flush=True)

    def stop(self) -> None:
        self.stopped.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(2.0)
        self.report()


def import_confirm_module():
    """scripts/modal_vjlm_confirm.py as a module, without the deployment of the confirm service (LV_CONFIRM_INPROC=1 before the import)."""
    os.environ["LV_CONFIRM_INPROC"] = "1"
    for d in (f"{CODE}/scripts", str(ROOT / "scripts")):
        if pathlib.Path(d, "modal_vjlm_confirm.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    import modal_vjlm_confirm as M
    if not M.INPROC_IMPORT or not hasattr(M, "ConfirmStack"):
        raise ImportError("modal_vjlm_confirm was imported with its deployment (LV_CONFIRM_INPROC) or has no ConfirmStack")
    return M


def load_confirm_stack(gate, reload, commit, say=print, cameras: int = 1):
    """T171: the confirm stack of scripts/modal_vjlm_confirm.py (`ConfirmStack`) in this process, on `gate`, with the settings that
    `container_env` put in the environment (Decision 28 on this card). No lease thread: there is no confirm app to lower. With
    `cameras` > 1 the rings and sessions are sized `confirm.session_limit(cameras)` (one camera: the stack's own defaults)."""
    M = import_confirm_module()
    extra = {}
    if cameras > 1:
        from secondlook.watch import confirm as C
        extra["max_sessions"] = C.session_limit(cameras)
    return M.ConfirmStack(reload, commit, lambda: None, gate=gate, gpu_name=M.GPU_NAME, log=lambda line: say(line, flush=True),
                          start_lease=False, **extra)


WARM_QUESTIONS = ("Is someone opening a door?", "Is someone closing a door?", "Is someone sitting down?", "Is someone standing up?")


def warm_image_count(w) -> int:
    """T219: the images of one proposer prompt in the warm-up: the live window's frame count (`WatchCfg.n_frames`), never above what the
    proposer engine accepts per prompt (`limit_mm_per_prompt`, vllm_backend.MAX_FRAMES; M143: 32 blank frames failed "At most 8 image(s)")."""
    from secondlook.slice import alerts as A
    from secondlook.watch import vllm_backend as VB
    be = w.loop.be
    sc = getattr(getattr(be, "inner", be), "sc", None)
    live = getattr(getattr(w.loop, "cfg", None), "n_frames", None) or A.N_FRAMES
    limit = getattr(sc, "max_frames", None) or VB.MAX_FRAMES
    return max(1, min(int(live), int(limit)))


def warm_models(w, say=print, gate=None) -> dict:
    """T215 (B-A7): before "ready", the calls that first compile kernels or build caches in live traffic (the Triton kernels of the logprob
    and prompt-embed paths, the structured-output grammar): one plan, one yes/no score (one question, then a batch of two), one JSON caption
    of a person crop, and one confirm with the live question count (`len(WARM_QUESTIONS)`) on the V-JEPA-LM engine. Every call is the one
    the live path makes (same backend methods, same sampling). A failing call is reported and start-up goes on (the first live call pays
    for it). -> {step: seconds, or "FAILED: ..."}."""
    from secondlook.watch import confirm as C
    from secondlook.watch import memory as MEM
    be = w.loop.be
    sc = getattr(getattr(be, "inner", be), "sc", None)
    jpegs, times = C._blank_clip()      # the confirm engine reads the whole clip (up to confirm.MAX_FRAMES)
    few = jpegs[:warm_image_count(w)]      # T219: the proposer's prompts carry the live window's frames
    out: dict = {}

    def run(name, fn):
        t0 = time.perf_counter()
        try:
            fn()
            out[name] = round(time.perf_counter() - t0, 2)
            say(f"[lv-live] warm-up {name}: {out[name]:.2f} s", flush=True)
        except Exception as e:  # noqa: BLE001 - reported, the live call pays instead
            out[name] = f"FAILED: {type(e).__name__}: {e}"
            say(f"[lv-live] warm-up {name}: {out[name]}", flush=True)

    run("plan", lambda: be.plan("tell me when someone opens a door", []))
    run("yes/no", lambda: be.score_yes(few, WARM_QUESTIONS[0]))
    if hasattr(be, "score_yes_batch"):
        run("yes/no batch", lambda: be.score_yes_batch(few, list(WARM_QUESTIONS[:2])))
    if sc is not None and hasattr(sc, "_structured"):
        def caption() -> None:
            sp = sc._sp(max_tokens=MEM.CAPTION_JSON_MAX_TOKENS, temperature=0.0, structured_outputs=sc._structured(MEM.CAPTION_SCHEMA))
            with gate.stage("proposer") if gate is not None else contextlib.nullcontext():     # the scorer takes the lock itself
                sc._generate(sc._requests([jpegs[0]], [MEM.CAPTION_JSON_Q]), sp)
        run("json caption", caption)
    backend = getattr(w.confirm, "backend", None)
    if backend is not None and hasattr(backend, "confirm"):
        run(f"confirm ({len(WARM_QUESTIONS)} questions)", lambda: backend.confirm(jpegs, times, list(WARM_QUESTIONS)))
    return out


def close_inproc(w, say=print) -> None:
    """T171: after `w.stop`: the final queue-wait line and the confirm stack's threads. A no-op for `remote`."""
    parts = getattr(w, "inproc", None)
    if parts is None:
        return
    parts.reporter.stop()
    try:
        parts.stack.close()
    except Exception as e:  # noqa: BLE001
        say(f"[lv-live] cleanup: stack {type(e).__name__}: {e}", flush=True)


def load_speech(cfg: LiveCfg, env, say=print):
    """T187: the speech-to-text engine (Whisper large-v3-turbo on vLLM) with its warm-up; None with `LV_STT=0`."""
    from secondlook.watch import speech
    if not cfg.stt:
        say("[lv-live] speech-to-text: off (LV_STT=0)", flush=True)
        return None
    return speech.load_stt({"LV_STT": "1"}, gpu_util(cfg.stt_gib, cfg.gpu), say)


def load_voice(cfg: LiveCfg, env, say=print, gate=None):
    """T208, T210: the server voice with its one-sentence warm-up; None with `LV_TTS=0`. With `LV_TTS_ENGINE=parler` the Parler process is
    started and NOT waited for (T216: Kokoro-82M, Psi, speaks until the Parler server reports ready; its compile
    caches are on the Volume, LV_PARLER_CACHE_DIR); `gate` is the GPU lock its calls take (None = no lock, or
    LV_PARLER_GATE=0). A voice that cannot load is reported and the service starts without it: the pages then speak with the browser's voice."""
    from secondlook.watch import tts
    venv = {"LV_TTS": "1" if cfg.tts else "0", "LV_TTS_ENGINE": cfg.tts_engine}
    for k in ("LV_PARLER_PY", "LV_PARLER_COMPILE_MODE", "LV_PARLER_CACHE_DIR", "HF_HOME"):
        if env.get(k):
            venv[k] = env[k]
    if venv.get("LV_PARLER_CACHE_DIR"):
        venv["LV_PARLER_CACHE_DIR"] = parler_cache_dir(venv["LV_PARLER_CACHE_DIR"])      # T217: one folder per speed configuration
    from secondlook.watch import confirm as C
    hold = parler_hold(C, gate) if gate is not None and tts.parler_gate_on(env) else None
    try:
        return tts.load_tts(venv, say, gate=hold)
    except Exception as e:  # noqa: BLE001 - optional: alerts still speak, with the browser's voice
        say(f"[lv-live] text-to-speech FAILED, the pages use the browser's voice: {type(e).__name__}: {e}", flush=True)
        return None


class Early:
    """T215 (B-A2): `fn()` run in a thread started now; `result()` joins it and returns its value (or raises its error). The proposer engine
    and the speech engine start while the confirm stack loads: a vLLM engine spends about 14 s of each start in process start-up alone."""

    def __init__(self, name: str, fn) -> None:
        self.name, self.value, self.error, self.secs = name, None, None, None

        def run() -> None:
            t0 = time.perf_counter()
            try:
                self.value = fn()
            except BaseException as e:  # noqa: BLE001 - re-raised by result()
                self.error = e
            self.secs = time.perf_counter() - t0
        self.thread = threading.Thread(target=run, name=f"early-{name}", daemon=True)
        self.thread.start()

    def result(self):
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.value


# T245 (C-69): the KV cache of each vLLM engine, from the plan above (max_num_seqs x max_model_len x bytes per token; the comments at
# DEFAULT_GIB, BAC_GIB / VJLM_GIB and STT_GIB). With `kv_cache_memory_bytes` an engine does not size its KV cache from what is free on the device,
# so engines that start together no longer count each other's memory as their own. UNVERIFIED on vLLM 0.34.0 (the documentation says so; no start
# has run with it): only the parallel start (LV_PARALLEL_START=1) uses it, and the cloud start of the arm checks it.
KV_TOKEN_BYTES_QWEN3_4B = 36 * 8 * 128 * 2 * 2           # 144 KiB: 36 layers x 8 KV heads x 128 x (K, V) x bf16
KV_CACHE_BYTES = {"proposer": 8 * 2560 * KV_TOKEN_BYTES_QWEN3_4B,      # 2.81 GiB
                  "bac": 4 * 2560 * KV_TOKEN_BYTES_QWEN3_4B,           # 1.41 GiB
                  "vjlm": 8 * 1136 * 113 * 1024,                       # 0.98 GiB (113 KiB a token, from the 24 Nov log)
                  "stt": int(0.19 * 2**30)}                            # Whisper: 4 / 9.67 x 0.46 GiB (an estimate, see STT_GIB)


def engine_kind(model: str, proposer: str) -> str | None:
    """T245 (C-69): which engine of the plan a `vllm.LLM(model=...)` is: "stt" (Whisper), "bac" (the merged BAC-4B checkpoint), "proposer" (the
    proposer model), "vjlm" (the V-JEPA-LM language model on the Volume); None for anything else (left as it is)."""
    m = str(model or "")
    if "whisper" in m.lower():
        return "stt"
    if "bac4b" in m.lower():
        return "bac"
    if m == proposer:
        return "proposer"
    if "vjlm" in m.lower():
        return "vjlm"
    return None


@contextlib.contextmanager
def fixed_kv_cache(cfg: LiveCfg, vllm_mod=None, say=print):
    """T245 (C-69): while the block runs, `vllm.LLM(...)` and `AsyncEngineArgs(...)` of a known engine (`engine_kind`) get
    `kv_cache_memory_bytes` from KV_CACHE_BYTES (unless the caller set it). The engine modules import them inside their functions, so they
    get the wrapper. No vLLM: nothing."""
    try:
        vllm = vllm_mod or importlib.import_module("vllm")
    except ImportError:
        yield None
        return
    real = vllm.LLM
    arg_utils, real_async_args = None, None
    try:
        arg_utils = importlib.import_module("vllm.engine.arg_utils")
        real_async_args = getattr(arg_utils, "AsyncEngineArgs", None)
    except ImportError:
        arg_utils = None

    def _inject(args, kw):
        kind = engine_kind(kw.get("model", args[0] if args else ""), cfg.model)
        if kind is not None and "kv_cache_memory_bytes" not in kw:
            kw["kv_cache_memory_bytes"] = KV_CACHE_BYTES[kind]
            say(f"[lv-live] {kind} engine: fixed KV cache {KV_CACHE_BYTES[kind] / 2**30:.2f} GiB (kv_cache_memory_bytes; parallel start)", flush=True)

    def LLM(*args, **kw):      # stands in for the class
        _inject(args, kw)
        return real(*args, **kw)

    def AsyncEngineArgs(*args, **kw):
        _inject(args, kw)
        return real_async_args(*args, **kw)

    vllm.LLM = LLM
    if arg_utils is not None and real_async_args is not None:
        arg_utils.AsyncEngineArgs = AsyncEngineArgs
    try:
        yield LLM
    finally:
        vllm.LLM = real
        if arg_utils is not None and real_async_args is not None:
            arg_utils.AsyncEngineArgs = real_async_args


def parallel_overlap_line(plan: dict, cfg: LiveCfg) -> str:
    """T215 (B-A2): the memory plan with the engines starting together. A vLLM engine takes at most its `gpu_memory_utilization` share while
    it starts, so the peak of the overlap is the sum of the shares, which is the plan's total (checked against the card by `check_plan`)."""
    shares = [g for n, g, _ in plan["rows"] if n.startswith(("proposer", "BAC", "V-JEPA-LM LM")) or n == STT_ROW]
    return (f"[lv-live] parallel start: proposer and speech engines start while the confirm stack loads; peak of the overlap at most the "
            f"sum of the vLLM budgets {sum(shares):.2f} GiB (plan total {plan['total_gib']:.2f} of {plan['limit_gib']:g} GiB)")


def start_service(cfg: LiveCfg, env, commit_hf=lambda: None, commit_data=lambda: None, say=print, reload=lambda: None,
                  load_stack=load_confirm_stack, load_stt=load_speech, load_tts=load_voice, parallel: bool | None = None,
                  warm=warm_models, progress=None, vllm_mod=None):
    """Container start. -> (watch system, history store). Any failing step stops what was built and raises. T171: the memory plan is
    printed first (and the start refused when it does not fit); `inproc` loads the confirm stack before the proposer (vLLM takes its
    share of what is free when it starts), and `w.inproc` holds the stack, the queue waits and their reporter. T187: the speech engine
    is loaded after the other engines (`w.stt`; None with LV_STT=0). T208: then the server voice (`w.tts`; None with LV_TTS=0).
    T245: `progress(dict)` (C-58) gets {step, index, of, failed, error} at every step, a failure, and "ready". With the parallel start (C-69)
    every vLLM engine gets a fixed KV cache (`fixed_kv_cache`, `vllm_mod` for the tests) and the voice starts first (C-72: Parler's 71 s run
    beside the engines; nobody waits for it)."""
    step = Steps(say, progress=progress, of=START_STEPS)
    parallel = (PARALLEL_START if parallel is None else parallel) and cfg.inproc
    try:
        with fixed_kv_cache(cfg, vllm_mod, say) if parallel else contextlib.nullcontext():
            return _start_service(cfg, env, commit_hf, commit_data, say, reload, load_stack, load_stt, load_tts, parallel, warm, step)
    except BaseException as e:
        if not step.failed_any:      # a failure outside a step (the plan, an import) is reported too
            step.report("start", True, f"{type(e).__name__}: {str(e)[:200]}")
        raise


def _start_service(cfg, env, commit_hf, commit_data, say, reload, load_stack, load_stt, load_tts, parallel, warm, step):
    from secondlook.watch import build as WB
    from secondlook.watch import confirm as C
    from secondlook.watch import ingest as I
    t_wall = time.perf_counter()
    w = history = stack = reporter = stt = voice = None
    others: list = []      # docs/MULTICAM_DESIGN.md step 5: the systems of cameras 1..N-1 (LV_MULTI_CAM above 1)
    early: list[Early] = []
    early_sc = early_stt = early_voice = None
    plan = memory_plan(cfg)
    for line in plan_lines(plan, cfg):
        say(line, flush=True)
    check_plan(plan, cfg)
    if parallel:
        say(parallel_overlap_line(plan, cfg), flush=True)
        # The confirm stack reloads the HF cache Volume when it starts; a reload while the proposer reads the same Volume made the
        # deployed proposer fail with PermissionError (3 starts, 26 Nov). Reload once here, before any engine starts, and not again.
        reload()
        reload = lambda: None
    waits = C.GateWaits()
    # alert path item 8: LV_ENGINE_LOCKS=1 = one lock per engine (C.EngineGates, its own `holds`); else the one hold-timed gate
    gate = C.EngineGates(waits) if C.engine_locks_on() else hold_timed_gate(C, waits)
    register_caption_priority(C)
    try:
        stt_name = (f"speech-to-text (Whisper large-v3-turbo, {cfg.stt_gib:g} GiB on {cfg.gpu}; warm-up)" if cfg.stt
                    else "speech-to-text (off)")
        proposer_name = f"proposer {cfg.model} ({cfg.proposer_gib:g} GiB on {cfg.gpu})"
        tts_name = (f"text-to-speech ({'Indic Parler-TTS process + Kokoro-82M fallback' if cfg.tts_engine == 'parler' else 'Kokoro-82M'}; "
                    "warm-up)" if cfg.tts else "text-to-speech (off)")
        if parallel:     # T245 (C-72): the voice first; its Parler process loads and compiles while the engines start
            def start_voice():
                with step(tts_name + " [parallel]"):
                    return load_tts(cfg, env, say, gate=gate)
            early_voice = Early("voice", start_voice)
            early.append(early_voice)
        if parallel:     # T215 (B-A2): these engines start while the confirm stack loads; each is joined where its result is used
            # transformers' lazy imports are not thread-safe (cloud start: "cannot import name 'AutoProcessor' / 'PreTrainedConfig'"
            # from two threads at once): import everything the threads need here, in this thread, first
            try:
                import transformers
                from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PretrainedConfig  # noqa: F401
                for name in ("PreTrainedConfig", "AutoModel", "AutoModelForCausalLM", "AutoImageProcessor", "AutoFeatureExtractor",
                             "WhisperProcessor", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor"):
                    getattr(transformers, name, None)
                import vllm  # noqa: F401

                from secondlook.watch import speech as _speech  # noqa: F401
                from secondlook.watch import vllm_backend as _vb  # noqa: F401
            except ImportError as e:      # laptop tests (fake loaders) have no vLLM
                say(f"[lv-live] pre-import before the parallel start skipped: {e}", flush=True)

            def start_proposer():
                from secondlook.watch.vllm_backend import VllmScorer
                with step(proposer_name + " [parallel]"):
                    return VllmScorer(cfg.model, gpu_util=gpu_util(cfg.proposer_gib, cfg.gpu), quantization=proposer_quantization(cfg.model, env))

            def start_stt():
                with step(stt_name + " [parallel]"):
                    return load_stt(cfg, env, say)
            early_sc = Early("proposer", start_proposer)
            early_stt = Early("speech", start_stt)
            early += [early_sc, early_stt]
        if cfg.inproc:
            with step("confirm stack (BAC-4B, V-JEPA-LM, SAM 3: engines, warm-up)"):
                # step 5: with several cameras the rings and sessions hold one per camera (confirm.session_limit)
                stack = (load_stack(gate, reload, commit_hf, say) if cfg.multi_cam <= 1
                         else load_stack(gate, reload, commit_hf, say, cameras=cfg.multi_cam))
        else:
            with step("confirm token"):
                write_confirm_token(env)
        with step("options"):
            opts = live_opts(cfg, say)

        built: dict = {}

        def make_backend():
            built["backend"] = backend = _make_backend()      # step 5: the other cameras share this one
            return backend

        def _make_backend():
            from secondlook.watch.vllm_backend import VllmScorer, VllmWatchBackend
            if early_sc is not None:
                sc = early_sc.result()
            else:
                with step(proposer_name):
                    sc = VllmScorer(cfg.model, gpu_util=gpu_util(cfg.proposer_gib, cfg.gpu), quantization=proposer_quantization(cfg.model, env))
            with step("hf cache commit"):
                commit_hf()
            backend = VllmWatchBackend(sc)
            return C.GatedBackend(backend, gate) if cfg.inproc else backend      # T171: one GPU lock

        with step("watch system (confirmer, tracker, loop; proposer inside)"):
            with inproc_confirmer(stack) if cfg.inproc else contextlib.nullcontext():
                w = WB.build_watch(opts, I.PushSource(), make_backend)
            others = build_other_cameras(cfg, opts, stack, built["backend"], say, others)
        with step("confirm warm-up"):
            wait_confirm(w.confirm)
        if early_stt is not None:
            stt = w.stt = early_stt.result()
        else:
            with step(stt_name):
                stt = w.stt = load_stt(cfg, env, say)
        with step("model warm-up (plan, yes/no, JSON caption, confirm with the live question count)"):
            warm(w, say, gate)
        if early_voice is not None:
            voice = w.tts = early_voice.result()
        else:
            with step(tts_name):
                voice = w.tts = load_tts(cfg, env, say, gate=gate)
        with step("history store"):
            history = make_history(DATA, commit_data)
            history.attach(w.hub, w.buffer, w.loop)
            for k, o in enumerate(others, start=1):      # step 4: one session per camera in the one store
                history.camera_session(o.cam_key, camera_default_name(k)).attach(o.hub, o.buffer, o.loop)
        with step("start (tracker, memory, ingest, loop)"):
            if others:
                say(f"[lv-live] camera phase stagger: {WB.stagger_cameras([w, *others])} s", flush=True)      # step 9
            w.start(run_loop=True)
            for o in others:
                o.start(run_loop=True)
            if others:
                w.others, w.cameras = others, [w, *others]
        if cfg.inproc:
            try:
                sc_async = proposer_scorer(w.loop)
            except RuntimeError:
                sc_async = None
            reporter = WaitsReporter(waits, say, holds=gate.holds, tracker=getattr(w, "runner", None),      # T234: tracker ms
                                     memory=lambda: memory_line(w),      # T236: the GPU memory every minute
                                     async_stats=getattr(sc_async, "async_stats", None) if getattr(sc_async, "async_mode", False) else None)
            reporter.start()
            w.inproc = types.SimpleNamespace(stack=stack, waits=waits, reporter=reporter, gate=gate)
    except BaseException:
        for e in early:       # an engine that was still starting is waited for, then closed with the rest
            with contextlib.suppress(BaseException):
                e.thread.join(600)
        if stt is None and early_stt is not None and early_stt.error is None:
            stt = early_stt.value
        if voice is None and early_voice is not None and early_voice.error is None:
            voice = early_voice.value
        # T245 (C-74): the loop stops before the history store closes (it writes into the store until it stops)
        fns = [*[lambda o=o: o.stop(5.0) for o in others],      # step 5: the other cameras first
               lambda: w.stop(5.0) if w is not None else None, lambda: history.close() if history is not None else None,
               lambda: stt.close() if stt is not None else None, lambda: voice.close() if voice is not None else None,
               lambda: stack.close() if stack is not None else None]
        for fn in fns:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - the start error is the one to report
                say(f"[lv-live] cleanup: {type(e).__name__}: {e}", flush=True)
        raise
    # T215 (B-A22): the elapsed time, not the sum of the steps (a step can run inside another, or beside it in a thread)
    say(cpu_line(), flush=True)              # T222: the CPUs and the load at ready, and who used them (the Parler warm-up is still running)
    say(process_cpu_line(), flush=True)
    cap_main_allocator(cfg, say)             # T236: a growth past the plan fails in this process, not in a vLLM engine
    say(memory_line(w), flush=True)          # T236: who holds the GPU memory at ready
    say(f"[lv-live] ready: {time.perf_counter() - t_wall:.1f} s in total (wall time, from the memory plan)", flush=True)
    step.report("ready", index=START_STEPS)
    return w, history


def camera_default_name(k: int) -> str:
    """docs/MULTICAM_DESIGN.md: the shown name of camera slot `k` until it is renamed (POST /api/cameras/name)."""
    return f"Camera {k + 1}"


def build_other_cameras(cfg: LiveCfg, opts, stack, backend, say=print, into: list | None = None) -> list:
    """docs/MULTICAM_DESIGN.md step 5: with LV_MULTI_CAM = N above 1, the systems of cameras 1..N-1 (`build_watch(..., cam_key="cam<k>",
    primary=False)`): each its own push source, buffer, confirm service (in process: `inproc_confirmer(stack, attach_focus=False)`, the
    one confirm stack), tracker and loop; the proposer `backend` (the primary camera's, already gated) is shared. One camera: []. The
    systems are appended to `into` as they are built (so a failure stops the ones built before it)."""
    from secondlook.watch import build as WB
    from secondlook.watch import ingest as I
    out = into if into is not None else []
    for k in range(1, cfg.multi_cam):
        with inproc_confirmer(stack, attach_focus=False) if cfg.inproc else contextlib.nullcontext():
            out.append(WB.build_watch(opts, I.PushSource(), backend, cam_key=f"cam{k}", primary=False))
        say(f"[lv-live] camera {k} (cam{k}) built: its own confirm session, tracker and loop; the proposer is shared", flush=True)
    return out


# ------------------------------------------------------------------ `check`: the start-up path on a CPU (T164)

def spec_key(spec: str) -> str:
    """Lower-case package name of a pip requirement; for a GitHub archive URL, `owner/repo`."""
    if spec.startswith("https://github.com/"):
        return "/".join(spec.split("/")[3:5]).lower()
    return re.split(r"[=<>!~\[ ;@]", spec, maxsplit=1)[0].lower().replace("_", "-")


def missing_from_image(imports=CHECK_IMPORTS, specs=IMAGE_PIP + IMAGE_PIP_NODEPS) -> list[str]:
    """Third-party imports of `imports` that no package of the image provides. secondlook.* and the standard library are skipped."""
    have = {spec_key(s) for s in specs}
    out = []
    for item in imports:
        top = item.split(":")[0].split(".")[0]
        if top == "secondlook" or top in sys.stdlib_module_names:
            continue
        if top not in IMPORT_PIP or (IMPORT_PIP[top] is not None and IMPORT_PIP[top] not in have):
            out.append(top)
    return out


def import_all(imports=CHECK_IMPORTS) -> int:
    """Import every item ("module" or "module:name"); all failures are reported together in one ImportError."""
    failed = []
    for item in imports:
        mod, _, name = item.partition(":")
        try:
            m = importlib.import_module(mod)
            if name and not hasattr(m, name):
                raise ImportError(f"{mod} has no {name}")
        except Exception as e:  # noqa: BLE001 - collect them all
            failed.append(f"{item}: {type(e).__name__}: {e}")
    if failed:
        raise ImportError("; ".join(failed))
    return len(imports)


def check_flashinfer(say=print, version=None) -> dict:
    """T232: FlashInfer's kernels for vLLM: flashinfer and flashinfer_cubin import, and the cubin package has the version of
    flashinfer-python (a mismatch makes vLLM fall back, as a missing one did). `version`: importlib.metadata.version (a test passes a fake)."""
    import importlib.metadata as md
    importlib.import_module("flashinfer")
    importlib.import_module("flashinfer_cubin")
    version = version or md.version
    got = {"flashinfer-python": version("flashinfer-python"), "flashinfer-cubin": version("flashinfer-cubin")}
    if got["flashinfer-python"] != got["flashinfer-cubin"]:
        raise RuntimeError(f"flashinfer-cubin {got['flashinfer-cubin']} does not match flashinfer-python {got['flashinfer-python']}")
    say(f"flashinfer kernels: {got}", flush=True)
    return got


def load_yoloe_cpu():
    """The YOLOE weights and the text prompt of the tracker, on the CPU (PersonTracker itself needs CUDA)."""
    from ultralytics import YOLOE

    from secondlook.watch import track as T
    T._local_assets()
    model = YOLOE(str(T.WEIGHTS))
    model.set_classes(T.PROMPTS, model.get_text_pe(T.PROMPTS))
    return model


def label_faces(history, volume_commit=None, env=None):
    """T229: the passive face memory (`face.build`): CPU ONNX Runtime models from the image (LV_FACE_DIR), galleries Fernet-encrypted in the
    history Volume (key LV_FACE_KEY, kept in the Secret lv-face-key; without it nothing is written), purge every 10 minutes. None when it is
    off (LV_FACE=0), a model file is missing, or anything fails: the labels then use OSNet alone, as before T229."""
    env = dict(os.environ if env is None else env)
    env.setdefault("LV_FACE_DIR", f"{CODE}/models/face")
    env.setdefault("LV_FACE_THREADS", str(FACE_THREADS))
    root = getattr(history, "root", None)
    try:
        from secondlook.watch import face as FC
        return FC.build(env, history_root=root, on_saved=volume_commit)
    except Exception as e:  # noqa: BLE001 - the watch runs without faces
        print(f"[lv-live] face memory: off ({type(e).__name__}: {e})", flush=True)
        return None


def label_embedder(system):
    """T203/T335: the re-ID embedder of the stable person labels: OSNet on the CPU (as `load_reid_cpu`); None when it cannot be
    loaded (the labels then keep the T192 numbers). `MemoryService` is retired when `StableLabels` is active (`source == "push"`),
    so only one re-ID service runs."""
    try:
        from secondlook.watch import build as WB
        from secondlook.watch.reid import ReidEmbedder
        return ReidEmbedder(WB.REID_WEIGHTS, "cpu", threads=2)
    except Exception as e:  # noqa: BLE001 - no re-ID weights: numbers per tracker id, as before
        print(f"[lv-live] stable person labels: off ({type(e).__name__}: {e})", flush=True)
        return None


def load_reid_cpu():
    """OSNet on the CPU through the same class as the live system; one blank crop -> (1, 512)."""
    import numpy as np

    from secondlook.watch import build as WB
    from secondlook.watch.reid import EMBED_DIM, ReidEmbedder
    out = ReidEmbedder(WB.REID_WEIGHTS, "cpu", threads=2).embed([np.zeros((256, 128, 3), np.uint8)])
    if out.shape != (1, EMBED_DIM):
        raise RuntimeError(f"OSNet embedding has shape {out.shape}")
    return out


class FakeProposer:
    """A watch backend that never loads a model: every score is 0.5, the plan clears the watch list."""

    def plan(self, instruction, current):
        from secondlook.watch.plan import Plan
        return Plan(mode="clear")

    def score_yes(self, frames, question):
        return 0.5, 0.5

    def score_options(self, frames, question, options):
        return [1.0 / (len(options) + 1)] * (len(options) + 1)

    def score_tags(self, frames, question, tokens):
        return [1.0 / len(tokens)] * len(tokens)

    def describe(self, frames):
        return "a person"


def fake_opts(say=print):
    """Watch options for the check: run_watch's parser with a fake confirmer (`stub`), no tracker (YOLOE needs CUDA), every
    frame stored, the same resolve_opts as the live system."""
    from secondlook.watch import build as WB
    ap = run_watch_module().make_parser()
    a = ap.parse_args(["--confirm", "stub", "--no-confirm-keep-warm"])
    a.source, a.keep_every_s = "push", 0
    WB.resolve_opts(a, ap.error, say)
    return a


def synthetic_jpeg(i: int, size=(64, 48)) -> bytes:
    import cv2
    import numpy as np
    img = np.full((size[1], size[0], 3), (i * 20) % 256, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def check_build(say=print, n_frames: int = CHECK_FRAMES, sleep=time.sleep, wait_s: float = 5.0) -> int:
    """Build the watch system with the fake proposer and the fake confirmer, push `n_frames` synthetic frames through the push
    source, wait until they are in the frame buffer, stop. -> the number of frames in the buffer."""
    from secondlook.watch import build as WB
    from secondlook.watch import ingest as I
    src = I.PushSource()
    w = WB.build_watch(fake_opts(say), src, FakeProposer)
    try:
        w.start()
        for i in range(n_frames):
            if not src.push(i, i * 100.0, synthetic_jpeg(i)):
                raise RuntimeError(f"synthetic frame {i} was refused")
            sleep(0.05)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_s and w.ingest.error is None and w.buffer.last_time() is None:
            sleep(0.05)
        if w.ingest.error:
            raise RuntimeError(f"ingest: {w.ingest.error}")
        n = len(w.buffer.since(-1e18))
        if src.received != n_frames or n < 1:
            raise RuntimeError(f"pushed {n_frames} frames, source received {src.received}, buffer holds {n}")
        return n
    finally:
        w.stop(1.0)


class FakeAttrib:
    """The AttribService of the fake stack: always ready, every person 0.9, takes the GPU lock like the real one."""
    status = "ready"

    def __init__(self, gate) -> None:
        self.gate = gate
        self.calls = 0

    def run(self, session, hdr: dict) -> dict:
        t0 = time.perf_counter()
        stop = threading.Event()
        if not self.gate.acquire_speculative(stop):
            return {"error": "busy"}
        try:
            self.calls += 1
        finally:
            self.gate.release_speculative()
        return {"p_yes": {p: 0.9 for p in hdr["people"]}, "attrib_s": time.perf_counter() - t0, "gate_wait_s": 0.0, "frames": 0}


class FakeStack:
    """A confirm stack without models (the attributes `InprocConfirmer` uses): the real rings, sessions and GPU lock, a confirm that
    answers 0.9 under the lock, an attribution that answers 0.9, no SAM."""

    def __init__(self, gate, max_sessions: int | None = None) -> None:
        from secondlook.watch import confirm as C
        self.model_lock = gate
        self.rings = C.SessionRings() if max_sessions is None else C.SessionRings(max_sessions=max_sessions)
        self.sessions = C.SessionManager(self.rings) if max_sessions is None else C.SessionManager(self.rings, max_sessions=max_sessions)
        self.lease = types.SimpleNamespace(renew=lambda session=None: None)
        self.focus = None
        self.attrib = FakeAttrib(gate)
        self.pushes = self.confirms = 0
        self.closed = False

    def push(self, session, frames, announce):
        self.pushes += 1
        return self.rings.push(session, frames)

    def confirm(self, jpegs, times, questions, session, path, prefill, compare, window, preencode):
        with self.model_lock:
            self.confirms += 1
        return {"p_yes": [0.9] * len(questions), "sec": 0.0, "encode_sec": 0.0, "mp4_sec": 0.0, "load_sec": 0.0, "score_sec": 0.0}

    def close(self) -> None:
        self.closed = True


def check_inproc(say=print, n_frames: int = CHECK_FRAMES, sleep=time.sleep, wait_s: float = 8.0) -> dict:
    """T171: the in-process path with fakes: the watch system is built with `--confirm modal --confirm-transport ws` as the live system
    is, the `InprocConfirmer` takes the place of the WebSocket client (`inproc_confirmer`), the fake proposer sits behind the GPU lock.
    Frames pushed into the source reach the stack's ring; one confirm, one per-person check and one proposer call run through the
    real code of the path; the queue waits are recorded per stage. -> {"ring_frames", "waits" (stages), ...}. Raises on any miss."""
    from secondlook.watch import build as WB
    from secondlook.watch import confirm as C
    from secondlook.watch import ingest as I
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    stack = FakeStack(gate)
    ap = run_watch_module().make_parser()
    a = ap.parse_args(["--confirm", "modal", "--confirm-transport", "ws", "--attrib", "bac", "--person-check", "periodic",
                       "--no-confirm-keep-warm"])
    a.source, a.keep_every_s = "push", 0
    WB.resolve_opts(a, ap.error, say)
    src, held = I.PushSource(), []

    def make_backend():
        held.append(C.GatedBackend(FakeProposer(), gate))
        return held[0]
    with inproc_confirmer(stack):
        w = WB.build_watch(a, src, make_backend)
    try:
        be = w.confirm.backend
        if not isinstance(be, C.InprocConfirmer):
            raise TypeError(f"the confirmer is {type(be).__name__}, not InprocConfirmer")
        w.start()
        for i in range(n_frames):
            if not src.push(i, i * 100.0, synthetic_jpeg(i)):
                raise RuntimeError(f"synthetic frame {i} was refused")
            sleep(0.05)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_s and stack.pushes == 0:
            sleep(0.05)
        if stack.pushes == 0 or w.confirm.pusher is None or stack.rings.span(be.session) is None:
            raise RuntimeError(f"no frame reached the ring of session {be.session}: pushes {stack.pushes}")
        be.push([(1000.0 + k * 0.1, synthetic_jpeg(k)) for k in range(4)])          # a direct push: the ring holds it at once
        window = stack.rings.span(be.session)
        res = be.confirm(None, None, ["Is a person moving?"], window=window)
        if res.get("transport") != "inproc" or res["p_yes"] != [0.9]:
            raise RuntimeError(f"confirm answered {res}")
        att = be.attrib(1000.3, "is moving", {"P1": [[1000.0, 1.0, 1.0, 5.0, 5.0]]})
        if att["p_yes"] != {"P1": 0.9}:
            raise RuntimeError(f"attrib answered {att}")
        be.heartbeat()
        if be.attrib_state != "ready":
            raise RuntimeError(f"ping says attrib {be.attrib_state!r}")
        held[0].score_yes([b""], "Is a person moving?")
        got = waits.summary()
        missing = [s for s in ("proposer", "confirm", "person_check") if s not in got]
        if missing:
            raise RuntimeError(f"no queue wait recorded for {missing}: {sorted(got)}")
        say(waits.line(), flush=True)
        return {"ring_frames": stack.pushes, "waits": sorted(got), "confirms": stack.confirms}
    finally:
        w.stop(1.0)
        if not stack.closed:
            stack.close()


class FakeWhisper:
    """The speech engine of the check: no model; says one phrase for any audio."""

    def transcribe(self, samples) -> str:
        return " watch P2 for drinking "


def kokoro_build_commands() -> list[str]:
    """T208: the image-build shell commands that put Kokoro-82M's files in KOKORO_DIR and misaki's spaCy model in the image (else misaki
    pip-installs it at the first request). The container reads the files from KOKORO_DIR: no network, no Volume."""
    files = ", ".join(repr(f) for f in KOKORO_FILES)
    fetch = (f"python -c \"from huggingface_hub import snapshot_download; snapshot_download({KOKORO_REPO!r}, local_dir={KOKORO_DIR!r}, "
             f"allow_patterns=[{files}])\"")
    return [fetch, "python -m spacy download en_core_web_sm"]


def parler_build_commands() -> list[str]:
    """T210: the image-build shell commands of the Parler venv: `python -m venv`, parler-tts (git) with transformers==4.46.1 and protobuf>=5.29 and
    its own torch, the installed versions written to PARLER_VENV/freeze.txt, and the weights of the model and the tokenizer of its description
    encoder fetched into PARLER_HF with the `lv-hf` secret (the repo is gated). Nothing of it is in the main venv; no network at run time."""
    py = f"{PARLER_VENV}/bin/python"
    specs = " ".join(f"'{x}'" for x in PARLER_PIP)
    fetch = (f"HF_HOME={PARLER_HF} HF_HUB_CACHE={PARLER_HF}/hub {py} -c \"import json; from huggingface_hub import snapshot_download as d; "
             f"p = d('{PARLER_REPO}'); t = json.load(open(p + '/config.json'))['text_encoder']['_name_or_path']; "
             f"d(t, allow_patterns=['*.json', '*.model', '*.txt'])\"")
    return [f"python -m venv {PARLER_VENV}", f"{PARLER_VENV}/bin/pip install --no-cache-dir {specs}", f"{PARLER_VENV}/bin/pip install --no-cache-dir 'protobuf>=5.29'",
            f"{PARLER_VENV}/bin/pip freeze > {PARLER_VENV}/freeze.txt",
            # parler-tts issue #214: with transformers 4.46 the static cache has `batch_size`, not `max_batch_size`
            (f"{py} -c \"import parler_tts, pathlib; p = pathlib.Path(parler_tts.__file__).parent / 'modeling_parler_tts.py'; "
            f"s = p.read_text(); o = 'cache_to_check.max_batch_size != max_batch_size'; "
            f"assert o in s, 'parler #214 line not found'; p.write_text(s.replace(o, 'cache_to_check.batch_size != max_batch_size'))\""),
            fetch]


class FakeParlerModel:
    """The Parler engine of the check and the tests: no model; a tone per sentence, two chunks when streamed."""
    rate = 44100

    def info(self) -> dict:
        return {"load_s": 0.0, "compiled": False, "peak_gib": 0.0}

    def synth(self, text, voice):
        import numpy as np
        return (0.2 * np.sin(2 * np.pi * 220 * np.arange(self.rate // 2) / self.rate)).astype("float32")

    def stream(self, text, voice):
        a = self.synth(text, voice)
        yield a[: len(a) // 2]
        yield a[len(a) // 2:]


def check_parler(say=print) -> dict:
    """T210: the Parler path without a model: the real server (parler_server.ParlerHttp on a local port) with `FakeParlerModel`, the real
    client `ParlerEngine`, `HybridEngine`, `Synth` and `PreSynth`; a WAV read back at 44.1 kHz, a stream, the cache, and the fallback to Kokoro
    (a fake) when the server is down."""
    import io
    import threading
    import wave

    from secondlook.watch import parler_server as PS
    from secondlook.watch import tts
    srv = PS.ParlerHttp(("127.0.0.1", 0), FakeParlerModel())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = tts.ParlerEngine(f"http://127.0.0.1:{srv.server_address[1]}")
        synth = tts.Synth(tts.HybridEngine(client, FakeKokoro(), log=lambda *a, **k: None), log=lambda *a, **k: None)
        wav = synth.synth("Alert: P1 is drinking.", "in_thoma")
        with wave.open(io.BytesIO(wav)) as f:
            res = {"rate": f.getframerate(), "frames": f.getnframes()}
        rate, chunks = synth.stream("Now watching for waving.", "in_thoma")
        n = sum(len(c) for c in chunks)
        client.close()
        srv.shutdown()
        down = tts.Synth(tts.HybridEngine(tts.ParlerEngine(f"http://127.0.0.1:{srv.server_address[1]}"), FakeKokoro(), log=lambda *a, **k: None),
                         log=lambda *a, **k: None)
        fb = tts.wav_samples(down.synth("Alert.", "in_thoma"))[1]
    finally:
        srv.server_close()
    if res["rate"] != 44100 or res["frames"] < 22050 or rate != 44100 or n != 22050 or fb != tts.RATE or down.cached("Alert.", "in_thoma"):
        raise RuntimeError(f"parler path answered {res} stream {rate}/{n} fallback {fb}")
    say(f"[lv-live] parler check: {res['frames'] / res['rate']:.2f} s at {res['rate']} Hz, streamed {n} samples, fallback {fb} Hz", flush=True)
    return res


BENCH_SENTENCES = ("Alert: P1 is drinking from a cup.", "Now watching for waving.", "P2 is opening the door.", "Someone is sitting down.",
                   "Rule confirmed: I'll tell you when someone picks up a phone.", "P3: puts on a jacket",
                   "The rule is now active. I will tell you as soon as someone picks up a phone, opens the door, or waves at the camera.",      # T216: replies (two sentences; one that is split into pieces)
                   ("Everyone is waving at the camera right now, and P1 is also holding a cup in one hand while P2 is standing near the door. "
                    "I will keep watching for new actions and tell you the moment anything changes in the scene in front of the camera."))
BENCH_TARGETS = {"recompiles_after_ready": 0, "gpu_used_mib_after_ready": 3072, "stream_first_ms": 400}      # T216: the targets of the ticket (3.0 GiB; first chunk under 400 ms)
RECOMPILE_LINE = re.compile(r"Recompiling function|cache_size_limit")      # the lines of TORCH_LOGS=recompiles that count


def count_recompiles(text: str, limit: int = 8) -> dict:
    """T216: the recompile lines of a TORCH_LOGS=recompiles stderr text -> {"n", "lines": the first `limit`}."""
    lines = [ln.strip()[:300] for ln in text.splitlines() if RECOMPILE_LINE.search(ln)]
    return {"n": len(lines), "lines": lines[:limit]}


CUDAGRAPH_SKIP_LINE = re.compile(r"skipping cudagraphs?|cudagraphs?[^\n]*(?:skipp|disabled|not supported)", re.IGNORECASE)    # TORCH_LOGS=perf_hints: why reduce-overhead did not use CUDA graphs
GRAPH_BREAK_LINE = re.compile(r"graph break", re.IGNORECASE)                                                                     # TORCH_LOGS=graph_breaks


def scan_logs(text: str, limit: int = 20) -> dict:
    """T217: what the TORCH_LOGS=recompiles,graph_breaks,perf_hints stderr text of a Parler child says: "recompiles", "cudagraph_skips", "graph_breaks",
    each {"n", "lines": the first `limit`}, and "stderr_lines" / "stderr_bytes" (0 = the child's logs were not captured at all)."""
    lines = text.splitlines()

    def pick(rx) -> dict:
        hits = [ln.strip()[:300] for ln in lines if rx.search(ln)]
        return {"n": len(hits), "lines": hits[:limit]}
    return {"recompiles": count_recompiles(text, limit), "cudagraph_skips": pick(CUDAGRAPH_SKIP_LINE), "graph_breaks": pick(GRAPH_BREAK_LINE),
            "stderr_lines": len(lines), "stderr_bytes": len(text.encode())}


def parler_cache_dir(base: str, speed=None) -> str:
    """T217: the compile-cache folder of one speed configuration: `base`/<hash of its settings> (default: the T216 settings)."""
    from secondlook.watch import parler_server as PS
    return f"{base}/{(speed or PS.Speed()).key()}"


def dir_stats(path: str) -> dict:
    """{"files", "mib"} under `path` (zeros when it does not exist)."""
    n = total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
                n += 1
            except OSError:
                pass
    return {"files": n, "mib": round(total / 2**20, 1)}


def bench_run(start, label: str, sentences=BENCH_SENTENCES, say=print, log_lines: int = 8) -> dict:
    """T210, T216: one Parler server (`start(label) -> (ParlerEngine, ParlerProcess)`, which waits until it is ready) measured from the client: seconds
    until ready, wall seconds and audio seconds per sentence (twice: the second pass is the warm one), the first chunk's latency in streaming mode, the
    server's own peak GiB, the card's MiB after the passes, and the recompiles logged after ready (the process's stderr, TORCH_LOGS=recompiles; None
    when it has none). T217: "logs" = `scan_logs` of the whole stderr (the warm-up too; None without a stderr file), `log_lines` lines of each kind.
    -> {"label", "ready_s", "per_sentence", "stream_first_ms", "info", "recompiles", "logs", "gpu_used_mib_after_passes", "wavs": {name: bytes}}."""
    from secondlook.watch import tts
    t0 = time.monotonic()
    client, proc = start(label)
    out = {"label": label, "ready_s": round(time.monotonic() - t0, 1), "per_sentence": [], "stream_first_ms": [], "stream_requests": [], "wavs": {},
           "gpu_used_mib_after_ready": bench_gpu_used_mib()}      # T218: the card right after ready (the figure of the plan row), before the first request
    mark = getattr(proc, "stderr_size", lambda: 0)()
    try:
        for pass_no in (1, 2):
            for text in sentences:
                t = time.monotonic()
                audio, rate = client.synth(text, "in_thoma")
                dt = time.monotonic() - t
                srv = getattr(client, "last_stats", None)      # T218: the server's own account of this request (tokens, bucket, pieces, compiled, prefill/decode/DAC/HTTP ms)
                out["per_sentence"].append({"pass": pass_no, "text": text, "wall_s": round(dt, 3), "audio_s": round(len(audio) / rate, 2),
                                            "rtf": round(dt / max(len(audio) / rate, 1e-9), 2), "server": srv})
                if pass_no == 2:
                    out["wavs"][f"{label}_{len(out['wavs']) + 1}"] = tts.wav_bytes(audio, rate)
        for text in sentences:
            t = time.monotonic()
            rate, chunks = client.stream(text, "in_thoma")
            next(chunks, None)
            first_ms = round((time.monotonic() - t) * 1000)
            out["stream_first_ms"].append(first_ms)
            for _ in chunks:
                pass
            last = getattr(client, "last_request", lambda *a, **k: None)("/stream", text)      # the stages of the first chunk, from the server (after the last chunk)
            out["stream_requests"].append({"text": text, "first_ms": first_ms, "server": last})
        out["info"] = client.health() or {}
        out["gpu_used_mib_after_passes"] = bench_gpu_used_mib()
        since = getattr(proc, "stderr_since", None)
        logged = since is not None and getattr(proc, "stderr_path", None)
        out["recompiles"] = count_recompiles(since(mark), log_lines) if logged else None
        out["logs"] = scan_logs(since(0), log_lines) if logged else None
    finally:
        proc.stop()
    say(f"[lv-live] tts_bench {label}: ready {out['ready_s']} s; warm wall_s " +
        ", ".join(str(r["wall_s"]) for r in out["per_sentence"] if r["pass"] == 2) + f"; stream first chunk ms {out['stream_first_ms']}; "
        f"recompiles after ready {None if out['recompiles'] is None else out['recompiles']['n']}", flush=True)
    return out


def bench_targets(runs: dict, used_mib: dict) -> dict:
    """T216: each run against BENCH_TARGETS -> {label: {"recompiles_after_ready": (value, met), "gpu_used_mib_after_ready": ..., "stream_first_ms": (worst, met)}};
    a figure that was not measured is (None, None)."""
    out = {}
    for label, r in runs.items():
        rec = None if r.get("recompiles") is None else r["recompiles"]["n"]
        mib = used_mib.get(label)
        first = max(r["stream_first_ms"]) if r.get("stream_first_ms") else None
        out[label] = {"recompiles_after_ready": (rec, None if rec is None else rec <= BENCH_TARGETS["recompiles_after_ready"]),
                      "gpu_used_mib_after_ready": (mib, None if mib is None else mib <= BENCH_TARGETS["gpu_used_mib_after_ready"]),
                      "stream_first_ms": (first, None if first is None else first < BENCH_TARGETS["stream_first_ms"])}
    return out


def bench_gpu_used_mib() -> int | None:
    """nvidia-smi `memory.used` of GPU 0 in MiB (the whole card: in the bench container only the Parler process runs); None without it."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=True)
        return int(r.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def tts_bench_run(say=print, start=None, commit=lambda: None) -> dict:
    """T210, T216: the GPU self-test of the Parler voice (the `tts_bench` entrypoint runs it in the live image on one GPU): the compiled
    (`reduce-overhead`) server twice, one after the other, on a compile-cache folder of the lv-bench Volume that the first one finds empty ("cold")
    and the second one filled ("cached"); `bench_run` of each (ready seconds, per-sentence speed, first chunk, recompiles after ready), the card's MiB
    right after ready, the targets, and the versions installed in the venv. `commit()` publishes the Volume after the cold run. `start(label)`
    replaces the real process starter in tests. -> a JSON-able dict; "wavs_b64" ({name: base64 of the WAV}) are the sentences of pass 2."""
    import base64
    import subprocess

    from secondlook.watch import tts
    cache = parler_cache_dir(PARLER_CACHE)      # T217: fixed (one folder per speed configuration), not one per run: a later run is a cache hit
    used = {}

    def real_start(label):
        env = tts.parler_env({"LV_PARLER_CACHE_DIR": cache}) | {"TORCH_LOGS": "recompiles"}
        proc = tts.ParlerProcess(env=env, compile_mode="reduce-overhead", say=say, stderr_path=f"/tmp/parler_{label}.err").start()
        client = tts.ParlerEngine(proc.url)
        if not proc.wait_ready(client):
            say(proc.stderr_since(0)[-2000:], flush=True)
            proc.stop()
            raise RuntimeError(f"the Parler server ({label}) did not become ready")
        used[label] = bench_gpu_used_mib()
        return client, proc
    res = {"runs": {}, "wavs_b64": {}, "gpu_used_mib_after_ready": used, "gpu_before_mib": bench_gpu_used_mib() if start is None else None,
           "compile_cache_dir": cache if start is None else None, "cache_before": dir_stats(cache) if start is None else None,
           "targets_def": BENCH_TARGETS}
    for label in ("cold", "cached"):
        r = bench_run(start or real_start, label, say=say)
        res["wavs_b64"] |= {k: base64.b64encode(v).decode() for k, v in r.pop("wavs").items()}
        res["runs"][label] = r
        if label == "cold":
            commit()
    res["targets"] = bench_targets(res["runs"], used)
    penv = tts.parler_env({})      # T218 (M143): the compile's CPU limits and the time the compile took with them
    res["compile_cpu"] = {"limits": {k: penv[k] for k in ("TORCHINDUCTOR_COMPILE_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LV_PARLER_NICE")},
                          "runs": {label: {"ready_s": r["ready_s"], "load_s": (r.get("info") or {}).get("load_s"), "warm_s": (r.get("info") or {}).get("warm_s"),
                                           "cpu": (r.get("info") or {}).get("cpu")} for label, r in res["runs"].items()}}
    if start is None:
        try:
            res["pip_freeze"] = subprocess.run([f"{PARLER_VENV}/bin/pip", "freeze"], capture_output=True, text=True, timeout=60, check=False).stdout
        except OSError:
            res["pip_freeze"] = None
    return res


# ------------------------------------------------------------------ T217: the speed matrix
MATRIX_TORCH_LOGS = "recompiles,graph_breaks,perf_hints"      # the child's stderr: recompiles, graph breaks, and why CUDA graphs were skipped
MATRIX_BUDGET_S = 25 * 60                                     # GPU time of one matrix run: a configuration that cannot start inside it is skipped
MATRIX_SENTENCES = (      # T218: twelve alert-like sentences (colons, "P1"-"P4", rule replies, one without a name), two passes each, then streamed once each
    "Alert: P1 is drinking from a cup.", "Now watching for waving.", "P2 is opening the door.", "Someone is sitting down.",
    "Rule confirmed: I'll tell you when someone picks up a phone.", "P3: puts on a jacket", "Alert: P2 is waving at the camera.",
    "P1 is picking up a phone.", "Everyone is waving.", "Alert: Someone is opening the door.", "P4: sits down on the chair.", "Now watching for drinking.")
MATRIX_RUN_MIN_S = 120                                        # a configuration is not started with less than this left of the budget


def matrix_configs(buckets: tuple[int, ...] = (32,)) -> list[tuple[str, object, str]]:
    """T217, T218: [(label, Speed, what it tests)]. `buckets` (default: only 32; the sentences are 10-25 tokens) is the bucket list of (b)-(g): every bucket
    is one more compile; (a) has the buckets of T210 that the sentences reach. T218: the defaults of `Speed` are config (e); (a)-(d) spell out the settings
    that are no longer the defaults; (f) and (g) are (e) with the CUDA-graph step marks off / before every step (the default is one per generation)."""
    import dataclasses

    from secondlook.watch import parler_server as PS
    t216 = PS.Speed(compile_target="forward", dynamo=True, buckets=tuple(buckets), max_new_tokens=768, piece_chars=110, step_marks="off")
    e = PS.Speed(buckets=tuple(buckets))
    return [
        ("a_t210", PS.Speed(compile_target="forward", dynamo=False, buckets=(16, 32), max_new_tokens=1024, stream_chunks_s=(0.5,), piece_chars=300,
                            warm_order="ascending", step_marks="off"),
         "the T210 settings that gave M140 (RTF 0.53): no dynamo settings, buckets ascending from 16, 1024 new tokens, 0.5 s chunks"),
        ("b_t216", t216, "the T216 settings (dynamo settings, largest bucket first, 768 new tokens, 0.25/0.5/1.0 s chunks): the 1.8-2.1 RTF"),
        ("c_t216_no_dynamo", dataclasses.replace(t216, dynamo=False), "T216 without the DYNAMO settings (automatic dynamic shapes, cache limit 8)"),
        ("d_t216_decoder", dataclasses.replace(t216, compile_target="decoder"), "T216 with only model.decoder.forward compiled (no graph breaks of the outer forward)"),
        ("e_decoder_nodynamo_512", e,
         "the defaults since T218 (M142 config e: decoder-only compile, no DYNAMO, one bucket, 512 frames, RTF 0.43), one generation thread, a step mark per generation"),
        ("f_e_no_marks", dataclasses.replace(e, step_marks="off"), "e without cudagraph_mark_step_begin (the generation thread alone)"),
        ("g_e_step_marks", dataclasses.replace(e, step_marks="step"), "e with cudagraph_mark_step_begin before every decoding step"),
    ]


def select_configs(configs: list, only: str = "") -> list:
    """T218: the configurations named in `only` ("e", "e,f": a label, or the letter before its first underscore); "" = all. An unknown name is an error."""
    names = [x.strip() for x in only.split(",") if x.strip()]
    if not names:
        return configs
    out = []
    for n in names:
        hit = [c for c in configs if n in (c[0], c[0].split("_")[0])]
        if not hit:
            raise ValueError(f"--only {n!r}: no such configuration; choose from {', '.join(c[0] for c in configs)}")
        out += [c for c in hit if c not in out]
    return out


def matrix_summary(r: dict) -> dict:
    """One line of the matrix for a `bench_run` result (or a failed / skipped one)."""
    if "error" in r:
        return {"label": r["label"], "error": r["error"]}
    rtf = [x["rtf"] for x in r["per_sentence"] if x["pass"] == 2]
    p1 = {x["text"]: x for x in r["per_sentence"] if x["pass"] == 1}
    p2 = {x["text"]: x for x in r["per_sentence"] if x["pass"] == 2}
    srv = [x["server"] for x in r["per_sentence"] if x.get("server")]
    logs, info = r.get("logs"), r.get("info") or {}
    stages = [(q["first_ms"], q["server"]) for q in r.get("stream_requests", []) if q.get("server")]
    worst = max(stages, key=lambda x: x[0], default=None)
    return {"label": r["label"], "ready_s": r["ready_s"], "rtf_pass2": rtf, "rtf_pass2_mean": round(sum(rtf) / len(rtf), 2) if rtf else None,
            # T218: the first request after ready against the second (1.0 = as fast), the slowest sentences, the server's account of every request
            "rtf_pass1": [x["rtf"] for x in p1.values()],
            "pass1_over_pass2_max": max((round(p1[t]["wall_s"] / max(p2[t]["wall_s"], 1e-9), 2) for t in p1 if t in p2), default=None),
            "slowest_pass2": [(t, x["rtf"]) for t, x in sorted(p2.items(), key=lambda kv: -kv[1]["rtf"])[:3]],
            "pieces": [s["pieces"] for s in srv], "prompt_tokens": [s["prompt_tokens"] for s in srv], "buckets": sorted({b for s in srv for b in s["bucket"] if b}),
            "compiled_path_all": bool(srv) and all(s["compiled"] for s in srv), "slow_steps": sum(s["slow_steps"] for s in srv),
            "compiles_in_requests": sum(s["compiles"] for s in srv), "ms_per_step": [s["step_ms"] for s in srv],
            "stream_first_ms": r["stream_first_ms"], "stream_first_stages_worst": None if worst is None else {"client_ms": worst[0], **{
                k: worst[1].get(k) for k in ("first_chunk_ms", "first_decode_at_ms", "first_decode_ms", "first_write_ms", "prefill_ms", "http_ms", "chunks")}},
            "warm_s": info.get("warm_s"), "cpu": info.get("cpu"), "server_warm_synth_ms": info.get("synth_ms"), "server_warm_first_chunk_ms": info.get("first_chunk_ms"),
            "gpu_used_mib_after_ready": r.get("gpu_used_mib_after_ready"), "gpu_used_mib_after_passes": r.get("gpu_used_mib_after_passes"),
            "compiled": info.get("compiled"), "compile_error": info.get("compile_error"),
            "recompiles_after_ready": None if r.get("recompiles") is None else r["recompiles"]["n"],
            "recompiles_total": None if logs is None else logs["recompiles"]["n"],
            "cudagraph_skips": None if logs is None else logs["cudagraph_skips"]["n"],
            "graph_breaks": None if logs is None else logs["graph_breaks"]["n"],
            "stderr_lines": None if logs is None else logs["stderr_lines"]}


def tts_matrix_run(say=print, start=None, commit=lambda: None, configs=None, sentences=MATRIX_SENTENCES, budget_s: float = MATRIX_BUDGET_S,
                   clock=time.monotonic) -> dict:
    """T217: the work of the `tts_matrix` entrypoint: `configs` ([(label, Speed, note)], default `matrix_configs()`) one after the other in this
    container, each in a Parler process of its own with TORCH_LOGS=MATRIX_TORCH_LOGS captured from the child's stderr and the compile caches in
    PARLER_CACHE/<speed key> (reported with the file counts before and after: a rerun reuses it). Per configuration `bench_run` (ready seconds,
    pass-2 RTF per sentence, first streamed chunk in ms, MiB after the passes, the first 20 recompile / cudagraph-skip / graph-break lines of the
    whole log) and `matrix_summary`. A configuration that fails is recorded and the run goes on; one that cannot start within `budget_s` of the
    first is skipped. `start(label)` replaces the real starter in tests. -> a JSON-able dict."""
    import base64
    import subprocess

    from secondlook.watch import tts
    configs = configs if configs is not None else matrix_configs()
    speeds = {label: speed for label, speed, _ in configs}
    t_start = clock()
    res = {"configs": {}, "runs": {}, "summary": [], "wavs_b64": {}, "torch_logs": MATRIX_TORCH_LOGS, "budget_s": budget_s,
           "sentences": list(sentences), "gpu_before_mib": bench_gpu_used_mib() if start is None else None}

    def real_start(label):
        speed = speeds[label]
        left = budget_s - (clock() - t_start)
        env = (tts.parler_env({"LV_PARLER_CACHE_DIR": res["configs"][label]["cache_dir"]})
               | {"TORCH_LOGS": MATRIX_TORCH_LOGS, "LV_PARLER_ARGS": shlex.join(speed.cli_args())})
        proc = tts.ParlerProcess(env=env, compile_mode=speed.compile_mode, say=say, stderr_path=f"/tmp/parler_{label}.err").start()
        client = tts.ParlerEngine(proc.url)
        if not proc.wait_ready(client, timeout_s=max(MATRIX_RUN_MIN_S, min(tts.PARLER_LOAD_S, left))):
            say(proc.stderr_since(0)[-2000:], flush=True)
            proc.stop()
            raise RuntimeError(f"the Parler server ({label}) did not become ready")
        return client, proc
    for label, speed, note in configs:
        cache = parler_cache_dir(PARLER_CACHE, speed)
        res["configs"][label] = {"speed": speed.to_json(), "key": speed.key(), "note": note, "cache_dir": cache, "cache_before": dir_stats(cache)}
        left = budget_s - (clock() - t_start)
        if left < MATRIX_RUN_MIN_S:
            r = {"label": label, "error": f"skipped: {left:.0f} s of the {budget_s:.0f} s GPU budget left"}
        else:
            try:
                r = bench_run(start or real_start, label, sentences, say=say, log_lines=20)
                res["wavs_b64"] |= {k: base64.b64encode(v).decode() for k, v in r.pop("wavs").items()}
            except Exception as e:  # noqa: BLE001 - one configuration failing does not cost the others
                r = {"label": label, "error": f"{type(e).__name__}: {e}"}
                say(f"[lv-live] tts_matrix {label} FAILED: {r['error']}", flush=True)
        res["configs"][label]["cache_after"] = dir_stats(cache)
        res["runs"][label] = r
        res["summary"].append(matrix_summary(r))
        say(f"[lv-live] tts_matrix {label}: {res['summary'][-1]}", flush=True)
        commit()      # the caches of this configuration are on the Volume for the next run
    res["elapsed_s"] = round(clock() - t_start, 1)
    if start is None:
        try:
            res["pip_freeze"] = subprocess.run([f"{PARLER_VENV}/bin/pip", "freeze"], capture_output=True, text=True, timeout=60, check=False).stdout
        except OSError:
            res["pip_freeze"] = None
    return res


class FakeKokoro:
    """The voice engine of the check: no model; a tone for any sentence."""

    def synth(self, text, voice):
        import numpy as np
        return (0.2 * np.sin(2 * np.pi * 440 * np.arange(12000) / 24000)).astype("float32")


def check_tts(say=print) -> dict:
    """T208: the voice path without a model: the real `Synth` (sentence split, WAV writer, cache) with the fake engine, a WAV read back."""
    import io
    import wave

    from secondlook.watch import tts
    synth = tts.Synth(FakeKokoro(), log=lambda *a, **k: None)
    text = "Now watching for drinking. Two people are in view."
    wav = synth.synth(text, "bf_emma")
    with wave.open(io.BytesIO(wav)) as f:
        res = {"rate": f.getframerate(), "channels": f.getnchannels(), "width": f.getsampwidth(), "frames": f.getnframes()}
    if (res["rate"], res["channels"], res["width"]) != (24000, 1, 2) or res["frames"] < 24000 or synth.synth(text, "bf_emma") != wav:
        raise RuntimeError(f"voice path answered {res}")
    say(f"[lv-live] voice check: {res['frames'] / 24000:.2f} s of 24 kHz audio from two sentences", flush=True)
    return res


def check_speech(say=print) -> dict:
    """T187: the speech path without a GPU: a 1 s WAV tone through the real decoder (PyAV) and the real `Transcriber`, with the fake engine.
    Raises on any miss. -> the transcriber's result."""
    import io
    import wave

    import numpy as np

    from secondlook.watch import speech
    tone = (np.sin(2 * np.pi * 440 * np.arange(speech.RATE) / speech.RATE) * 8000).astype("<i2")
    tone[: speech.RATE // 5] //= 100      # T244 (C-34): a quiet lead-in; a steady tone is noise to speech.voiced_seconds
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(speech.RATE)
        f.writeframes(tone.tobytes())
    tr = speech.Transcriber(FakeWhisper())
    res = tr.transcribe(buf.getvalue(), "audio/wav")
    if res["text"] != "watch P2 for drinking" or abs(res["audio_s"] - 1.0) > 0.05:
        raise RuntimeError(f"speech path answered {res}")
    say(f"[lv-live] speech check: decoded {res['audio_s']} s, stt_s {res['stt_s']}", flush=True)
    return res


def check_memory_v2(say=print) -> None:
    """T305: in this image, the memory's text search (SQLite FTS5) finds a scene row and the keyframe store writes, encrypts, reads back
    and forgets one frame on a temporary disk tier (a random key; nothing is kept)."""
    import base64
    import tempfile

    from secondlook.watch.keyframes import KeyframeStore, load_key
    from secondlook.watch.memory import MemoryStore
    with tempfile.TemporaryDirectory() as d:
        mem = MemoryStore(pathlib.Path(d) / "memory.sqlite", tick_s=0.05)
        try:
            if not mem.fts:
                raise RuntimeError("this SQLite has no FTS5: asker v2 would have no text search")
            mem.observe_scene(session="check", text="a bus arrives at the stop", t_ms=1_000_000, labels=["P1"])
            if not mem.flush(10) or not mem.search("bus arrived"):
                raise RuntimeError("FTS5 search found nothing")
        finally:
            mem.close()
        key = load_key({"LV_MEMORY_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()})
        kf = KeyframeStore(pathlib.Path(d) / "kf", key, ram_mb=0.0001)
        try:
            kf.add("check", 1_000_000, b"\xff\xd8 check \xff\xd9", [{"label": "P1", "id": 1, "box": [0, 0, 1, 1]}])
            kf.flush(10)
            with kf._rlock:
                kf._ram.clear()      # the read must come from the disk tier
            got = kf.window(999_000, 1_001_000, "check")
            if len(got) != 1 or got[0].jpeg != b"\xff\xd8 check \xff\xd9" or kf.forget("check") != 1:
                raise RuntimeError("the keyframe disk tier did not round-trip")
        finally:
            kf.close()
    say("memory v2: FTS5 search and the encrypted keyframe tier work", flush=True)


def check_memory_search(say=print, embedders=None) -> dict:
    """T307: in this image, the two embedding models load (downloaded into the HF cache when absent) and embed one memory row and one
    keyframe: the row is found by meaning (a question that shares no word with it), the frame's vector is encrypted on a temporary
    disk tier, read back by `nearest` from disk, and forgotten with the frame.
    `embedders` (tests): stand-ins for recall.TextEmbedder / ClipEmbedder. -> the numbers said."""
    import base64
    import io
    import tempfile

    from PIL import Image

    from secondlook.watch import recall
    from secondlook.watch.keyframes import KeyframeStore, load_key, vec_bytes
    from secondlook.watch.memory import MemoryStore
    text = getattr(embedders, "text", None) or recall.TextEmbedder()
    clip = getattr(embedders, "clip", None) or recall.ClipEmbedder()
    t0 = time.perf_counter()
    text.load()
    clip.load()
    out = {"load_s": round(time.perf_counter() - t0, 1)}
    buf = io.BytesIO()
    Image.new("RGB", (448, 252), (200, 30, 30)).save(buf, format="JPEG", quality=90)
    jpeg = buf.getvalue()
    with tempfile.TemporaryDirectory() as d:
        mem = MemoryStore(pathlib.Path(d) / "memory.sqlite", tick_s=0.05)
        try:
            mem.set_embedder(text)
            mem.observe_scene(session="check", text="a man drinks coffee from a mug", t_ms=1_000_000, labels=["P1"])
            got = mem.search_meaning("someone having a hot beverage") if mem.flush(30) else []
            if not got or not got[0]["text"].startswith("a man drinks") or not mem.vindex.loaded:
                raise RuntimeError("meaning search did not find the row")
            out["meaning_cosine"] = got[0]["score"]
        finally:
            mem.close()
        key = load_key({"LV_MEMORY_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()})
        kf = KeyframeStore(pathlib.Path(d) / "kf", key, ram_mb=0.0001)
        try:
            kf.add("check", 1_000_000, jpeg, [], vec_bytes(clip.embed_images([jpeg])[0]))
            kf.flush(10)
            with kf._rlock:
                kf._ram.clear()      # the vector must come from the disk tier
            q = clip.embed_texts([recall.CLIP_PROMPT.format("a red wall")])[0]
            hit = kf.nearest(q, 999_000, 1_001_000, "check", 5)
            if len(hit) != 1 or hit[0]["t_ms"] != 1_000_000 or kf.forget("check") != 1 or kf.nearest(q, 0, 2_000_000):
                raise RuntimeError("the keyframe vector did not round-trip through the disk tier")
            out["picture_cosine"] = hit[0]["score"]
        finally:
            kf.close()
    say(f"memory v2 search: text and CLIP models load and embed (load {out['load_s']} s, meaning cosine {out['meaning_cosine']}, "
        "picture round-trip ok)", flush=True)
    return out


class _CheckScorer:
    """T308: a stand-in VllmScorer for `check_verify` (no GPU in the check): the attributes `verify_requests` / `make_verifier` use;
    `_generate` records the call and answers each request's first token with yes = 0.8 / no = 0.2 when its question names "red",
    else 0.1 / 0.9."""
    long_side, logprobs, exact_yes_no = 448, 20, False
    yes_ids, no_ids = [1], [3]

    def __init__(self) -> None:
        self.calls: list[tuple[list, object]] = []
        self.missing_tokens = 0
        self.gate_stage = None

    def _chat(self, n_images: int, text: str) -> str:
        return "<image>" * n_images + text

    def _sp(self, **kw):
        return dict(kw)

    def _generate(self, reqs: list, sp) -> list:
        import math
        self.calls.append((reqs, sp))
        outs = []
        for r in reqs:
            y = 0.8 if "red" in r["prompt"] else 0.1
            lp = {1: types.SimpleNamespace(logprob=math.log(y)), 3: types.SimpleNamespace(logprob=math.log(1 - y))}
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[lp])]))
        return outs


def check_verify(say=print) -> dict:
    """T308: the verify call's shape, with a stand-in scorer (`_CheckScorer`) and the real request builder and reader: N items -> one
    generate call of N requests, each with its own images and question, one token at temperature 0 with the top `logprobs`, under
    the GPU-lock stage VERIFY_STAGE; p(yes) read as the rule checks read theirs. -> {"requests", "images", "p"}."""
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (480, 270), (200, 30, 30)).save(buf, format="JPEG", quality=90)
    jpeg = buf.getvalue()
    scorer = _CheckScorer()
    stages: list[str] = []

    class Gate:
        @contextlib.contextmanager
        def stage(self, name):
            stages.append(name)
            yield
    verify = make_verifier(types.SimpleNamespace(be=types.SimpleNamespace(sc=scorer)), Gate())
    items = [{"frames": [jpeg, jpeg], "question": "Do these pictures show a red wall? Answer yes or no."},
             {"frames": [jpeg], "question": "Does this picture show a blue car? Answer yes or no."}]
    ps = verify(items)
    reqs, sp = scorer.calls[0]
    images = [len(r["multi_modal_data"]["image"]) for r in reqs]
    if (len(scorer.calls) != 1 or len(reqs) != 2 or images != [2, 1] or not reqs[0]["prompt"].endswith(items[0]["question"])
            or sp != {"max_tokens": 1, "temperature": 0.0, "logprobs": 20} or stages != [VERIFY_STAGE]
            or [round(p, 3) for p in ps] != [0.8, 0.1] or max(max(im.size) for r in reqs for im in r["multi_modal_data"]["image"]) > 448):
        raise RuntimeError("the verify call does not have its shape")
    say(f"memory v2 verify: {len(reqs)} requests in one call ({images} images), stage {VERIFY_STAGE}, p(yes) {ps}", flush=True)
    return {"requests": len(reqs), "images": images, "p": ps}


def run_check(say=print) -> str:
    """Everything the GPU class imports and builds that needs no GPU. Raises at the first failing step; -> "check ok"."""
    step = Steps(say)
    with step("imports"):
        import_all()
    with step("FlashInfer kernels (report only: flashinfer-cubin 0.7.x is not on PyPI)"):
        try:
            check_flashinfer(say)
        except Exception as e:  # noqa: BLE001
            say(f"flashinfer kernels: not available ({type(e).__name__}: {e}); vLLM uses its fallback", flush=True)
    with step("YOLOE weights on CPU"):
        load_yoloe_cpu()
    with step("OSNet weights on CPU"):
        load_reid_cpu()
    with step(f"watch system with fake proposer and confirmer, {CHECK_FRAMES} frames"):
        check_build(say)
    with step("confirm stack module (modal_vjlm_confirm.ConfirmStack, no deployment)"):
        import_confirm_module()
    with step("in-process path: InprocConfirmer, GPU lock, fake stack and proposer"):
        check_inproc(say)
    with step("speech path: decoder and transcriber with a fake engine"):
        check_speech(say)
        check_parler()      # T210: the real Parler server and client with a fake model, on a local port; prints its own line
        check_tts()      # T208: the voice path (sentence split, WAV writer, cache) with a fake engine; prints its own line
    with step("memory v2: SQLite FTS5 search, AES-GCM keyframe store round trip"):
        check_memory_v2(say)      # T305
    with step("memory v2 search: the text and CLIP models load and embed one row and one frame"):
        check_memory_search(say)      # T307
    with step("memory v2 verify: the batched yes / no call over candidate moments (stand-in scorer)"):
        check_verify(say)      # T308
    say("check ok", flush=True)
    return "check ok"


# ------------------------------------------------------------------ T233 arm A4: engine start-up and the first-call spike
# docs/SPEED_RESEARCH_T231.md section 3 item 4. Each arm is a child process of one L40S container (`engine-arm`, below) that starts the
# service as `Live.load` does (`start_service`: the memory plan, the confirm stack with BAC-4B and V-JEPA-LM, the proposer, Whisper, the
# warm-up), with the voice off (Parler is not a vLLM engine), then sends two real-shaped requests per engine on the live code paths. vLLM's
# `LLM` class is wrapped in the child only (start seconds, nvidia-smi memory around each start, the generate seconds while measuring);
# nothing of the live defaults changes. Arms: current; warm (the measured requests sent once before measuring: one real-shaped call per
# engine with the live sampling, logprobs=20, and a prompt-embeds confirm on V-JEPA-LM); video0 (`limit_mm_per_prompt` video 0 on the
# engines that take images); kernels (`vllm download-kernels`, else `flashinfer download-kernels`, run in the container first; last,
# because it changes the container for any later arm).
ENGINE_ARMS = ("current", "warm", "video0", "kernels")
ENGINE_BENCH_GPU = "L40S"
ENGINE_ARM_TIMEOUT_S = 900                  # one arm: four engine starts (ready 200-241 s, M145-M149) and the requests
ENGINE_BENCH_TIMEOUT_S = 3600
KERNEL_COMMANDS = (("vllm", "download-kernels"), ("flashinfer", "download-kernels"))
KERNEL_TIMEOUT_S = 600
ENGINE_DIR_T233 = f"{BENCH}/runs/t233/a4"
MEASURE_MARK = "[engine_bench] measure begin"
_LOG_RX = {
    "flashinfer_disabled": re.compile(r"FlashInfer kernels are disabled"),
    "flashinfer_sampler_fallback": re.compile(r"FlashInfer[^\n]*(?:sampling|sampler)[^\n]*(?:unavailable|fall)", re.IGNORECASE),
    "jit": re.compile(r"jit_monitor"),
}
_LOG_NUM = {
    "mm_warmup_s": re.compile(r"Multi-modal warmup completed in ([\d.]+)\s*s"),
    "kv_cache_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
    "model_loading_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
}


def video_zero(limit):
    """`limit_mm_per_prompt` with video 0 for an engine that takes images (the Qwen3-VL recipe for image-only serving); others unchanged."""
    if isinstance(limit, dict) and "image" in limit:
        return {**limit, "video": 0}
    return limit


def engine_label(model: str) -> str:
    """The live engine a vLLM `model` path or id belongs to."""
    m = str(model).lower()
    if "bac4b" in m:
        return "BAC-4B"
    if "vjlm" in m or "vjepa" in m:
        return "V-JEPA-LM LM"
    if "whisper" in m:
        return "Whisper"
    if "qwen3-vl" in m:
        return "proposer"
    return f"other: {pathlib.PurePath(m).name}"


def scan_engine_log(text: str, mark: str = MEASURE_MARK, examples: int = 5) -> dict:
    """The lines of one arm's log that A4 reports: FlashInfer warnings (whole log), `jit_monitor` lines before and after the measuring
    mark (after must be 0), and the numbers vLLM logs per engine start (multimodal warm-up, KV cache, weights), in start order."""
    before, _, after = text.partition(mark)
    out: dict = {"mark_found": bool(_)}
    for k, rx in _LOG_RX.items():
        out[f"{k}_lines"] = len(rx.findall(text))
    out["jit_lines_before_mark"] = len(_LOG_RX["jit"].findall(before))
    out["jit_lines_after_mark"] = len(_LOG_RX["jit"].findall(after)) if _ else None
    out["jit_examples_after_mark"] = [ln.strip()[:300] for ln in after.splitlines() if _LOG_RX["jit"].search(ln)][:examples]
    for k, rx in _LOG_NUM.items():
        out[k] = [float(v.replace(",", "")) for v in rx.findall(text)]
    return out


def smi_memory() -> dict:
    """Device memory from nvidia-smi (no CUDA context in this process): {"used_mib", "free_mib"}; None values when it cannot run."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True, timeout=20).stdout.splitlines()[0]
        used, free = (int(x) for x in out.split(","))
        return {"used_mib": used, "free_mib": free}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {"used_mib": None, "free_mib": None}


def engine_weights(llm, kw: dict) -> dict:
    """T296: what an engine's weights are, as vLLM resolved them: the `quantization` argument given, the model config's quantization
    ("fp8" online, "compressed-tensors" / "fp8" for a checkpoint; None = unquantised) and dtype. Plain strings or None."""
    mc = getattr(getattr(getattr(llm, "llm_engine", None), "vllm_config", None), "model_config", None)
    q = getattr(mc, "quantization", None)
    dt = getattr(mc, "dtype", None)
    return {"quantization_arg": kw.get("quantization"), "quantization": None if q is None else str(q),
            "dtype": None if dt is None else str(dt)}


def wrap_llm(LLM, arm: str, rec: dict, clock=time.perf_counter, memory=smi_memory) -> None:
    """Wraps `LLM.__init__` and `LLM.generate` (the class, so every holder of the name sees it) for one A4 arm. `rec["engines"]` gets one
    entry per engine start (label, start seconds, memory before and after, the limit_mm_per_prompt used, the cache config the front end
    sees); while `rec["measuring"]` is true, each generate's seconds are appended to its engine's `calls`."""
    init, generate = LLM.__init__, LLM.generate
    rec.setdefault("engines", [])

    def __init__(self, *a, **kw):
        if arm == "video0" and "limit_mm_per_prompt" in kw:
            kw["limit_mm_per_prompt"] = video_zero(kw["limit_mm_per_prompt"])
        model = kw.get("model") or (a[0] if a else "")
        e = {"engine": engine_label(model), "model": str(model), "limit_mm_per_prompt": kw.get("limit_mm_per_prompt"),
             "gpu_memory_utilization": kw.get("gpu_memory_utilization"), "memory_before": memory(), "calls": []}
        t0 = clock()
        init(self, *a, **kw)
        e["start_s"] = round(clock() - t0, 2)
        e["memory_after"] = memory()
        cc = getattr(getattr(getattr(self, "llm_engine", None), "vllm_config", None), "cache_config", None)
        e["kv_cache_memory_bytes"] = getattr(cc, "kv_cache_memory_bytes", None)
        e["num_gpu_blocks"] = getattr(cc, "num_gpu_blocks", None)
        e |= engine_weights(self, kw)       # T296: the weight precision the engine loaded (plain strings)
        self._lv_t233 = e
        rec["engines"].append(e)

    def gen(self, *a, **kw):
        t0 = clock()
        out = generate(self, *a, **kw)
        e = getattr(self, "_lv_t233", None)
        if e is not None and rec.get("measuring"):
            e["calls"].append(round(clock() - t0, 4))
        return out

    LLM.__init__, LLM.generate = __init__, gen


def noise_window(seed: int, n: int = 8, size=(640, 360), span_s: float = 3.5) -> tuple[list, list]:
    """`n` JPEGs of noise different for each `seed` (no prefix-cache hit between two measured requests) and their times."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(seed)
    jpegs = [cv2.imencode(".jpg", rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))[1].tobytes() for _ in range(n)]
    return jpegs, [round(span_s * k / max(1, n - 1), 3) for k in range(n)]


def engine_requests(w, seed: int) -> dict:
    """One real-shaped request per engine on the live code paths -> {engine: seconds of the whole call or "FAILED: ..."}: the proposer's
    yes/no score (live window frame count), a one-person BAC-4B check under the GPU lock, a V-JEPA-LM confirm with the live question count
    (prompt embeds), and two seconds of audio through Whisper."""
    import numpy as np

    from secondlook.watch import speech
    M = import_confirm_module()
    jpegs, times = noise_window(seed, M.N_FRAMES)
    out: dict = {}

    def run(name, fn):
        t0 = time.perf_counter()
        try:
            fn()
            out[name] = round(time.perf_counter() - t0, 4)
        except Exception as e:  # noqa: BLE001 - reported per engine
            out[name] = f"FAILED: {type(e).__name__}: {e}"
    run("proposer", lambda: w.loop.be.score_yes(jpegs[:warm_image_count(w)], WARM_QUESTIONS[seed % len(WARM_QUESTIONS)]))
    stack = getattr(getattr(w, "inproc", None), "stack", None)
    if stack is not None and getattr(stack, "attrib", None) is not None:
        def bac():
            with stack.model_lock:
                stack.attrib.score(jpegs, times, M.selftest_people(1), [640, 360], "is waving")
        run("BAC-4B", bac)
    backend = getattr(w.confirm, "backend", None)
    if backend is not None and hasattr(backend, "confirm"):
        run("V-JEPA-LM LM", lambda: backend.confirm(jpegs, times, list(WARM_QUESTIONS)))
    engine = getattr(getattr(w, "stt", None), "engine", None)
    if engine is not None:
        noise = np.random.default_rng(seed).normal(0, 0.05, 2 * speech.RATE).astype(np.float32)
        run("Whisper", lambda: engine.transcribe(noise))
    return out


def engine_arm(arm: str, out_path: str, say=print) -> dict:
    """The child of one A4 arm: start the service as the live class does (voice off), then the two measured requests per engine."""
    if arm not in ENGINE_ARMS:
        raise ValueError(f"arm {arm!r}: choose from {', '.join(ENGINE_ARMS)}")
    import vllm
    rec: dict = {"arm": arm, "measuring": False}
    wrap_llm(vllm.LLM, arm, rec)
    cfg = dataclasses.replace(CFG, tts=False)
    t0 = time.perf_counter()
    w, history = start_service(cfg, os.environ, say=say)
    rec["ready_s"] = round(time.perf_counter() - t0, 1)
    try:
        if arm == "warm":
            rec["warm_requests_s"] = engine_requests(w, 100)
        say(MEASURE_MARK, flush=True)
        rec["measuring"] = True
        rec["first_request_s"] = engine_requests(w, 1)
        rec["second_request_s"] = engine_requests(w, 2)
        rec["measuring"] = False
        rec["memory_end"] = smi_memory()
        say("[engine_bench] measure end", flush=True)
    finally:
        pathlib.Path(out_path).write_text(json.dumps(rec, indent=1, default=str))
        for fn in (lambda: history.close(), lambda: w.stop(5.0), lambda: w.stt.close() if w.stt else None, lambda: close_inproc(w)):
            with contextlib.suppress(Exception):
                fn()
    return rec


def run_kernel_download(commands=KERNEL_COMMANDS, run=None) -> dict:
    """The `kernels` arm's first step: each command in turn until one exits 0 -> {"ok", "tries": [{"cmd", "rc", "seconds", "tail"}]}."""
    import subprocess
    run = run or (lambda cmd: subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=KERNEL_TIMEOUT_S))
    tries = []
    for cmd in commands:
        t0 = time.perf_counter()
        try:
            r = run(list(cmd))
            rc, text = r.returncode, (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError) as e:
            rc, text = None, f"{type(e).__name__}: {e}"
        tries.append({"cmd": " ".join(cmd), "rc": rc, "seconds": round(time.perf_counter() - t0, 1), "tail": text.strip().splitlines()[-15:]})
        if rc == 0:
            break
    return {"ok": bool(tries) and tries[-1]["rc"] == 0, "tries": tries}


def engine_summary(arms: dict) -> dict:
    """Per arm: ready seconds, per engine start seconds / multimodal warm-up / KV, first and second request, jit lines after the mark,
    FlashInfer warning count; and the first-request change of each arm against `current`."""
    out: dict = {}
    cur = arms.get("current", {}).get("child", {}).get("first_request_s", {})
    for name, a in arms.items():
        ch, log = a.get("child", {}), a.get("log", {})
        first, second = ch.get("first_request_s", {}), ch.get("second_request_s", {})
        row = {"ready_s": ch.get("ready_s"), "rc": a.get("rc"),
               "engines": [{k: e.get(k) for k in ("engine", "start_s", "kv_cache_memory_bytes", "num_gpu_blocks")}
                           | {"free_mib_after": (e.get("memory_after") or {}).get("free_mib")} for e in ch.get("engines", [])],
               "mm_warmup_s": log.get("mm_warmup_s"), "kv_cache_gib": log.get("kv_cache_gib"), "kv_cache_tokens": log.get("kv_cache_tokens"),
               "first_request_s": first, "second_request_s": second, "jit_lines_after_mark": log.get("jit_lines_after_mark"),
               "flashinfer_disabled_lines": log.get("flashinfer_disabled_lines")}
        if name != "current" and cur:
            row["first_request_minus_current_s"] = {k: round(v - cur[k], 4) for k, v in first.items()
                                                    if isinstance(v, (int, float)) and isinstance(cur.get(k), (int, float))}
        out[name] = row
    return out


def engine_bench_run(arms=ENGINE_ARMS, stamp: str = "", commit=lambda: None, say=print) -> dict:
    """The container body of A4: each arm in a child process (fresh engines, GPU memory released between arms), logs kept on the Volume."""
    import subprocess
    import sys as _sys
    bad = [a for a in arms if a not in ENGINE_ARMS]
    if bad:
        raise ValueError(f"arms {bad}: choose from {', '.join(ENGINE_ARMS)}")
    arms = sorted(arms, key=ENGINE_ARMS.index)      # `kernels` last
    out_dir = pathlib.Path(ENGINE_DIR_T233, stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict = {"arm": "A4 engine start-up and first call", "stamp": stamp, "gpu": ENGINE_BENCH_GPU, "voice": "off (LV_TTS=0)", "arms": {}}
    for arm in arms:
        a: dict = {}
        if arm == "kernels":
            a["download"] = run_kernel_download()
            say(f"[engine_bench] kernels: {a['download']}", flush=True)
        log_path, res_path = out_dir / f"{arm}.log", out_dir / f"{arm}.json"
        env = {**os.environ, "LV_TTS": "0", "LV_FACE": "0"}
        t0 = time.perf_counter()
        with log_path.open("w") as fh:
            try:
                # the parent passed require_gpu_ok; modal_vjepa_trt checks LV_MODAL_GPU_OK at import (first run: every arm rc 1)
                p = subprocess.run([_sys.executable, str(pathlib.Path(__file__).resolve()), "engine-arm", arm, str(res_path)],
                                   stdout=fh, stderr=subprocess.STDOUT, env={**env, "LV_MODAL_GPU_OK": "1"}, timeout=ENGINE_ARM_TIMEOUT_S, check=False)
                a["rc"] = p.returncode
            except subprocess.TimeoutExpired:
                a["rc"] = "timeout"
        a["wall_s"] = round(time.perf_counter() - t0, 1)
        text = log_path.read_text(errors="replace")
        a["log"] = scan_engine_log(text)
        a["child"] = json.loads(res_path.read_text()) if res_path.is_file() else {"error": "no result file", "log_tail": text.splitlines()[-30:]}
        rep["arms"][arm] = a
        say(f"[engine_bench] {arm}: rc {a['rc']}, {a['wall_s']} s, first {a['child'].get('first_request_s')}, "
            f"jit after mark {a['log']['jit_lines_after_mark']}, FlashInfer disabled lines {a['log']['flashinfer_disabled_lines']}", flush=True)
        commit()
    rep["summary"] = engine_summary(rep["arms"])
    (out_dir / "engine_bench.json").write_text(json.dumps(rep, indent=1, default=str))
    commit()
    return rep


# ------------------------------------------------------------------ T252: the held arms of the cloud start (docs/HELD_ARMS_T252.md)
# One L40S container (`held_bench`), each arm a child process (fresh engines, the GPU memory back between arms), as A4 above. A start arm
# starts the service as `Live.load` does (voice on, as live) with its switches, then: C-71, a real SAM session of SAM_MAX_PEOPLE people for
# HELD_SAM_STEPS steps under the cap the start set; and in the first arm only (`lock_probe`), C-47: SAM stepping beside BAC-4B judge calls
# for HELD_PROBE_S seconds with the model lock, then without it (same frames: the boxes of both runs are compared).
HELD_START_ARMS = {
    "start_seq": {"LV_PARALLEL_START": "0"},
    "start_par": {"LV_PARALLEL_START": "1"},
    "start_par_stack": {"LV_PARALLEL_START": "1", "LV_STACK_PARALLEL": "1"},
}
HELD_GPU = "L40S"
HELD_ARM_TIMEOUT_S = 900                    # one arm: one service start (214 s on 24 Nov) plus the probes (about 2 min)
HELD_BENCH_TIMEOUT_S = 2700                 # the container's hard limit: three arms at their timeout is 2,700 s
HELD_SAM_STEPS = 20
HELD_PROBE_S = 20.0
HELD_PROBE_PEOPLE = (1, 4)                  # T266: C-47's lock probe at 1 person and at 4 (SAM_MAX_PEOPLE)
HELD_DIR = f"{BENCH}/runs/t252"
READY_PATH = "/healthz"                     # T266: the live server's unauthenticated readiness route ({"ready": true|false})


def lock_probe_key(people: int) -> str:
    """The record key of C-47's probe at `people`: "sam_lock" at 1 (as T252 wrote it), "sam_lock_<n>p" otherwise."""
    return "sam_lock" if people == 1 else f"sam_lock_{people}p"


def held_frames(n: int, size=(640, 360), people: int = 4) -> tuple[list[bytes], dict]:
    """`n` JPEGs of grey noise with `people` bright upright boxes that move 4 px per frame, and their boxes at frame 0 ({"P1": [...]})."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(252)
    w, h = size
    seeds = {f"P{i + 1}": [40.0 + 140 * i, 60.0, 120.0 + 140 * i, 300.0] for i in range(people)}
    out = []
    for k in range(n):
        im = rng.integers(60, 120, (h, w, 3), dtype=np.uint8)
        for b in seeds.values():
            x0 = int(b[0]) + 4 * k
            im[int(b[1]):int(b[3]), x0:x0 + int(b[2] - b[0])] = (235, 235, 235)
        out.append(cv2.imencode(".jpg", im)[1].tobytes())
    return out, seeds


def box_iou(a, b) -> float:
    if a is None or b is None:
        return 1.0 if a is None and b is None else 0.0
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def pct(xs: list, q: float):
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 4) if s else None


def sam_cap_probe(stack, steps: int = HELD_SAM_STEPS, torch_mod=None) -> dict:
    """C-71: SAM_MAX_PEOPLE people stepped `steps` times in one group session after the start's cap: errors (out of memory), this
    process's allocated / reserved peak against the cap (`torch.cuda` fraction x total)."""
    torch = torch_mod or importlib.import_module("torch")
    from secondlook.watch import confirm as C
    model = stack.focus.model if stack.focus is not None else None
    if model is None:
        return {"error": "no SAM in the stack (LV_SAM=0)"}
    jpegs, seeds = held_frames(steps, people=C.SAM_MAX_PEOPLE)
    torch.cuda.reset_peak_memory_stats()
    errors, secs = [], []
    with stack.model_lock:
        g = model.open_group([640, 360])
        for k, j in enumerate(jpegs):
            t0 = time.perf_counter()
            try:
                model.step_group(g, j, seeds if k == 0 else None)
            except Exception as e:  # noqa: BLE001 - counted: an out-of-memory here is what C-71 is about
                errors.append(f"{type(e).__name__}: {str(e)[:200]}")
            torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
    del g
    total = torch.cuda.get_device_properties(0).total_memory
    return {"people": C.SAM_MAX_PEOPLE, "steps": steps, "errors": len(errors), "first_error": errors[0] if errors else None,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3), "total_gib": round(total / 2**30, 2),
            "step_s_p50": pct(secs[1:], 0.5), "step_s_p95": pct(secs[1:], 0.95)}


def sam_lock_probe(stack, seconds: float = HELD_PROBE_S, people: int = 1) -> dict:
    """C-47: for "lock" and "no_lock": a thread steps SAM (one group of `people`) on the same frame sequence as fast as it can, with or
    without the model lock around each step, while this thread sends one-person BAC-4B checks under the lock for `seconds`. -> SAM steps
    per second, the judge's seconds p50 / p95, and the box IoU of the two runs step by step (parity: the same frames, the same seeds)."""
    import threading as _th
    M = import_confirm_module()
    model = stack.focus.model
    jpegs, seeds = held_frames(64, people=people)
    wins, times = noise_window(7, M.N_FRAMES)
    out: dict = {}
    boxes: dict = {}
    for mode in ("lock", "no_lock"):
        stop, got, judge = _th.Event(), [], []

        def sam_loop(locked=mode == "lock", got=got, stop=stop):
            g = model.open_group([640, 360])
            k = 0
            while not stop.is_set():
                with stack.model_lock if locked else contextlib.nullcontext():
                    res = model.step_group(g, jpegs[k % len(jpegs)], seeds if k == 0 else None)
                got.append((time.perf_counter(), {p: (list(b) if b is not None else None) for p, (b, _s) in res.items()}))
                k += 1
        t = _th.Thread(target=sam_loop, name=f"t252-sam-{mode}", daemon=True)
        t0 = time.perf_counter()
        t.start()
        while time.perf_counter() - t0 < seconds:
            s = time.perf_counter()
            with stack.model_lock:
                stack.attrib.score(wins, times, M.selftest_people(1), [640, 360], "is waving")
            judge.append(time.perf_counter() - s)
        stop.set()
        t.join(timeout=30)
        span = time.perf_counter() - t0
        boxes[mode] = [b for _t, b in got]
        out[mode] = {"sam_steps": len(got), "sam_per_s": round(len(got) / span, 2), "judge_calls": len(judge),
                     "judge_s_p50": pct(judge, 0.5), "judge_s_p95": pct(judge, 0.95)}
    n = min(len(boxes["lock"]), len(boxes["no_lock"]), len(jpegs))
    ious = [box_iou(boxes["lock"][k].get(p), boxes["no_lock"][k].get(p)) for k in range(n) for p in seeds]
    out["parity"] = {"steps_compared": n, "box_iou_min": round(min(ious), 4) if ious else None,
                     "box_iou_mean": round(sum(ious) / len(ious), 4) if ious else None}
    return out


def held_arm(arm: str, out_path: str, lock_probe: bool = False, say=print) -> dict:
    """The child of one T252 start arm: the service as `Live.load` starts it (its switches are in the environment), then the probes."""
    if arm not in HELD_START_ARMS:
        raise ValueError(f"arm {arm!r}: choose from {', '.join(HELD_START_ARMS)}")
    import vllm
    lines: list[str] = []

    def keep(*a, **kw):
        lines.append(" ".join(str(x) for x in a))
        say(*a, **kw)
    rec: dict = {"arm": arm, "env": HELD_START_ARMS[arm], "measuring": False}
    wrap_llm(vllm.LLM, "current", rec)
    t0 = time.perf_counter()
    w, history = start_service(CFG, os.environ, say=keep)
    rec["ready_s"] = round(time.perf_counter() - t0, 1)
    try:
        rec["no_cache_blocks_lines"] = sum("No available memory for the cache blocks" in ln for ln in lines)
        rec["fixed_kv_lines"] = sum("fixed KV cache" in ln for ln in lines)
        rec["cap_line"] = next((ln for ln in lines if "main process allocator capped at" in ln), None)
        rec["together_line"] = next((ln for ln in lines if "started together in" in ln), None)
        rec["ready_line"] = next((ln for ln in lines if "[lv-live] ready:" in ln), None)
        stack = getattr(getattr(w, "inproc", None), "stack", None)
        rec["sam_cap"] = sam_cap_probe(stack) if stack is not None else {"error": "no in-process stack"}
        if lock_probe and stack is not None:
            for n in HELD_PROBE_PEOPLE:      # T266: C-47 at 1 person (M164) and at 4 (the adoption rule's open case)
                rec[lock_probe_key(n)] = sam_lock_probe(stack, people=n)
        rec["memory_end"] = smi_memory()
    finally:
        pathlib.Path(out_path).write_text(json.dumps(rec, indent=1, default=str))
        for fn in (lambda: history.close(), lambda: w.stop(5.0), lambda: w.stt.close() if w.stt else None, lambda: close_inproc(w)):
            with contextlib.suppress(Exception):
                fn()
    return rec


def held_bench_run(arms=tuple(HELD_START_ARMS), stamp: str = "", commit=lambda: None, say=print) -> dict:
    """The container body of T252's start arms: each arm in a child process with its switches; the first arm also runs the C-47 probe."""
    import subprocess
    import sys as _sys
    bad = [a for a in arms if a not in HELD_START_ARMS]
    if bad:
        raise ValueError(f"arms {bad}: choose from {', '.join(HELD_START_ARMS)}")
    out_dir = pathlib.Path(HELD_DIR, stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict = {"ticket": "T252", "stamp": stamp, "gpu": HELD_GPU, "arms": {}}
    for i, arm in enumerate(arms):
        log_path, res_path = out_dir / f"{arm}.log", out_dir / f"{arm}.json"
        env = {**os.environ, **HELD_START_ARMS[arm], "LV_MODAL_GPU_OK": "1"}
        a: dict = {}
        t0 = time.perf_counter()
        with log_path.open("w") as fh:
            try:
                p = subprocess.run([_sys.executable, str(pathlib.Path(__file__).resolve()), "held-arm", arm, str(res_path),
                                    "1" if i == 0 else "0"], stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=HELD_ARM_TIMEOUT_S,
                                   check=False)
                a["rc"] = p.returncode
            except subprocess.TimeoutExpired:
                a["rc"] = "timeout"
        a["wall_s"] = round(time.perf_counter() - t0, 1)
        text = log_path.read_text(errors="replace")
        a["child"] = json.loads(res_path.read_text()) if res_path.is_file() else {"error": "no result file", "log_tail": text.splitlines()[-30:]}
        rep["arms"][arm] = a
        say(f"[held_bench] {arm}: rc {a['rc']}, {a['wall_s']} s, ready {a['child'].get('ready_s')}", flush=True)
        commit()
    (out_dir / "held_bench.json").write_text(json.dumps(rep, indent=1, default=str))
    commit()
    return rep


def timed_start_run(url: str, scale, stop, name: str, timeout_s: float = HELD_ARM_TIMEOUT_S, get=None, clock=time.monotonic,
                    sleep=time.sleep) -> dict:
    """T252 (the memory snapshot, C-74): one cold start of the deployed live app timed from the client: `scale(1)` (min_containers=1),
    then GET `<url>/healthz` (READY_PATH, no key: /cam answers the sign-in page with 401) every 2 s until it answers 200 with
    {"ready": true} (once `Live.load` has finished), then `stop()`. `get(url) -> (status, ready)`."""
    import urllib.request

    def fetch(u):
        with urllib.request.urlopen(u, timeout=30) as r:      # the app's own https address
            return r.status, json.loads(r.read(256) or b"{}").get("ready") is True
    get = get or fetch
    t0 = clock()
    scale(1)
    status, ready, tries = None, False, 0
    try:
        while clock() - t0 < timeout_s:
            tries += 1
            try:
                status, ready = get(url.rstrip("/") + READY_PATH)
            except Exception as e:  # noqa: BLE001 - not up yet
                status, ready = f"{type(e).__name__}", False
            if status == 200 and ready:
                break
            sleep(2.0)
    finally:
        stop()
    up = status == 200 and ready
    return {"name": name, "ready": up, "start_to_ready_s": round(clock() - t0, 1) if up else None, "tries": tries, "last_status": status}


# ------------------------------------------------------------------ T233 arm A5: YOLOE-26s-seg on a TensorRT FP16 engine
# docs/SPEED_RESEARCH_T231.md section 3 item 5. The tracker's call (`track.PersonTracker.update`: model.track, conf 0.25, fp16, ByteTrack,
# persist within a clip) on frames shaped as the live buffer holds them (`ingest.to_jpeg`: long side 448, JPEG q90, decoded as the tracker
# decodes), PyTorch against an engine exported after `set_classes(PROMPTS)` (classes are baked in at export). The engine is built on the
# L40S and kept on the Volume (/models/yoloe_trt/l40s/); engines are tied to one GPU model and TensorRT version.
YOLO_GPU = "L40S"
YOLO_CLIPS, YOLO_FRAMES_PER_CLIP = 5, 60          # 300 frames of the first 5 dev clips
YOLO_WARMUP = 5                                    # frames per arm and clip dropped from the timings
YOLO_IMGSZ = 640                                   # ultralytics' default predict size, what the live track() call uses
YOLO_IOU_GATE, YOLO_COUNT_SHARE = 0.95, 0.99       # parity: matched-box mean IoU and the share of frames with the same person count
YOLO_TIMEOUT_S = 1800
YOLO_ENGINE_DIR = f"{BENCH}/models/yoloe_trt/l40s"
YOLO_DIR_T233 = f"{BENCH}/runs/t233/a5"
DEV_PLAN_T233 = "/ava/plans/dev.json"
EXPORT_FP16 = ({"quantize": 16}, {"half": True})   # tried in order: 8.4.215's track() takes quantize=16 (track.py); export may want half


def box_iou_xyxy(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(a: list, b: list) -> list[float]:
    """Greedy one-to-one matching of two box lists by IoU (highest first, IoU > 0) -> the IoUs of the matched pairs."""
    pairs = sorted(((box_iou_xyxy(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v <= 0:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append(v)
    return out


def yolo_parity(ref: list, new: list, iou_gate: float = YOLO_IOU_GATE, count_share: float = YOLO_COUNT_SHARE) -> dict:
    """ref / new: the person boxes per frame of the two arms (same frames). -> mean IoU of the matched boxes, share of frames with the same
    number of people, the worst frame, and the gate (mean IoU >= iou_gate AND same count on >= count_share of the frames)."""
    if len(ref) != len(new):
        raise ValueError("the two arms have different frame counts")
    ious, same, worst = [], 0, (1.0, None)
    for k, (a, b) in enumerate(zip(ref, new, strict=True)):
        m = match_boxes(a, b)
        ious += m
        same += len(a) == len(b)
        lo = min(m) if m else (1.0 if not a and not b else 0.0)
        if lo < worst[0]:
            worst = (lo, k)
    mean = sum(ious) / len(ious) if ious else None
    share = same / len(ref) if ref else None
    return {"frames": len(ref), "matched_boxes": len(ious), "mean_iou": mean, "same_count_share": share,
            "worst_frame_iou": worst[0], "worst_frame": worst[1], "iou_gate": iou_gate, "count_share_gate": count_share,
            "pass": mean is not None and share is not None and mean >= iou_gate and share >= count_share}


def split_times(wall_ms: float, speed: dict) -> dict:
    """One track() call: ultralytics' `speed` (preprocess, inference, postprocess ms) and the rest of the call (ByteTrack and the result
    handling) = wall - their sum."""
    pre, inf, post = (float(speed.get(k) or 0.0) for k in ("preprocess", "inference", "postprocess"))
    return {"wall_ms": wall_ms, "preprocess_ms": pre, "model_ms": inf, "postprocess_ms": post, "tracker_rest_ms": max(0.0, wall_ms - pre - inf - post)}


def time_stats(rows: list, keys=("wall_ms", "preprocess_ms", "model_ms", "postprocess_ms", "tracker_rest_ms")) -> dict:
    return {k: {"n": len(rows), "p50": A.percentile([r[k] for r in rows], 50), "p95": A.percentile([r[k] for r in rows], 95)} for k in keys}


def live_frames(plan_path: str, clips_dir: str, n_clips: int = YOLO_CLIPS, per_clip: int = YOLO_FRAMES_PER_CLIP) -> dict:
    """{clip: [BGR frames]}: `per_clip` frames evenly over each of the first `n_clips` dev clips, through ingest.to_jpeg (448 px, q90)
    and the tracker's decode, as the live buffer gives them to the tracker."""
    from secondlook.watch import ingest as I
    from secondlook.watch import track as T
    segs = json.loads(pathlib.Path(plan_path).read_text())["segments"][:n_clips]
    out = {}
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        rgb, _ = A._frames(f"{clips_dir}/{name}.mp4")
        idx = sorted({round(i * (len(rgb) - 1) / max(1, per_clip - 1)) for i in range(per_clip)}) if rgb else []
        out[name] = [T.decode_jpeg(I.to_jpeg(rgb[i])) for i in idx]
    return out


def track_clips(model, clips: dict, kw: dict) -> tuple[dict, list]:
    """The tracker's call over each clip (persist after the first frame of a clip) -> ({clip: [person boxes per frame]}, timing rows
    without each clip's first YOLO_WARMUP frames)."""
    from secondlook.watch import track as T
    boxes, times = {}, []
    for name, frames in clips.items():
        boxes[name] = []
        for k, fr in enumerate(frames):
            t0 = time.perf_counter()
            r = model.track(fr, conf=T.CONF, verbose=False, device=0, persist=k > 0, tracker="bytetrack.yaml", **kw)[0]
            xyxy = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None and len(r.boxes) else []
            wall = (time.perf_counter() - t0) * 1000.0
            boxes[name].append([[float(v) for v in b] for b in xyxy])
            if k >= YOLO_WARMUP:
                times.append(split_times(wall, getattr(r, "speed", {}) or {}))
    return boxes, times


def export_engine(model, out_dir: str, rebuild: bool = False, say=print, meta: dict | None = None) -> dict:
    """The FP16 TensorRT engine of the YOLOE model whose classes are set, exported on this GPU and copied to `out_dir` (reused when it is
    there and `rebuild` is off). -> {"path", "built", "fp16_arg", "export_s", "errors"}. T234: with `meta` (track.engine_meta of this GPU)
    `<engine>.json` is written next to a new engine, and a kept engine is reused only when its `.json` says the same."""
    import shutil
    dst = pathlib.Path(out_dir) / YOLO_ENGINE_NAME
    if dst.is_file() and not rebuild and (meta is None or _engine_meta_matches(dst, meta)):
        return {"path": str(dst), "built": False, "fp16_arg": None, "export_s": None, "errors": []}
    errors = []
    for fp16 in EXPORT_FP16:
        t0 = time.perf_counter()
        try:
            made = model.export(format="engine", imgsz=YOLO_IMGSZ, device=0, **fp16)
        except Exception as e:  # noqa: BLE001 - the next spelling of FP16 is tried
            errors.append(f"{fp16}: {type(e).__name__}: {e}")
            say(f"[yolo_bench] export {fp16} failed: {type(e).__name__}: {e}\n" + "".join(__import__("traceback").format_exc().splitlines(True)[-12:]), flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(made), dst)
        if meta is not None:
            from secondlook.watch import track as T
            T.write_engine_meta(dst, meta)
        return {"path": str(dst), "built": True, "fp16_arg": fp16, "export_s": round(time.perf_counter() - t0, 1), "errors": errors}
    raise RuntimeError("TensorRT export failed: " + " | ".join(errors))


def _engine_meta_matches(engine: pathlib.Path, meta: dict) -> bool:
    from secondlook.watch import track as T
    return T.engine_problem(engine, meta["gpu"], meta["prompts"]) is None


def yolo_engine_run(engine_path: str, rebuild: bool = False, commit=lambda: None, say=print) -> dict:
    """T234 container body of `yolo_engine` (bench image: ModelOpt): the tracker's model with its prompts set (as PersonTracker), exported
    to `engine_path` with its `.json` (this GPU's name, the prompts, the size); a matching engine is kept unless `rebuild`."""
    import torch
    from ultralytics import YOLOE

    from secondlook.watch import track as T
    T._local_assets()
    model = YOLOE(str(T.WEIGHTS))
    model.set_classes(T.PROMPTS, model.get_text_pe(T.PROMPTS))
    meta = T.engine_meta(torch.cuda.get_device_name(0), T.PROMPTS, YOLO_IMGSZ)
    rep = export_engine(model, str(pathlib.Path(engine_path).parent), rebuild, say, meta)
    commit()
    rep["meta"] = meta
    say(f"[yolo_engine] {'built' if rep['built'] else 'kept'} {rep['path']} ({meta['gpu']}, prompts {meta['prompts']})", flush=True)
    return rep


def yolo_bench_run(stamp: str = "", rebuild: bool = False, commit=lambda: None, say=print) -> dict:
    """A5 container body: PyTorch YOLOE (the live tracker's settings) against its FP16 engine on 300 live-shaped frames of 5 dev clips."""
    from ultralytics import YOLO, YOLOE

    from secondlook.watch import track as T
    T._local_assets()
    out_dir = pathlib.Path(YOLO_DIR_T233, stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = live_frames(f"{BENCH}{DEV_PLAN_T233}", f"{BENCH}/ava/clips")
    rep: dict = {"arm": "A5 YOLOE on TensorRT FP16", "stamp": stamp, "gpu": YOLO_GPU, "frames": sum(len(v) for v in clips.values()),
                 "clips": list(clips), "imgsz": YOLO_IMGSZ, "warmup_frames_per_clip": YOLO_WARMUP, "memory_before": smi_memory()}
    torch_model = YOLOE(str(T.WEIGHTS))
    torch_model.set_classes(T.PROMPTS, torch_model.get_text_pe(T.PROMPTS))
    ref, t_ref = track_clips(torch_model, clips, {"quantize": 16})      # = PersonTracker.update
    rep["pytorch"] = time_stats(t_ref)
    import torch
    rep["export"] = export_engine(torch_model, YOLO_ENGINE_DIR, rebuild, say,
                                  T.engine_meta(torch.cuda.get_device_name(0), T.PROMPTS, YOLO_IMGSZ))      # T234: with its .json
    commit()
    eng = YOLO(rep["export"]["path"], task="segment")
    new, t_new = track_clips(eng, clips, {})
    rep["engine"] = time_stats(t_new)
    rep["memory_after"] = smi_memory()
    rep["parity"] = yolo_parity([f for name in clips for f in ref[name]], [f for name in clips for f in new[name]])
    rep["faster_model"] = rep["engine"]["model_ms"]["p50"] < rep["pytorch"]["model_ms"]["p50"] and \
        rep["engine"]["model_ms"]["p95"] < rep["pytorch"]["model_ms"]["p95"]
    rep["faster_call"] = rep["engine"]["wall_ms"]["p50"] < rep["pytorch"]["wall_ms"]["p50"] and \
        rep["engine"]["wall_ms"]["p95"] < rep["pytorch"]["wall_ms"]["p95"]
    rep["adopt"] = bool(rep["parity"]["pass"] and rep["faster_call"])
    (out_dir / "yolo_bench.json").write_text(json.dumps(rep, indent=1, default=str))
    commit()
    return rep


# ------------------------------------------------------------------ T268 (I3, C6): CUDA stream priorities in the main process
# docs/ARCH_V2_T264.md section (e) item I3. One L40S container with the live image: the tracker (YOLOE TensorRT engine of the Volume),
# SAM 3 (`Sam3Stepper` as the in-process stack builds it) and the V-JEPA-LM TensorRT encoder, each in its own thread as live: the tracker at
# the live rate on dev-clip frames, SAM stepping one group of `people` as fast as it can, the encoder one window per 1/STREAM_ENC_HZ s. Each
# arm runs STREAM_ARM_S seconds with the streams off (every model on the default stream, today's code) or on (track.make_stream: encoder >
# tracker > SAM). Per stage p50 / p95 (ms), SAM steps/s, CPU seconds per thread (time.thread_time) and per tracker step (the CPU-or-GPU split
# of M159's tracker p95), and the outputs of each step (boxes; SAM mask digests; the encoder output's sum) for the parity of on against off.
STREAM_GPU = "L40S"
STREAM_PEOPLE = (1, 4)
STREAM_MODES = ("off", "on")
STREAM_ARM_S = 30.0
STREAM_WARM_S = 5.0                 # one unrecorded run first (engines, allocator, cuDNN picks)
STREAM_TRACK_HZ = 16.0              # = LIVE_ARGV --track-rate
STREAM_ENC_HZ = 1.0                 # a window per second: the 2 s pre-encode step plus the confirms (NOT MEASURED live; a load, not a model)
STREAM_TRACK_FRAMES = (2, 60)       # dev clips x frames per clip (live_frames), cycled
STREAM_SAM_FRAMES = 64              # held_frames, cycled
STREAM_SAM_SLACK = 0.05             # T231 section 3 rule: SAM steps/s may fall by at most this share
STREAM_TIMEOUT_S = 1500
STREAM_DIR = f"{BENCH}/runs/t268"
STREAM_FORGET_S = 7.5               # = LIVE_ARGV --track-forget-s


def stream_arm_key(people: int, mode: str) -> str:
    return f"{people}p_{mode}"


def stream_bench_arms(people=STREAM_PEOPLE, modes=STREAM_MODES) -> list[dict]:
    """The arms in run order: per people count, priorities off then on."""
    bad = [m for m in modes if m not in STREAM_MODES]
    if bad or not people or any(int(n) < 1 for n in people):
        raise ValueError(f"stream_bench: people {list(people)} (each >= 1), modes {list(modes)} (from {', '.join(STREAM_MODES)})")
    return [{"key": stream_arm_key(int(n), m), "people": int(n), "prio": m == "on"} for n in people for m in modes]


def parse_people(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(text).split(",") if x.strip())


def stream_bench_plan(people=STREAM_PEOPLE, seconds: float = STREAM_ARM_S, stamp: str = "") -> dict:
    """What `stream_bench --dry-run` prints: the arms and the loads, nothing started."""
    return {"dry_run": True, "ticket": "T268", "gpu": STREAM_GPU, "arms": stream_bench_arms(people), "seconds_per_arm": seconds,
            "warm_s": STREAM_WARM_S, "timeout_s": STREAM_TIMEOUT_S,
            "load": {"tracker": f"YOLOE TensorRT engine at {STREAM_TRACK_HZ:g}/s on {STREAM_TRACK_FRAMES[0]}x{STREAM_TRACK_FRAMES[1]} dev-clip frames",
                     "sam": f"Sam3Stepper.step_group, one group of `people`, back to back on {STREAM_SAM_FRAMES} synthetic frames",
                     "encoder": f"V-JEPA-LM TensorRT encoder (encode_video), {STREAM_ENC_HZ:g} window/s"},
            "priorities": "encoder > tracker > sam (secondlook.watch.track.stream_priority)",
            "adoption": {"tracker": "p50 and p95 lower with priorities on", "sam": f"steps/s not lower by more than {STREAM_SAM_SLACK:.0%}",
                         "encoder": "p50 and p95 not higher", "parity": "tracker boxes IoU 1.0, SAM boxes IoU 1.0 and masks identical, encoder output equal"},
            "results": f"Volume {BENCH_VOLUME}: /runs/t268/{stamp or '<stamp>'}/stream_bench.json; logs/t268/gpu/stream_bench.json"}


def ms_stats(secs: list) -> dict:
    ms = [s * 1000.0 for s in secs]
    return {"n": len(ms), "p50": A.percentile(ms, 50), "p95": A.percentile(ms, 95)}


def tracker_parity(ref: list, new: list) -> dict:
    """Per step (the same frame index in both arms) the matched-box IoUs of the two arms' boxes; identical = same counts and IoU 1.0."""
    n = min(len(ref), len(new))
    ious, same = [], 0
    for a, b in zip(ref[:n], new[:n], strict=True):
        m = match_boxes(a, b)
        same += len(a) == len(b)
        ious += m
    lo = min(ious) if ious else None
    return {"steps_compared": n, "boxes": len(ious), "iou_min": lo, "same_count_steps": same,
            "identical": n > 0 and same == n and (lo is None or lo >= 1.0 - 1e-9)}


def sam_parity(ref: list, new: list) -> dict:
    """ref / new: per step ({person: box or None}, mask digest). Identical = every box IoU 1.0 and every mask digest equal."""
    n = min(len(ref), len(new))
    ious = [box_iou(a[0].get(p), b[0].get(p)) for a, b in zip(ref[:n], new[:n], strict=True) for p in set(a[0]) | set(b[0])]
    masks = sum(a[1] == b[1] for a, b in zip(ref[:n], new[:n], strict=True))
    lo = min(ious) if ious else None
    return {"steps_compared": n, "box_iou_min": lo, "masks_same_steps": masks,
            "identical": n > 0 and masks == n and (lo is None or lo >= 1.0 - 1e-9)}


def stream_verdict(arms: dict, people=STREAM_PEOPLE, slack: float = STREAM_SAM_SLACK) -> dict:
    """T231 section 3 rule, fixed before the GPU run: per people count, with priorities on against off: tracker p50 AND p95 lower; SAM
    steps/s not lower by more than `slack`; encoder p50 and p95 not higher; outputs identical. Adopt = all of them at every people count."""
    out: dict = {}
    for n in people:
        off, on = arms.get(stream_arm_key(n, "off")), arms.get(stream_arm_key(n, "on"))
        if not off or not on or off.get("error") or on.get("error"):
            out[f"{n}p"] = {"pass": False, "why": "an arm is missing or failed"}
            continue
        t_off, t_on = off["tracker"]["step_ms"], on["tracker"]["step_ms"]
        e_off, e_on = off["encoder"]["ms"], on["encoder"]["ms"]
        checks = {
            "tracker_faster": all(t_on[k] is not None and t_off[k] is not None and t_on[k] < t_off[k] for k in ("p50", "p95")),
            "sam_rate_kept": on["sam"]["steps_per_s"] >= (1.0 - slack) * off["sam"]["steps_per_s"],
            "encoder_not_slower": all(e_on[k] is not None and e_off[k] is not None and e_on[k] <= e_off[k] for k in ("p50", "p95")),
            "outputs_identical": bool(on.get("parity", {}).get("identical")),
        }
        out[f"{n}p"] = {**checks, "pass": all(checks.values())}
    out["adopt"] = bool(people) and all(out.get(f"{n}p", {}).get("pass") for n in people)
    return out


def mask_digest(masks) -> str | None:
    import hashlib

    import numpy as np
    return None if masks is None else hashlib.sha1(np.packbits(np.asarray(masks, dtype=bool)).tobytes() + str(masks.shape).encode()).hexdigest()


def stream_models(say=print) -> dict:
    """The three per-frame models of the main process, loaded as live loads them (the in-process stack's choices from the environment)."""
    import torch

    from secondlook.eval import vlmprobe as vp
    from secondlook.watch import track as T
    M = import_confirm_module()
    t0 = time.perf_counter()
    tracker = T.PersonTracker(forget_s=STREAM_FORGET_S, env={T.ENGINE_ENV: yolo_engine_path(CFG)}, say=say)
    model, _sec = vp.load_vjlm(M.MODEL_ID, "cuda", precision="bf16")
    enc, info = M.start_trt_encoder(model, M._trt(), log=lambda line: say(line, flush=True))
    sam = M.Sam3Stepper()
    torch.cuda.synchronize()
    return {"tracker": tracker, "vjlm": model, "encoder": enc, "sam": sam, "M": M, "load_s": round(time.perf_counter() - t0, 1),
            "tracker_backend": tracker.backend, "encoder_engine": info.get("engine"), "sam_enc": sam.enc, "sam_prep": sam.prep}


def set_streams(models: dict, prio: bool, torch_mod=None) -> dict:
    """Each model's stream for one arm: new streams at their priorities (on) or None (off). -> {role: priority or None}."""
    from secondlook.watch import track as T
    out = {}
    for role, obj in (("tracker", models["tracker"]), ("sam", models["sam"]), ("encoder", models["encoder"])):
        obj.stream = T.make_stream(role, prio, torch_mod)
        out[role] = None if obj.stream is None else obj.stream.priority
    return out


def stream_arm(models: dict, frames: list, people: int, prio: bool, seconds: float, record: bool = True) -> dict:
    """One arm: the three loads in their own threads for `seconds`; -> per-stage times, CPU seconds per thread, outputs per step."""
    import torch
    M = models["M"]
    tracker, sam, model, enc = models["tracker"], models["sam"], models["vjlm"], models["encoder"]
    prios = set_streams(models, prio)
    tracker.first = True                 # a fresh ByteTrack state per arm: the same frames give the same ids in both arms
    tracker.recent.clear()
    jpegs, seeds = held_frames(STREAM_SAM_FRAMES, people=people)
    _, ft = M.select_indices(M.NUM_FRAMES, M.SPAN_S)
    g0 = torch.Generator(device="cuda").manual_seed(0)
    video = torch.randn(3, M.NUM_FRAMES, M.IMAGE_SIZE, M.IMAGE_SIZE, device="cuda", generator=g0)
    torch.cuda.synchronize()
    stop, errors = threading.Event(), []
    res: dict = {"tracker": {"step": [], "cpu": [], "boxes": []}, "sam": {"step": [], "out": []}, "encoder": {"step": [], "sums": []},
                 "threads": {}}

    def worker(name, body):
        def run():
            c0, w0 = time.thread_time(), time.perf_counter()
            try:
                body()
            except Exception as e:  # noqa: BLE001 - recorded: an arm that fails is reported, the others still run
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
                stop.set()
            res["threads"][name] = {"cpu_s": round(time.thread_time() - c0, 3), "wall_s": round(time.perf_counter() - w0, 3)}
        return threading.Thread(target=run, name=f"t268-{name}", daemon=True)

    def track_body():
        period, k, nxt = 1.0 / STREAM_TRACK_HZ, 0, time.perf_counter()
        while not stop.is_set():
            c, s = time.thread_time(), time.perf_counter()
            out = tracker.update(s, frames[k % len(frames)])
            res["tracker"]["step"].append(time.perf_counter() - s)
            res["tracker"]["cpu"].append(time.thread_time() - c)
            res["tracker"]["boxes"].append([o["box"] for o in out])
            k += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def sam_body():
        grp, k = sam.open_group([640, 360]), 0
        while not stop.is_set():
            s = time.perf_counter()
            r = sam.step_group(grp, jpegs[k % len(jpegs)], seeds if k == 0 else None)
            res["sam"]["step"].append(time.perf_counter() - s)
            res["sam"]["out"].append(({p: (list(b) if b is not None else None) for p, (b, _sc) in r.items()}, mask_digest(sam.masks)))
            k += 1

    def enc_body():
        period, nxt = 1.0 / STREAM_ENC_HZ, time.perf_counter()
        while not stop.is_set():
            s = time.perf_counter()
            with torch.no_grad():
                model.encode_video(video, ft)
            torch.cuda.current_stream().synchronize()      # this thread's stream only (the others keep running)
            res["encoder"]["step"].append(time.perf_counter() - s)
            res["encoder"]["sums"].append(float(enc.last.float().sum()) if enc.last is not None else None)
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    threads = [worker("tracker", track_body), worker("sam", sam_body), worker("encoder", enc_body)]
    p0, w0 = os.times(), time.perf_counter()
    for t in threads:
        t.start()
    stop.wait(seconds)
    stop.set()
    for t in threads:
        t.join(timeout=60)
    span, p1 = time.perf_counter() - w0, os.times()
    torch.cuda.synchronize()
    if not record:
        return {"errors": errors}
    tr, sm, en = res["tracker"], res["sam"], res["encoder"]
    return {"people": people, "prio": prio, "priorities": prios, "seconds": round(span, 2), "errors": errors,
            "error": errors[0] if errors else None,
            "tracker": {"steps": len(tr["step"]), "step_ms": ms_stats(tr["step"]), "cpu_ms": ms_stats(tr["cpu"]),
                        "per_s": round(len(tr["step"]) / span, 2)},
            "sam": {"steps": len(sm["step"]), "step_ms": ms_stats(sm["step"]), "steps_per_s": round(len(sm["step"]) / span, 2)},
            "encoder": {"calls": len(en["step"]), "ms": ms_stats(en["step"]), "sums": sorted({x for x in en["sums"] if x is not None})[:4]},
            "threads": res["threads"],
            "process_cpu_s": round((p1.user - p0.user) + (p1.system - p0.system), 2), "cgroup_cpus": cgroup_cpus(),
            "_outputs": {"tracker": tr["boxes"], "sam": sm["out"], "encoder": en["sums"]}}


def stream_bench_run(people=STREAM_PEOPLE, seconds: float = STREAM_ARM_S, stamp: str = "", commit=lambda: None, say=print) -> dict:
    """The container body of `stream_bench`: the models once, one warm-up run, then the arms; parity of each "on" arm against its "off"."""
    arms = stream_bench_arms(people)
    out_dir = pathlib.Path(STREAM_DIR, stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict = {"ticket": "T268", "stamp": stamp, "gpu": STREAM_GPU, "seconds_per_arm": seconds, "memory_before": smi_memory(), "arms": {}}
    models = stream_models(say)
    rep["models"] = {k: models[k] for k in ("load_s", "tracker_backend", "encoder_engine", "sam_enc", "sam_prep")}
    n_clips, per_clip = STREAM_TRACK_FRAMES
    try:
        clips = live_frames(f"{BENCH}{DEV_PLAN_T233}", f"{BENCH}/ava/clips", n_clips, per_clip)
        frames = [f for v in clips.values() for f in v]
        rep["tracker_frames"] = {"source": "dev clips", "clips": list(clips), "frames": len(frames)}
    except Exception as e:  # noqa: BLE001 - the load still runs on the synthetic frames (no people: parity is then trivial; reported)
        from secondlook.watch import track as T
        frames = [T.decode_jpeg(j) for j in held_frames(STREAM_SAM_FRAMES, people=4)[0]]
        rep["tracker_frames"] = {"source": f"synthetic ({type(e).__name__}: {e})", "frames": len(frames)}
    stream_arm(models, frames, max(people), False, STREAM_WARM_S, record=False)
    outputs: dict = {}
    for a in arms:
        say(f"[stream_bench] {a['key']}: {seconds:g} s", flush=True)
        r = stream_arm(models, frames, a["people"], a["prio"], seconds)
        outputs[a["key"]] = r.pop("_outputs")
        rep["arms"][a["key"]] = r
        say(f"[stream_bench] {a['key']}: tracker p50/p95 {r['tracker']['step_ms']['p50']}/{r['tracker']['step_ms']['p95']} ms, "
            f"SAM {r['sam']['steps_per_s']}/s, encoder p50/p95 {r['encoder']['ms']['p50']}/{r['encoder']['ms']['p95']} ms", flush=True)
    for n in people:
        on, off = stream_arm_key(n, "on"), stream_arm_key(n, "off")
        if on in outputs and off in outputs:
            enc_on, enc_off = {x for x in outputs[on]["encoder"] if x is not None}, {x for x in outputs[off]["encoder"] if x is not None}
            par = {"tracker": tracker_parity(outputs[off]["tracker"], outputs[on]["tracker"]),
                   "sam": sam_parity(outputs[off]["sam"], outputs[on]["sam"]),
                   "encoder": {"distinct_sums": sorted(enc_on | enc_off)[:4], "identical": len(enc_on | enc_off) == 1}}
            par["identical"] = all(par[k]["identical"] for k in ("tracker", "sam", "encoder"))
            rep["arms"][on]["parity"] = par
    rep["verdict"] = stream_verdict(rep["arms"], people)
    rep["memory_after"] = smi_memory()
    (out_dir / "stream_bench.json").write_text(json.dumps(rep, indent=1, default=str))
    commit()
    return rep


# ------------------------------------------------------------------ Modal wiring

CFG = config_from_env(os.environ)

if modal is not None:
    app = modal.App(CFG.app)
    # `inproc`: the confirm service's Volume holds the weights (HF cache /vol/hf, the BAC-4B and V-JEPA-LM checkpoints, the TensorRT
    # engines, the compile caches) and takes the place of lv-hf-cache; `remote` as before.
    hf_vol = modal.Volume.from_name(BENCH_VOLUME if CFG.inproc else A.HF_VOLUME, create_if_missing=True)
    hf_mount = BENCH if CFG.inproc else HF
    data_vol = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
    _env = container_env(CFG) | {"LV_FACE": os.environ.get("LV_FACE", "1")}      # T229: face memory on by default (23 Nov); LV_FACE=0 at deploy turns it off
    _env |= deploy_environment(os.environ)      # T302: the target environment of the deploy (none: nothing added, the image is unchanged)

    def _with_scripts(img, names):
        for name in names:
            img = img.add_local_file(str(ROOT / "scripts" / name), f"{CODE}/scripts/{name}")
        return img

    def _with_code(img):
        img = _with_scripts(img, SCRIPT_FILES)
        for rel in () if WEIGHTS_FROM_VOLUME else WEIGHTS:      # T245 (C-73): LV_WEIGHTS_VOLUME=1: read from the Volume (link_weights)
            img = img.add_local_file(str(ROOT / rel), f"{CODE}/{rel}")
        for d in ("src", "configs", "assets"):
            img = img.add_local_dir(str(ROOT / d), f"{CODE}/{d}", ignore=["**/__pycache__/**", "**/*.pyc"])
        return img

    # The vLLM pins of modal_bac_vllm (vLLM brings its own torch) and what the watch code imports (IMAGE_PIP; `check` compares
    # them with CHECK_IMPORTS). ultralytics, torchreid and CLIP go in without their dependencies (as on the laptop): their
    # opencv-python would sit next to opencv-python-headless, and torchreid's import chain needs gdown (reid.py loads only its
    # osnet_ain.py).
    _base_image = (modal.Image.debian_slim(python_version="3.12")
                        .apt_install("espeak-ng",      # T208: misaki's fallback G2P for words the dictionary lacks
                                     "git", "gcc")      # T210: parler-tts is installed from git; triton (torch.compile) builds a small C helper
                        .pip_install(*IMAGE_PIP, *(IMAGE_PIP_INPROC if CFG.inproc else ()))
                        .pip_install(*IMAGE_PIP_NODEPS, extra_options="--no-deps")
                        .run_commands(*kokoro_build_commands())      # T208: the weights and misaki's spaCy model, once, at the image build
                        .run_commands(*parler_build_commands(), secrets=[modal.Secret.from_name(SECRET_HF)])      # T210: /opt/parler venv + weights (gated repo)
                        .workdir(CODE).env(_env))
    _image = _with_code(_base_image)
    # The CPU functions load this file too (top-level imports of modal_attrib and modal_bac_vllm).
    _cpu_image = _with_scripts(modal.Image.debian_slim(python_version="3.12"), TOP_LEVEL_LOCAL)

    @app.cls(image=_image, gpu=CFG.gpu, volumes={hf_mount: hf_vol, DATA: data_vol},
             secrets=[modal.Secret.from_name(SECRET_HF), modal.Secret.from_name(SECRET_CONFIRM), modal.Secret.from_name(SECRET_KEY),
                      modal.Secret.from_name(SECRET_FACE),
                      *([modal.Secret.from_name(SECRET_MEMORY)] if MEMORY_SECRET else []),      # T305: opt-in (LV_MEMORY_SECRET=1)
                      *([modal.Secret.from_name(SECRET_NOTIFY)] if NOTIFY_SECRET else [])],      # item 4: opt-in (LV_NOTIFY_SECRET=1)
             cpu=LIVE_CPU, memory=32 * 1024, min_containers=MIN_CONTAINERS, max_containers=MAX_CONTAINERS, scaledown_window=SCALEDOWN_S,
             timeout=TIMEOUT_S, retries=0, **snapshot_options(), **region_options(CFG))      # T245 (C-70): LV_LIVE_REGION
    @modal.concurrent(max_inputs=MAX_INPUTS)
    class Live:
        @modal.enter(snap=bool(snapshot_options()))      # snap=True needs enable_memory_snapshot on the class
        def preload(self) -> None:
            """T215 (B-A2): before the memory snapshot is taken (no GPU there): only the imports that need none. Importing vLLM or torch here
            would let them pick their platform without a GPU, so they stay in `load`."""
            for name in SNAPSHOT_IMPORTS:
                importlib.import_module(name)

        @modal.enter(snap=False)
        def load(self) -> None:
            from secondlook.control.clientlog import ServerLog
            self.slog = ServerLog(None).install_tail()
            os.environ["OMP_NUM_THREADS"] = str(OMP_THREADS)
            progress = dict_progress(modal.Dict.from_name(START_DICT, create_if_missing=True))
            if WEIGHTS_FROM_VOLUME:      # T245 (C-73)
                try:
                    link_weights(weights_root(CFG))
                except Exception as e:
                    progress({"step": "weights", "index": 0, "of": START_STEPS, "failed": True, "error": f"weights: {e}"[:300]})
                    raise
            self.system, self.history = start_service(CFG, os.environ, hf_vol.commit, data_vol.commit, reload=hf_vol.reload,
                                                      progress=progress)

        @modal.asgi_app()
        def web(self):
            from secondlook.watch.live_server import create_live_app
            kf = make_keyframes(CFG, self.history)      # T305: None unless LV_MEMORY_V2=1
            emb = make_embedders(CFG)      # T307: None unless LV_MEMORY_V2=1
            v2 = memory_v2_kwargs(CFG, self.system, kf, emb)
            app = create_live_app(self.system, os.environ["LV_LIVE_KEY"].strip(), self.history, stt=getattr(self.system, "stt", None),
                                  embedder=label_embedder(self.system), tts=getattr(self.system, "tts", None),      # T203, T208
                                  faces=label_faces(self.history, data_vol.commit),      # T229
                                  server_log=getattr(self, "slog", None),
                                  **control_url_kwargs(create_live_app, os.environ), **v2)      # T245 (C-57): the app's address, when the server takes it
            self.captions = start_captions(CFG, self.system, self.history, app.state.live.labels)      # T199
            self.memory_v2 = start_memory_v2(CFG, self.system, self.history, app.state.live.labels, kf, embedders=emb)      # T305, T307
            from secondlook.watch.live_server import freeze_gc
            freeze_gc()      # T223: what is alive now (models, engines, stores) leaves the collector's sight: no later full collection stops every thread
            return app

        @modal.exit()
        def close(self) -> None:
            shutdown(getattr(self, "system", None), getattr(self, "history", None), getattr(self, "captions", None),
                     memory_v2=getattr(self, "memory_v2", None))

    bench_vol = modal.Volume.from_name(BENCH_VOLUME, create_if_missing=True)      # T216: the compile caches of the Parler server live on it (PARLER_CACHE)

    @app.function(image=_image, gpu=CFG.gpu, cpu=4, memory=16 * 1024, timeout=3600, retries=0, volumes={BENCH: bench_vol})      # T210: no secrets (the weights are in the image)
    def tts_bench_remote() -> dict:
        return tts_bench_run(commit=bench_vol.commit)

    @app.function(image=_image, gpu=CFG.gpu, cpu=4, memory=16 * 1024, timeout=2400, retries=0, volumes={BENCH: bench_vol})      # T217: 40 min hard cap, 25 min budget
    def tts_matrix_remote(buckets: str = "32", only: str = "") -> dict:
        return tts_matrix_run(commit=bench_vol.commit, configs=select_configs(matrix_configs(tuple(int(x) for x in buckets.split(",") if x.strip())), only))

    @app.function(image=_image, cpu=4, memory=16 * 1024, timeout=1200, retries=0)      # no GPU, no Volumes, no secrets
    def check_remote() -> str:
        return run_check()

    # T233 arm A4: one L40S container, the live image and Volume, no history Volume (the history store of the child is a local folder).
    @app.function(image=_image, gpu=ENGINE_BENCH_GPU, volumes={hf_mount: hf_vol}, secrets=[modal.Secret.from_name(SECRET_HF)],
                  cpu=LIVE_CPU, memory=32 * 1024, timeout=ENGINE_BENCH_TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def engine_bench_remote(gpu_ok: bool, arms: str, stamp: str) -> dict:
        B.require_gpu_ok(gpu_ok)
        return engine_bench_run(tuple(a for a in arms.split(",") if a), stamp, hf_vol.commit)

    def _arm_checks(gpu: str) -> None:
        if not CFG.inproc or CFG.gpu != gpu:
            raise SystemExit(f"T233 arms need LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU={gpu} (have {CFG.confirm}, {CFG.gpu})")

    @app.local_entrypoint()
    def engine_bench(arms: str = ",".join(ENGINE_ARMS), dry_run: bool = False):
        """T233 A4 (docs/SPEED_RESEARCH_T231.md section 3 item 4). --dry-run: what would run, nothing started."""
        _arm_checks(ENGINE_BENCH_GPU)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        chosen = [a for a in arms.split(",") if a]
        if dry_run or any(a not in ENGINE_ARMS for a in chosen):
            print(json.dumps({"dry_run": True, "arm": "A4", "gpu": ENGINE_BENCH_GPU, "arms": chosen, "known_arms": list(ENGINE_ARMS),
                              "timeout_s": ENGINE_BENCH_TIMEOUT_S, "per_arm_timeout_s": ENGINE_ARM_TIMEOUT_S,
                              "results": f"Volume {BENCH_VOLUME}: /runs/t233/a4/{stamp}/"}))
            return
        B.require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = engine_bench_remote.remote(True, ",".join(chosen), stamp)
        print(json.dumps({"stamp": rep["stamp"], "summary": rep["summary"]}, default=str))

    # T252: the held start arms, one L40S container (the live image and Volumes, as the live class; the history store is a local folder).
    # As A4's container (engine_bench_remote, which ran): no live data Volume, so no bench session enters the user's History.
    @app.function(image=_image, gpu=HELD_GPU, volumes={hf_mount: hf_vol}, secrets=[modal.Secret.from_name(SECRET_HF)],
                  cpu=LIVE_CPU, memory=32 * 1024, timeout=HELD_BENCH_TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def held_bench_remote(gpu_ok: bool, arms: str, stamp: str) -> dict:
        B.require_gpu_ok(gpu_ok)
        return held_bench_run(tuple(a for a in arms.split(",") if a), stamp, hf_vol.commit)

    @app.local_entrypoint()
    def held_bench(arms: str = ",".join(HELD_START_ARMS), limit: int = 0, dry_run: bool = False):
        """T252 (docs/HELD_ARMS_T252.md): the timed cloud start, sequential / parallel / parallel with BAC and V-JEPA-LM side by side, each
        with C-71's SAM session after the cap; the first arm also C-47's lock probe (T266: at 1 and at 4 people). --limit N: the first N arms only (smoke: 1);
        --dry-run: what would run, nothing started. The report is printed and written to logs/t252/gpu/held_bench.json."""
        _arm_checks(HELD_GPU)
        chosen = [a for a in arms.split(",") if a][: limit or None]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if dry_run or any(a not in HELD_START_ARMS for a in chosen):
            print(json.dumps({"dry_run": True, "ticket": "T252", "gpu": HELD_GPU, "arms": {a: HELD_START_ARMS.get(a) for a in chosen},
                              "timeout_s": HELD_BENCH_TIMEOUT_S, "per_arm_timeout_s": HELD_ARM_TIMEOUT_S,
                              "lock_probe": {lock_probe_key(n): {"people": n, "seconds": HELD_PROBE_S, "arm": chosen[0] if chosen else None}
                                             for n in HELD_PROBE_PEOPLE},
                              "timed_start_polls": READY_PATH,
                              "results": f"Volume {A.HF_VOLUME if not CFG.inproc else BENCH_VOLUME}: /runs/t252/{stamp}/"}))
            return
        B.require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = held_bench_remote.remote(True, ",".join(chosen), stamp)
        out = ROOT / "logs" / "t252" / "gpu"
        out.mkdir(parents=True, exist_ok=True)
        (out / "held_bench.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({a: {"rc": x.get("rc"), "ready_s": x.get("child", {}).get("ready_s")} for a, x in rep["arms"].items()}))

    @app.local_entrypoint()
    def timed_start(name: str = "start"):
        """T252 (memory snapshot): one cold start of the deployed app timed from here (min_containers=1 until /healthz answers ready), then `stop`.
        Writes logs/t252/gpu/timed_<name>.json."""
        live = _live()
        url = live.web.get_web_url()

        def scale(n):
            live.update_autoscaler(min_containers=n)

        def halt():
            live.update_autoscaler(min_containers=0)
            stop_live_containers(CFG.app)
        rec = timed_start_run(url, scale, halt, name)
        out = ROOT / "logs" / "t252" / "gpu"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"timed_{name}.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec))

    # T233 arm A5: one L40S container, the live image (ultralytics 8.4.215, TensorRT from IMAGE_PIP_INPROC) and Volume.
    # ultralytics 8.4.215 imports NVIDIA ModelOpt for its TensorRT export (first run: ModuleNotFoundError 'modelopt'); bench image only.
    # ModelOpt with its [onnx] extras (onnx-graphsurgeon etc.; TensorRT 11 needs its FP16 ONNX conversion); torch held at the live pin.
    _yolo_image = _with_code(_base_image.pip_install("nvidia-modelopt[onnx]==0.48.0", "torch==2.14.0"))

    @app.function(image=_yolo_image, gpu=YOLO_GPU, volumes={hf_mount: hf_vol}, cpu=LIVE_CPU, memory=32 * 1024, timeout=YOLO_TIMEOUT_S,
                  retries=0, max_containers=1, min_containers=0)
    def yolo_bench_remote(gpu_ok: bool, stamp: str, rebuild: bool) -> dict:
        B.require_gpu_ok(gpu_ok)
        return yolo_bench_run(stamp, rebuild, hf_vol.commit)

    @app.local_entrypoint()
    def yolo_bench(rebuild: bool = False, dry_run: bool = False):
        """T233 A5 (section 3 item 5). --rebuild: export the engine again; --dry-run: what would run, nothing started."""
        _arm_checks(YOLO_GPU)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if dry_run:
            print(json.dumps({"dry_run": True, "arm": "A5", "gpu": YOLO_GPU, "timeout_s": YOLO_TIMEOUT_S,
                              "frames": YOLO_CLIPS * YOLO_FRAMES_PER_CLIP, "engine": f"Volume {BENCH_VOLUME}: /models/yoloe_trt/l40s/",
                              "parity": {"mean_iou": YOLO_IOU_GATE, "same_count_share": YOLO_COUNT_SHARE},
                              "results": f"Volume {BENCH_VOLUME}: /runs/t233/a5/{stamp}/yolo_bench.json"}))
            return
        B.require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = yolo_bench_remote.remote(True, stamp, rebuild)
        print(json.dumps({k: rep.get(k) for k in ("stamp", "frames", "pytorch", "engine", "export", "parity", "faster_model",
                                                    "faster_call", "adopt")}, default=str))

    # T234: the tracker's engine for the live GPU and Volume (yolo_engine_path), built once in the bench image (the live image has no
    # ModelOpt, so the live start never exports); the live tracker loads it at its next start.
    @app.function(image=_yolo_image, gpu=CFG.gpu, volumes={hf_mount: hf_vol}, cpu=4, memory=16 * 1024, timeout=YOLO_TIMEOUT_S,
                  retries=0, max_containers=1, min_containers=0)
    def yolo_engine_remote(gpu_ok: bool, rebuild: bool) -> dict:
        B.require_gpu_ok(gpu_ok)
        return yolo_engine_run(yolo_engine_path(CFG), rebuild, hf_vol.commit)

    @app.local_entrypoint()
    def yolo_engine(rebuild: bool = False, dry_run: bool = False):
        """T234: build the live tracker's TensorRT engine + .json on the Volume (kept when it matches). --dry-run: where, nothing started."""
        if dry_run:
            print(json.dumps({"dry_run": True, "gpu": CFG.gpu, "volume": BENCH_VOLUME if CFG.inproc else A.HF_VOLUME,
                              "engine": yolo_engine_path(CFG), "rebuild": rebuild}))
            return
        B.require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = yolo_engine_remote.remote(True, rebuild)
        print(json.dumps(rep, default=str))

    # T268 (I3, C6): one L40S container, the live image and weights Volume (the tracker engine, SAM 3 and V-JEPA-LM engines, the dev clips);
    # no live data Volume, no live secrets beyond the HF one (as held_bench_remote). LIVE_CPU CPUs: the CPU share of the live container.
    @app.function(image=_image, gpu=STREAM_GPU, volumes={hf_mount: hf_vol}, secrets=[modal.Secret.from_name(SECRET_HF)],
                  cpu=LIVE_CPU, memory=32 * 1024, timeout=STREAM_TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def stream_bench_remote(gpu_ok: bool, people: str, seconds: float, stamp: str) -> dict:
        B.require_gpu_ok(gpu_ok)
        return stream_bench_run(parse_people(people), seconds, stamp, hf_vol.commit)

    @app.local_entrypoint()
    def stream_bench(people: str = ",".join(str(n) for n in STREAM_PEOPLE), seconds: float = STREAM_ARM_S, dry_run: bool = False):
        """T268 (I3): tracker + SAM 3 + V-JEPA encoder in one process, CUDA stream priorities off and on, at each people count
        (--people 1,4). --dry-run: the arms, nothing started. The report is printed and written to logs/t268/gpu/stream_bench.json."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        chosen = parse_people(people)
        if dry_run:
            print(json.dumps(stream_bench_plan(chosen, seconds, stamp), indent=1))
            return
        _arm_checks(STREAM_GPU)
        B.require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = stream_bench_remote.remote(True, ",".join(str(n) for n in chosen), seconds, stamp)
        out = ROOT / "logs" / "t268" / "gpu"
        out.mkdir(parents=True, exist_ok=True)
        (out / "stream_bench.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({"verdict": rep["verdict"], "arms": {k: {s: a.get(s) for s in ("tracker", "sam", "encoder", "parity", "error")}
                                                               for k, a in rep["arms"].items()}}, default=str))

    def _live():
        return modal.Cls.from_name(CFG.app, "Live")()

    @app.local_entrypoint()
    def check():
        """The start-up path without a GPU, in the image of the live class (imports, YOLOE and OSNet on CPU, fake build)."""
        print(check_remote.remote())

    @app.local_entrypoint()
    def tts_bench(save_wavs: bool = False):
        """T210, T216: the GPU self-test of the Indic Parler-TTS voice (one GPU, nothing else loaded): the compiled server twice (cold and cached
        compile cache): seconds to ready, seconds per sentence, the first chunk's latency when streaming, recompiles after ready (TORCH_LOGS=recompiles),
        the card's MiB after ready, the venv's versions. The numbers are written to logs/t216/tts_bench.json; with --save-wavs the sentences of pass 2
        are written to logs/t216/*.wav. Run by the coordinator, not from a ticket."""
        import base64
        import json
        res = tts_bench_remote.remote()
        out = ROOT / "logs" / "t216"
        out.mkdir(parents=True, exist_ok=True)
        wavs = res.pop("wavs_b64")
        if save_wavs:
            for name, data in wavs.items():
                (out / f"{name}.wav").write_bytes(base64.b64decode(data))
        (out / "tts_bench.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))

    @app.local_entrypoint()
    def tts_matrix(buckets: str = "32", save_wavs: bool = False, only: str = ""):
        """T217, T218: Parler speed configurations one after the other on one GPU (each in its own Parler process, TORCH_LOGS=recompiles,graph_breaks,
        perf_hints captured): a = T210 settings, b = T216, c = T216 without DYNAMO, d = T216 with only the decoder compiled, e = the defaults since T218
        (M142 config e + one generation thread + a step mark per generation), f = e without the mark, g = e with a mark before every step. `--only e`
        (or `e,f`, a label or its first letter) runs just those. Per configuration: ready s, MiB after ready and after the passes, pass-1 and pass-2 RTF of
        the 12 MATRIX_SENTENCES with the server's own account of every request (tokens, bucket, pieces, compiled path, prefill / decode / DAC / HTTP ms,
        slow steps, compiles) and the stages of every first streamed chunk, the first 20 recompile / cudagraph-skip / graph-break lines, the compile-cache
        folder. One configuration is about 5 min of GPU, all seven 25 min (the caches stay on the Volume). Written to logs/t217/tts_matrix.json. Run by the
        coordinator, not from a ticket."""
        import base64
        import json
        res = tts_matrix_remote.remote(buckets, only)
        out = ROOT / "logs" / "t217"
        out.mkdir(parents=True, exist_ok=True)
        wavs = res.pop("wavs_b64")
        if save_wavs:
            for name, data in wavs.items():
                (out / f"{name}.wav").write_bytes(base64.b64decode(data))
        (out / "tts_matrix.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["summary"], indent=1))

    @app.local_entrypoint()
    def upload_weights():
        """T245 (C-73): put WEIGHTS on the weights Volume once (folder WEIGHTS_VOLUME_DIR); a deploy with LV_WEIGHTS_VOLUME=1 then needs none of them."""
        with hf_vol.batch_upload(force=True) as batch:
            for rel in WEIGHTS:
                batch.put_file(str(ROOT / rel), f"/{WEIGHTS_VOLUME_DIR}/{rel}")
        print(f"upload_weights: {len(WEIGHTS)} files in {BENCH_VOLUME if CFG.inproc else A.HF_VOLUME}:/{WEIGHTS_VOLUME_DIR}", flush=True)

    @app.local_entrypoint()
    def urls():
        """Print the phone and dashboard links of the deployed app (T245: without the key; the pages ask for it)."""
        links = build_urls(_live().web.get_web_url())
        print(f"phone     (open on the phone, HTTPS): {links['cam']}")
        print(f"dashboard (any browser):              {links['dash']}")

    @app.local_entrypoint()
    def warm(minutes: int = 30):
        """Keep one container up for `minutes` (min_containers=1), then back to 0 (also on Ctrl-C)."""
        check_minutes(minutes)
        live = _live()
        try:
            live.update_autoscaler(min_containers=1)
        except Exception as e:  # T215 (A-A21): an app that is not deployed gets the command that deploys it
            if is_not_deployed(e):
                print(not_deployed_message(CFG.app), flush=True)
                return
            raise
        print(f"warm: min_containers=1 for {minutes} min; the container starts now (about the proposer load time to be ready)",
              flush=True)
        try:
            for left in range(minutes, 0, -1):
                print(f"warm: {left} min left", flush=True)
                time.sleep(60)
        except KeyboardInterrupt:
            print("warm: interrupted", flush=True)
        finally:
            live.update_autoscaler(min_containers=0)
            print("warm: min_containers=0 (the container leaves after the scaledown window once the last connection closes)",
                  flush=True)

    @app.local_entrypoint()
    def stop():
        """min_containers back to 0, then every running container of the app stopped (T235: not left up for the scale-down window); the
        deployment stays. Exit code 1 when a container is still running after the wait."""
        _live().update_autoscaler(min_containers=0)
        print(f"stop: min_containers=0 on {CFG.app}.Live", flush=True)
        res = stop_live_containers(CFG.app)
        if res["left"]:
            raise SystemExit(f"stop: {len(res['left'])} container(s) of {CFG.app} still running: {', '.join(res['left'])}")


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "held-arm":      # T252: the child of one start arm (held_bench_run)
    held_arm(sys.argv[2], sys.argv[3], lock_probe=sys.argv[4] == "1")
    sys.stdout.flush()
    os._exit(0)

if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "engine-arm":      # T233 A4: the child of one arm (engine_bench_run)
    engine_arm(sys.argv[2], sys.argv[3])
    sys.stdout.flush()
    os._exit(0)      # vLLM's engine processes and the service threads are not waited for: the result file is written
