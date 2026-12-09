"""T137: the V-JEPA-LM language model (Qwen3-1.7B, fully fine-tuned) on vLLM 0.34.0 with prompt embeddings. Modal, never run from a ticket.

    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_vllm.py::extract_main                        (CPU: language_model.* -> standalone Qwen3 checkpoint)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_vllm.py::parity_main [--gpu-util 0.20] [--stamp s]   (A10: Transformers `_score` vs vLLM)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_vllm.py::bench_main [--gpu-util 0.20]        (A10: p50/p95, engine start, peak memory)
    modal volume get lv-bench /runs/vjlm_vllm/<stamp>/report.json logs/t137/report.json

Why it can work: the live score (`modal_vjlm_confirm._score`, "shared" prefill) is the logit pair of the option letters A/B at the position that
predicts the first answer token. The LM input of the checkpoint is `emb = embed_tokens(input_ids)` with the evidence rows scattered into the
visual positions (modeling_jepa_llm.py `_embed`, lines 214-216 at revision 46acea21; line numbers are counted from the fetched file). The same
matrix, cut at the first answer position, goes to vLLM as `{"prompt_embeds": [L, 2048]}`. The encoder and the bridge stay in Transformers.

vLLM 0.34.0 facts used (read from the tag's source by a fetch agent; line numbers only where it counted them):
- `LLM(..., enable_prompt_embeds=True)` and `llm.generate({"prompt_embeds": tensor [seq, hidden]})`: examples/features/prompt_embed/
  prompt_embed_offline.py lines 30 and 52-56.
- `SamplingParams(max_tokens=1, logprob_token_ids=[A_id, B_id])`: field and `_validate_logprobs` in vllm/sampling_params.py (limit
  MAX_LOGPROB_TOKEN_IDS = 128, not capped by max_logprobs); the values are `outputs[0].logprobs[0][token_id].logprob`.
- `LLM(..., logprobs_mode="raw_logits")`: vllm/config/model.py (default "raw_logprobs"). The A-minus-B margin is the same in both modes.
- Prefix caching with prompt embeds: vllm/v1/core/kv_cache_utils.py `_gen_prompt_embeds_extra_hash_keys` (sha256 of each block's embedding bytes).
- A prompt must be shorter than max_model_len (at least one output token); `RequestOutput.prompt_token_ids` is [0] * seq_len for embeds.
NOT verified here (no run): the sampler path of logprob_token_ids with embeds, `get_metrics` names, `num_cached_tokens`, rope parity (the
reference rounds the rotary frequencies to bf16, `_prepare_rope`, lines 147-166; vLLM computes them in fp32). The parity gate decides.

Only stdlib (+ modal) at the top level; torch / vllm / transformers / cv2 are imported inside functions.
"""
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

try:
    import modal
except ImportError:  # the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _d in (str(pathlib.Path(__file__).resolve().parent), "/repo/scripts"):
    if pathlib.Path(_d, "modal_vjlm_confirm.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

MODEL_ID = "kkt94/Llama-V-JEPA-LM-Qwen3-1.7B"
REVISION = "46acea21e14fa86b67d2b5787db1d77fea01699a"
VOLUME = "lv-bench"
V = "/vol"                                   # Volume mount; the HF cache is V/hf as in modal_vjlm_confirm.py
LM_DIR = "/models/vjlm_lm_qwen3"             # inside the Volume
LM_PATH = f"{V}{LM_DIR}"
RUNS_DIR = f"{V}/runs/vjlm_vllm"
CODE = "/repo"
SAMPLE_DIR_REMOTE = "/data/sample20"
GPU = "A10"
# Same pins as modal_bac_vllm.py / modal_vjlm_confirm.py (T134): vLLM brings its own torch; transformers 5.20.2 is inside its range.
VLLM_PIN = "vllm==0.34.0"
TRANSFORMERS_VLLM = "transformers==5.20.2"
PIP_VLLM_KEPT = ["av==19.0.2", "PyYAML==6.0.2", "accelerate==1.12.0", "eva-decord==0.6.1"]
TORCH_CPU = "torch==2.14.0"                  # same torch as the vLLM image
# CPU image (extract_lm): torch, safetensors(.torch), huggingface_hub, and numpy (tensor_sha256 `.numpy()`, safetensors.torch).
PIP_CPU = ["numpy==2.2.6", "safetensors", "huggingface_hub"]
TIMEOUT_S = 3600
# The weights carry the prefix `language_model.` (modeling_jepa_llm.py: `self.language_model = AutoModelForCausalLM.from_config(text_config)`).
LM_PREFIX = "language_model."
N_LAYERS = 28
LAYER_TENSORS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                 "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                 "mlp.down_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
CODE_FILES = ("processing_jepa_llm.py",)
VIS = "<|jepa_evidence|>"                    # processing_jepa_llm.py line 14
OPTIONS = ["yes", "no"]                      # modal_vjlm_confirm.OPTIONS: the letters are A and B
LETTER_NAMES = ("A", "B")
MIN_P = 0.8                                  # = secondlook.watch.confirm.MIN_P: p_yes needed to emit the alert (the live cutoff)
MARGIN_TOL = 0.125                           # gate: max |reference margin - vLLM margin|
DEFAULT_GPU_UTIL = 0.20
MAX_NUM_SEQS = 8
LEN_MARGIN = 64                              # tokens added to the longest prompt for max_model_len
N_CLIPS, N_WINDOWS, WINDOW_S, N_FRAMES, JPEG_Q = 10, 3, 2.0, 32, 75
QUESTION_CLASSES = ("Opening a door", "Closing a door", "Drinking from a cup", "Taking a box", "Opening a laptop")   # selftest qs5
BENCH_CALLS, BENCH_WARMUP, BENCH_QUESTIONS = 30, 5, (1, 4)


# ------------------------------------------------------------------ pure helpers (tested)

def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: LV_MODAL_GPU_OK=1 is not set on the local side")


def map_weight_name(name: str) -> str | None:
    """Name in the checkpoint -> name in a standalone Qwen3ForCausalLM checkpoint; None for the encoder and the bridge.
    `language_model.model.X` -> `model.X`, `language_model.lm_head.weight` -> `lm_head.weight`; anything else under `language_model.` is an error."""
    if not name.startswith(LM_PREFIX):
        if name.startswith(("vision_encoder.", "bridge.")):
            return None
        raise ValueError(f"unexpected weight name {name!r}")
    rest = name[len(LM_PREFIX):]
    if rest.startswith("model.") or rest == "lm_head.weight":
        return rest
    raise ValueError(f"unexpected language model weight {name!r}")


def expected_lm_names(n_layers: int = N_LAYERS, tied: bool = True) -> set[str]:
    """Every name a Qwen3ForCausalLM checkpoint needs. Tied embeddings: no `lm_head.weight` (the checkpoint has none)."""
    names = {"model.embed_tokens.weight", "model.norm.weight"}
    names |= {f"model.layers.{i}.{t}" for i in range(n_layers) for t in LAYER_TENSORS}
    if not tied:
        names.add("lm_head.weight")
    return names


def standalone_config(cfg: dict) -> dict:
    """config.json of the standalone Qwen3 checkpoint from the `text_config` of the V-JEPA-LM config (tie_word_embeddings kept)."""
    tc = dict(cfg["text_config"])
    if tc.get("model_type") != "qwen3":
        raise ValueError(f"text_config.model_type {tc.get('model_type')!r}, expected 'qwen3'")
    tc["architectures"] = ["Qwen3ForCausalLM"]
    tc["tie_word_embeddings"] = bool(tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)))
    return tc


def a_b_ids(tok_encode) -> list[int]:
    """Token ids of the option letters A, B (single tokens): `tok_encode(letter) -> list[int]` without special tokens."""
    ids = []
    for letter in LETTER_NAMES:
        enc = list(tok_encode(letter))
        if len(enc) != 1:
            raise RuntimeError(f"answer letter {letter!r} is {len(enc)} tokens: {enc}")
        ids.append(int(enc[0]))
    return ids


def visual_positions(vis_mask) -> list[int]:
    """Positions of the visual (evidence) tokens in a 0/1 mask of one sequence."""
    return [i for i, m in enumerate(vis_mask) if m]


def first_answer_index(labels, ignore: int = -100) -> int:
    """Index of the first answer token (first label != ignore). The prompt is input_ids[:index]: the last hidden state of the prompt
    predicts that token (modal_vjlm_confirm.shared_scores: `emb[:, cut:first[k]]`)."""
    for i, lab in enumerate(labels):
        if lab != ignore:
            return i
    raise ValueError("no answer token in labels")


def splice_embeddings(emb, vis_mask, ev):
    """The LM input of the checkpoint: `emb` [L, H] text embeddings, the rows of `ev` [N, H] go, in order, to the positions where
    `vis_mask` [L] is true (modeling_jepa_llm.py `_embed`: `emb.masked_scatter(vis_mask.unsqueeze(-1), ev.to(emb.dtype))`)."""
    n = int(vis_mask.sum())
    if n != ev.shape[0]:
        raise ValueError(f"{n} visual positions but {ev.shape[0]} evidence rows")
    return emb.masked_scatter(vis_mask.unsqueeze(-1), ev.to(emb.dtype))


def prompt_len_limit(prompt_lens: list[int], margin: int = LEN_MARGIN) -> int:
    """max_model_len: the longest prompt plus a margin (vLLM needs prompt < max_model_len, room for the one output token)."""
    if not prompt_lens or min(prompt_lens) <= 0:
        raise ValueError("prompt lengths must be positive")
    return max(prompt_lens) + margin


def margin_ab(scores) -> float:
    """A-minus-B of one question's [A, B] scores."""
    return float(scores[0]) - float(scores[1])


def p_yes_from_margin(m: float) -> float:
    """softmax over (A, B) scores, probability of A = sigmoid(A - B); the live p_yes (`vp.softmax_scores(s)[0]`)."""
    return 1.0 / (1.0 + math.exp(-m)) if m >= 0 else math.exp(m) / (1.0 + math.exp(m))


def is_flip(m_ref: float, m_new: float, min_p: float = MIN_P) -> bool:
    """True when the two margins fall on different sides of the live cutoff p_yes >= min_p."""
    return (p_yes_from_margin(m_ref) >= min_p) != (p_yes_from_margin(m_new) >= min_p)


def gate(ref: list, new: list, tol: float = MARGIN_TOL, min_p: float = MIN_P) -> dict:
    """ref, new: [[A, B] per question] in the same order. ok = max abs margin error <= tol and zero yes/no flips at min_p."""
    if len(ref) != len(new) or not ref:
        raise ValueError(f"{len(ref)} reference and {len(new)} vLLM score pairs: need equal, non-zero counts")
    errs = [abs(margin_ab(a) - margin_ab(b)) for a, b in zip(ref, new, strict=True)]
    flips = sum(is_flip(margin_ab(a), margin_ab(b), min_p) for a, b in zip(ref, new, strict=True))
    worst = max(errs)
    return {"n": len(errs), "max_abs_margin_error": worst, "mean_abs_margin_error": sum(errs) / len(errs), "flips": flips,
            "tol": tol, "min_p": min_p, "ok": bool(worst <= tol and flips == 0)}


def window_starts(duration: float, n: int = N_WINDOWS, span: float = WINDOW_S) -> list[float]:
    """Start times of n windows of `span` s centred at 1/(n+1), 2/(n+1), ... of the clip, kept inside [0, duration - span]."""
    last = max(duration - span, 0.0)
    return [round(min(max(duration * (k + 1) / (n + 1) - span / 2, 0.0), last), 3) for k in range(n)]


def window_times(start: float, span: float = WINDOW_S, n: int = N_FRAMES) -> list[float]:
    """n frame times from start to start + span inclusive (the selftest rule `start + (end - start) * i / (n - 1)`)."""
    return [start + span * i / (n - 1) for i in range(n)]


def cache_hit_rate(cached_tokens: list[int | None], prompt_tokens: list[int]) -> float | None:
    """Share of prompt tokens served from the prefix cache (`RequestOutput.num_cached_tokens` / prompt length); None when unknown."""
    if not prompt_tokens or any(c is None for c in cached_tokens):
        return None
    return sum(cached_tokens) / sum(prompt_tokens)


def percentile(xs: list, q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_stats(xs: list[float]) -> dict:
    return {"n": len(xs), "p50_s": percentile(xs, 50), "p95_s": percentile(xs, 95)}


def tensor_sha256(t) -> str:
    """sha256 of the raw bytes of a torch tensor (any dtype, any device)."""
    import torch
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _smi_used() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


class GpuPeak:
    """Highest device-wide `memory.used` seen by a sampling thread (the vLLM engine runs in its own process)."""

    def __init__(self, read=_smi_used, period_s: float = 0.25) -> None:
        self.read, self.period_s, self.peak = read, period_s, 0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, name="gpu-peak", daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period_s)

    def sample(self) -> None:
        v = self.read()
        if v is not None:
            self.peak = max(self.peak, v)

    def start(self) -> "GpuPeak":
        self.sample()
        self._thr.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thr.join(5)
        self.sample()
        return self.peak


# ------------------------------------------------------------------ container part (imports inside functions)

def extract_lm() -> dict:
    """Save the `language_model.*` weights as a standalone Qwen3 checkpoint at LM_PATH (CPU). Skipped when it exists."""
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    out = pathlib.Path(LM_PATH)
    if (out / "model.safetensors").is_file() and (out / "config.json").is_file():
        print("standalone checkpoint exists, skipped:", out, flush=True)
        return {"skipped": True, "path": str(out)}
    src = pathlib.Path(snapshot_download(MODEL_ID, revision=REVISION,
                                         allow_patterns=["config.json", "*.safetensors", *TOKENIZER_FILES]))
    cfg = json.loads((src / "config.json").read_text())
    tensors, dropped = {}, []
    with safe_open(str(next(src.glob("*.safetensors"))), framework="pt") as f:
        for name in list(f.keys()):
            new = map_weight_name(name)
            if new is None:
                dropped.append(name)
                continue
            tensors[new] = f.get_tensor(name).contiguous()
    tc = standalone_config(cfg)
    want = expected_lm_names(tc["num_hidden_layers"], tied=tc["tie_word_embeddings"])
    if set(tensors) != want:
        raise RuntimeError(f"weights differ from a Qwen3 checkpoint: missing {sorted(want - set(tensors))[:5]}, "
                           f"extra {sorted(set(tensors) - want)[:5]}")
    emb = tensors["model.embed_tokens.weight"]
    if emb.dtype != torch.bfloat16 or tuple(emb.shape) != (tc["vocab_size"], tc["hidden_size"]):
        raise RuntimeError(f"embedding matrix {emb.dtype} {tuple(emb.shape)} does not match the config")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(tc, indent=1))
    for fn in TOKENIZER_FILES:
        shutil.copy(src / fn, out / fn)
    n_params = sum(t.numel() for t in tensors.values())
    sha = tensor_sha256(emb)
    with safe_open(str(out / "model.safetensors"), framework="pt") as f:      # read back from the saved file
        sha_back = tensor_sha256(f.get_tensor("model.embed_tokens.weight"))
    print(f"[extract] tensors {len(tensors)} (dropped {len(dropped)} encoder/bridge), parameters {n_params} "
          f"({n_params / 1e9:.3f} B), tied embeddings {tc['tie_word_embeddings']}", flush=True)
    print(f"[extract] embedding matrix {tuple(emb.shape)} {emb.dtype} sha256 {sha} (read back {sha_back})", flush=True)
    if sha != sha_back:
        raise RuntimeError("embedding checksum differs after saving")
    return {"skipped": False, "path": str(out), "tensors": len(tensors), "dropped": len(dropped), "parameters": n_params,
            "embedding_sha256": sha, "tie_word_embeddings": tc["tie_word_embeddings"]}


def check_checkpoint(path: str = LM_PATH) -> None:
    """Raise FileNotFoundError naming the missing files of the extracted checkpoint (weights, config, tokenizer)."""
    p = pathlib.Path(path)
    missing = [fn for fn in ("model.safetensors", "config.json", *TOKENIZER_FILES) if not (p / fn).is_file()]
    if missing:
        raise FileNotFoundError(f"extracted checkpoint {path} lacks {missing}; run extract_main first "
                                f"(modal run scripts/modal_vjlm_vllm.py::extract_main)")


def load_processing():
    """The checkpoint's `processing_jepa_llm.py` (pure Python + torch, no CUDA) at REVISION, as a module; plus a tokenizer with the
    template the model was trained with (`config.chat_template_name`, modeling_jepa_llm.py `set_tokenizer`, lines 175-178)."""
    import importlib.util

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    check_checkpoint()
    path =hf_hub_download(MODEL_ID, CODE_FILES[0], revision=REVISION)
    spec = importlib.util.spec_from_file_location("vjlm_processing", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = json.loads(pathlib.Path(hf_hub_download(MODEL_ID, "config.json", revision=REVISION)).read_text())
    tok = AutoTokenizer.from_pretrained(LM_PATH)
    tok.chat_template = mod.CHAT_TEMPLATES[cfg.get("chat_template_name", "qwen3_instruct")]
    return mod, tok, cfg


def scoring_examples(mod, tok, questions: list, n_vis: int) -> list[dict]:
    """The scoring example of each question exactly as `choose` / `shared_scores` build it, with `first` = first answer index."""
    exs = [mod.build_scoring_example(tok, f"{mod.VIS}\n{mod.mc_prompt(q, OPTIONS)}", n_vis) for q in questions]
    for e in exs:
        e["first"] = first_answer_index(e["labels"], mod.IGNORE)
    return exs


# T322 send-back: the larger prefill budget (`batched_tokens`) is opt-in, LV_BATCHED_PREFILL=1 (default off: max_num_batched_tokens =
# max_model_len, as before T322). Its extra activation memory is an estimate, not measured (modal_live.VJLM_BATCH_EXTRA_GIB).
BATCHED_PREFILL_ENV = "LV_BATCHED_PREFILL"
BATCHED_TOKENS_CAP = 8192                    # = modal_vjlm_confirm.BAC_BATCHED_TOKENS_CAP: the same rule for both confirm engines


def batched_prefill(env=None) -> bool:
    """T322: LV_BATCHED_PREFILL -> on ("1") or off (unset, empty or "0", the default); anything else is an error. `env` None = os.environ."""
    v = ((os.environ if env is None else env).get(BATCHED_PREFILL_ENV) or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"{BATCHED_PREFILL_ENV} {v!r}: 1 (on) or 0 / unset (off)")
    return v == "1"


def batched_tokens(max_model_len: int, max_num_seqs: int = MAX_NUM_SEQS, on: bool | None = None, cap: int = BATCHED_TOKENS_CAP) -> int:
    """T322 (audit F15): max_num_batched_tokens of the engine. Off (the default, `on` None = `batched_prefill()`): max_model_len, one
    prompt a scheduler step. On: a batch of `max_num_seqs` prompts of up to `max_model_len` tokens (the questions of one window go in ONE
    generate call), at most `cap` as for BAC-4B (never below max_model_len): with the logged 1,136 tokens, min(8192, 8 x 1,136 = 9,088) =
    8192, so a window's 5 questions (QUESTION_CLASSES, about 1,072 tokens each) are one step and a full batch of 8 two. vLLM 0.34.0
    vllm/config/scheduler.py: "Maximum number of tokens that can be processed in a single iteration" (line 48); above max_num_seqs x
    max_model_len it only warns (lines 391-397)."""
    mml = int(max_model_len)
    if not (batched_prefill() if on is None else on):
        return mml
    return max(mml, min(int(cap), max(1, int(max_num_seqs)) * mml))


def make_engine(gpu_util: float, max_model_len: int, quantization: str | None = None):
    """vLLM engine on the standalone LM (bf16, prompt embeds, prefix caching, raw logits). -> (llm, sampling, A/B ids, start seconds).
    T296: `quantization` "fp8" = vLLM's online FP8 of the Linear layers (the confirm stack's default, LV_VJLM_QUANT); None = bf16.
    T322: max_num_batched_tokens = `batched_tokens(max_model_len)` (max_model_len unless LV_BATCHED_PREFILL=1; every caller, the confirm
    stack and this file's offline arms, follows the same switch)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    t0 = time.time()
    ids = a_b_ids(lambda s: AutoTokenizer.from_pretrained(LM_PATH).encode(s, add_special_tokens=False))
    llm = LLM(model=LM_PATH, dtype="bfloat16", enable_prompt_embeds=True, enable_prefix_caching=True, max_model_len=max_model_len,
              max_num_seqs=MAX_NUM_SEQS, max_num_batched_tokens=batched_tokens(max_model_len), gpu_memory_utilization=gpu_util,
              logprobs_mode="raw_logits", enforce_eager=False, seed=0, disable_log_stats=False,
              **({"quantization": quantization} if quantization else {}))
    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=ids)
    sec = round(time.time() - t0, 1)
    print(f"[engine] gpu_util {gpu_util}, max_model_len {max_model_len}, max_num_seqs {MAX_NUM_SEQS}, quantization {quantization}, "
          f"start {sec} s", flush=True)
    return llm, sampling, ids, sec


def vllm_prompts(model, mod, ev, questions: list) -> tuple[list, list[int]]:
    """[{"prompt_embeds": [first, H] bf16 CPU}] per question and the prompt lengths. Same ids, visual mask and splice as
    `shared_scores` / `choose`, then cut at the first answer position."""
    import torch
    tok = model.tokenizer
    out, lens = [], []
    with torch.no_grad():
        for ex in scoring_examples(mod, tok, questions, ev.shape[1]):
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            vis = torch.tensor([ex["vis_mask"]], device=model.device).bool()
            emb = model._embed(ids, vis, ev)[0, :ex["first"]].contiguous().cpu()      # _embed = modeling_jepa_llm.py 214-216
            out.append({"prompt_embeds": emb})
            lens.append(emb.shape[0])
    return out, lens


def vllm_scores(llm, sampling, prompts: list, ids: list[int]) -> tuple[list, dict]:
    """ONE generate call for all prompts of a window. -> ([[A, B] per prompt], {"cached": [...], "prompt": [...]})."""
    outs = llm.generate(prompts, sampling, use_tqdm=False)
    if len(outs) != len(prompts):
        raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(prompts)} prompts")
    scores, cached = [], []
    for o in outs:
        top = {tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()}
        if any(i not in top for i in ids):
            raise RuntimeError(f"vLLM output lacks the letter ids {ids}: {sorted(top)[:5]}")
        scores.append([float(top[i]) for i in ids])
        cached.append(getattr(o, "num_cached_tokens", None))
    return scores, {"cached": cached, "prompt": [int(p["prompt_embeds"].shape[0]) for p in prompts]}


def windows_plan() -> list[dict]:
    """10 clips x 3 windows of 2 s from the sample directory, sorted by file name."""
    import cv2
    out = []
    for p in sorted(pathlib.Path(SAMPLE_DIR_REMOTE).glob("*.mp4"))[:N_CLIPS]:
        cap = cv2.VideoCapture(str(p))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        out += [{"clip": p.name, "start": s} for s in window_starts(dur)]
    return out


def window_jpegs(clip: str, start: float) -> tuple[list[bytes], list[float]]:
    """32 frames over the window, JPEG q75 (the selftest's frame reading, a different quality)."""
    import cv2
    cap = cv2.VideoCapture(str(pathlib.Path(SAMPLE_DIR_REMOTE) / clip))
    times, jpegs = window_times(start), []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read {clip} at {t:.2f} s")
        jpegs.append(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes())
    cap.release()
    return jpegs, times


def start_stack(gpu_util: float):
    """Engine FIRST (T134: it takes its share of the device and starts its own process before this one has a CUDA context), then the
    Transformers model. -> dict with llm, sampling, ids, model, vp, cf (modal_vjlm_confirm), mod (processing module), questions."""
    mod, tok, cfg = load_processing()
    from secondlook.eval import vlmprobe as vp
    questions = [vp.prompt_yesno(vp.phrase(n)) for n in QUESTION_CLASSES]
    n_vis = (cfg["num_frames"] // 2) * cfg["evidence_cells"] ** 2
    lens = [e["first"] for e in scoring_examples(mod, tok, questions, n_vis)]
    limit = prompt_len_limit(lens)
    print(f"[stack] expected prompt tokens {min(lens)}..{max(lens)}, max_model_len {limit}", flush=True)
    llm, sampling, ids, engine_s = make_engine(gpu_util, limit)
    import modal_vjlm_confirm as cf
    model, load_s = vp.load_vjlm(MODEL_ID, "cuda", precision="bf16")
    model._prepare_rope()
    return {"llm": llm, "sampling": sampling, "ids": ids, "model": model, "vp": vp, "cf": cf, "mod": mod, "questions": questions,
            "engine_start_s": engine_s, "model_load_s": round(load_s, 1), "n_vis": n_vis, "max_model_len": limit}


def run_parity(gpu_util: float, stamp: str, commit=lambda: None) -> dict:
    import torch
    s = start_stack(gpu_util)
    llm, sampling, ids, model, vp, cf, questions = (s[k] for k in ("llm", "sampling", "ids", "model", "vp", "cf", "questions"))
    mod = sys.modules[type(model).__module__]        # the model's remote code, as shared_scores uses it
    emb_sha_model = tensor_sha256(model.language_model.get_input_embeddings().weight)
    from safetensors import safe_open
    with safe_open(f"{LM_PATH}/model.safetensors", framework="pt") as f:
        emb_sha_saved = tensor_sha256(f.get_tensor("model.embed_tokens.weight"))
    rows, all_ref, all_new, cached, plen = [], [], [], [], []
    for w in windows_plan():
        jpegs, times = window_jpegs(w["clip"], w["start"])
        ev = cf.encode_window(vp, model, jpegs, times)["ev"]
        if ev.shape[1] != s["n_vis"]:
            raise RuntimeError(f"evidence has {ev.shape[1]} tokens, the engine was sized for {s['n_vis']}")
        ref, ref_s, bad = cf._score(vp, model, ev, questions, "shared")
        prompts, _ = vllm_prompts(model, mod, ev, questions)
        new, st = vllm_scores(llm, sampling, prompts, ids)
        g = gate(ref, new)
        rows.append({**w, "reference": ref, "vllm": new, "gate": g, "reference_nonfinite": bad, "reference_s": ref_s,
                     "prompt_tokens": st["prompt"], "cached_tokens": st["cached"]})
        all_ref += ref
        all_new += new
        cached += st["cached"]
        plen += st["prompt"]
        print(f"[parity] {w['clip']} @{w['start']:.2f}s max margin err {g['max_abs_margin_error']:.4f} flips {g['flips']} "
              f"cached {st['cached']}", flush=True)
        torch.cuda.empty_cache()
    total = gate(all_ref, all_new)
    rate = cache_hit_rate(cached, plen)
    print(f"[parity] ALL {total['n']} questions: max margin error {total['max_abs_margin_error']:.4f} (tol {MARGIN_TOL}), "
          f"flips {total['flips']} at p_yes >= {MIN_P}: {'PASS' if total['ok'] else 'FAIL'}; prefix-cache hit rate {rate}", flush=True)
    rep = {"gate": total, "prefix_cache_hit_rate": rate, "windows": rows, "vllm": VLLM_PIN, "gpu_util": gpu_util,
           "engine_start_s": s["engine_start_s"], "max_model_len": s["max_model_len"], "questions": questions,
           "embedding_sha256": {"transformers_model": emb_sha_model, "saved_checkpoint": emb_sha_saved,
                                "match": emb_sha_model == emb_sha_saved},
           "note": "reference = modal_vjlm_confirm._score(..., 'shared'); margin = A - B; hit rate = num_cached_tokens / prompt tokens"}
    out = pathlib.Path(RUNS_DIR) / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    commit()
    return {k: rep[k] for k in ("gate", "prefix_cache_hit_rate", "engine_start_s", "embedding_sha256")} | {"report": str(out / "report.json")}


def run_bench(gpu_util: float, stamp: str, commit=lambda: None) -> dict:
    import torch
    peak = GpuPeak().start()
    s = start_stack(gpu_util)
    llm, sampling, ids, model, vp, cf, questions = (s[k] for k in ("llm", "sampling", "ids", "model", "vp", "cf", "questions"))
    mod = sys.modules[type(model).__module__]
    plan = windows_plan()[::N_WINDOWS][:N_CLIPS]        # one window per clip: a different evidence every call
    evs = []
    for w in plan:
        jpegs, times = window_jpegs(w["clip"], w["start"])
        evs.append(cf.encode_window(vp, model, jpegs, times)["ev"])
    res: dict = {"engine_start_s": s["engine_start_s"], "model_load_s": s["model_load_s"], "calls": BENCH_CALLS, "warmup": BENCH_WARMUP,
                 "windows": len(evs), "vllm": VLLM_PIN, "gpu_util": gpu_util,
                 "prefix_cache": "reset before every vLLM call (cold window); questions of a call in one generate"}
    for nq in BENCH_QUESTIONS:
        qs = questions[:nq]

        def hf(i, qs=qs):
            cf._score(vp, model, evs[i % len(evs)], qs, "shared")

        def vl(i, qs=qs):
            llm.reset_prefix_cache()
            prompts, _ = vllm_prompts(model, mod, evs[i % len(evs)], qs)      # building the prompts is part of the vLLM path
            vllm_scores(llm, sampling, prompts, ids)

        for name, fn in (("transformers", hf), ("vllm", vl)):
            xs = []
            for i in range(BENCH_WARMUP + BENCH_CALLS):
                t0 = time.perf_counter()
                fn(i)
                vp.sync("cuda")
                if i >= BENCH_WARMUP:
                    xs.append(time.perf_counter() - t0)
            res[f"{name}_{nq}_questions"] = latency_stats(xs)
            print(f"[bench] {name} {nq} questions: p50 {res[f'{name}_{nq}_questions']['p50_s']:.3f}s "
                  f"p95 {res[f'{name}_{nq}_questions']['p95_s']:.3f}s", flush=True)
    res["peak_gpu_used_mib"] = peak.stop()
    res["peak_gpu_note"] = "nvidia-smi memory.used of the whole device (engine + Transformers model), sampled every 0.25 s"
    res["torch_max_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    out = pathlib.Path(RUNS_DIR) / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    commit()
    print(json.dumps(res, indent=1), flush=True)
    return res


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    app =modal.App("lv-vjlm-vllm")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    _env = {"HF_HOME": f"{V}/hf", "HF_HUB_CACHE": f"{V}/hf/hub", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{CODE}/src"}
    _env |= {BATCHED_PREFILL_ENV: "1"} if batched_prefill() else {}      # T322: the offline arms build the engine as set at run (unset = off)
    _secrets = [modal.Secret.from_name("lv-hf")]
    _cpu_image = (modal.Image.debian_slim(python_version="3.12")
                  .pip_install(TORCH_CPU, index_url="https://download.pytorch.org/whl/cpu")
                  .pip_install(*PIP_CPU).env(_env))       # unpinned except numpy: UNVERIFIED versions, only file IO
    # `.env` BEFORE the add_local_* steps: Modal refuses build steps after them (T64).
    _vllm_image = (modal.Image.debian_slim(python_version="3.12")
                   .pip_install(VLLM_PIN, TRANSFORMERS_VLLM)
                   .pip_install(*PIP_VLLM_KEPT).env(_env)
                   .add_local_dir(str(ROOT / "src"), f"{CODE}/src", ignore=["**/__pycache__", "**/*.pyc"])
                   .add_local_file(str(ROOT / "scripts/modal_vjlm_confirm.py"), f"{CODE}/scripts/modal_vjlm_confirm.py")
                   .add_local_dir(str(ROOT / "data/charades/sample20"), SAMPLE_DIR_REMOTE, ignore=["*.json"]))

    @app.function(image=_cpu_image, volumes={V: vol}, secrets=_secrets, cpu=4, memory=24 * 1024, timeout=1800, retries=0)
    def extract() -> dict:
        vol.reload()
        r = extract_lm()
        vol.commit()
        return r

    @app.function(image=_vllm_image, gpu=GPU, volumes={V: vol}, secrets=_secrets, cpu=4, memory=24 * 1024, timeout=TIMEOUT_S, retries=0)
    def parity(gpu_util: float, stamp: str) -> dict:
        vol.reload()
        return run_parity(gpu_util, stamp, vol.commit)

    @app.function(image=_vllm_image, gpu=GPU, volumes={V: vol}, secrets=_secrets, cpu=4, memory=24 * 1024, timeout=TIMEOUT_S, retries=0)
    def bench(gpu_util: float, stamp: str) -> dict:
        vol.reload()
        return run_bench(gpu_util, stamp, vol.commit)

    @app.local_entrypoint()
    def extract_main():
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(extract.remote(), indent=1))

    @app.local_entrypoint()
    def parity_main(gpu_util: float = DEFAULT_GPU_UTIL, stamp: str = ""):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        print(json.dumps(parity.remote(gpu_util, stamp), indent=1))
        print(f"report on Volume {VOLUME}: /runs/vjlm_vllm/{stamp}/report.json")

    @app.local_entrypoint()
    def bench_main(gpu_util: float = DEFAULT_GPU_UTIL, stamp: str = ""):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        bench.remote(gpu_util, stamp)
        print(f"bench on Volume {VOLUME}: /runs/vjlm_vllm/{stamp}/bench.json")
