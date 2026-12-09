# Architecture

SecondLook splits responsibilities into a lightweight **Control Plane** (CPU) and a GPU-backed **Live Service** (1x Modal L40S) that scales to zero when idle.

```
Client (Browser PWA / Android APK / Windows or Linux Launcher)
   │
   ├── HTTPS ──► lv-control (Modal CPU)
   │               ├─ Web app (/ui/), auth, session management, Web Push
   │               ├─ /live/* proxy to lv-live (adds the live key server-side)
   │               ├─ Setup & HF dataset restore orchestration
   │               └─ Start / Warm / Stop lv-live GPU worker
   │
   └── WSS / HTTPS ──► lv-live (Modal 1x L40S GPU)
                         ├─ /cam  (camera ingest at 16 fps)
                         ├─ /dash (live video, overlays, rules, Q&A)
                         ├─ Stage 1: Proposer (Qwen3-VL-4B-Instruct-FP8 via vLLM)
                         ├─ Stage 2: Confirm Stack (V-JEPA-LM + SAM 3 + BAC-4B)
                         ├─ Tracking: YOLOE-26s-seg (TensorRT) + OSNet ReID + YuNet/ArcFace
                         ├─ Memory v2: Periodic scene/person captions + 1 Hz keyframes + PastAsker
                         └─ Voice: Whisper-large-v3-turbo-FP8 (STT) + Kokoro-82M / Indic-Parler-TTS
```

## Key Modules

- `src/secondlook/watch/` — Live monitoring engine:
  - `loop.py` — Main tick loop (2 s step, 4 s sliding windows), rule evaluation, and alert emission.
  - `plan.py` — Natural-language rule parser (splits compound requests into tracked rules).
  - `vllm_backend.py` & `backend.py` — Proposer scoring (`Qwen3-VL-4B-Instruct-FP8`).
  - `confirm.py` & `focus.py` — Second-stage confirmation and SAM 3 mask-focused cropping.
  - `track.py`, `reid.py`, `face.py` — Person detection/tracking, ReID, and optional face memory.
  - `memory.py`, `keyframes.py`, `recall.py` — Memory v2 (scene captions every 4 s, person captions every 6 s, keyframes every 1 s, and `PastAsker` retrospective Q&A).
  - `speech.py`, `tts.py`, `parler_server.py` — Voice input and spoken alert synthesis.
  - `live_server.py`, `web.py`, `static/` — FastAPI/WebSocket server and `/cam`, `/dash`, `/watch` UIs.
  - `notify.py`, `health.py` — Notification channels with escalation and signed acknowledge links; camera health checks.
  - `sensitivity.py`, `suppress.py`, `temporal.py`, `zones.py` — Sensitivity tiers and calibration from ratings, false-alarm memory, time conditions, zones and masks.
  - `recipes.py`, `routines.py`, `counting.py`, `digest.py`, `auto_select.py`, `tick.py` — Rule recipes, daily routines, counting answers, hourly digest, auto-select of a described person, and window scheduling options.
- `src/secondlook/control/` — Control plane (`server.py`, `auth.py`, `jobs.py`, `restore.py`, `weights.py`, `push.py`, `proxy.py` for `/live/*`, `alerting.py` for the service-down check, `static/` with the classic console and the new app under `static/ui/`).
- `scripts/lv_bridge.py` & `cloud/bridge/Dockerfile` — RTSP / ONVIF camera bridge (CPU only).
- `scripts/modal_live.py` & `scripts/modal_control.py` — Modal app definitions and container image specs.
- `scripts/modal_vjlm_confirm.py`, `modal_vjlm_vllm.py`, `modal_vjepa_trt.py`, `modal_sam3_trt.py` — Confirmation stack and TensorRT engine builders.
