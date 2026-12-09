# SecondLook

SecondLook is a real-time, open-vocabulary camera monitoring and video memory Q&A system built to run on a single cloud GPU ([Modal](https://modal.com) L40S). Point a phone or browser camera at a scene, define plain-English monitoring rules (for example, *"alert me if someone falls"* or *"tell me if someone enters the room"*), receive live alerts with spoken or push notifications, and ask natural-language questions about what happened earlier.

## What It Does

- **Open-vocabulary live monitoring:** Watch for arbitrary user-defined actions and events without retraining a classifier. Multiple rules run simultaneously with flat per-tick latency.
- **Two-stage detection & confirmation:** A fast vision-language proposer (`Qwen3-VL-4B-Instruct-FP8`) scans incoming 4-second windows, and a second-stage confirmation stack (`V-JEPA-LM` + `SAM 3` + `BAC-4B` attribution) verifies candidate events to suppress false alarms.
- **Person tracking & identity:** Multi-person tracking (`YOLOE` + `OSNet` ReID + optional `YuNet`/`ArcFace` face memory) keeps track of who is in the room across frames.
- **Video memory Q&A (Memory v2):** Continuously records periodic scene captions, person captions, and keyframes so you can ask retrospective questions (*"when did someone pick up the cup?"*, *"who was in the room?"*).
- **Voice & push alerts:** Built-in speech-to-text (`Whisper-large-v3-turbo-FP8`), text-to-speech (`Kokoro-82M` / `Indic-Parler-TTS`), and Web Push notifications.
- **Notifications with escalation:** ntfy, Telegram, Slack, Discord, webhook, email and SMS; an unacknowledged Urgent alert escalates to a second set of channels, and signed single-use links acknowledge it. Quiet hours hold Notice alerts.
- **Fewer false alarms:** per-rule sensitivity tiers (balanced, high recall for life-safety rules, high precision), alert ratings, optional calibration from those ratings, and a false-alarm memory that tags (or, if enabled, suppresses) alerts that look like a past false alarm.
- **Richer rules:** time conditions ("for more than 15 seconds", "no one ... for 2 hours", "at night"), floor and furniture zones with enter / exit / dwell, privacy masks, ready-made recipes (eldercare, home security, shop / lab, kitchen), daily routines, and "how many times" counting.
- **Auto-select:** an instruction that describes one person or object ("track the man in the red jacket") selects it without a tap.
- **Daily digest & privacy panel:** an hour-by-hour summary of alerts and activity; forget memory, set retention, see who opened clips and what leaves the service.
- **Several cameras:** up to 4 cameras on the one GPU (`LV_MULTI_CAM`), camera health warnings (no frames, dark or covered, frozen), and an RTSP / ONVIF bridge (`scripts/lv_bridge.py`) for IP cameras.
- **New web app:** `lv-control` serves a mobile-first app at `/ui/` (Home, Activity, Rules, Settings) that reaches the live service through the control origin; the classic dashboard stays available.

## Architecture Overview

SecondLook consists of two Modal apps and lightweight client shells:

1. **Control App (`lv-control`, CPU):** Web app (`/ui/`) and classic console (`/app/`), a proxy to the live service's API (`/live/`), authentication, setup/restore orchestration, push subscription management, and one-click start/stop of the GPU worker.
2. **Live Service (`lv-live`, 1x L40S GPU):** Streams camera frames over WebSocket (`/cam`, `/ws/*`), serves the live dashboard (`/dash`), runs the two-stage alert loop, maintains Memory v2, and scales to zero when stopped.
3. **Client Shells:** WebView / browser-app launchers that point at your deployed `lv-control` HTTPS URL.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full pipeline diagram and module layout.

## Supported Platforms

| Platform | Status | How to Use |
|---|---|---|
| **Any modern browser (PWA)** | Supported | Open `https://<your-control-host>/app/` (Chrome, Edge, Firefox, Safari) |
| **Android (APK)** | Supported | Build `phone/lvapp` with your `CONTROL_URL` and signing key ([docs/APPS.md](docs/APPS.md)) |
| **Windows (Launcher `.exe`)** | Supported | Build `desktop/win/secondlook.cs` with your `CONTROL_URL` ([docs/APPS.md](docs/APPS.md)) |
| **Linux (`.deb` & tarball)** | Supported | Build with `CONTROL_URL=... desktop/linux/build_deb.sh` ([docs/APPS.md](docs/APPS.md)) |
| **iOS native app** | Not supported | Use Safari / Add to Home Screen (PWA) |
| **macOS native app** | Not supported | Use Chrome / Edge / Safari (PWA) |

## Hardware & Cost Expectations

- **Cloud GPU:** 1x NVIDIA **L40S** (48 GB VRAM) on Modal. Measured peak VRAM under the full deployed configuration (proposer + confirm stack + Memory v2 + voice) is **~30.6 GiB / 44.99 GiB**.
- **Idle cost:** `lv-live` scales to `0` containers when stopped (`$0/hr`). While warm, an L40S on Modal costs roughly **~$2.58/hr** (billed per second; check Modal's current pricing).
- **Local machine:** Any laptop/desktop with Python 3.12 (no local GPU required).

## Quick Start

1. **Set up accounts & secrets:** Follow [docs/SETUP.md](docs/SETUP.md) to configure your Modal account, create the required Modal Secrets (by name), request access to gated Hugging Face models, and set `LV_HF_DATASET=<your-hf-user>/<dataset-name>`.
2. **Stage models & engines:** Follow [docs/REPRODUCE_DATASET.md](docs/REPRODUCE_DATASET.md) to populate your Modal Volume and private Hugging Face dataset.
3. **Deploy:** Follow [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) to deploy `lv-live` and `lv-control`:
   ```bash
   modal deploy scripts/modal_live.py
   modal deploy scripts/modal_control.py
   ```
4. **Open the console:** Navigate to your `lv-control` URL, start a live session, and connect a camera.

## Documentation

- [RESULTS.md](RESULTS.md) — Measured benchmark results (URFD, GMDCSA-24, PaSBench-Video, Idle & Multi-Rule Scaling, OVO-Bench, Memory Set D, and deployed runtime)
- [docs/SETUP.md](docs/SETUP.md) — Accounts, Modal Secrets, and gated model access
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Deploying, warming, stopping, and cost control
- [docs/REPRODUCE_DATASET.md](docs/REPRODUCE_DATASET.md) — Rebuilding the private Hugging Face dataset (`code`, `models`, `engines`)
- [docs/APPS.md](docs/APPS.md) — Building the Android APK, Windows launcher, and Linux `.deb`/tarball
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Fetching official benchmark datasets and reproducing results
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture and pipeline stages
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — Environment variables and configuration files
- [docs/LICENCES.md](docs/LICENCES.md) — Repository licence (MIT) and third-party model/dataset licences

## Licence

The SecondLook source code in this repository is licensed under the [MIT License](LICENSE). Third-party model weights and benchmark datasets are not redistributed in this repository and remain subject to their own licences — see [docs/LICENCES.md](docs/LICENCES.md).
