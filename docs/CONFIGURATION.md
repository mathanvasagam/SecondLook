# Configuration Reference

## Environment Variables

| Variable | Where Used | Description |
|---|---|---|
| `LV_HF_DATASET` | `restore.py`, `weights.py`, `modal_hf_export.py`, `modal_hf_backup.py` | **Required** for HF dataset export/restore: `<hf-user>/<dataset-name>` (must be a private HF dataset). |
| `CONTROL_URL` / `LV_CONTROL_URL` | `desktop/linux/build_deb.sh`, `desktop/win/secondlook.cs`, `phone/lvapp/app.conf` | **Required** HTTPS URL of your deployed `lv-control` app (e.g. `https://<workspace>--lv-control-serve.modal.run/app/`). |
| `LV_MODAL_GPU_OK` | All GPU benchmark & engine build scripts | Safety guard: must be set to `1` to launch paid GPU Modal runs. |
| `LV_MEMORY_V2` | `modal_live.py`, `control/jobs.py` | Set to `1` to enable Memory v2 (periodic captions, 1 Hz keyframes, `PastAsker`). |
| `LV_MEMORY_SECRET` | `modal_live.py` | Set to `1` to mount the `lv-memory-key` Modal Secret for at-rest keyframe encryption. |
| `LV_BATCHED_PREFILL` | `modal_live.py`, `modal_vjlm_confirm.py` | Set to `1` to enable batched prefill on BAC-4B and V-JEPA-LM. |
| `LV_PROPOSER_GIB` | `modal_live.py` | VRAM budget (GiB) for the proposer (`Qwen3-VL-4B-Instruct-FP8`); default `10.2`. |
| `LV_ATTRIB_GIB` | `modal_vjlm_confirm.py` | VRAM budget (GiB) for BAC-4B; default `11.26` with batched prefill (`10.7` without). |
| `LV_VJLM_GIB` | `modal_vjlm_confirm.py` | VRAM budget (GiB) for V-JEPA-LM; default `5.28` with batched prefill (`4.95` without). |
| `LV_YOLO_ENGINE` | `modal_live.py` | Set to `1` (default) to use the compiled TensorRT YOLOE engine on the Volume. |
| `LV_TRT_GPU` | `modal_vjepa_trt.py`, `modal_sam3_trt.py` | Target GPU tag for TensorRT builds (e.g. `L40S`). |
| `LV_KAGGLE_SECRET` | `bench_charades.py`, `modal_data.py` | Name of the Modal Secret holding Kaggle credentials (for GMDCSA-24). |

## Feature Switches

Switches read by `lv-live` are set in the environment of `modal deploy scripts/modal_live.py` (or of the `lv-control` deploy, which forwards the ones marked below); `modal_live.py` copies each one that is set into the container. Unset means the default.

| Variable | Where Used | Description |
|---|---|---|
| `LV_MULTI_CAM` | `modal_live.py`, `control/jobs.py` | Number of cameras watched on the one GPU, `1`-`4` (default `1`). Values above `1` need `LV_LIVE_CONFIRM=inproc`. Forwarded by `lv-control` Start / Setup deploys. |
| `LV_NOTIFY_SECRET` | `modal_live.py`, `control/jobs.py` | Set to `1` to attach the optional Modal Secret `lv-notify` (notification channel credentials, below) to `lv-live`. Without it, notifications have no channel. Forwarded by `lv-control`. |
| `LV_NOTIFY` | `modal_control.py`, `watch/live_server.py` | On `lv-control`: set to `1` to attach `lv-notify` for the service-down check (and to pass `LV_NOTIFY_SECRET=1` to the live deploy). On `lv-live`: `0` turns the notifier off (default on). |
| `LV_SUPPRESS` | `watch/suppress.py` | False-alarm memory: `off`, `tag` (a look-alike of a rated false alarm is marked "Unsure") or `on` (it is held back, never on life-safety rules and only after 3 rated true alerts; held alerts stay listed with Undo). The control app deploys `on`; module default `tag`. |
| `LV_ACI` | `watch/sensitivity.py` | Calibration of a rule's confirm threshold from ratings: `off`, `shadow` (default: logged, not applied) or `on`. |
| `LV_AUTO_SELECT` | `watch/auto_select.py` | `0` turns off auto-select of a described person or object (default on). Set it when deploying the live service; it is passed into the container. |
| `LV_AUTO_SELECT_P` | `watch/auto_select.py` | Proposer P(yes) needed to route an instruction to auto-select, `0`-`1` (default `0.5`). Set it when deploying, as `LV_AUTO_SELECT`. |
| `LV_LIVE_DATA_VOLUME` | `modal_live.py` | Name of the Modal Volume holding alert history and memory (default `lv-live-data`); a test deploy can keep its own. |
| `LV_VIDEO_CREDIT_S` | `watch/live_server.py` | Seconds of video the dashboard relay may have in flight (default `0.4`). |

## Latency Options

Every Start from the control app deploys the best measured setup: `LV_STEP_S=auto`, `LV_KEEP_FPS=16`, `LV_PROPOSER_ASYNC=1`,
`LV_PROPOSER_LONG_SIDE=336`, `LV_ENGINE_LOCKS=1`, `LV_FRAME_SYNC=1` (`control/jobs.py` `FEATURE_DEPLOY`). Set any of them when you
deploy `lv-control` to override it (for example `LV_STEP_S=2` for the 2 s grid). The defaults below are the module defaults, used when
the live service is deployed by hand without them.

| Variable | Where Used | Description |
|---|---|---|
| `LV_STEP_S` | `watch/tick.py` | Window step in seconds (`0.1`-`4.0`) or `auto` for continuous windows (the next starts when the previous returns). Default: the 2 s grid. |
| `LV_STEP_MIN_S` | `watch/tick.py` | With `auto`: shortest time between two window starts (default `0.25`). |
| `LV_PROPOSER_DUTY` | `watch/tick.py` | With `auto`: largest share of wall time the proposer may take (default `0.75`, range `0.05`-`0.95`). |
| `LV_KEEP_FPS` | `watch/tick.py`, `watch/build.py` | Frames stored per second for the windows (default `4`; `16` suits continuous windows). |
| `LV_TRIGGER_TICK` | `watch/tick.py` | `1`: a sudden change in a person's tracker box runs a window at once (needs the tracker). |
| `LV_PROPOSER_ASYNC` | `watch/vllm_backend.py` | `1`: run the proposer on vLLM's async engine with priority scheduling instead of the offline engine. |
| `LV_PROPOSER_LONG_SIDE` | `watch/vllm_backend.py` | Longest side, in pixels, of frames sent to the proposer (default `448`; smaller means fewer image tokens). |
| `LV_ENGINE_LOCKS` | `watch/loop.py`, `watch/confirm.py` | `1`: one GPU lock per engine instead of one shared lock, so the encoder can run beside the proposer. |
| `LV_FRAME_SYNC` | `watch/loop.py` | `1`: with continuous windows, start each window right after a new frame is stored. |
| `LV_SPEC_CONFIRM` | `watch/loop.py` | `1`: submit a window's confirm before the proposer for rules whose last proposer read was at least `LV_SPEC_P` (default `0.3`). |
| `LV_CONFIRM_RESERVE`, `LV_ALERT_FINISHER`, `LV_SUPPRESS_PREFETCH`, `LV_ALERT_ATTRIB_RANK`, `LV_SECOND_SHADOW_AFTER`, `LV_VJLM_PROMPT_CACHE` | `watch/confirm.py`, `watch/loop.py`, `modal_vjlm_confirm.py` | Alert-path changes that are on by default; set any of them to `0` to restore the earlier behaviour. |

## Notification Channels (Modal Secret `lv-notify`)

Create the optional Modal Secret `lv-notify` with the keys of the channels you want, then deploy with `LV_NOTIFY_SECRET=1` (`lv-live`) and `LV_NOTIFY=1` (`lv-control`). Values are never logged, returned by the API or written to disk. Which channel is level 1 or level 2 (escalation) is chosen in the app.

| Channel | Keys |
|---|---|
| ntfy | `LV_NTFY_TOPIC`, `LV_NTFY_TOKEN` (access token), optional `LV_NTFY_URL` (default `https://ntfy.sh`) |
| Telegram | `LV_TELEGRAM_TOKEN`, `LV_TELEGRAM_CHAT` |
| Slack | `LV_SLACK_WEBHOOK` |
| Discord | `LV_DISCORD_WEBHOOK` |
| Webhook (JSON) | `LV_WEBHOOK_URL` |
| Email (SMTP, STARTTLS) | `LV_SMTP_HOST`, `LV_SMTP_FROM`, `LV_SMTP_TO`, optional `LV_SMTP_PORT` (default `587`), `LV_SMTP_USER`, `LV_SMTP_PASS` |
| SMS (Twilio) | `LV_TWILIO_SID`, `LV_TWILIO_TOKEN`, `LV_TWILIO_FROM`, `LV_TWILIO_TO` |
| Acknowledge links | optional `LV_PUBLIC_URL`: the https origin used in links (default: the host of an authenticated dashboard request) |

The `lv-control` service-down check reads `LV_NTFY_URL`, `LV_NTFY_TOPIC`, `LV_NTFY_TOKEN` and `LV_WEBHOOK_URL` from the same Secret.

## RTSP Bridge (`scripts/lv_bridge.py`)

| Variable | Description |
|---|---|
| `LV_LIVE_KEY` | The live access key (read from the environment, never the command line). |
| `LV_RTSP_URL` | Camera address, e.g. `rtsp://user:pass@<camera-ip>:554/stream1` (keeps the camera password out of the process list). |
| `LV_CONTROL_TOKEN` | Optional wake token for `--wake-url`; default: derived from `LV_LIVE_KEY`. |

Docker: `docker build -f cloud/bridge/Dockerfile -t lv-bridge .`, then `docker run --rm --env-file bridge.env lv-bridge --url https://<your-live-host> --name front-door [--wake-url https://<your-control-host>]`, with `bridge.env` (mode `600`) holding `LV_LIVE_KEY` and `LV_RTSP_URL`.

## Configuration Files (`configs/`)

- `configs/control.yaml` — Control app settings (timeouts, defaults).
- `configs/face.yaml` — Face detection and recognition thresholds.
- `configs/history.yaml` — Alert history retention and storage settings.
- `configs/ledger.json` — Rule/alert ledger configuration.
- `configs/bench_*.json` — Fixed benchmark split definitions for URFD, GMDCSA-24, Charades, PaSBench-Video, and OVO-Bench.
