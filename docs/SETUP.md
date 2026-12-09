# Setup Guide

## Prerequisites

- Python **3.12** on your local machine (no local GPU required)
- A [Modal](https://modal.com) account with billing enabled (for 1x L40S GPU)
- A [Hugging Face](https://huggingface.co) account and access token (`HF_TOKEN`)

## 1. Install Local CLI Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
modal token new
```

## 2. Request Access to Gated Models

SecondLook uses two gated Hugging Face models. Visit each model card while signed in to your Hugging Face account and accept its licence:

1. **SAM 3:** https://huggingface.co/facebook/sam3
2. **Indic-Parler-TTS:** https://huggingface.co/ai4bharat/indic-parler-tts

All other models in `scripts/modal_hf_export.py::MODELS` are public (see [LICENCES.md](LICENCES.md)).

## 3. Configure Your Private Hugging Face Dataset

SecondLook stores your staged code archive, local weights, and compiled TensorRT engines in a **private** Hugging Face dataset that you own. Never use a public dataset.

```bash
export LV_HF_DATASET="<your-hf-username>/<your-private-dataset>"
```

See [REPRODUCE_DATASET.md](REPRODUCE_DATASET.md) for step-by-step instructions to populate it.

**The dataset is the deploy source.** Setup and Start in the control app download the dataset's code archive
(`code/secondlook-code.tar.gz`) and deploy from it, not from the copy that was uploaded with `lv-control`. To ship a code change,
update the archive (`modal run scripts/modal_hf_export.py::export --what code` from a checkout of the new code); the next Setup or
Start deploys it. A new Modal account is set up from the app alone: Settings, Service, **Cloud account and Setup** (Modal token
pair, Hugging Face token, Run Setup), which also deploys `lv-control` on that account.

## 4. Create Required Modal Secrets (By Name)

Create these Modal Secrets in your Modal workspace (values are never stored in this repository):

| Modal Secret Name | Environment Key(s) | Purpose |
|---|---|---|
| `lv-hf` | `HF_TOKEN` | Hugging Face token (read/write for export, read for deploy) |
| `lv-live-key` | `LV_LIVE_KEY` | Shared bearer key between `lv-control` and `lv-live` |
| `lv-confirm-token` | `LV_CONFIRM_TOKEN` | Internal confirmation service token |
| `lv-memory-key` | `LV_MEMORY_KEY` | 32-byte base64 key for at-rest Memory v2 keyframe encryption |
| `lv-vapid` | `VAPID_PRIVATE_KEY`, `VAPID_PUBLIC_KEY` | Web Push VAPID key pair |
| `lv-control-secret` | `LV_CONTROL_SECRET` | Control app session signing secret |
| `lv-notify` (optional) | `LV_NTFY_*`, `LV_TELEGRAM_*`, `LV_SLACK_WEBHOOK`, `LV_DISCORD_WEBHOOK`, `LV_WEBHOOK_URL`, `LV_SMTP_*`, `LV_TWILIO_*`, `LV_PUBLIC_URL` | Notification channel credentials; attached only when deploying with `LV_NOTIFY_SECRET=1` / `LV_NOTIFY=1` (see [CONFIGURATION.md](CONFIGURATION.md#notification-channels-modal-secret-lv-notify)) |

> Note: When using `lv-control`'s built-in Setup flow (`src/secondlook/control/jobs.py`), missing internal secrets (`lv-confirm-token`, `lv-memory-key`, `lv-vapid`, `lv-control-secret`) are generated automatically on the target Modal account.

## 5. Create Modal Volumes

```bash
modal volume create lv-bench
modal volume create lv-live-data
```
