# Deployment Guide

## Prerequisites

Complete [SETUP.md](SETUP.md) and [REPRODUCE_DATASET.md](REPRODUCE_DATASET.md) first so your Modal Secrets, Volumes, and TensorRT engines are in place.

## 1. Deploy the Live Service (`lv-live`)

```bash
export LV_HF_DATASET="<your-hf-username>/<your-private-dataset>"
LV_MEMORY_SECRET=1 LV_MEMORY_V2=1 LV_BATCHED_PREFILL=1 modal deploy scripts/modal_live.py
```

- **Cold start (1x L40S):** ~115–182 s depending on cache state.
- **Peak GPU memory:** ~29.5–30.6 GiB / 44.99 GiB on L40S.
- **Idle cost:** `0` running containers when stopped (`$0/hr`).

## 2. Deploy the Control App (`lv-control`)

```bash
modal deploy scripts/modal_control.py
```

Note the HTTPS URL printed by Modal for `lv-control` (for example, `https://<workspace>--lv-control-serve.modal.run/app/`). Use this URL as `CONTROL_URL` when opening the PWA or building the Android/desktop clients ([APPS.md](APPS.md)).

## 3. Warming & Stopping Containers

You can start and stop `lv-live` directly from the `lv-control` web UI, or from the CLI:

```bash
# Keep 1 L40S container warm for 30 minutes (paid GPU: ~$2.58/hr while warm)
modal run scripts/modal_live.py::warm --minutes 30

# Immediately scale back to 0 and stop running containers
modal run scripts/modal_live.py::stop

# Print the phone (/cam) and dashboard (/dash) URLs
modal run scripts/modal_live.py::urls

# CPU-only startup/import check (no GPU)
modal run scripts/modal_live.py::check
```

## 4. Verify Zero Running GPU Containers

Always verify no GPU containers are left running when you finish a session:

```bash
modal app list
```
