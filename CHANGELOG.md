# Changelog

## v1.1.6 (2026-12-03)

### Follow a person without tapping
- **A follow is a rule.** "Track this person", "follow the man in the red jacket", "track Dad" or a tap creates a follow that is
  listed under **Rules, Following** with a live picture of the person and its status (following, lost for a moment, out of view,
  not seen yet). It stays on that person through tracker id changes, leaving and coming back, and appearance changes while the
  segmentation mask still covers them, until **Stop following**.
- **Who is meant, without a tap:** an answer to the app's question, a name, the person of the alert you just opened, the one person
  in view, or a description matched among the people the tracker sees (the room plus a close-up of each person, then a second
  yes/no check on the chosen one). When two could fit, the app asks once in words ("I see 2 people: P3 on the left and P4 on the
  right. Which one?") and you answer in words ("the one on the right"). Someone not in view yet: the follow starts when they appear.
- **Live view** draws the segmentation outline of each followed person.
- Fix: a follow with no rule was dropped at the first tracker id change, so the outline vanished after "Following them".

## v1.1.5 (2026-12-02)

### Apps: switch to another Modal account without reinstalling
- **Android (version 1.1):** a saved server address wins over the built-in one; when the address no longer answers (404) the app shows **Set Server URL**. After a Setup on another Modal account, the web app (Settings, Service, Cloud account and Setup) shows that account's app with **Use it on this phone** and **Open it**.
- **Windows and Linux launchers:** ask for the server address when none is set, save it, and `--configure` changes it.
- **Setup** reports the address of the lv-control it deploys on the target account.

## v1.1.4 (2026-12-02)

### Deploys from the cloud
- Setup and Start download the private dataset's code archive and deploy from it, so updating the dataset updates what is deployed, with no laptop involved. When the dataset cannot be read, the code uploaded with `lv-control` is used and the log says so.
- The web app has a **Cloud account and Setup** section (Settings, Service): connect or switch the Modal account, save the Hugging Face token and run Setup with its progress. A new account is set up from the app alone.

## v1.1.3 (2026-12-02)

### Faster Setup on a new account
- Setup (copying the dataset into the account's Volumes) and the deploy's weights fetch check each file's size against `manifest.json` instead of hashing it. A re-run no longer reads back every file already there, and nothing is hashed after a download; a download of the wrong size (a cut transfer) is still deleted and reported.

## v1.1.2 (2026-12-02)

### Tested features on by default
- Every Start now deploys the fastest measured setup: continuous checking with 16 stored frames a second, the async proposer engine, a 336 px proposer input, one GPU lock per engine and frame-synced windows. In testing it brought the alert to the screen in a median of about 0.5 s (from about 0.7 s) and caught 60 of 60 falls.
- The false-alarm memory now acts: an alert that looks like one you rated a false alarm is held back (never on life-safety rules, and only after 3 alerts of that rule were rated true); held alerts stay listed with Undo.
- Each setting can be overridden when deploying `lv-control` (see docs/CONFIGURATION.md). The deployed-configuration benchmark uses the same settings.

## v1.1.1 (2026-12-02)

### The apps open the new web app
- The Android, Windows and Linux apps, and the control service's root address, now open the new web app (`/ui/`) instead of the old control page. `/`, `/app` and `/app/` redirect there (a `?open=cam` and a `#pair=` code are kept), and so do the sign-in hand-back and pairing links.
- The old page's service worker served the old page from its cache first, so an installed app kept showing it. It is replaced by a worker that deletes the old cache, moves any open old page to the new app and removes itself: installed apps switch on their next open, without reinstalling.
- Inside the Android app the new web app now shows the "SecondLook is ready" notification and keeps the app's notification on while the service starts, as the old page did.

## v1.1.0 (2026-12-02)

### Alerts That Reach You
- **Notifications with escalation (`watch/notify.py`):** ntfy, Telegram, Slack, Discord, a generic JSON webhook, SMTP email and Twilio SMS. Level 1 channels get an alert at once; an Urgent alert that nobody acknowledges within the escalation delay (default 90 s) goes to the level 2 channels. Pending escalations survive a restart. Channel credentials come only from the optional Modal Secret `lv-notify` (deploy with `LV_NOTIFY_SECRET=1`) and are never logged or stored. Messages carry no picture unless you turn it on.
- **Acknowledge links:** signed, single-use links that expire after 24 h. Opening a link shows a button; only pressing it acknowledges, so link previews and mail scanners cannot use it up.
- **Alert levels and quiet hours:** each rule is Urgent or Notice. Notice alerts, routine and health messages are held during quiet hours and summarised when they end; Urgent alerts are never held.
- **Evidence card and ratings:** every alert keeps the scores and the gate that let it through, plus an animated clip of its frames. Rate an alert "True alert" or "False alarm" (with a note).
- **Camera health (`watch/health.py`):** warns when a camera sends no frames, is too dark or covered, or is frozen; "dark is OK" can be set per camera.
- **Service-down check:** `lv-control` sends one notice per outage when the live service stops answering during a session (ntfy or webhook, opt-in with `LV_NOTIFY=1`).

### Fewer False Alarms
- **Sensitivity tiers (`watch/sensitivity.py`):** `balanced` keeps the previous gate, `high_recall` lets more alerts through for life-safety rules (picked automatically for wording such as falls or fire), `high_precision` needs two proposer windows in a row ("only if sure"). The tier can be changed per rule.
- **Calibration from ratings:** the confirm threshold of a rule can follow your ratings (adaptive conformal steps that decay back to the tier default and never make a life-safety rule stricter). It runs in `shadow` mode by default (logged, not applied; `LV_ACI`).
- **False-alarm memory (`watch/suppress.py`):** an alert that looks like an alarm you rated false is tagged "Unsure - looks like a past false alarm" (default) or, with `LV_SUPPRESS=on`, suppressed under strict guards (enough rated true alerts, never on life-safety rules). Suppressed alerts stay visible with Undo.
- **Time conditions (`watch/temporal.py`):** "for more than 15 seconds", "no one ... for 2 hours", "has not moved for 10 minutes", "between 11 PM and 6 AM" / "at night".
- **Zones and masks (`watch/zones.py`):** floor zones (by a person's foot point), furniture zones such as a bed or sofa, enter / exit / dwell rules, and privacy masks painted black before any model sees or stores a frame.

### Daily Use
- **Rule recipes (`watch/recipes.py`):** ready-made rule sets for eldercare, home security, shop / lab and kitchen.
- **Routines (`watch/routines.py`):** daily checks such as "remind me if P1 has not taken medicine by 9 PM", counted from the activity memory; a missed routine is reported once a day.
- **Counting (`watch/counting.py`):** "how many times did ..." answers say which source they counted (rule sightings, activity notes or picture checks) and that unseen moments are not counted.
- **Digest (`watch/digest.py`):** an hour-by-hour summary of alerts and activity (`GET /api/memory/digest`).
- **Names (opt-in):** a name on a face-memory person, questions about that person across sessions, and "forget <name>".
- **Privacy panel:** forget this session's or all memory, set alert-history retention, see who opened alert clips, and a list of exactly what leaves the service. Retention also clears notifier rows, ratings, the false-alarm memory and cached clips and digests.

### Cameras
- **Up to 4 cameras on one GPU (`LV_MULTI_CAM`):** each camera has its own rules, zones, health and history; a camera keeps its slot across reconnects and restarts. Requires the in-process confirmer (`LV_LIVE_CONFIRM=inproc`). One camera (the default) runs the same code path as before.
- **RTSP / ONVIF bridge (`scripts/lv_bridge.py`, `cloud/bridge/Dockerfile`):** use an IP camera as a SecondLook camera with no GPU. A still scene is sent as a 2 fps heartbeat and motion switches to the full rate; with `--wake-url` it can wake a stopped service on motion. The access key and camera address are read from the environment, never the command line.
- **Browser motion gate (opt-in, `cam.html?gate=1`):** the same still-scene heartbeat for the browser camera page.
- **Auto-select:** an instruction that describes one person or object ("track the man in the red jacket and tell me when he sits down") selects it without a tap. The route decision was measured on a 40-prompt held-out set: 39/40. `LV_AUTO_SELECT=0` in the live service's environment turns it off.

### New Web App (`/ui/`)
- A new app served by `lv-control` at `/ui/`, with four places: Home, Activity, Rules and Settings. It shows the service state (off, starting, live) and the budget left, plain-language rules with a preview of how the service reads them before saving, certainty in words ("Looks like", "Probably", "Possibly ... please check"), and whether each picture is live, delayed or the last image. A full-screen Urgent alert closes when the alert is acknowledged anywhere.
- `lv-control` forwards the live service's API and sockets (`/live/api/*`, `/live/ws/*`, an allowlist of routes) and adds the live key on the server side, so the browser only holds the control session cookie.
- Plain ES modules with design tokens, light / dark themes, large text, and a component gallery (`/ui/gallery.html`). The classic dashboard stays available under Advanced.

### Latency Options (all off by default)
- `LV_STEP_S=auto` with `LV_KEEP_FPS=16` runs continuous windows instead of the 2 s grid; `LV_PROPOSER_ASYNC=1` runs the proposer on vLLM's async engine with priority scheduling; `LV_PROPOSER_LONG_SIDE`, `LV_ENGINE_LOCKS=1`, `LV_FRAME_SYNC=1`, `LV_TRIGGER_TICK=1` and `LV_SPEC_CONFIRM=1` are further options. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md).
- On by default: alert attribution has its own thread pool and gate rank, and a finisher thread completes an alert's slow steps off the window thread (each has an off switch).

### Fixes
- Rule state: "has not moved for N minutes" measures stillness of a person in view, not absence; zone and absence state are cleared on reset, snooze and camera change; alerts whose confirm returns after a rule's hours are not sent; "9 to 5:30" is read as a daytime range; a changed rating takes back its earlier step.
- Server: the live key is checked before the rate limiter; idle sleep counts activity on every camera; Stop marks the service "stopping" before anything else; the network probe's socket no longer leaks a cancel on client close.
- Privacy: retention purges by alert time and spares the live session; "forget <name>" also reaches scene rows, keyframes, alert clips, notifier rows, ratings and routines.
- Pipeline: continuous windows no longer stop scoring when the proposer is slower than 0.375 s; a hung async proposer call restarts the engine; `lv-control` Start / Setup deploys keep `LV_NOTIFY_SECRET`, `LV_NOTIFY`, `LV_PUSH` and `LV_MULTI_CAM`; named-person questions, counting and routines work when a track is bound before the first face; suppressed alerts are left out of history search.

## v1.0.3 (2026-12-01)

### Critical Runtime-Wiring & Pipeline Bug Fixes
- **Joint proposer+confirmer gate (`loop.py`):** Fixed `p_prop` lookup in `_finish_entry` (`float(p)` instead of `pend.get("p")`) so the joint gate (`px >= 0.55` with proposer `p >= 0.90`) actually fires in live and benchmark runs.
- **Proposer prompt isolation (`vllm_backend.py`, `vlmprobe.py`, `vlmlocal.py`):** Moved `" Answer yes or no."` out of `_requests()` (which also serves `describe()`, `letters()`, and `tags()`) into `yes_no_batch()`, `null_requests()`, and `warm()` only; filtered `YES_WORDS`/`NO_WORDS` to single-token encodings only.
- **Live `gpu_resize` letterbox parity (`modal_vjepa_trt.py`, `modal_vjlm_confirm.py`):** Ported aspect-preserving 384×384 letterbox resize to `preprocess_gpu()` and `preprocess_frames()`, and switched `encode_window()` to `"direct"` on CPU.
- **Live `bac_vllm` & offline BAC-4B parity (`modal_vjlm_confirm.py`, `modal_bac_vllm.py`, `modal_attrib.py`):** Ported conditional `P(A | A or B)` with `P(C) >= 0.5` abstention to `p_yes_from_logprobs()` and synced `modal_attrib.py` (`CROP_SCALE = 1.8`, `"A: yes."`, `p_yes`).
- **Memory v2 & History edge cases (`memory.py`, `history.py`):** Fixed `plan2()` `before`/`after` fallback hijacking time phrases; fixed `parse_clock_range()` single-sided AM/PM and full-day calendar precedence (without double-adding day-part offsets); retained `appearance` rows at lower priority for clothing/appearance queries; populated `labels`/`found`/`timings_ms["verify"]` on uncertain-anchor abstention; fixed `strongest_run()` non-transitive cross-hour tie-break; removed premature `LIMIT limit * 4` in `HistoryStore.search`.

## v1.0.2 (2026-12-01)

### Confirmer, Alert-Gate, Proposer & Per-Person BAC-4B
- **Aspect-preserving V-JEPA-LM preprocessing:** Replaced 384×384 center-crop (which discarded ~44% of 16:9 widescreen edges) with letterbox resize to `384×384`.
- **Joint proposer + confirmer gate:** Added `joint_gate` (`px >= 0.55` when proposer `p_yes >= 0.90`, while keeping `min_p = 0.8`, direction-pair `px > py`, and hard veto below `0.55`).
- **Live proposer formatting:** Added leading-space yes/no token variants and ensured live proposer prompts end with `" Answer yes or no."`.
- **SAM-vs-Tracker staleness fix:** Capped `sam_primary_s = 0.6` (`<= ATTRIB_BOX_GAP_S`) so stale SAM boxes never shadow fresh tracker boxes.
- **BAC-4B per-person scoring:** Switched from raw 3-way softmax to conditional `P(A)/(P(A)+P(B))` with `P(C) >= 0.5` abstention and widened `CROP_SCALE` to `1.8`.

### Memory v2 & Episodic Video RAG
- **Removed 90s `appearance` pollution** from `context()` notes and `res["labels"]`.
- **Deterministic clock-range parser** (`parse_clock_range`) in `resolve_time2()`.
- **Chronological `before`/`after` frame ordering** in `near_pick()`, wider `ANCHOR_SPAN_S = 20.0 s`, broader chronological timeline notes (`±45 s`), and uncertain-anchor abstention.
- **Run-level verification & `also_ms` precision gate:** Widened `VERIFY_RUN_GAP_S = 6.0 s`, ranked runs by `(round(max_p, 2), len(run), -min_rank)`, gated `also_ms` with `p >= max(0.65, top_p - 0.15)`, suppressed `"Also seen at ..."` on negative answers, and added tracker-grounded `who` context.

## v1.0.1 (2026-12-01)
- Strict person filtering, deictic current-person resolution, deterministic calendar date parsing, irregular verb lemmatization, cross-day recency tie-breaking, and `GET /api/history/search`.

## v1.0.0 (2026-12-01)
- Initial clean release of SecondLook with generic first-launch Server URL installers (`SecondLook.apk`, `SecondLook.exe`, `secondlook_1.0.0_all.deb`, `SecondLook-linux.tar.gz`).
