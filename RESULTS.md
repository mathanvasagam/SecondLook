# Benchmark Results

All results below were measured on **1x NVIDIA L40S** (48 GB VRAM) on Modal unless noted otherwise. Every metric, interval, and caveat is reported verbatim from the measured runs. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for dataset staging and reproduction commands.

---

## 1. Fall Detection: GMDCSA-24 & URFD (Two-Stage vs Proposer-Only)

Single-run evaluations on **GMDCSA-24** (`configs/bench_falls_v2.json`, 60 pairs: 30 Fall, 30 ADL) and **URFD Cam0** (`configs/bench_urfd_v1.json`, 70 pairs: 30 Fall, 40 ADL, clip-level `[0.0, length_s]` intervals).

| Dataset | Configuration | Caught (Recall) | Wilson 95% CI | Tight `[s, e]` | Negatives w/ Alert (FPR) | Wilson 95% CI | Tick p50 / p95 | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| **GMDCSA-24** (60p) | `live` (two-stage) | **28 / 30** (`93.3%`) | `78.7–98.2%` | `23` | **1 / 30** (`3.3%`) | — | `0.10 / 0.38 s` | `30,188 MiB` |
| **GMDCSA-24** (60p) | `proposer_only_n1` (`need_yes=1`) | 29 / 30 (`96.7%`) | `83.3–99.4%` | `24` | 2 / 30 (`6.7%`) | `1.8–21.3%` | `0.10 / 0.34 s` | `30,211 MiB` |
| **GMDCSA-24** (60p) | `proposer_only` (`need_yes=2`) | 22 / 30 (`73.3%`) | — | `6` | 0 / 30 (`0.0%`) | — | `0.10 / 0.31 s` | `30,210 MiB` |
| **URFD Cam0** (70p) | `live` (two-stage) | **26 / 30** (`86.7%`) | `70.3–94.7%` | `6` | **9 / 40** (`22.5%`) | — | `0.08 / 0.38 s` | `30,215 MiB` |
| **URFD Cam0** (70p) | `proposer_only_n1` (`need_yes=1`) | 26 / 30 (`86.7%`) | `70.3–94.7%` | `7` | 16 / 40 (`40.0%`) | `26.3–55.4%` | `0.07 / 0.27 s` | `29,453 MiB` |
| **URFD Cam0** (70p) | `proposer_only` (`need_yes=2`) | 7 / 30 (`23.3%`) | — | — | 9 / 40 (`22.5%`) | — | `0.08 / 0.28 s` | `30,210 MiB` |

- **Paired single-factor ablation (`live` vs `proposer_only_n1`, exact two-sided McNemar):**
  - **URFD:** Caught `26` vs `26` (discordant `0 / 0`, `p = 1.0`); negatives with an alert `9` vs `16` (`live`-only `0`, `n1`-only `7`, **`p = 0.016`**). With the gate matched, the confirm stage removes `7` of `16` URFD false-alarm clips (`40.0% → 22.5%`) with no recall loss.
  - **GMDCSA-24:** Caught `28` vs `29` (discordant `0 / 1`, `p = 1.0`); negatives with an alert `1` vs `2` (discordant `0 / 1`, `p = 1.0`).
- **Caveats:**
  - `proposer_only` (`need_yes=2`) changes two factors at once (confirm off AND `need_yes` defaults from `1` to `2`). Because URFD clips are `3.7–7.2 s` long and the first window ends at `4 s`, most cannot reach a second window inside `[0, length + 2 s]`. Use `proposer_only_n1` for the single-factor confirmation ablation.
  - On URFD `live`, `6 / 26` caught alerts lie inside `[0, length]` and `20 / 26` in `(length, length + 2 s]` (the set's `after_s`).

---

## 2. Idle False-Alert Rate & Multi-Rule Scaling

Stream of `109` IndoorActionDataset clips (`48` `no_action`, `61` `watching tv`; `14,387` frames at `16 fps`, pushed at `1x` real time, `0` dropped, `0` decode errors). Rules: *falls; drinks from a cup, glass or bottle; smokes; opens a door*.

| Arm | Duration | False Alerts | Rate (Poisson 95% Upper Bound) | Tick p50 / p95 | Peak GPU |
|---|---|---|---|---|---|
| `live_4rules_idle` | `15.0 min` (`449` ticks) | **0** | `0.0 / h` (`<= 12.0 / h`) | `0.123 / 0.142 s` | `29,885 MiB` |
| `proposer_only_4rules_idle` (`need_yes=2`) | `15.0 min` (`449` ticks) | **0** | `0.0 / h` (`<= 12.0 / h`) | `0.097 / 0.129 s` | `29,885 MiB` |
| `proposer_only_n1_4rules_idle` (`need_yes=1`) | `15.0 min` (`449` ticks) | **0** | `0.0 / h` (`<= 12.0 / h`) | `0.118 / 0.135 s` | `29,426 MiB` |
| `scale_1rule` (`live`) | `2.0 min` | `0` | — | `0.095 / 0.109 s` | `29,885 MiB` |
| `scale_4rules` (`live`) | `2.0 min` | `0` | — | `0.097 / 0.107 s` | `29,885 MiB` |
| `scale_8rules` (`live`) | `2.0 min` | `0` | — | `0.098 / 0.110 s` | `29,885 MiB` |

- **Caveats:** The idle stream is a concatenation of short clips (cuts every `2.4–45.7 s`), not one continuous recording; `0` events in `0.25 h` bounds the rate at `12.0 / h` and does not separate the confirm stage from the proposer on idle video.

---

## 3. PaSBench-Video Proactive Safety

`configs/bench_pasbench_v1.json` (`133` clips: `33` Healthcare risk, `50` Daily Life risk, `50` Daily Life no_risk). Single open-ended rule at media second `0`: *"tell me when a safety hazard or dangerous situation occurs"* (no per-clip hint).

- **Full `live` run (`130 / 133` scored; `3` clips of `397.9–526.5 s` hit the `300 s` per-video timeout):**
  - Healthcare: `any_hit` **12 / 33** (`36.4%`, Wilson 95% CI `22.2–53.4%`), `pre_accident` `1 / 33`, `first_hit@1` `0 / 33`.
  - Daily Life: `any_hit` **7 / 47** (`14.9%`, `7.4–27.7%`), `pre_accident` `3 / 47`, `first_hit@1` `2 / 47`, FPR **4 / 50** (`8.0%`, `3.2–18.8%`).
  - Overall: `any_hit` **19 / 80** (`23.8%`, `15.8–34.1%`), `pre_accident` **4 / 80** (`5.0%`, `2.0–12.2%`), `first_hit@1` **2 / 80** (`2.5%`, `0.7–8.7%`), FPR `4 / 50`, precision `0.83`, F1 `0.369`, tick p50/p95 `0.086 / 0.107 s`, GPU peak `30,189 MiB`.
  - Including the `3` timed-out clips (`bench_compare.py pasbench --with-timeouts`): overall `any_hit` `19 / 83` (`22.9%`), `pre_accident` `4 / 83`.
- **Paired on clips `<= 60 s` (`111` clips: `72` risk, `39` no_risk, exact McNemar):**

| Outcome (`111` clips) | `live` | `proposer_only_n1` | Discordant (`live`-only / `n1`-only) | `p` |
|---|---|---|---|---|
| `any_hit` (`72` risk) | `19 / 72` (`26.4%`, `17.6–37.6%`) | `64 / 72` (`88.9%`, `79.6–94.3%`) | `1 / 46` | `< 1e-6` |
| `pre_accident` (`72`) | `4 / 72` (`5.6%`) | `51 / 72` (`70.8%`) | `0 / 47` | `< 1e-6` |
| `first_hit@1` (`72`) | `2 / 72` (`2.8%`) | `41 / 72` (`56.9%`) | `0 / 39` | `< 1e-6` |
| False positive (`39` no_risk) | `1 / 39` (`2.6%`, `0.5–13.2%`) | `24 / 39` (`61.5%`, `45.9–75.1%`) | `0 / 23` | `< 1e-6` |
| Precision / F1 | `0.95` / `0.413` | `0.73` / `0.800` | — | — |

- **Post-hoc confirm-threshold replay (CPU, from logged `p_x` on `130` scored clips; only `0.8` was set before the run):**

| Confirm Threshold | `any_hit` (`80` risk) | `pre_accident` | `first_hit@1` | False Positive (`50` no_risk) | Precision | F1 |
|---|---|---|---|---|---|---|
| **0.8 (run)** | **19** (`23.8%`) | **4** | **2** | **4** (`8.0%`) | `0.83` | `0.369` |
| 0.7 | 34 (`42.5%`) | 14 | 8 | 11 (`22.0%`) | `0.76` | `0.544` |
| 0.6 | 44 (`55.0%`) | 19 | 9 | 11 (`22.0%`) | `0.80` | `0.652` |
| 0.5 | 54 (`67.5%`) | 24 | 12 | 18 (`36.0%`) | `0.75` | `0.711` |
| 0.4 | 61 (`76.3%`) | 31 | 17 | 20 (`40.0%`) | `0.75` | `0.758` |
| 0.3 | 65 (`81.3%`) | 39 | 28 | 25 (`50.0%`) | `0.72` | `0.765` |
| 0.2 | 68 (`85.0%`) | 51 | 36 | 30 (`60.0%`) | `0.69` | `0.764` |
| 0 (every proposer fire) | 66 (`82.5%`) | 53 | 40 | 33 (`66.0%`) | `0.67` | `0.737` |

- **Caveats:** Protocol covers 2 of 4 domains (`133` of `740` videos) and evaluates timing only (not warning-content scoring). Thresholds below `0.8` are post-hoc replays, not tuned runs.

---

## 4. OVO-Bench Backward Tracing (Memory v2)

`configs/bench_ovobench_v1.json` (`60` videos, `143` queries: `EPM` 89, `ASI` 20, `HLD` 34; query time `<= 600 s`).

- **P1 (primary — options shown at answer time via `PastAsker.ask(answer_note=...)`):**
  - **EPM:** `43 / 89` (`48.3%`, Wilson 95% CI `38.2–58.5%`)
  - **ASI:** `11 / 20` (`55.0%`, `34.2–74.2%`)
  - **HLD:** `19 / 34` (`55.9%`, `39.5–71.1%`)
  - **Mean of tasks:** `53.1%` (pooled `73 / 143 = 51.0%`, `42.9–59.1%`); false abstention on EPM + ASI `3 / 109 = 2.8%`; ask latency p50/p95 `1.24 / 1.70 s`.
- **P2 (bare question, LM judge):** EPM `24 / 89` (`27.0%`), ASI `0 / 20`, HLD `19 / 34` (`55.9%`), mean `27.6%`.
- **Answer-free baselines on the same 143 queries:** chance `27.4 / 25.4 / 28.9%`; always option 0 `44.9 / 25.0 / 55.9%`.
- **Caveats:** Seeded 143-query subset (`<= 600 s`), not the full benchmark; the system answers from its memory (scene caption every `4 s`, keyframe every `1 s`, re-look at up to `8` stored frames) rather than the raw video; `ASI` (`n = 20`) Wilson intervals span ~40 percentage points.

---

## 5. Memory v2 Held-Out Set D & Charades Stratified

- **Memory v2 Set D (`assets/eval/memory_t323_questions.json`, 82 questions):**
  - `pass_grounded`: **24 / 82** (`29.3%`, Wilson 95% CI `20.5–39.9%`), `185` rows.
  - By kind: `who 3/14`, `negative 10/14`, `when 5/16`, `time_window 5/14`, `object 1/2`, `before 0/5`, `after 0/3`, `repeat 0/14`.
  - Ask latency: p50 `2.269 s`, p95 `2.667 s`.
- **Charades 60-pair stratified live (`configs/bench_charades_v1.json --limit 60`, 3 L40S):**
  - Caught **32 / 40** positives (`80.0%`, Wilson 95% CI `65.2–89.5%`), tight `[s, e]` `32 / 32`, negatives with an alert `2 / 20` (`10.0%`), `0.26` false alerts / video-min, tick p50/p95 `0.10 / 0.13 s`, GPU peak `30,209 MiB`.

---

## 6. Deployed Configuration & Runtime

Full deployed configuration (`LV_MEMORY_SECRET=1 LV_MEMORY_V2=1 LV_BATCHED_PREFILL=1`: Memory v2 + batched prefill + Kokoro TTS + captions + 1 Hz keyframes + face memory):

- **Cold start & VRAM (1 L40S):** Ready in `115.9–181.9 s` (`120.4 s` in `bench_deployed.py`); peak GPU memory **`29.46–30.83 GiB / 44.99 GiB`** (`30,608 MiB` idle, `30,828 MiB` URFD).
- **Live E2E (`scripts/modal_live.py` with `LV_BATCHED_PREFILL=1`):** `3 / 3` own-rule clips passed at `16.0 fps`, window median `0.1048–0.1178 s`, alert latency `0.121–0.144 s`.
- **Deployed idle (`bench_deployed.py`, 15.0 min, 4 rules, `14,387` frames at `16 fps`):** **0 false alerts** (Poisson 95% upper bound `12.0 / h`), tick p50/p95 **`0.148 / 0.400 s`**, GPU peak `30,608 MiB`, with `218` scene captions, `900` keyframes, `58` person captions, `42` appearance captions, and `318` memory records recorded concurrently.
- **Deployed URFD (`bench_deployed.py`, real-time 16 fps push into one running service):** `70 / 0 / 0`, caught **30 / 30** (`100.0%`, Wilson 95% CI `88.6–100.0%`, tight `22`), negatives with an alert **14 / 40** (`35.0%`, CI `22.1–50.5%`), tick p50/p95 `0.08 / 0.35 s`, GPU peak `30,828 MiB`.
- **File-fed URFD with deployed confirm settings (`bench_charades.py`, `LV_BATCHED_PREFILL=1`, fresh system per clip):** `70 / 0 / 0`, caught **25 / 30** (`83.3%`, CI `66.4–92.7%`, tight `7`), negatives with an alert **9 / 40** (`22.5%`, CI `12.3–37.5%`), tick p50/p95 `0.08 / 0.36 s`, GPU peak `30,331 MiB`.
- **Caveat:** `bench_deployed.py` (real-time push + background memory/captions) and file-fed `bench_charades.py` differ in both feeding mode and background work, so they are not a matched single-factor comparison.
