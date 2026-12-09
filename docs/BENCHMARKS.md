# Benchmark Reproduction Guide

Benchmark datasets are **not** redistributed in this repository. Each script below stages data directly onto your Modal Volume `lv-bench` from its official upstream source (cloud-to-cloud, no local video downloads).

Commands marked **Paid GPU** require `LV_MODAL_GPU_OK=1` and run on 1x Modal L40S (unless noted). Estimated costs reflect measured L40S runs.

---

## 1. Staging Official Datasets (CPU Only)

| Dataset | Official Source & Licence | Staging Command (CPU) |
|---|---|---|
| **UR Fall Detection (URFD)** | [fenix.ur.edu.pl/mkepski/ds/uf.html](https://fenix.ur.edu.pl/mkepski/ds/uf.html) (Academic/research) | `modal run scripts/bench_urfd.py::fetch_main` |
| **GMDCSA-24** | Kaggle `gmdcsa-24` (Requires Modal Secret `LV_KAGGLE_SECRET`) | `LV_KAGGLE_SECRET=<secret-name> modal run scripts/bench_charades.py::falls_build_main` |
| **IndoorActionDataset** | [Zenodo 14551902](https://zenodo.org/records/14551902) | `modal run scripts/modal_data.py::main --only idle --force` |
| **PaSBench-Video** | [beingbetter11643/PaSBench-Video](https://huggingface.co/datasets/beingbetter11643/PaSBench-Video) | `modal run scripts/bench_pasbench.py::fetch_main` |
| **OVO-Bench** | [JoeLeelyf/OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) | `modal run scripts/bench_ovobench.py::fetch_main` |
| **Charades** | [prior.allenai.org/projects/charades](https://prior.allenai.org/projects/charades) (Non-commercial research) | `modal run scripts/modal_data.py::main --only charades` |

---

## 2. Running the Benchmarks (Paid GPU)

### Falls: GMDCSA-24 (60 pairs) & URFD Cam0 (70 pairs)
- **Live (two-stage):**
  ```bash
  # GMDCSA-24 (est. ~$0.57, 1 L40S)
  LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config live --set-path configs/bench_falls_v2.json --containers 1

  # URFD Cam0 (est. ~$0.56, 1 L40S)
  LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config live --set-path configs/bench_urfd_v1.json --containers 1
  ```
- **Single-factor confirmation ablation (`proposer_only_n1`, confirm + focus-sam off, `--need-yes 1`):**
  ```bash
  # URFD (est. ~$0.47, 1 L40S)
  LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config proposer_only_n1 --set-path configs/bench_urfd_v1.json --containers 1

  # GMDCSA-24 (est. ~$0.52, 1 L40S)
  LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config proposer_only_n1 --set-path configs/bench_falls_v2.json --containers 1
  ```
- **Paired McNemar comparison (CPU):**
  ```bash
  python scripts/bench_compare.py falls <live_run_dir> <ablation_run_dir>
  ```

### Idle False-Alert Rate & Multi-Rule Scaling
```bash
# 15 min live + 15 min proposer_only + 1/4/8-rule scaling (est. ~$1.77, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_idle_multirule.py::bench_main --idle-minutes 15 --scale-minutes 2

# Matched need_yes=1 idle arm (est. ~$0.87, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_idle_multirule.py::bench_main --arm-set proposer_only_n1 --idle-minutes 15
```

### PaSBench-Video Proactive Safety (133 clips)
```bash
# Full 133 clips, live (est. ~$4.44, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_pasbench.py::bench_main --config live

# Clips <= 60 s (111 clips), proposer_only_n1 (est. ~$1.90, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_pasbench.py::bench_main --config proposer_only_n1 --max-clip-s 60

# Paired comparison & post-hoc confirm-threshold replay (CPU)
python scripts/bench_compare.py pasbench <live_dir> <n1_dir> --max-clip-s 60
python scripts/bench_compare.py thresholds <live_dir>
```

### OVO-Bench Backward Tracing (Memory v2, 60 videos, 143 queries)
```bash
# Full 60 videos / 143 queries (est. ~$1.88, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_ovobench.py::bench_main
```

### Memory v2 Held-Out Set D (82 questions)
```bash
# Set D (est. ~$0.71, 1 L40S)
LV_MODAL_GPU_OK=1 modal run scripts/bench_memory_t305.py::bench_main --rule t323
```

### Deployed Configuration (Memory v2 + Batched Prefill + Voice + Captions)
```bash
# 15 min idle + 70-pair URFD push stream (est. ~$1.34, 1 L40S)
LV_MEMORY_SECRET=1 LV_MEMORY_V2=1 LV_BATCHED_PREFILL=1 LV_MODAL_GPU_OK=1 modal run scripts/bench_deployed.py::bench_main

# File-fed URFD with deployed confirm settings (est. ~$0.56, 1 L40S)
LV_MEMORY_SECRET=1 LV_MEMORY_V2=1 LV_BATCHED_PREFILL=1 LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config live --set-path configs/bench_urfd_v1.json --containers 1
```

### Charades 60-Pair Stratified Live Benchmark
```bash
# 60 pairs across 3 L40S containers (est. ~$1.79)
LV_MODAL_GPU_OK=1 modal run scripts/bench_charades.py::bench_main --config live --limit 60 --containers 3
```
