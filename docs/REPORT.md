# Comprehensive Project Report

**Eye-Movement Biometric Identification Using Binocular Gaze Dynamics and Deep Learning**

| | |
|---|---|
| **Author** | FOZIA (Roll No. 25MAM012) |
| **Supervisor** | Prof. Suraiya Jabin |
| **Department** | Computer Science, Jamia Millia Islamia, New Delhi |
| **Degree** | M.Sc. AI & ML (Session 2025–2027) |
| **Companion document** | [`docs/PREPROCESSING.md`](PREPROCESSING.md) — deep dive on missing values, interpolation, gap handling and window quality rules |

> **How to read this report.** Every number quoted here was read directly from the
> repository artifacts (`results/reports/*.csv|json`, `results/cache/*.npz`,
> `results/sequences/*.npz`, source code under `src/`) or recomputed from
> `data/*.csv` during verification. Where a claim could not be verified from an
> artifact it is marked *(inference)*. Source files are cited inline as `filename`.

---

## 1. Executive Summary

This project performs **closed-set multiclass biometric identification of 407 people**
from binocular eye movements recorded in VR. The pipeline turns ~105 million raw
gaze samples (5,020 recordings, GazeBaseVR, 250 Hz) into 100,321 labelled
2-second training windows, trains three deep architectures on a 407-way
cross-entropy objective, and evaluates them at three aggregation levels
(window → recording → participant).

**Headline results (test split, 909 recordings / 18,164 cached windows):**

| Level | Metric | Result | Source |
|---|---|---|---|
| Isolated 2 s window | Top-1 (CNN) | **19.80 %** | `id_cnn_binocular_test_evaluation.csv` |
| Full recording (probability voting) | Top-1 (CNN) | **46.86 %** (Top-5 71.84 %, Top-10 79.87 %) | same |
| All test recordings of a participant | Top-1 (fusion) | **60.20 %** | `mc_v2_fusion_results.csv` |
| Genuine/impostor verification | ROC-AUC / EER (Transformer) | **88.03 % / 20.50 %** | `model_comparison.csv` |
| Binocular vs. monocular | AUC gain | **+6 to +8 AUC points** | `model_comparison.csv` |

Chance level is 1/407 ≈ 0.24 %.

**Key design facts:**

- Missing gaze samples are handled by **row removal + linear interpolation with a
  limit of 5 samples (20 ms)**, plus a **window-quality rule that discards any
  2-second window whose missing-data rows exceed 5 % (>25 of 500 rows)**.
  See `docs/PREPROCESSING.md` — *interpolation **is** used; see §14 caveats*.
- Windows: **500 samples (2.0 s) wide, step 250 samples (1.0 s), 50 % overlap**;
  final training cache keeps **at most 20 windows per recording**.
- Split is **recording-level stratified**: 3,202 / 909 / 909 recordings, all 407
  participants present in every partition, no window-level leakage.
- The **1D Residual CNN** is the flagship model for identification (best Top-k);
  the **Transformer** is marginally best on verification AUC/EER (§9).

---

## 2. Repository Structure — What Is Done Where

```
Minor Project/
├── src/                              # Core package (tracked)
│   ├── config.py                     # Paths, SAMPLING_RATE=250, WINDOW_SIZE=500,
│   │                                 #   STEP_SIZE=250, NUM_CLASSES=407, batch/lr/wd
│   ├── dataset.py                    # to_channels() 7→6 feature derivation,
│   │                                 #   GazeWindowDataset (z-score + jitter),
│   │                                 #   GazeDataManager (cache loading, split maps,
│   │                                 #   train-only normalization stats)
│   ├── models.py                     # GazeCNN, GazeCNNGRU, GazeTransformer, build_model()
│   └── metrics.py                    # Top-k / macro metrics, CMC curve
├── data/                             # 5,020 raw GazeBaseVR CSVs (gitignored, ~11.4 GB)
├── results/
│   ├── processed_recordings/         # Stage 02 output: 5,020 *.csv.gz (gitignored)
│   ├── sequences/                    # Stage 03 output: 5,020 *.npz windows (gitignored)
│   ├── sequences_gap_cleaned_20ms/   # Gap-segmentation experiment (built, not canonical)
│   ├── sequences_gap_cleaned_50ms/   # Gap-segmentation experiment (built, not canonical)
│   ├── sequences_gap_cleaned_10ms/   # Empty (abandoned)
│   ├── sequences_mask_aware_*/       # Empty (all runs failed — §11.3)
│   ├── missingness_masks/            # 5,020 *_mask.csv.gz (per-row missingness masks)
│   ├── cache/                        # Stage 05 output: mc_all_20_v1.npz + variants
│   ├── models/                       # Checkpoints *.pt (gitignored)
│   ├── reports/                      # ALL metrics/manifests/summaries (tracked)
│   └── figures/                      # Charts, CMC curves (tracked)
├── main.ipynb                        # 11-section master notebook (§10)
├── train.py                          # CLI training runner (§5.6)
├── evaluate.py                       # CLI evaluation engine (§5.7)
├── predict.py                        # Single-recording identification demo (§5.8)
├── demo_identification.py            # Cohort-sweep / ensemble demo (§5.8)
├── participant_details.xlsx          # Participant metadata workbook (dimensions unverified — openpyxl not installed)
├── requirements.txt, README.md, .gitignore
└── docs/REPORT.md, docs/PREPROCESSING.md   # This report + preprocessing deep dive
```

**Git history (5 commits, clean `main`):**

```
7b54740 feat: add full 407-participant cohort demo with 3-model ensemble + visualization
201f6f6 results: add trained model evaluation reports and figures (25 epochs, all 3 architectures)
cb08fbf fix: ensure validation batch tensor is moved to target device before normalization
21ad469 feat: add interactive biometric identification demo script predict.py
3a14897 feat: initialize thesis codebase for binocular gaze biometric identification
```

**Tracked vs. ignored.** 90 files are tracked: all source, notebook, reports and
figures. Ignored by `.gitignore`: `data/`, `results/processed_recordings/`,
`results/sequences*/`, `results/missingness_masks/`, `results/cache/`, and all
`*.pt/*.pth/*.npy/*.npz` binaries. The reports directory is therefore the only
persistent record of the preprocessing stage.

---

## 3. Dataset (GazeBaseVR)

### 3.1 Scale and structure

| Parameter | Value | Source |
|---|---|---|
| Participants | 407 (`P_002` … `P_408`, labels `y = 0…406`) | `multiclass_split_recording.csv` |
| Recordings | 5,020 CSVs in `data/` | `raw_dataset_audit.csv` |
| Sampling rate | 250 Hz ⇒ **1 sample = 4 ms** | `src/config.py` |
| Sessions | 2 (`S1`, `S2`) | manifest |
| Tasks | 5: `VRG`, `PUR`, `VID`, `TEX`, `RAN` | manifest |
| Total raw rows | **104,670,655** | `preprocessing_report.csv` |
| Rows after preprocessing | **103,666,172** (1,004,483 dropped, −0.96 %) | same |
| Raw size on disk | ≈ 11.4 GB (11,699.7 MB) | `raw_dataset_audit.csv` |
| Rows per recording | mean 20,651 (min 5,518 → max 41,716 ≈ 22 s – 167 s) | manifest |

File naming: `S_1002_S1_2_PUR.csv` = participant `S_1002` (= `P_002`), session 1,
task index 2, task **PUR** (smooth pursuit).

Recordings per (participant, session, task) cell: 3,220 cells with 1 recording,
750 with 2, 100 with 3.

### 3.2 Raw columns (16)

| Column(s) | Meaning |
|---|---|
| `n` | Timestamp (ms), median spacing ≈ 4 ms |
| `x`, `y` | Combined (cyclopean) gaze position, degrees |
| `lx`, `ly` | Left-eye gaze position |
| `rx`, `ry` | Right-eye gaze position |
| `xT`, `yT`, `zT` | Stimulus target position in 3D (all-NaN in tasks without an explicit target, e.g. `VID`) |
| `clx, cly, clz` | Left-eye auxiliary 3D channels (missingness-matched to `lx/ly`) |
| `crx, cry, crz` | Right-eye auxiliary 3D channels (missingness-matched to `rx/ry`) |

All 5,020 files pass the audit (`status = ok`, `has_timestamp = True`,
`has_all_eye_columns = True`).

### 3.3 Missingness profile (from `raw_dataset_audit.csv`)

| Column | Rows missing | % of 104.67 M |
|---|---|---|
| `lx` = `ly` | 1,625,415 each | 1.55 % |
| `rx` = `ry` | 1,498,118 each | 1.43 % |
| `x` / `y` (combined) | ≈ 1,004,483 rows affected | 0.96 % of rows |

567 recordings contain **zero** left-eye missingness; the rest are affected by
blinks/tracking loss. Per-file detail: `raw_dataset_audit.csv`
(`missing_lx/ly/rx/ry` columns). Full missing-value analysis:
**[`docs/PREPROCESSING.md`](PREPROCESSING.md)**.

---

## 4. End-to-End Workflow (Big Picture)

```
 data/*.csv ──► [01 AUDIT] ──────────────► raw_dataset_audit.csv
      │
      ▼
 [02 PREPROCESS]  drop x/y-missing rows → linear interp (limit 5) →
      │           derive binocular_dx/dy/distance
      ▼
 results/processed_recordings/*.csv.gz ──► preprocessing_report.csv, preprocessing_summary.json
      │
      ▼
 [03 SEQUENCES]   fill residual NaN (limit 5 + ffill/bfill) → slide 500/250 windows →
      │           reject windows with >5 % missing rows → save (W, 500, 7)
      ▼
 results/sequences/*.npz ────────────────► sequence_generation_report.csv, sequence_summary.json
      │
      ▼
 [04 SPLIT]       recording-level stratified split, y = participant id
      ▼
 results/reports/multiclass_split_recording.csv   (5,020 rows: rec_id, y, mc_split, …)
      │
      ▼
 [05 CACHE]       to_channels() 7→6, cap 20 windows/recording, float16
      ▼
 results/cache/mc_all_20_v1.npz ───────── X (100,321, 6, 500), rec (100,321)
      │
      ├──► [TRAIN]  train.py      → results/models/*_best.pt + *_history.csv
      ├──► [EVAL]   evaluate.py   → *_test_evaluation.csv, *_task/session_breakdown.csv, *_cmc.csv
      ├──► [DEMO]   predict.py / demo_identification.py
      └──► [NOTE]   main.ipynb    (reads reports/figures, prints synthesis)
```

**Artifact flow per stage:**

| Stage | Inputs | Outputs | Reports written |
|---|---|---|---|
| 01 Audit | `data/*.csv` | (scan only) | `raw_dataset_audit.csv` |
| 02 Preprocess | raw CSVs | `processed_recordings/*.csv.gz` (19 cols) | `preprocessing_report.csv`, `preprocessing_summary.json` |
| 03 Sequences | processed CSVs | `sequences/*.npz` `(W,500,7)` | `sequence_generation_report.csv`, `sequence_summary.json` |
| 04 Split | sequence report | `multiclass_split_recording.csv` (+ legacy `participant_split.csv`) | `participant_split_summary.json` |
| 05 Cache | sequences + split | `cache/mc_all_20_v1.npz` | — |
| Train | cache + split | `models/*_best.pt` | `*_history.csv` |
| Eval | checkpoint + sequences | `*_test_evaluation.csv` etc. | + `figures/*_evaluation_plots.png` |

> **Note:** stages 01–05 are *not* present as runnable scripts in the repository
> (only `train.py`, `evaluate.py`, `predict.py`, `demo_identification.py` are
> code). The next section documents them as step-by-step pseudocode reproducing
> exactly the artifacts on disk.

---

## 5. Stage-by-Stage Workflow Documentation

### 5.1 Stage 01 — Raw dataset audit

```
for each file in data/*.csv:
    read header + row count
    record: participant, session, task_index, task,
            rows, column count, has_timestamp, has_all_eye_columns,
            file size, missing counts for lx, ly, rx, ry
    status = "ok" if all eye columns present else "error"
write results/reports/raw_dataset_audit.csv          # 5,020 rows, all "ok"
```

*Verification:* 5,020 rows, all `status = ok`, total rows 104,670,655,
`missing_lx` total 1,625,415.

### 5.2 Stage 02 — Preprocessing (missing values, interpolation, derived features)

Full detail in **[`docs/PREPROCESSING.md`](PREPROCESSING.md)**. In brief:

```
for each raw CSV:
    1. DROP rows where x or y is NaN            # rows_before → rows_after
       (104,670,655 → 103,666,172 total)
    2. LINEAR INTERPOLATION, limit = 5 samples (≈ 20 ms), direction = forward,
       applied per column to lx, ly, rx, ry
       (pandas: df[cols].interpolate(method="linear", limit=5,
                                     limit_direction="forward"))
       → runs longer than 5 samples keep a residual NaN tail
    3. DERIVE features from the filled eyes:
         binocular_dx      = lx - rx
         binocular_dy      = ly - ry
         binocular_distance= sqrt(dx^2 + dy^2)
       (NaN exactly where an eye value is still missing)
    4. save results/processed_recordings/<name>.csv.gz   # 19 columns
    5. log per-file: rows_before, rows_after,
       missing_before_pct, missing_after_pct
```

*Evidence:* `preprocessing_summary.json` → `"interpolation_limit_samples": 5`,
5,020/5,020 processed, 0 failed. `preprocessing_report.csv` →
mean per-file missing 0.559 % → 0.143 %, 3,786 files retain a small residual.
The rule was **reproduced cell-for-cell** against stored files (see
PREPROCESSING §4.5).

### 5.3 Stage 03 — Sequence (window) generation

```
for each processed recording (N rows, 7 model features):
    1. FILL residual NaN per column:
         interpolate(method="linear", limit=5, limit_direction="forward")
         .ffill().bfill()                    # → zero NaN in every window
    2. SLIDE windows: start = 0, 250, 500, ... while start + 500 <= N
         possible = floor((N - 500) / 250) + 1
    3. QUALITY FILTER: reject a window if more than 5 % of its rows
         (i.e. > 25 of the 500 rows) contain any NaN in the 7 features,
         measured on the pre-fill processed data
    4. save results/sequences/<name>.csv.npz:
         X (W, 500, 7), features[7], window_size=500, step_size=250
```

*Evidence (exact totals):*

| Quantity | Value | Source |
|---|---|---|
| Possible windows (Σ floor((N−500)/250)+1) | **407,150** | recomputed from manifest |
| Rejected by quality rule | **4,216** (1.04 %) | `possible − accepted` |
| Accepted windows | **402,934** | `sequence_summary.json` |
| Recordings with zero rejects | 4,490 / 5,020 | recomputed |
| Accepted per recording | min 4 · median 59 · max 165 (mean 80.3) | manifest |

The 5 %-rule threshold was reverse-verified: applying `missing_fraction > 0.05`
reproduced the accepted-window count of a 120-file sample **120/120 exactly**
(also `> 25` rows: 120/120). A window with exactly 25 missing rows is kept.

### 5.4 Stage 04 — Recording-level stratified split

```
read sequence_generation_report (one row per recording)
assign rec_id = 0 … 5019 ; y = participant label 0 … 406
split each recording into mc_split ∈ {train, validation, test}
    stratified by task × session, recording-level (all windows of a
    recording stay together), all 407 participants in every partition
write results/reports/multiclass_split_recording.csv
```

*Resulting distribution:*

| mc_split | Recordings | Participants | Windows (full, uncapped) |
|---|---|---|---|
| train | 3,202 | 407 | 255,754 |
| validation | 909 | 407 | 74,050 |
| test | 909 | 407 | 73,130 |

Task × split (recordings): train 632–668 per task; validation 163–192;
test 173–190. Session × split: train 1,597/1,605, val 449/460, test 464/445.

The manifest also carries a legacy `split` column and there is a
`participant_split.csv` + `participant_split_summary.json` — the **superseded
participant-disjoint design** (284/61/62 participants, `participant_overlap: 0`).
See §11.2 for why it was replaced.

### 5.5 Stage 05 — Training cache (`mc_all_20_v1.npz`)

```
for each recording:
    load its sequence npz (W, 500, 7)
    X6 = to_channels(X)                    # 7 features → 6 model channels (§6)
    keep at most 20 windows per recording  # the "20" in the file name
concatenate everything →  cache["X"]   (100,321, 6, 500)  float16
                           cache["rec"] (100,321,)        int64  (rec_id 0…5019)
```

*Verified identities:*

- `Σ min(20, accepted_windows) = 100,321` over all 5,020 recordings — the cache
  count matches **exactly** (100 % of recordings), i.e. the cache is built from
  the canonical `results/sequences/` folder, capped at 20 windows/recording.
- Windows per recording in cache: min 4, median 20, max 20.
- Cache windows per split: **train 63,982 · validation 18,175 · test 18,164**
  (the 18,164 test windows are the N of every `*_test_evaluation.csv`).
- Zero NaN values in the cache (verified by chunked scan).
- Note the cache stores `float16`; the per-item `float32` conversion happens in
  `GazeWindowDataset.__getitem__`.

Other files in `results/cache/` are experiment variants (§12):
`train/validation/test_20_v2.npz` (69,721 / 14,400 / 16,200 — the same 100,321
windows under a different partition), `strict_*.npz` (66,607 / 14,038 / 15,649 —
missing-free recordings for the strict ablation), `train_20_temp.npz`,
and a zero-byte corrupt `train_20.npz`.

### 5.6 Training (`train.py`)

```bash
python train.py --model cnn|cnngru|transformer \
                --channels binocular|left|right \
                --epochs 25 --name <experiment>
```

What it does:

1. `GazeDataManager()` loads `mc_all_20_v1.npz` (mmap) + the split manifest and
   computes normalization μ/σ from **6,000 randomly sampled train windows
   (seed 42)**, per channel (shape `(1, 6, 1)`).
2. Optimizer **AdamW** (lr `1e-3`, weight decay `1e-4`), scheduler
   **CosineAnnealingLR** → `1e-5`, loss **CrossEntropyLoss(label_smoothing=0.05)**,
   batch 128, gradient clipping 5.0, Gaussian jitter σ=0.05 on train batches.
3. Each epoch: manual shuffled batch slicing (sorted index batches), then fast
   validation giving **window Top-1** and **recording Top-1** (softmax averaged
   over the validation windows of each recording).
4. Saves `{name}_best.pt` whenever *validation recording accuracy* improves —
   checkpoint embeds `model_type, channels, in_channels, num_classes, epoch,
   val_win_acc, val_rec_acc, mu, sd`.
5. Writes `{name}_history.csv` (epoch, train_loss, val_window_acc,
   val_recording_acc).

Run commands used for the reported results (README §Quickstart):

```bash
python train.py --model cnn        --channels binocular --epochs 25 --name id_cnn_binocular
python train.py --model cnngru     --channels binocular --epochs 25 --name id_cnngru_binocular
python train.py --model transformer --channels binocular --epochs 25 --name id_transformer_binocular
python train.py --model cnn --channels left  --epochs 20 --name id_cnn_left
python train.py --model cnn --channels right --epochs 20 --name id_cnn_right
```

Observed convergence (epoch 25, `id_*_history.csv`): CNN val recording acc
≈ 47.5 % (peak 48.7 % @ epoch 23), CNN-GRU ≈ 34.4 %, Transformer ≈ 35.9 %.

### 5.7 Evaluation (`evaluate.py`)

```bash
python evaluate.py --checkpoint results/models/id_cnn_binocular_best.pt          # full recording eval
python evaluate.py --checkpoint results/models/id_cnn_binocular_best.pt --fast   # cached test windows only
```

Five evaluation blocks, in order:

1. **Window level** — softmax over the 18,164 cached test windows.
2. **Recording level** — for each of the 909 test recordings, load *all* its
   windows from the sequence `.npz` (`GazeDataManager.load_full_recording_windows`),
   average the softmax vectors, argmax (mean-probability voting). `--fast`
   instead averages only the cached windows.
3. **Task breakdown** (`VRG/PUR/VID/TEX/RAN`), 4. **Session breakdown** (S1/S2).
5. **CMC curve** rank 1–20.

Outputs: `{stem}_test_evaluation.csv`, `{stem}_task_breakdown.csv`,
`{stem}_session_breakdown.csv`, `{stem}_cmc.csv`,
`figures/{stem}_evaluation_plots.png` (CMC + task bar chart).

Metrics (`src/metrics.py`): Top-k (1/5/10), balanced accuracy,
macro precision/recall/F1, CMC.

### 5.8 Demos

```bash
# Single test recording: top-k candidates + confidence + correctness (+ plot)
python predict.py [--checkpoint PATH] [--index 0–908 | --participant P_004 | --random]

# Cohort sweep: "X of 407 correctly identified", optional per-participant chart
python demo_identification.py --mode full                                # default: 3-model ensemble
python demo_identification.py --mode single --random
python demo_identification.py --mode single --participant P_004
```

`predict.py` resolves checkpoints in priority order
`id_cnn_binocular_best.pt → mc_v2_best.pt → mc_v3_dev_best.pt`.
`demo_identification.py` builds an ensemble by averaging per-model recording
probabilities (defaults to the three `id_*` checkpoints).

---

## 6. Derived Features (7 stored → 6 model channels)

### 6.1 Stored per-window features (stage 03 output)

`results/sequences/*.npz` stores `X (W, 500, 7)` with
`features = [lx, ly, rx, ry, binocular_dx, binocular_dy, binocular_distance]`
(`sequence_summary.json`). The disparities are computed in stage 02:

| Feature | Formula | Meaning |
|---|---|---|
| `binocular_dx` | `lx − rx` | horizontal disparity / vergence (IPD-parameterized) |
| `binocular_dy` | `ly − ry` | vertical disparity |
| `binocular_distance` | `√(dx² + dy²)` | total binocular separation |

Verified: `proc.binocular_dx == proc.lx − proc.rx` exactly (max diff 0.0);
`binocular_distance == √(dx²+dy²)` to float precision on NaN-free files.

### 6.2 Model channels — `to_channels()` (`src/dataset.py`)

```python
pos  = X[:, :, :4]                                   # lx, ly, rx, ry
vel  = clip(diff(pos, axis=1, prepend=pos[:, :1]), -5.0, 5.0)   # per-eye velocity
disp = X[:, :, 4:6] - mean(X[:, :, 4:6], axis=1, keepdims=True) # mean-centered dx, dy
out  = concat([vel, disp], axis=2).transpose(0, 2, 1)           # (W, 6, 500)
```

| Ch | Content | Notes |
|---|---|---|
| 0, 1 | left-eye velocity `v_lx, v_ly` | first sample of each window = 0 (prepend) |
| 2, 3 | right-eye velocity `v_rx, v_ry` | clipped to ±5 (units: degrees/sample ⇒ ±1,250 °/s) |
| 4, 5 | disparity `dx, dy`, **mean-centered per window** | removes static IPD offset, keeps dynamic vergence |

`binocular_distance` (feature 7) is *not* used by the model — it is a stored
by-product. Channel slicing for the ablations: `binocular = [0..5]`,
`left = [0,1]`, `right = [2,3]` (`GazeWindowDataset`).

### 6.3 Normalization

- μ/σ computed **from training windows only** (6,000 sampled, seed 42), reduced
  over axes `(0, 2)` → per-channel scalars shape `(1, 6, 1)`; applied as
  `(x − μ) / (σ + 1e-6)` at `__getitem__` time.
- Training-only Gaussian jitter `x += 0.05·N(0,1)` (both in the dataset flag and
  the train loop).
- `results/reports/gaze_normalization_stats*.npz` stores the older 7-feature
  mean/std (used by earlier experiment branches).

---

## 7. Chunking / Window-Size Mapping

### 7.1 Time ↔ samples

| Quantity | Samples | Time ( @250 Hz ) |
|---|---|---|
| Sample interval | 1 | 4 ms |
| `WINDOW_SIZE` | **500** | **2.0 s** |
| `STEP_SIZE` | **250** | **1.0 s** (50 % overlap) |
| Interpolation limit (stage 02/03) | 5 | 20 ms |
| Gap thresholds tested (dry run) | — | 6 ms (1.5 × median interval) |
| Gap thresholds tested (segmentation) | — | 10 / 20 / 50 ms |
| Missing-row budget per window | **25 rows** | 5 % of 500 rows = 100 ms |
| Cache cap | 20 windows | ≤ 40 s of usable content per recording |

### 7.2 Formulas

```
possible_windows(N) = max(0, floor((N − 500) / 250) + 1)
window k covers rows [k·250, k·250 + 500)   (time [k·1.0 s, k·1.0 s + 2.0 s))
accepted = possible − rejected_quality(>5 % missing rows)
cache    = min(20, accepted) per recording
```

### 7.3 Count flow through the pipeline

```
raw rows                 104,670,655
  − x/y-missing rows     −  1,004,483   → 103,666,172 processed rows
possible windows                 407,150
  − quality rejects              −  4,216   → 402,934 accepted (sequences)
  (train 255,754 | val 74,050 | test 73,130)
  − cap 20 windows/rec      → 100,321 cached (train 63,982 | val 18,175 | test 18,164)
  − splits                  → test windows 18,164 (window-level N)
                              test recordings 909   (recording-level N)
                              participants 407      (fusion-level N)
```

### 7.4 Gap-based variants (experiment, not canonical)

Segment the recording wherever the timestamp jump exceeds a threshold, then slide
windows *inside segments only*:

| Threshold | Segments | Possible (in-segment) | Quality rejects | Accepted |
|---|---|---|---|---|
| 20 ms | 67,923 | 362,977 | 2,869 | **360,108** |
| 50 ms | 28,734 | — | 3,320 | **376,968** |

Source: `gap_threshold_final_comparison.csv`, `gap_cleaning_20ms/gap_cleaning_report.csv`.
A complementary dry run used a 6 ms threshold (`gap_filter_dry_run.csv`,
median interval 4.0 ms) and `gap_threshold_comparison.csv` compares 10/20/50 ms
per file. These variants were **built and measured but not adopted** for the
canonical cache — see §11.4.

---

## 8. Model Suite & Training Configuration

### 8.1 Architectures (`src/models.py`)

| Model | Class | Structure | Parameters *(counted)* | `README.md` |
|---|---|---|---|---|
| **1D Residual CNN** (baseline) | `GazeCNN` | stem Conv(6→32,k7)+MaxPool → 3 residual blocks (32→64 k5 pool, 64→128 k3 pool, 128→192 k3) → global mean+max pool (384) → Dropout .3 + Linear→128 + BN → head 407 | **429,335** | 428,928 |
| **CNN-GRU** | `GazeCNNGRU` | 3 stride-2 convs (500→250→125→63, 128ch) → 2-layer bidirectional GRU (hidden 64, dropout .2) → mean pool → embedding 128 → head | **254,871** | 254,464 |
| **Temporal Transformer** | `GazeTransformer` | 2 stride-2 convs (→125 tokens, d=64) → sinusoidal PE (max_len 150) → TransformerEncoder 2 layers × 4 heads (FFN 128, dropout .1) → mean pool → embedding 128 → head | **139,799** | 139,392 |

Parameter counts were obtained by instantiating `build_model(...)` and summing
`p.numel()`; the README values are each exactly **407 lower** (the 407-element
output-head bias appears to have been excluded there). Notebook cell 4 prints
the live count.

All three expose `extract_features(x)` (128-d embedding) and are built by
`build_model(name, in_channels, num_classes=407)`.

### 8.2 Shared training configuration

| Hyper-parameter | Value |
|---|---|
| Batch size | 128 (validation 256) |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Scheduler | CosineAnnealingLR → 1e-5 |
| Loss | CrossEntropy, label smoothing 0.05 |
| Grad clipping | 5.0 |
| Augmentation | Gaussian jitter σ = 0.05 (train only) |
| Epochs | 25 (id_* runs), 40 (multiclass_v2), 30 (default) |
| Selection criterion | best validation **recording** Top-1 |
| Device / threads | CUDA if available, else CPU; `NUM_THREADS = 4` |

---

## 9. Evaluation Methodology & Results

### 9.1 Two metric families

1. **Closed-set identification** (`evaluate.py`, `src/metrics.py`): Top-k,
   balanced accuracy, macro-F1, CMC — at window / recording / participant level.
2. **Verification-style** (`model_comparison.csv`, `identity_cnn_final_eval.csv`):
   ROC-AUC, EER, FAR/FRR computed from **genuine vs. impostor pairs**
   (`authentication_pairs.csv`, 14,000 labelled pairs with task/session
   metadata), including the hard splits *different-task+different-session* and
   *same-task+different-session*.

### 9.2 Monocular vs. binocular (objective 2) — `model_comparison.csv`

| Representation | Ch | Test ROC-AUC | Test EER | Bal. acc. | AUC (diff task+sess) | AUC (same task, diff sess) |
|---|---|---|---|---|---|---|
| Left eye only | 2 | 79.01 % | 28.25 % | 71.74 % | 77.24 % | 83.23 % |
| Right eye only | 2 | 81.93 % | 26.51 % | 73.47 % | 80.34 % | 88.64 % |
| **Binocular (vel + disparity)** | 6 | **87.31 %** | **21.50 %** | **78.52 %** | **86.02 %** | **90.36 %** |

**Binocular dynamics add +6 to +8 AUC points** over either eye alone — the
central finding of the synopsis.

### 9.3 Architecture benchmark

| Model | Params | Test ROC-AUC | Test EER | Bal. acc. | **Test Top-1 (recording)** | Test Top-1 (window) |
|---|---|---|---|---|---|---|
| 1D CNN | 429,335 | 87.31 % | 21.50 % | 78.52 % | **46.86 %** | **19.80 %** |
| CNN-GRU | 254,871 | 87.11 % | 21.51 % | 78.56 % | 33.77 % | 15.28 % |
| Transformer | 139,799 | **88.03 %** | **20.50 %** | **79.57 %** | 30.14 % | 14.08 % |

Sources: AUC/EER/bal-acc → `model_comparison.csv`; Top-k →
`id_*_test_evaluation.csv`.

> **Metric divergence worth noting:** the Transformer is best on the
> threshold-free *pairwise* metric (AUC/EER), while the CNN is far ahead on
> *407-way identification* Top-1 (46.9 % vs 30.1 % recording-level). Both
> statements are true of the stored artifacts; the CNN is therefore used as the
> flagship/demo model (`predict.py` checkpoint priority), while the Transformer
> supports the "attention models capture long-range structure" claim.

### 9.4 Multi-scale decision fusion (objective 5)

| Setting | Decisions | Top-1 | Top-5 | Top-10 | Source |
|---|---|---|---|---|---|
| Isolated 2 s window | 18,164 | 18.58 % | 41.29 % | 52.80 % | `multiclass_v2_test_results.csv` |
| Single full recording | 909 | 46.42 % | 72.17 % | 80.31 % | `mc_v2_fusion_results.csv` |
| Same participant + session | 652 | 48.93 % | 75.15 % | 82.21 % | same |
| All test recordings of participant | 407 | **60.20 %** | 82.80 % | 87.96 % | same |
| CNN, single full recording (current suite) | 909 | 46.86 % | 71.84 % | 79.87 % | `id_cnn_binocular_test_evaluation.csv` |
| v3 dev, embedding-average fusion | 407 | 50.12 % | 80.10 % | 85.01 % | `multiclass_v3_dev_fusion.csv` |

Aggregation = arithmetic mean of softmax (or embedding, for v3) vectors across
windows → recordings → all recordings of a participant.

### 9.5 Task & session breakdown (CNN, recording level)

`id_cnn_binocular_task_breakdown.csv` / `..._session_breakdown.csv`:

| Task | N | Top-1 | Top-5 |
|---|---|---|---|
| VID (video viewing) | 173 | **64.16 %** | 85.55 % |
| TEX (text reading) | 190 | 57.37 % | 83.68 % |
| RAN (random saccades) | 180 | 51.11 % | 80.56 % |
| PUR (smooth pursuit) | 187 | 39.57 % | 67.38 % |
| VRG (vergence) | 179 | 22.35 % | 41.90 % |

| Session | N | Top-1 |
|---|---|---|
| Session 1 | 464 | 49.14 % |
| Session 2 | 445 | 44.49 % |

Cross-session drop is modest (≈ 4.7 points); **VID/TEX are the most
discriminative stimuli and VRG the hardest** for this model. (Note: the
narrative tables in `README.md` §4 and the older `PROJECT_REPORT.md` §9.4 claim
"PUR highest / RAN lowest" — that ordering is **not** what
`id_cnn_binocular_task_breakdown.csv` shows; see §14.)

### 9.6 CMC (CNN, test)

`id_cnn_binocular_cmc.csv`: rank-1 46.86 %, rank-2 58.42 %, rank-5 71.84 %,
rank-10 79.87 %, rank-12 81.41 % (curve continues to rank 20).

### 9.7 Verification-style final evaluation

`identity_cnn_final_eval.csv` (genuine pairs: 4,440 val / 5,745 test):

| Split | Window AUC/EER | Recording AUC/EER | diff-task+diff-sess | same-task+diff-sess |
|---|---|---|---|---|
| validation | 77.65 % / 29.37 % | 86.61 % / 21.92 % | 85.83 % / 22.39 % | 90.84 % / 17.31 % |
| test | 79.43 % / 27.94 % | **88.59 % / 20.00 %** | 87.52 % / 20.77 % | 91.91 % / 16.45 % |

### 9.8 Missing-value ablation — `ablation_missing.csv`

| Method | Test rec AUC | EER | Bal. acc. | Train windows |
|---|---|---|---|---|
| **A: interpolation (≤5 samples)** — pipeline default | 87.31 % | 21.50 % | 78.52 % | **69,721** |
| **B: strict removal (no missing data)** | 87.92 % | 20.53 % | 79.43 % | 66,607 |

Interpolation costs ≈ 0.6 AUC points but keeps **3,114 more training windows**
(+4.7 %) and every recording; the pipeline keeps method A (§11.6).

---

## 10. `main.ipynb` Walkthrough (11 sections)

| # | Section | Code cell | What it does / reads |
|---|---|---|---|
| 1 | Project Synopsis & Theoretical Framework | Cell 1 | Imports `src.*`, prints workspace, device, 407-class cohort, window settings |
| 2 | Dataset Architecture & Stratified Partitioning | Cell 2 | `GazeDataManager()`; split summary (participants/recordings per `mc_split`), task × split, session × split tables |
| 3 | Biomechanical Feature Engineering & Channel Slicing | Cell 3 | Loads train/val/test arrays from cache, prints manifest (windows/recordings/classes, memory-mapped), inspects a sample `(6, 500)` window |
| 4 | Deep Learning Model Suite | Cell 4 | Instantiates all 3 models on a dummy `(2,6,500)` batch; parameter counts, embedding dim, output shape |
| 5 | Training Convergence & Optimization Dynamics | Cell 5 | Reads `id_cnn_binocular_history.csv` (fallback `multiclass_v2_history.csv`); dual-axis loss/accuracy plot |
| 6 | Multi-Scale Decision Fusion | Cell 6 | Window vs recording vs participant fusion table (README numbers) |
| 7 | Comparative Evaluation: Monocular vs. Binocular | Cell 7 | Bar comparison from `model_comparison.csv` (left/right/binocular AUC-EER) |
| 8 | Comparative Evaluation: Architectures | Cell 8 | CNN vs CNN-GRU vs Transformer benchmark table + chart |
| 9 | Stimulus & Session Robustness | Cell 9 | Per-task and per-session breakdown tables |
| 10 | CMC & Academic Visualizations | Cell 10 | Loads saved figures/CMC curves for the thesis |
| 11 | Conclusions & Synopsis Synthesis | — | Four synthesis points: binocular superiority (+8–9 AUC), architecture parity (>87 % AUC, Transformer slightly ahead), fusion gain (18 % → 42–60 %), task dependence |

Run with `jupyter notebook main.ipynb` and execute cells top-to-bottom; it only
*reads* artifacts (no training inside).

---

## 11. Rejected & Alternative Approaches — Why

### 11.1 Siamese / metric-learning verification → **abandoned**

- **Evidence:** `siamese_cnn_20ms_training_history.csv` (+ `continued`,
  `matched`, `safety` histories) and `siamese_cnn_20ms_epoch_{1..3}.pth`.
  Validation AUC after 3 epochs: **0.534 → 0.535 → 0.537** — essentially chance
  (0.5) and flat.
- **Why rejected:** binary genuine/impostor training failed to separate classes
  at this data scale/window length, and the project objective is *closed-set
  multiclass identification*, for which a 407-way cross-entropy head is the
  direct formulation. *(inference on motivation, supported by the flat AUC)*
- **Replacement:** closed-set CE training (`train.py`); verification metrics are
  now derived *post-hoc* from the trained classifier's scores
  (`authentication_pairs.csv`, `model_comparison.csv`) instead of a Siamese
  embedder.

### 11.2 Participant-disjoint split → **replaced by recording-level split**

- **Evidence:** `participant_split.csv` + `participant_split_summary.json`
  (284/61/62 participants, `participant_overlap: 0`, random_state 42) and the
  legacy `split` column (3,490/720/810 recordings) still present in the master
  manifest; the active column is `mc_split` (3,202/909/909, all 407 participants
  in every partition).
- **Why rejected:** a participant-disjoint split puts *unseen identities* in the
  test set, which is incompatible with a closed-set 407-way classifier — the
  model can only predict classes it has seen in training. *(inference from the
  closed-set design; the two artifacts document the before/after)*
- **Replacement:** recording-level stratified split (`mc_split`) — every class
  appears in all partitions while whole recordings (never windows) are kept
  intact, preventing temporal leakage from the 50 % overlapping windows.

### 11.3 Mask-aware missingness handling → **failed runs, abandoned**

- **Evidence:** `results/sequences_mask_aware_20ms/` and `..._50ms/` are
  **empty (0 files)**; `results/reports/mask_aware_*/mask_aware_report.csv`
  contain the error `None of [Index(['lx', 'ly', 'rx', 'ry'], dtype='str')] are
  in the [columns]` — a pandas `KeyError` from selecting raw column names on a
  frame that did not contain them.
- **Why rejected:** the approach never produced a usable artifact; every run
  aborted. *(inference: column-selection bug in the mask-aware builder)*
- **Replacement:** interpolation + the 5 %-missing window-quality rule
  (`docs/PREPROCESSING.md` §5–6), with per-row `missingness_masks/` retained as
  provenance.

### 11.4 Gap-cleaned (segmented) windowing → **measured, not adopted**

- **Evidence:** `sequences_gap_cleaned_20ms/` and `..._50ms/` (5,020 files each)
  with `gap_threshold_ms` in every npz; comparison in
  `gap_threshold_final_comparison.csv` (§7.4); `sequences_gap_cleaned_10ms/`
  empty (aborted at 10 ms).
- **Why not adopted:** the canonical cache `mc_all_20_v1.npz` matches
  `min(20, accepted_from_plain_sequences)` for **100 % of recordings** (vs
  97.35 % for the gap-20 ms variant) — i.e. training used the plain sequences.
  Trade-off: segmentation loses 8–12 % of windows (360 k vs 403 k) but guarantees
  no window straddles a tracker dropout; 50 ms keeps more windows (377 k) but
  tolerates longer discontinuities. *(inference: kept as a documented
  alternative, superseded by the simpler quality rule)*

### 11.5 Monocular-only input → **kept only as an ablation**

- **Evidence:** `cnn_left` / `cnn_right` rows of `model_comparison.csv`
  (AUC 79.01 % / 81.93 % vs 87.31 % binocular).
- **Why not used as the final representation:** −5 to −8 AUC points; the
  disparity channels encode vergence/IPD physiology that single eyes cannot
  provide. Monocular runs remain as objective-2 evidence.

### 11.6 Strict removal of all missing data → **rejected as default**

- **Evidence:** `ablation_missing.csv` (§9.8) and the `strict_*.npz` caches
  (66,607/14,038/15,649 windows; `strict_train_20.npz` keeps 3,469 of 3,202…
  recordings flagged in `kept`).
- **Why rejected as default:** only +0.6 AUC while discarding 3,114 train
  windows and excluding every recording with any residual missingness; the
  interpolation pipeline retains near-full data with negligible metric cost.
  Strict caches remain available for comparison.

### 11.7 Earlier multiclass iterations → **superseded**

| Iteration | Window Top-1 | Recording Top-1 | Artifact |
|---|---|---|---|
| v1 `multiclass_*` | 11.90 % | 24.53 % | `multiclass_test_results_recording.csv` |
| v2 `mc_v2_*` | 18.58 % | 46.42 % | `multiclass_v2_test_results.csv`, `mc_v2_fusion_results.csv` |
| v3-dev embedding-average | **38.06 %** | 50.12 % (fusion) | `multiclass_v3_dev_test_results.csv`, `..._fusion.csv` |
| Current `id_*` suite (CNN) | 19.80 % | **46.86 %** | `id_cnn_binocular_test_evaluation.csv` |

Each iteration changed training/fusion details (embedding vs probability
averaging); v3-dev's embedding-average is the best window-level number in the
repo. The `id_*` suite is the canonical, reproducible CLI run.

### 11.8 Design choices **not** backed by experiments (rationale only)

The following are justified by reasoning in the notebook/README but have **no
artifacts in the repo** (no run logs): 2D-CNN on gaze heatmaps, plain LSTM,
patch-based ViT, TCN, GNNs, autoencoder pre-training, learned (weighted)
ensembles. Treat them as *a-priori* design rationale, not measured comparisons.
Similarly, `README.md`'s claim that Transformer is "slightly superior" is
AUC-based; on identification Top-1 the CNN wins (§9.3).

---

## 12. Experiment Iterations & Artifact Provenance

`results/reports/` mixes several generations of runs. Canonical vs. legacy:

| Group | Files | Status |
|---|---|---|
| **Preprocessing** | `raw_dataset_audit.csv`, `preprocessing_report.csv`, `preprocessing_summary.json`, `sequence_generation_report.csv`, `sequence_summary.json` | canonical (stage 01–03) |
| **Split** | `multiclass_split_recording.csv` (`mc_split`, `y`) | canonical (stage 04) |
| | `participant_split.csv`, `participant_split_summary.json`, legacy `split` column | superseded participant-disjoint design |
| **Gap experiments** | `gap_*`, `gap_cleaning_20ms/50ms/` | documented alternative, not in training path |
| **Mask-aware** | `mask_aware_20ms/50ms/` | failed runs (error logs only) |
| **Siamese branch** | `siamese_cnn_*` histories + `.pth` | abandoned (§11.1) |
| **Multiclass v1/v2/v3** | `multiclass_*`, `mc_v2_*`, `mc2_*`, `mc_*` | earlier iterations; README fusion table cites `mc_v2_fusion_results.csv` |
| **Canonical model suite** | `id_*_{history,test_evaluation,task,session,cmc}.csv`, `model_comparison.csv`, `identity_cnn_final_eval.csv`, `ablation_missing.csv` | current `train.py`/`evaluate.py` outputs |
| **Pair scoring** | `authentication_pairs.csv` (+ backup), 14,000 pairs | input to verification-style metrics |
| **Caches** | `mc_all_20_v1.npz` | canonical (code default in `src/dataset.py`) |
| | `*_20_v2.npz`, `strict_*.npz`, `train_20_temp.npz`, `train_20.npz` (0-byte, corrupt) | experiment variants |

Checkpoint resolution order in `predict.py`:
`id_cnn_binocular_best.pt → mc_v2_best.pt → mc_v3_dev_best.pt`.

---

## 13. Reproduction From Scratch (Step-by-Step)

> Stages 01–05 exist as artifacts but not as scripts; the pseudocode below is
> specified exactly enough to regenerate them (and is what produced the numbers
> in this report). Stages 06–09 are runnable code.

**0. Environment**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt # torch>=2.0, numpy, scipy, pandas, sklearn, matplotlib
# place the 5,020 GazeBaseVR CSVs in data/
```

**1. Audit** → `results/reports/raw_dataset_audit.csv`
*(pseudocode §5.1)* — one row per file: rows, columns, timestamp/eye-column
flags, missing counts per eye column.

**2. Preprocess** → `results/processed_recordings/*.csv.gz`
*(pseudocode §5.2, full spec `docs/PREPROCESSING.md`)* —
drop rows with NaN `x`/`y`; per-column linear interpolation `limit=5`
(forward); derive `binocular_dx/dy/distance`; write
`preprocessing_report.csv` + `preprocessing_summary.json`
(`"interpolation_limit_samples": 5`).

**3. Build sequences** → `results/sequences/*.npz`
*(pseudocode §5.3)* — fill residual NaN (`limit=5` forward → `ffill` → `bfill`);
slide 500/250; reject windows with >25 NaN rows; write
`sequence_generation_report.csv` + `sequence_summary.json`
(expect **407,150 possible → 402,934 accepted**).

**4. Split** → `results/reports/multiclass_split_recording.csv`
*(pseudocode §5.4)* — recording-level stratification by task × session;
assign `rec_id`, `y` (0–406), `mc_split`; expect
**3,202 / 909 / 909** recordings with all 407 participants per partition.

**5. Build cache** → `results/cache/mc_all_20_v1.npz`
*(pseudocode §5.5)* — `to_channels()` then ≤20 windows per recording; expect
**X (100,321, 6, 500) float16, rec (100,321)**, zero NaN.

**6. Train**

```bash
python train.py --model cnn         --channels binocular --epochs 25 --name id_cnn_binocular
python train.py --model cnngru      --channels binocular --epochs 25 --name id_cnngru_binocular
python train.py --model transformer --channels binocular --epochs 25 --name id_transformer_binocular
python train.py --model cnn --channels left  --epochs 20 --name id_cnn_left
python train.py --model cnn --channels right --epochs 20 --name id_cnn_right
```

→ `results/models/<name>_best.pt`, `results/reports/<name>_history.csv`.

**7. Evaluate**

```bash
python evaluate.py --checkpoint results/models/id_cnn_binocular_best.pt
```

→ `id_cnn_binocular_{test_evaluation,task_breakdown,session_breakdown,cmc}.csv`
+ `figures/id_cnn_binocular_evaluation_plots.png`. Expect window Top-1 ≈ 19.8 %,
recording Top-1 ≈ 46.9 %.

**8. Demo**

```bash
python predict.py --random
python demo_identification.py --mode full        # 3-model ensemble sweep
```

**9. Notebook** — `jupyter notebook main.ipynb`, run all 11 sections (read-only
over the reports/figures produced above).

**Expected-artifact checklist**

- [ ] `raw_dataset_audit.csv` — 5,020 rows, all `ok`
- [ ] `preprocessing_report.csv` — 5,020 `processed`, mean missing 0.559 % → 0.143 %
- [ ] `sequence_summary.json` — 402,934 accepted windows, 500/250, 7 features
- [ ] `multiclass_split_recording.csv` — 3,202/909/909, 407 participants each
- [ ] `cache/mc_all_20_v1.npz` — 100,321 × 6 × 500, no NaN
- [ ] `id_*_test_evaluation.csv` — N = 18,164 windows / 909 recordings
- [ ] `model_comparison.csv` — 5 runs (left, right, binocular ×3 architectures)

---

## 14. Known Caveats & Data-Consistency Notes

1. **`README.md` / `PROJECT_REPORT.md` vs. artifacts.**
   The untracked `PROJECT_REPORT.md` states *"NO INTERPOLATION USED"* and
   *"interpolation rejected"*. This is contradicted by
   `preprocessing_summary.json` (`"interpolation_limit_samples": 5`) and by
   direct value inspection: filled gaps in `results/processed_recordings/*.gz`
   and `results/sequences/*.npz` are exact linear-interpolation values
   (verification recipes in `docs/PREPROCESSING.md` §10). The correct statement
   is: *short gaps (≤5 samples / 20 ms) are linearly interpolated; longer gaps
   are interpolated up to the limit, forward-filled, and windows with >5 %
   missing rows are rejected.* It also claims per-timestep normalization
   `(1,6,500)`; the code computes per-channel stats `(1,6,1)`
   (`src/dataset.py`, axes `(0,2)`).
2. **Task-order narrative.** `README.md` §4 and `PROJECT_REPORT.md` §9.4 say
   *PUR highest / RAN lowest*; `id_cnn_binocular_task_breakdown.csv` shows
   *VID highest (64.2 %), VRG lowest (22.4 %), PUR 39.6 %*. Cite the CSV.
3. **Sequence/processed revision skew.** In a 12-file spot check, 6 files
   reproduced exactly from the current `processed_recordings`, while 6 had a
   contiguous suffix of windows offset by **+250…+1,250 rows** (exact content
   match at the shifted offset, max diff ≈ 1e-6) — i.e. some
   `results/sequences/*.npz` were generated against an earlier preprocessing
   revision and were not regenerated together with
   `processed_recordings`/manifests. Window *counts* and all summary reports are
   consistent; identification labels are unaffected (the offset stays within the
   same recording). Re-running stage 03 would realign them.
4. **Stale absolute paths.** Several reports contain
   `C:\Users\FARIA\Desktop\Minor Project\...`; `src/dataset.py` rewrites that
   prefix to the current root at load time.
5. **Mixed-run report files.** `mc_v2_test_evaluation.csv`,
   `mc_v2_task_breakdown.csv` and `mc_v2_cmc.csv` show near-chance numbers
   (Top-1 0.55 %) from a defective late run, while
   `multiclass_v2_test_results.csv` / `mc_v2_fusion_results.csv` hold the good
   v2 numbers quoted in the README. Always check which file a number comes from.
6. **Corrupt/unused caches.** `results/cache/train_20.npz` is 0 bytes (zip
   error on load); `train_20_temp.npz` is a leftover. The training path uses
   only `mc_all_20_v1.npz`.
7. **`LICENSE` missing.** `README.md` links an MIT `LICENSE` file that does not
   exist in the repo.
8. **Two metric families.** Top-k identification and pair-based AUC/EER rank the
   models differently (§9.3); quote both when comparing architectures.
9. **Parameter counts.** Live counts from `build_model` are 429,335 / 254,871 /
   139,799; `README.md` lists 428,928 / 254,464 / 139,392 (each exactly 407
   lower — the output-head bias appears to be excluded). Notebook cell 4 prints
   the live value.

---

## 15. Appendix A — Key Report Files

| File | Contents |
|---|---|
| `raw_dataset_audit.csv` | 5,020 rows: per-file rows, flags, missing `lx/ly/rx/ry` |
| `preprocessing_report.csv` | per-file `rows_before/after`, `missing_before/after_pct`, status |
| `preprocessing_summary.json` | run totals, `interpolation_limit_samples: 5`, feature list |
| `sequence_generation_report.csv` | per-file `recording_rows`, `accepted_windows`, status |
| `sequence_summary.json` | 402,934 accepted, window 500 / step 250, 7 features |
| `multiclass_split_recording.csv` | master manifest: `rec_id, y, mc_split` (+ legacy `split`) |
| `participant_split_summary.json` | superseded participant-disjoint split stats |
| `model_comparison.csv` | 5 runs × AUC/EER/FAR/FRR/bal-acc + task/session AUC |
| `ablation_missing.csv` | interpolation vs strict-removal |
| `authentication_pairs.csv` | 14,000 genuine/impostor pairs (task/session tagged) |
| `gap_*.csv`, `gap_cleaning_*/` | gap-threshold experiments (6/10/20/50 ms) |
| `mask_aware_*/` | failed mask-aware runs (error logs) |
| `siamese_cnn_*` | abandoned Siamese branch histories/checkpoints |
| `id_*_*.csv` | canonical model-suite outputs (history/eval/task/session/CMC) |
| `multiclass_*`, `mc_v2_*`, `mc2_*` | earlier multiclass iterations |

## 16. Appendix B — Glossary

| Term | Meaning |
|---|---|
| Closed-set identification | Every probe identity is one of the 407 classes seen in training |
| Window level | Decision from one 2 s window (18,164 test decisions) |
| Recording level | Softmax averaged over all windows of one 30–167 s recording (909 decisions) |
| Participant level | Fusion across all test recordings of one participant (407 decisions) |
| CMC | Cumulative Match Characteristic: P(true identity in top-r) |
| EER | Equal Error Rate: FAR = FRR operating point |
| `mc_split` | Active recording-level split column (`train/validation/test`) |
| Quality rule | Window rejected when >5 % (>25/500) of its rows contain missing data |
| Interpolation limit | 5 samples ≈ 20 ms maximum linearly bridged gap |

---

*Generated from repository analysis of `E:\Minor Project`. All figures were read
from the stored artifacts or recomputed from `data/` during verification.*
