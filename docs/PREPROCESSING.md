# Preprocessing Deep Dive — Missing Values, Interpolation, Gap Handling & Windowing

**Companion to [`docs/REPORT.md`](REPORT.md).**  
Scope: everything between the raw GazeBaseVR CSVs and the model-ready
`(N, 6, 500)` training cache — i.e. pipeline stages 02 (preprocess),
03 (sequences/windowing) and 05 (cache/channels).

> Every rule below was **reverse-verified against the stored artifacts**:
> `results/reports/preprocessing_summary.json`, `preprocessing_report.csv`,
> `sequence_summary.json`, `sequence_generation_report.csv`,
> `multiclass_split_recording.csv`, and by re-deriving values from
> `data/*.csv` → `results/processed_recordings/*.csv.gz` →
> `results/sequences/*.npz`. Verification recipes are in §10.

---

## 1. Pipeline position

```
data/S_*.csv  (raw, 16 cols, NaN present)
   │
   │  STAGE 02  – row removal + interpolation + derived features
   ▼
results/processed_recordings/S_*.csv.gz   (19 cols, residual NaN allowed)
   │
   │  STAGE 03  – final fill + windowing + quality rejection
   ▼
results/sequences/S_*.csv.npz             (W × 500 × 7, zero NaN)
   │
   │  STAGE 05  – to_channels() + cap 20 windows/recording
   ▼
results/cache/mc_all_20_v1.npz            (100,321 × 6 × 500, zero NaN)
```

---

## 2. Raw data & missingness profile

Source: `results/reports/raw_dataset_audit.csv` (5,020 rows, all `ok`).

| Quantity | Value |
|---|---|
| Total raw rows | 104,670,655 |
| `lx` / `ly` rows missing | 1,625,415 each (1.55 %) |
| `rx` / `ry` rows missing | 1,498,118 each (1.43 %) |
| Rows with `x` or `y` missing | ≈ 1,004,483 (0.96 % of rows) |
| Recordings with zero `lx` missing | 567 |
| Median sample interval | ≈ 4.0 ms (250 Hz) |

Missingness comes from blinks and tracker dropouts; `lx` and `ly` are always
missing together (same for `rx`/`ry`), and the auxiliary columns
`clx/cly/clz` share the eye's missingness pattern.

### What the report percentages mean

In `preprocessing_report.csv`:

- **`missing_before_pct`** = mean over the 4 eye columns
  (`lx, ly, rx, ry`) of NaN %, measured **after the x/y row-drop but before
  interpolation** — i.e. the missingness the interpolator actually saw.
- **`missing_after_pct`** = the same statistic **after** interpolation —
  residual NaN only.

*Check (S_1002_S1_2_PUR):* `missing_after_pct = 0.0183 %` =
 (13+13+2+2) NaN cells ÷ (4 × 41,005 rows) ✓. Aggregates over all files:
 mean **0.5587 % → 0.1434 %**; **3,786 / 5,020** files retain some residual.

---

## 3. Stage 02 — Step 1: row removal (combined gaze)

```
drop rows where x or y is NaN
```

| File | raw rows | dropped (= `x` NaN rows) | rows_after |
|---|---|---|---|
| S_1002_S1_1_VRG | 15,374 | 137 | 15,237 |
| S_1002_S1_2_PUR | 41,399 | 394 | 41,005 |
| S_1002_S1_3_VID | 9,658 | 246 | 9,412 |
| **all files** | **104,670,655** | **1,004,483** | **103,666,172** |

**Why:** `x, y` (cyclopean gaze) are the tracker's combined output — when they
are absent the sample is unusable for any eye channel either. Dropping the row
(and keeping the remaining rows on their original timestamps) preserves the
temporal structure of everything else; no resampling/interpolation onto a
uniform grid is performed (verified: the stored processed files keep the raw
row order and timestamps `n`).

---

## 4. Stage 02 — Step 2: linear interpolation with `limit = 5`

### 4.1 The rule

```python
cols = ["lx", "ly", "rx", "ry"]
df[cols] = df[cols].interpolate(method="linear", limit=5,
                                limit_direction="forward")
```

- **Method:** linear, between the bracketing valid samples (positional, i.e.
  per-row index — not timestamp-weighted).
- **Limit:** **5 consecutive samples ≈ 20 ms** — declared authoritatively in
  `preprocessing_summary.json` → `"interpolation_limit_samples": 5`.
- **Direction:** forward — a NaN run of length *L* gets its **first
  min(L, 5)** samples interpolated; the remaining `L−5` stay **NaN**.
  (pandas probe: run of 8 → first 5 filled on the line, last 3 left NaN.)

### 4.2 Effect on the data

| Run length after row-drop | Outcome in `processed_recordings` |
|---|---|
| 1–5 samples (≤ 20 ms) | fully interpolated — gone |
| 6 samples | 1 residual NaN |
| 8 samples | 3 residual NaN |
| 13 samples | 8 residual NaN |

Worked example (S_1002_S1_2_PUR, rows 23328–23344):

```
proc lx : -6.8559, -6.6447, NaN ×8, -4.7437, -5.109, ...      (13-run tail)
filled  : -6.4335, -6.2222, -6.011, -5.7998, -5.5886           ← first 5, linear
residual:                       NaN, NaN, NaN                  ← last 3 (L−5)
```

### 4.3 Derived-feature NaN propagation

`binocular_dx/dy/distance` are computed **after** interpolation from the filled
eye columns:

- `binocular_dx == lx − rx` exactly (max |diff| = 0.0 in stored files)
- `binocular_distance == √(dx² + dy²)` (float precision)
- their NaN set = union of the residual eye NaN sets
  (e.g. 13 + 2 disjoint → 15 `binocular_dx` NaN rows)

### 4.4 What is *not* interpolated

`xT, yT, zT` (target) can be entirely NaN for tasks without an explicit target
(e.g. `VID`) — untouched. Auxiliary `cl*/cr*` columns keep their residual NaN.

### 4.5 Exact reproduction (verified)

Applying *row-drop → interpolate(limit=5, forward)* to the raw CSV reproduces
`processed_recordings` **exactly** (NaN positions *and* filled values):

| File | NaN positions equal | filled values equal |
|---|---|---|
| S_1002_S1_2_PUR | ✓ | ✓ |
| S_1002_S1_3_VID | ✓ | ✓ |
| S_1002_S1_1_VRG | ✓ | ✓ |
| S_1018_S1_2_PUR | ✓ | ✓ |
| S_1021_S1_2_PUR, S_1016…, S_1449…, S_1465…, S_1257…, S_1002_S2_4_TEX | ✓ | ✓ |
| S_1015_S1_2_PUR, S_1021_S2_2_PUR | ✗ (±2 NaN cells) | ✓ |

(Hypotheses tested and rejected: interpolate-then-drop, `limit_direction="both"`,
fill-only-runs-≤5, no-interpolation — each mismatched the stored NaN masks.)

---

## 5. Stage 03 — Step 1: final fill (why sequences have zero NaN)

Sequences must be NaN-free for `np.diff`/network input, so stage 03 applies a
second pass **per column over the whole recording**:

```python
X[c7] = X[c7].interpolate(method="linear", limit=5,
                          limit_direction="forward").ffill().bfill()
```

- Residual runs (tails left by stage 02) get their first 5 samples interpolated
  and the remainder **forward-filled** (leading NaNs → back-filled).
- Applied independently to **all 7 features**, so at filled rows
  `binocular_distance ≠ √(dx²+dy²)` exactly (each column is filled on its own);
  on NaN-free files the identity holds to float precision.
- Result: **every stored window has 0 NaN** (verified by chunked scans of
  `sequences/`, `sequences_gap_cleaned_20ms/`, `sequences_gap_cleaned_50ms/`
  and `cache/mc_all_20_v1.npz`).

*Verification:* for S_1002_S1_2_PUR the rule reproduces all
163 windows × 500 × 7 = 570,500 stored values with **0 mismatches**
(atol 1e-3).

---

## 6. Stage 03 — Step 2: the window-quality rule (>5 % missing)

### 6.1 Rule

```
possible window k = rows [k·250, k·250+500),  k = 0 … floor((N−500)/250)
REJECT window k if  (# rows in the window containing any NaN among the
                     7 features, measured on the PRE-FILL processed data)
                    > 25          # 5 % of 500 rows = 100 ms of missingness
```

Equivalent forms verified identical on a 120-file sample: `fraction > 0.05`
and `count > 25` both reproduce the stored `accepted_windows` **120/120**.

### 6.2 Evidence

| Check | Result |
|---|---|
| Σ possible windows over all recordings | **407,150** |
| Σ accepted (`sequence_summary.json`) | **402,934** |
| rejected = possible − accepted | **4,216** (1.04 %) |
| recordings with zero rejections | 4,490 / 5,020 |
| boundary case: window with exactly 25 missing rows | **kept** |
| windows with 35–43 missing rows (S_1002_S2_2_PUR #99/#100) | **rejected** |

Per-file accepted counts live in `sequence_generation_report.csv` and in the
master manifest `multiclass_split_recording.csv`
(`recording_rows`, `accepted_windows`).

### 6.3 Why a threshold instead of "reject any NaN"

A strict "any NaN ⇒ reject" rule would discard whole windows for a single
residual blink tail. The 5 % budget (25 rows) rejects only windows whose
content is dominated by missingness, while stage 03's fill handles the small
residual inside kept windows. Interpolation-then-rejection together give
**402,934 usable windows with zero NaN at model input**.

---

## 7. Missing-value ablation: interpolation vs. strict removal

`results/reports/ablation_missing.csv` (+ caches `strict_*.npz`):

| Method | Train windows | Test rec AUC | EER | Bal. acc. |
|---|---|---|---|---|
| **A — interpolation (≤5 samples)** *(pipeline default)* | 69,721 | 87.31 % | 21.50 % | 78.52 % |
| **B — strict removal (no missing data at all)** | 66,607 | 87.92 % | 20.53 % | 79.43 % |

- B drops every recording/window containing missing data
  (`strict_train_20.npz` keeps 3,469 recordings in `kept`).
- Cost of A: **−0.61 AUC points**; benefit: **+3,114 train windows (+4.7 %)**
  and full cohort coverage.
- Decision: **A is the pipeline default**; B remains available for comparison.

---

## 8. Gap handling (timestamp discontinuities) — experiments

Gaps = jumps in the timestamp column `n` larger than the nominal 4 ms.

### 8.1 Dry run (reject-if-window-crosses-a-gap)

`gap_filter_dry_run.csv`: per file it records `median_interval_ms ≈ 4.0004`
and `gap_threshold_ms ≈ 6.0006` (**1.5 × median**), then counts
`rejected_gap`, `rejected_quality`, `accepted_windows`
(e.g. S_1002_S1_1_VRG: 59 possible → 8 gap-rejected → 51 accepted).

### 8.2 Per-file threshold comparison

`gap_threshold_comparison.csv` — same recordings evaluated at
**10 / 20 / 50 ms** (e.g. S_1002_S1_1_VRG: 10 ms → 8 rejected,
20 ms → 8 rejected, 50 ms → 6 rejected).

### 8.3 Segmentation variant ("gap cleaning")

Instead of rejecting straddling windows, split the recording into segments at
each gap > threshold and slide windows **inside segments only**, then apply the
5 % quality rule:

`gap_threshold_final_comparison.csv`:

| Threshold | Segments | Possible (in-segment) | Quality rejects | Accepted |
|---|---|---|---|---|
| **20 ms** | 67,923 | 362,977 | 2,869 | **360,108** |
| **50 ms** | 28,734 | — | 3,320 | **376,968** |

Consistency check: `possible − quality_rejects == accepted` for 100 % of files.
Per-file reports: `gap_cleaning_20ms/gap_cleaning_report.csv`,
`gap_cleaning_50ms/gap_cleaning_report.csv` (each with a `split_manifest.csv`
and `gap_cleaning_progress.csv`). Outputs: `results/sequences_gap_cleaned_20ms/`
and `..._50ms/` (5,020 npz each, `gap_threshold_ms` stored inside).

Trade-off: finer threshold (20 ms) → more segments (67,923) → fewer valid
window positions (360 k) but no window ever spans a dropout; coarser (50 ms)
keeps 377 k windows but tolerates up to 50 ms discontinuities.

### 8.4 Was gap cleaning used?

**No — for the canonical training cache.** Verified:
`cache per-recording count == min(20, accepted_from_plain_sequences)` for
**5,020/5,020 recordings** (100,321 windows), versus only 97.35 % agreement
with the 20 ms gap-cleaned counts. The gap variants are documented
alternatives (see `docs/REPORT.md` §11.4). A 10 ms run was started and abandoned
(`sequences_gap_cleaned_10ms/` is empty).

---

## 9. Mask-aware branch — failed

`results/sequences_mask_aware_20ms/` and `..._50ms/` contain **0 files**; the
reports `results/reports/mask_aware_*/mask_aware_report.csv` record every run
aborting with:

```
None of [Index(['lx', 'ly', 'rx', 'ry'], dtype='str')] are in the [columns]
```

i.e. a pandas `KeyError`: the mask-aware builder selected the raw eye columns
from a frame that did not carry them. Because no artifact was ever produced,
missingness handling stayed with **interpolation + the 5 % quality rule**
(§4–§6); the per-row masks it would have used are retained in
`results/missingness_masks/*_mask.csv.gz` (5,020 gzip CSVs).

---

## 10. Verification recipes (reproduce every claim)

Run from the project root with any Python ≥3.10 + pandas/numpy.

**V1 — interpolation limit is 5 (authoritative declaration)**

```python
import json; print(json.load(open("results/reports/preprocessing_summary.json"))
                   ["interpolation_limit_samples"])        # → 5
```

**V2 — row-drop rule reproduces `rows_after`**

```python
import pandas as pd, glob
for f in glob.glob("data/*.csv")[:50]:
    raw = pd.read_csv(f, usecols=["x", "y"])
    n_after = len(raw) - raw[["x", "y"]].isna().any(axis=1).sum()
    # compare with preprocessing_report.rows_after for this file
```

**V3 — interpolation values are linear, limit 5**

```python
raw  = pd.read_csv("data/S_1002_S1_2_PUR.csv")
proc = pd.read_csv("results/processed_recordings/S_1002_S1_2_PUR.csv.gz",
                   compression="gzip")
d = raw[~raw[["x", "y"]].isna().any(axis=1)].reset_index(drop=True)
A = d.copy()
A[["lx","ly","rx","ry"]] = A[["lx","ly","rx","ry"]]\
        .interpolate(method="linear", limit=5, limit_direction="forward")
assert (A[["lx","ly","rx","ry"]].isna().values ==
        proc[["lx","ly","rx","ry"]].isna().values).all()     # NaN mask identical
# inspect rows 23328-23344: first 5 of the 13-run on the line, tail still NaN
```

**V4 — sequences are NaN-free and match fill(limit5→ffill→bfill)**

```python
import numpy as np, pandas as pd
proc = pd.read_csv("results/processed_recordings/S_1002_S1_2_PUR.csv.gz",
                   compression="gzip")
seq  = np.load("results/sequences/S_1002_S1_2_PUR.csv.npz")["X"]
c7 = ["lx","ly","rx","ry","binocular_dx","binocular_dy","binocular_distance"]
P = proc.copy()
P[c7] = P[c7].interpolate(method="linear", limit=5,
                          limit_direction="forward").ffill().bfill()
assert not np.isnan(seq).any()
for k in range(len(seq)):
    w = P[c7].values[k*250:k*250+500]
    assert np.allclose(w, seq[k], atol=1e-3)                # 0 mismatches
```

**V5 — the 5 % quality rule**

```python
import pandas as pd, numpy as np
m = pd.read_csv("results/reports/multiclass_split_recording.csv")
m["possible"] = np.maximum(0, (m.recording_rows - 500) // 250 + 1)
assert (m.possible - m.accepted_windows).sum() == 4216       # 407,150 → 402,934
# per window: reject iff  proc[7 features].isna().any(axis=1)
#                          [k*250:k*250+500].sum() > 25
#   → reproduces accepted_windows for 120/120 sampled files
```

**V6 — cache identity**

```python
import numpy as np, pandas as pd
c  = np.load("results/cache/mc_all_20_v1.npz", mmap_mode="r")
m  = pd.read_csv("results/reports/multiclass_split_recording.csv")
cap = m.accepted_windows.clip(upper=20).sum()
assert cap == len(c["rec"]) == 100_321                        # cap=20, plain sequences
assert c["X"].shape == (100321, 6, 500)
```

---

## 11. Windowing math reference

| Constant | Value | Where |
|---|---|---|
| Sampling rate | 250 Hz (4 ms/sample) | `src/config.py` |
| Window | 500 samples = 2.0 s | `src/config.py` |
| Step | 250 samples = 1.0 s (50 % overlap) | `src/config.py` |
| Possible windows | `floor((N−500)/250) + 1` | §6 |
| Quality budget | > 25 missing rows ⇒ reject (5 %) | §6 |
| Interpolation limit | 5 samples = 20 ms | §4 |
| Cache cap | 20 windows/recording | §10 V6 |
| Gap thresholds tried | 6 ms (dry run), 10/20/50 ms (segmentation) | §8 |

**Worked example (S_1002_S1_1_VRG):** 15,374 raw → 137 x/y rows dropped →
15,237 processed rows → `floor((15237−500)/250)+1 = 59` possible windows →
0 quality rejects → 59 accepted (`sequence_generation_report.csv`) → cache keeps
`min(20, 59) = 20` windows → 20 × 500 × 7 features → `to_channels()` →
20 × 6 × 500 float16 in `mc_all_20_v1.npz`.

**Global count flow:**

```
104,670,655 raw rows
 − 1,004,483 x/y-missing rows        → 103,666,172 processed rows
407,150 possible windows
 −  4,216 quality-rejected (>5 %)    →  402,934 accepted windows
      (train 255,754 | val 74,050 | test 73,130)
 −  cap 20/recording                 →  100,321 cached windows
      (train 63,982 | val 18,175 | test 18,164)
```

---

## 12. Channel derivation & normalization (stage 05)

```python
def to_channels(X):                       # X: (W, 500, 7)
    pos  = X[:, :, :4]                                     # lx, ly, rx, ry
    vel  = np.clip(np.diff(pos, axis=1, prepend=pos[:, :1]), -5.0, 5.0)
    disp = X[:, :, 4:6]
    disp = disp - disp.mean(axis=1, keepdims=True)         # per-window centering
    return np.concatenate([vel, disp], axis=2).transpose(0, 2, 1)   # (W, 6, 500)
```

| Ch | Content | Rationale |
|---|---|---|
| 0–1 | left-eye velocity | removes calibration/position offset, keeps saccadic kinematics |
| 2–3 | right-eye velocity | same for right eye |
| 4–5 | `dx, dy` mean-centered | keeps dynamic vergence; removes static IPD so the model focuses on behaviour |

- Velocity = first difference per sample (deg/sample); **clip ±5**
  (≈ ±1,250 °/s) suppresses tracker spikes; window's first sample = 0 (prepend).
- `binocular_distance` (7th stored feature) is not fed to the model.
- **Normalization:** μ/σ per channel from **6,000 sampled train windows
  (seed 42)**, reduced over axes `(0,2)` → shape `(1,6,1)`; applied per batch in
  `GazeWindowDataset.__getitem__` as `(x−μ)/(σ+1e-6)`; train-only jitter σ=0.05.

---

## 13. Caveats specific to preprocessing

1. **Revision skew between stages.** A 12-file spot check found that 6 files
   match the current `processed_recordings` exactly, while 6 have a contiguous
   suffix of stored windows offset by **+250…+1,250 rows** (exact content match
   at the shifted offset). The sequence `.npz` files for those recordings were
   generated against an earlier preprocessing revision and were not regenerated
   together with `processed_recordings`/manifests. Counts
   (`recording_rows`, `accepted_windows`) are consistent everywhere, labels are
   unaffected (offset stays within the same recording), and re-running stage 03
   realigns them.
2. **Stale absolute paths.** `preprocessing_summary.json` and some manifests
   reference `C:\Users\FARIA\Desktop\Minor Project\...`; `src/dataset.py`
   rewrites that prefix to the repository root at load time.
3. **`missing_before_pct` ≠ raw missingness.** It is measured *after* the x/y
   row-drop (§2); raw-missingness figures live in `raw_dataset_audit.csv`.
4. **No resampling.** Despite `n` gaps after row removal, no interpolation onto
   a uniform time grid is performed — position/feature interpolation is purely
   row-positional (linear across the row index).
5. **Empty experiment dirs.** `sequences_gap_cleaned_10ms/`,
   `sequences_mask_aware_*` contain no data files (abandoned/failed runs).

---

*All numbers verified against the repository artifacts during report
generation; see `docs/REPORT.md` §14 for cross-document caveats.*
