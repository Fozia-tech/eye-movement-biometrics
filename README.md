# Eye-Movement Biometric Identification Using Binocular Gaze Dynamics and Deep Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Minor Project Dissertation**  
Submitted in partial fulfilment of the requirements for the degree of  
**Master of Science in Artificial Intelligence and Machine Learning (M.Sc. AI & ML)**  
*(Session 2025–2027)*

* **Author**: FOZIA (Roll No: **25MAM012**)  
* **Supervisor**: Prof. Suraiya Jabin  
* **Department**: Department of Computer Science, Jamia Millia Islamia, New Delhi - 110025  

---

## 📌 Project Overview

Eye movement biometrics is an emerging behavioral biometric modality leveraging individual-specific oculomotor dynamics for user recognition. While traditional gaze biometrics has focused primarily on monocular signals or binary authentication (genuine vs. impostor verification), this project investigates **closed-set multiclass biometric identification** across a large cohort of **407 participants** using **binocular gaze dynamics**.

Using the large-scale **GazeBaseVR** dataset (5,020 binocular recordings sampled at 250 Hz across 5 visual tasks and multiple recording sessions), this framework addresses the core objectives from the project synopsis:

1. **Biomechanical Feature Engineering**: Transforming raw spatial gaze into continuous angular velocities, tangential speeds, and physiological binocular disparity ($dx, dy$) parameterizing interpupillary distance (IPD).
2. **Monocular vs. Binocular Comparison**: Quantifying the biometric superiority of joint binocular dynamics over individual monocular eyes.
3. **Deep Learning Model Suite**: Comparative evaluation of three paradigms:
   * **1D Residual CNN (ResNet Baseline)** for spatial and kinematic motif extraction.
   * **CNN-GRU** combining convolutional feature downsampling with bidirectional recurrent temporal modeling.
   * **Temporal Transformer** utilizing multi-head self-attention with sinusoidal positional encoding for long-range temporal representations.
4. **Stimulus & Longitudinal Robustness**: Evaluating recognition stability across 5 visual tasks (`VRG`, `PUR`, `VID`, `TEX`, `RAN`) and repeated recording sessions (`Session 1` vs `Session 2`).
5. **Multi-Scale Decision Fusion**: Demonstrating that aggregating probability distributions over full 30–60 second recordings boosts Top-1 recognition from isolated 2-second glimpse windows.

---

## 📁 Repository Structure

```
Minor Project/
├── src/                               # Core modular package
│   ├── config.py                      # Central paths, CPU threads, and hyperparameters
│   ├── dataset.py                     # Memory-mapped fast data streaming (0.16s batch slicing)
│   ├── models.py                      # 1D CNN, CNN-GRU, and Temporal Transformer architectures
│   └── metrics.py                     # Top-k accuracy, Macro F1, and CMC curve computation
├── data/                              # GazeBaseVR raw CSV recordings (untracked)
├── results/
│   ├── figures/                       # Evaluation charts, CMC curves, and comparison plots
│   ├── reports/                       # Evaluation metrics CSVs, split manifests, and summaries
│   ├── models/                        # Saved model checkpoints (*.pt)
│   └── cache/                         # Memory-mapped precomputed arrays
├── main.ipynb                         # 📖 Master Thesis Notebook (11 structured sections)
├── train.py                           # CLI training runner with validation tracking
├── evaluate.py                        # CLI test evaluation engine (Task, Session, Window, Recording)
├── requirements.txt                   # Project dependencies
├── .gitignore                         # Comprehensive ignore rules for large datasets
└── README.md                          # Project documentation
```

---

## 🔬 Dataset (GazeBaseVR)

The study utilizes the **GazeBaseVR** dataset:
* **Participants**: 407 unique human subjects.
* **Recordings**: 5,020 total recordings collected at **250 Hz**.
* **Visual Tasks**:
  1. `VRG` (Vergence): Tracking a point target moving in depth.
  2. `PUR` (Smooth Pursuit): Continuous tracking of a moving visual target.
  3. `VID` (Video Viewing): Free viewing of natural video scenes.
  4. `TEX` (Text Reading): Left-to-right rhythmic reading saccades and fixations.
  5. `RAN` (Random Saccades): Ballistic saccadic jumps across wide visual angles.
* **Sessions**: Repeat recordings separated by longitudinal intervals (`Session 1`, `Session 2`).
* **Partitioning**: Closed-set, recording-level stratified split (Train: 3,202, Validation: 909, Held-Out Test: 909 recordings). All 407 participants exist in all partitions without window-level data leakage.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/eye-movement-biometrics.git
cd eye-movement-biometrics
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Quickstart & Usage

### Option A: Interactive Master Notebook (Recommended)
Launch Jupyter and open `main.ipynb`:
```bash
jupyter notebook main.ipynb
```
The notebook contains **11 numbered sections** executing the entire pipeline from data inspection to model comparison, task-wise breakdowns, and CMC visualization.

---

### Option B: Command-Line Training & Evaluation

#### 1. Train the Three Synopsis Models (Binocular Dynamics)
```bash
# 1. 1D CNN (ResNet Baseline)
python train.py --model cnn --channels binocular --epochs 25 --name id_cnn_binocular

# 2. CNN-GRU Spatio-Temporal Model
python train.py --model cnngru --channels binocular --epochs 25 --name id_cnngru_binocular

# 3. Temporal Transformer Model
python train.py --model transformer --channels binocular --epochs 25 --name id_transformer_binocular
```

#### 2. Train Monocular Models (Left vs. Right Eye Ablation)
```bash
# Left Eye Only
python train.py --model cnn --channels left --epochs 20 --name id_cnn_left

# Right Eye Only
python train.py --model cnn --channels right --epochs 20 --name id_cnn_right
```

#### 3. Run Full Held-Out Test Evaluation
```bash
# Evaluate any saved checkpoint on all 909 test recordings
python evaluate.py --checkpoint results/models/id_cnn_binocular_best.pt --fast
```
*Outputs generated in `results/reports/` and `results/figures/`:*
* `*_test_evaluation.csv`: Window vs. Recording Level Top-1, Top-5, Top-10, Macro F1.
* `*_task_breakdown.csv`: Accuracy breakdown for `VRG`, `PUR`, `VID`, `TEX`, `RAN`.
* `*_session_breakdown.csv`: Robustness between `Session 1` and `Session 2`.
* `*_cmc.csv` & `*_evaluation_plots.png`: Cumulative Match Characteristic curves (Rank-1 through Rank-20).

---

## 📊 Key Findings & Experimental Results

### 1. Monocular vs. Binocular Discriminability
| Gaze Representation | Input Channels | Test ROC-AUC | Test EER | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Left Eye Monocular** | 2 ($v_{lx}, v_{ly}$) | 79.01% | 28.25% | 71.74% |
| **Right Eye Monocular** | 2 ($v_{rx}, v_{ry}$) | 81.93% | 26.51% | 73.47% |
| **Binocular Dynamics** | 6 (Velocities + Disparities) | **87.31%** | **21.50%** | **78.52%** |

*Conclusion*: Joint binocular dynamics provide a **$+6\%$ to $+8\%$ gain in recognition AUC**, demonstrating that vergence and stereoscopic alignment parameters capture critical biometric identity.

---

### 2. Deep Learning Model Benchmark (Binocular Gaze)
| Model Architecture | Parameters | Test ROC-AUC | Test EER | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **1D CNN (ResNet Baseline)** | 428,928 | 87.31% | 21.50% | 78.52% |
| **CNN-GRU (Spatio-Temporal)** | 254,464 | 87.11% | 21.51% | 78.56% |
| **Temporal Transformer** | 139,392 | **88.03%** | **20.50%** | **79.57%** |

---

### 3. Multi-Scale Decision Fusion (407 Classes)
| Aggregation Setting | Window Duration | Decisions | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Isolated Window** | 2.0 seconds | 18,164 | 18.58% | 41.29% | 52.80% |
| **Single Full Recording** | 30–60 seconds | 909 | **41.80% – 46.42%** | **68.43% – 72.17%** | **80.31%** |
| **Multi-Recording Fusion** | Longitudinal | 407 | **60.20%** | **82.80%** | **87.96%** |

*(Random guessing chance across 407 classes is $\frac{1}{407} \approx 0.24\%$. Recording decision fusion achieves $>175\times$ baseline performance).*

---

### 4. Visual Task Breakdown (Recording Level)
* **Video Viewing (`VID`)**: **64.2% Top-1 / 85.5% Top-5** — Strongest discriminative salience patterns in natural scenes.
* **Text Reading (`TEX`)**: **57.4% Top-1 / 83.7% Top-5** — High personal reading rhythmicity.
* **Random Saccades (`RAN`)**: **51.1% Top-1 / 80.6% Top-5** — Ballistic saccade velocity signatures.
* **Smooth Pursuit (`PUR`)**: **39.6% Top-1 / 67.4% Top-5** — Continuous target-driven kinematic feedback.
* **Vergence (`VRG`)**: **22.3% Top-1 / 41.9% Top-5** — Depth-driven motion dominates over individual identity.

---

### 5. Longitudinal 3-Round Unseen Generalization (Trained Strictly on Round 1)
To measure true out-of-session generalization across months-apart visits, the 1D ResNet CNN was trained **exclusively on Round 1** (`S_1xxx`, 25 epochs) and evaluated on **completely unseen Round 2 (`S_2xxx`) and Round 3 (`S_3xxx`)**:

| Evaluation Round | Participants | Recordings | Window Top-1 | Recording Top-1 | Top-5 | Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1 (Held-Out)** | 407 | 814 | 23.40% | **57.49%** | **81.20%** | **88.57%** |
| **Round 2 (Unseen)** | 35 | 350 | 6.19% | **12.00%** | **32.00%** | **40.86%** |
| **Round 3 (Unseen)** | 60 | 600 | 7.28% | **16.83%** | **35.50%** | **46.17%** |

*Conclusion*: Same-visit held-out recognition reaches **57.49% Top-1 (81.20% Top-5)**. Across completely unseen longitudinal visits months later (Rounds 2 & 3), accuracy drops to **12.00%–16.83% Top-1 (40.86%–46.17% Top-10)**—still **50×–70× above random chance (0.24%)**, highlighting longitudinal headset/calibration drift as a key real-world challenge.

---

## 🛠️ Dependencies

* Python 3.10+
* PyTorch
* NumPy
* Pandas
* SciPy
* Scikit-Learn
* Matplotlib

Install via `pip install -r requirements.txt`.

---

## 📜 Citation & Academic Use

If referencing this work in academic research, please cite:

```bibtex
@mastersthesis{fozia2027eyebiometrics,
  author    = {Fozia},
  title     = {Eye-Movement Biometric Identification Using Binocular Gaze Dynamics and Deep Learning},
  school    = {Jamia Millia Islamia},
  department= {Department of Computer Science},
  year      = {2027},
  address   = {New Delhi, India},
  note      = {Supervised by Prof. Suraiya Jabin}
}
```

---

## 📄 License
This repository is released under the [MIT License](LICENSE).
