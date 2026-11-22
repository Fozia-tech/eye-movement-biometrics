import os
from pathlib import Path
import torch

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
SEQUENCES_DIR = RESULTS_DIR / "sequences"
REPORTS_DIR = RESULTS_DIR / "reports"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"
SPLIT_FILE = REPORTS_DIR / "multiclass_split_recording.csv"

# Ensure output directories exist
for folder in [RESULTS_DIR, REPORTS_DIR, MODELS_DIR, FIGURES_DIR, CACHE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Dataset & Task Constants
SAMPLING_RATE = 250  # Hz
WINDOW_SIZE = 500    # samples = 2.0 seconds
STEP_SIZE = 250      # samples = 1.0 second (50% overlap)
NUM_CLASSES = 407    # GazeBaseVR total participants

# Hardware & Training Constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_THREADS = 4
torch.set_num_threads(NUM_THREADS)

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
