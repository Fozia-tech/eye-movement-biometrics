"""
Interactive Eye-Movement Biometric Identification Demonstration
===============================================================
Performs real-time biometric identification on a single test recording or window.
Outputs the top-k predicted candidates, their confidence probabilities, and
whether the true subject was correctly identified.
"""

import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src import config
from src.dataset import GazeDataManager
from src.models import build_model

def run_identification(checkpoint_path=None, rec_index=None, participant=None, save_plot=True):
    # 1. Resolve checkpoint
    if checkpoint_path is None:
        # Check available checkpoints in priority order
        for candidate in ["id_cnn_binocular_best.pt", "mc_v2_best.pt", "mc_v3_dev_best.pt"]:
            p = config.MODELS_DIR / candidate
            if p.exists():
                checkpoint_path = p
                break
    else:
        checkpoint_path = Path(checkpoint_path)

    if checkpoint_path is None or not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # 2. Load model
    ckpt = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model_type = ckpt.get("model_type", "cnn")
    channels = ckpt.get("channels", "binocular")
    in_channels = ckpt.get("in_channels", 6)
    num_classes = ckpt.get("num_classes", config.NUM_CLASSES)

    model = build_model(model_type, in_channels=in_channels, num_classes=num_classes).to(config.DEVICE)
    state = ckpt.get("model_state", ckpt.get("model", None))
    if state is None:
        raise KeyError("Could not find 'model_state' or 'model' in checkpoint")
    model.load_state_dict(state)
    model.eval()

    # 3. Load dataset manager and filter test split
    dm = GazeDataManager()
    test_df = dm.df[dm.df["mc_split"] == "test"].copy().reset_index(drop=True)

    if participant is not None:
        matched = test_df[test_df["participant"] == participant]
        if len(matched) == 0:
            raise ValueError(f"Participant '{participant}' not found in test set. Available examples: {list(test_df['participant'].unique()[:5])}")
        row = matched.iloc[0]
    elif rec_index is not None:
        if rec_index < 0 or rec_index >= len(test_df):
            raise IndexError(f"rec_index must be between 0 and {len(test_df)-1}")
        row = test_df.iloc[rec_index]
    else:
        # Pick a random sample from test set
        row = test_df.sample(1, random_state=None).iloc[0]

    rec_id = int(row.rec_id)
    true_participant = row.participant
    true_class = int(row.y)
    task_name = row.task
    session_num = row.session

    # 4. Extract windows for this recording
    channel_idx = [0, 1, 2, 3, 4, 5] if channels == "binocular" else ([0, 1] if channels == "left" else [2, 3])
    mask = (dm.RB == rec_id)
    if not np.any(mask):
        raise ValueError(f"No cached windows found for recording {rec_id}")

    windows = dm.XB[mask][:, channel_idx, :].astype(np.float32)
    x_tensor = torch.from_numpy(windows).to(config.DEVICE)
    
    # Use normalization stats stored in checkpoint if available, else from dataset manager
    if "mu" in ckpt and "sd" in ckpt:
        mu = ckpt["mu"].to(config.DEVICE)
        sd = ckpt["sd"].to(config.DEVICE)
    else:
        mu = dm.mu[:, channel_idx, :].to(config.DEVICE)
        sd = dm.sd[:, channel_idx, :].to(config.DEVICE)

    x_norm = (x_tensor - mu) / sd

    # 5. Run forward inference
    with torch.no_grad():
        logits = model(x_norm)
        win_probs = F.softmax(logits, dim=1).cpu().numpy()  # (num_windows, num_classes)
        rec_probs = np.mean(win_probs, axis=0)              # Average voting over recording

    # 6. Rank predictions
    ranked_classes = np.argsort(rec_probs)[::-1]
    top5_classes = ranked_classes[:5]
    top5_probs = rec_probs[top5_classes]

    # Map class index back to participant label
    class_to_participant = dict(zip(dm.df["y"], dm.df["participant"]))
    top5_participants = [class_to_participant.get(c, f"Class_{c}") for c in top5_classes]

    # True class rank
    true_rank = int(np.where(ranked_classes == true_class)[0][0]) + 1
    is_correct_top1 = (true_rank == 1)
    is_correct_top5 = (true_rank <= 5)

    # 7. Print CLI Report
    print("\n" + "=" * 65)
    print("      🎯 OCULOMOTOR BIOMETRIC IDENTIFICATION DEMONSTRATION")
    print("=" * 65)
    print(f"Evaluated Checkpoint : {checkpoint_path.name} ({model_type.upper()})")
    print(f"Recording ID         : {rec_id} (Test Split)")
    print(f"Ground Truth Subject : {true_participant} (Class ID: {true_class})")
    print(f"Visual Task          : {task_name} | Session: {session_num}")
    print(f"Windows Analyzed     : {len(windows)} windows ({len(windows)*1.0 + 1.0:.1f} seconds of gaze)")
    print("-" * 65)
    print("Top-5 Predicted Identities (across 407 cohort participants):")
    print("-" * 65)
    for rank, (cand, p_idx, prob) in enumerate(zip(top5_participants, top5_classes, top5_probs), 1):
        match_symbol = "✓ [GROUND TRUTH]" if p_idx == true_class else ""
        print(f"  Rank {rank}: {cand:<8} (Class {p_idx:3d})  -->  {prob*100:6.2f}% confidence  {match_symbol}")
    print("-" * 65)
    if is_correct_top1:
        print(f"RESULT: SUCCESSFUL IDENTIFICATION (Rank 1, Confidence: {top5_probs[0]*100:.2f}%)")
    elif is_correct_top5:
        print(f"RESULT: PARTIAL MATCH (Identified within Top-5, True Rank: {true_rank})")
    else:
        print(f"RESULT: MISIDENTIFIED (True Subject Rank: {true_rank} of 407)")
    print("=" * 65 + "\n")

    # 8. Visual plot
    if save_plot:
        fig, (ax_sig, ax_bar) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={'width_ratios': [1.8, 1.2]})
        
        # Plot 1: Gaze dynamics snippet (first 2-second window)
        time_axis = np.linspace(0, 2.0, 500)
        ax_sig.plot(time_axis, windows[0, 0, :], label="Left Eye Horiz. Vel (vlx)", color='#1f77b4', alpha=0.85)
        ax_sig.plot(time_axis, windows[0, 1, :], label="Left Eye Vert. Vel (vly)", color='#aec7e8', alpha=0.85)
        ax_sig.plot(time_axis, windows[0, 2, :], label="Right Eye Horiz. Vel (vrx)", color='#ff7f0e', alpha=0.85)
        if in_channels == 6:
            ax_sig.plot(time_axis, windows[0, 4, :] * 5, label="Horiz. Disparity dx (x5)", color='#2ca02c', linewidth=1.5)
        ax_sig.set_title(f"Gaze Dynamics Sample: {true_participant} ({task_name}, S{session_num})", fontsize=11, fontweight='bold')
        ax_sig.set_xlabel("Time (seconds)", fontsize=10)
        ax_sig.set_ylabel("Velocity (°/s) / Disparity (°)", fontsize=10)
        ax_sig.legend(loc="upper right", fontsize=8)
        ax_sig.grid(True, linestyle="--", alpha=0.4)

        # Plot 2: Top-5 Prediction Probability Bar Chart
        colors = ['#2ca02c' if p_idx == true_class else '#1f77b4' for p_idx in top5_classes[::-1]]
        y_pos = np.arange(len(top5_participants))
        bars = ax_bar.barh(y_pos, top5_probs[::-1] * 100, color=colors, height=0.55)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(top5_participants[::-1], fontsize=10, fontweight='bold')
        ax_bar.set_xlabel("Identification Confidence (%)", fontsize=10)
        ax_bar.set_title(f"Identification Probabilities (True Rank: {true_rank})", fontsize=11, fontweight='bold')
        ax_bar.set_xlim(0, max(100, float(np.max(top5_probs)*100) + 15))
        for bar in bars:
            w = bar.get_width()
            ax_bar.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center', fontsize=9, fontweight='bold')
        ax_bar.grid(axis="x", linestyle="--", alpha=0.4)

        plt.tight_layout()
        plot_out = config.FIGURES_DIR / "demo_identification.png"
        plt.savefig(plot_out, dpi=150)
        plt.close()
        print(f"Demo plot saved to: {plot_out}\n")

    return {
        "true_participant": true_participant,
        "true_class": true_class,
        "true_rank": true_rank,
        "top5_participants": top5_participants,
        "top5_probs": top5_probs
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demonstrate live biometric identification on a test sample.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--index", type=int, default=None, help="Test recording index (0 to 908)")
    parser.add_argument("--participant", type=str, default=None, help="Specific participant ID (e.g. P_004)")
    parser.add_argument("--random", action="store_true", help="Pick a random test recording")
    args = parser.parse_args()

    run_identification(
        checkpoint_path=args.checkpoint,
        rec_index=args.index,
        participant=args.participant,
        save_plot=True
    )
