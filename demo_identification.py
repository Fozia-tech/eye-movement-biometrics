"""
Comprehensive Biometric Identification Demo
============================================
Shows exactly how many of the 407 participants the model can correctly
identify, using three modes:
  1. Single random identification challenge (interactive)
  2. Full cohort sweep - shows "X out of 407 correctly identified"
  3. Per-participant bar chart visualization
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn.functional as F

from src import config
from src.dataset import GazeDataManager
from src.models import build_model


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model_type = ckpt.get("model_type", "cnn")
    channels   = ckpt.get("channels", "binocular")
    in_channels = ckpt.get("in_channels", 6)
    num_classes = ckpt.get("num_classes", config.NUM_CLASSES)
    model = build_model(model_type, in_channels=in_channels, num_classes=num_classes).to(config.DEVICE)
    state = ckpt.get("model_state", ckpt.get("model", None))
    model.load_state_dict(state)
    model.eval()
    return model, channels, in_channels, ckpt


def get_channel_idx(channels):
    if channels == "binocular": return [0, 1, 2, 3, 4, 5]
    if channels == "left":      return [0, 1]
    return [2, 3]


def predict_recording(model, dm, rec_id, channel_idx, mu, sd):
    """Returns avg_probs (num_classes,) or None if no windows."""
    mask = dm.RB == rec_id
    if not np.any(mask):
        return None
    windows = dm.XB[mask][:, channel_idx, :].astype(np.float32)
    x = torch.from_numpy(windows).to(config.DEVICE)
    x = (x - mu) / sd
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).cpu().numpy()
    return np.mean(probs, axis=0)


# ------------------------------------------------------------------
# ENSEMBLE: average probabilities from multiple checkpoints
# ------------------------------------------------------------------
def build_ensemble(checkpoints, dm):
    loaded = []
    for cp in checkpoints:
        p = Path(cp)
        if p.exists():
            m, channels, _, ckpt = load_model(p)
            ch_idx = get_channel_idx(channels)
            mu = dm.mu[:, ch_idx, :].to(config.DEVICE)
            sd = dm.sd[:, ch_idx, :].to(config.DEVICE)
            loaded.append((m, ch_idx, mu, sd, p.name))
            print(f"  Loaded: {p.name}")
    return loaded


# ------------------------------------------------------------------
# MODE 1: Single live demo
# ------------------------------------------------------------------
def run_single_demo(ensemble, dm, test_df, rec_index=None, participant=None):
    if participant:
        rows = test_df[test_df["participant"] == participant]
        if rows.empty:
            print(f"Participant {participant} not in test set.")
            return
        row = rows.iloc[0]
    elif rec_index is not None:
        row = test_df.iloc[rec_index]
    else:
        row = test_df.sample(1).iloc[0]

    rec_id        = int(row.rec_id)
    true_class    = int(row.y)
    true_part     = row.participant
    task          = row.task
    session       = row.session
    class_to_part = dict(zip(dm.df["y"], dm.df["participant"]))

    # Average ensemble probabilities
    all_probs = []
    for model, ch_idx, mu, sd, name in ensemble:
        p = predict_recording(model, dm, rec_id, ch_idx, mu, sd)
        if p is not None:
            all_probs.append(p)
    if not all_probs:
        print("No windows found for this recording.")
        return
    avg_probs = np.mean(all_probs, axis=0)

    ranked = np.argsort(avg_probs)[::-1]
    top5   = ranked[:5]
    true_rank = int(np.where(ranked == true_class)[0][0]) + 1

    print("\n" + "=" * 65)
    print("   🎯 LIVE BIOMETRIC IDENTIFICATION DEMO")
    print("=" * 65)
    print(f"Models in Ensemble  : {len(ensemble)}")
    print(f"Recording ID        : {rec_id}  |  Task: {task}  |  Session: {session}")
    print(f"True Identity       : {true_part} (Class {true_class})")
    print(f"Windows Analysed    : {int(np.sum(dm.RB == rec_id))} × 2s windows of binocular gaze")
    print("-" * 65)
    print("Top-5 Predicted Identities (from 407 candidates):")
    print("-" * 65)
    for rank, cls in enumerate(top5, 1):
        label = "✓ MATCH" if cls == true_class else ""
        print(f"  Rank {rank}: {class_to_part.get(cls,'?'):<8}  confidence {avg_probs[cls]*100:6.2f}%  {label}")
    print("-" * 65)
    result = ("✅ CORRECTLY IDENTIFIED (Rank 1)" if true_rank == 1
              else f"⚠️  FOUND in Top-{true_rank}" if true_rank <= 10
              else f"❌  NOT IDENTIFIED  (True Rank: {true_rank}/407)")
    print(f"RESULT: {result}")
    print("=" * 65)


# ------------------------------------------------------------------
# MODE 2 + 3: Full cohort sweep
# ------------------------------------------------------------------
def run_full_cohort(ensemble, dm, test_df, save_plot=True):
    class_to_part = dict(zip(dm.df["y"], dm.df["participant"]))

    # Per-participant aggregation: pool ALL their test recordings
    participant_probs = {}  # participant -> sum of probs
    participant_true  = {}

    print(f"\nRunning full cohort sweep over {len(test_df)} test recordings …")

    for _, row in test_df.iterrows():
        rec_id     = int(row.rec_id)
        true_class = int(row.y)
        part       = row.participant

        all_probs = []
        for model, ch_idx, mu, sd, _ in ensemble:
            p = predict_recording(model, dm, rec_id, ch_idx, mu, sd)
            if p is not None:
                all_probs.append(p)
        if not all_probs:
            continue
        avg_p = np.mean(all_probs, axis=0)

        if part not in participant_probs:
            participant_probs[part] = np.zeros(config.NUM_CLASSES)
            participant_true[part]  = true_class
        participant_probs[part] += avg_p

    # Evaluate each participant
    results = []
    for part, probs in participant_probs.items():
        pred_class = int(np.argmax(probs))
        ranked     = np.argsort(probs)[::-1]
        true_cls   = participant_true[part]
        true_rank  = int(np.where(ranked == true_cls)[0][0]) + 1
        results.append({
            "participant": part,
            "true_class":  true_cls,
            "pred_class":  pred_class,
            "confidence":  float(probs[pred_class] / probs.sum()),
            "correct_top1": (true_rank == 1),
            "correct_top5": (true_rank <= 5),
            "correct_top10": (true_rank <= 10),
            "rank": true_rank
        })

    res_df = results_df = pd.DataFrame(results).sort_values("participant").reset_index(drop=True)

    total  = len(res_df)
    top1   = res_df["correct_top1"].sum()
    top5   = res_df["correct_top5"].sum()
    top10  = res_df["correct_top10"].sum()
    wrong  = total - top1

    print("\n" + "=" * 65)
    print("   📊 IDENTIFICATION REPORT — 407 PARTICIPANTS COHORT")
    print("=" * 65)
    print(f"  Total Participants : {total}")
    print(f"  Correctly Identified (Rank-1) : {top1:3d} / {total}  = {top1/total*100:.1f}%")
    print(f"  Found within Top-5            : {top5:3d} / {total}  = {top5/total*100:.1f}%")
    print(f"  Found within Top-10           : {top10:3d} / {total}  = {top10/total*100:.1f}%")
    print(f"  Misidentified                 : {wrong:3d} / {total}  = {wrong/total*100:.1f}%")
    print("=" * 65)

    # Show some correctly identified examples
    correct_examples = res_df[res_df["correct_top1"]].head(10)
    print("\n✅ Sample Correctly Identified Participants:")
    for _, r in correct_examples.iterrows():
        print(f"   {r['participant']}  confidence {r['confidence']*100:.1f}%")

    # Show some hardest failures
    failures = res_df[~res_df["correct_top1"]].sort_values("rank", ascending=False).head(5)
    print("\n❌ Hardest Misidentifications (highest rank error):")
    for _, r in failures.iterrows():
        print(f"   {r['participant']}  → true rank {r['rank']}/407")

    if save_plot:
        _plot_cohort(res_df, top1, top5, top10, total)

    return res_df


def _plot_cohort(res_df, top1, top5, top10, total):
    fig = plt.figure(figsize=(18, 8))
    gs  = fig.add_gridspec(1, 3, width_ratios=[2.5, 1, 1], wspace=0.3)

    # --- Panel 1: Per-participant rank heatmap ---
    ax1 = fig.add_subplot(gs[0])
    n   = len(res_df)
    side = int(np.ceil(np.sqrt(n)))
    grid = np.full(side * side, np.nan)
    for i, rank in enumerate(res_df["rank"].values):
        grid[i] = rank
    grid = grid.reshape(side, side)

    cmap = plt.cm.RdYlGn_r
    im   = ax1.imshow(grid, cmap=cmap, vmin=1, vmax=50, aspect="auto")
    ax1.set_title("Per-Participant True Rank (1=Correct, Green=Good)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Participant Index (column)", fontsize=9)
    ax1.set_ylabel("Participant Index (row)", fontsize=9)
    ax1.axis("off")
    plt.colorbar(im, ax=ax1, label="Rank (capped at 50)", fraction=0.03, pad=0.02)

    # --- Panel 2: Rank distribution histogram ---
    ax2 = fig.add_subplot(gs[1])
    ranks = res_df["rank"].clip(upper=50).values
    ax2.hist(ranks, bins=30, color="#2a7f62", edgecolor="white", alpha=0.85)
    ax2.axvline(1,  color="green", linestyle="--", linewidth=1.5, label=f"Rank-1: {top1} ({top1/total*100:.0f}%)")
    ax2.axvline(5,  color="orange", linestyle="--", linewidth=1.5, label=f"Rank-5: {top5} ({top5/total*100:.0f}%)")
    ax2.axvline(10, color="red", linestyle="--", linewidth=1.5, label=f"Rank-10: {top10} ({top10/total*100:.0f}%)")
    ax2.set_title("Rank Distribution\nacross 407 Participants", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Rank of True Identity", fontsize=9)
    ax2.set_ylabel("Count of Participants", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # --- Panel 3: Summary donut chart ---
    ax3 = fig.add_subplot(gs[2])
    only_top1  = top1
    only_top5  = top5  - top1
    only_top10 = top10 - top5
    rest        = total - top10
    sizes  = [only_top1, only_top5, only_top10, rest]
    labels = [f"Rank-1\n{only_top1} ({only_top1/total*100:.0f}%)",
              f"Rank 2-5\n{only_top5} ({only_top5/total*100:.0f}%)",
              f"Rank 6-10\n{only_top10} ({only_top10/total*100:.0f}%)",
              f"Rank>10\n{rest} ({rest/total*100:.0f}%)"]
    colors = ["#2ca02c", "#98df8a", "#ffbb78", "#d62728"]
    wedges, texts = ax3.pie(sizes, labels=labels, colors=colors,
                            startangle=90, wedgeprops=dict(width=0.55),
                            textprops=dict(fontsize=8))
    ax3.set_title(f"407-Class Identification\nSummary", fontsize=11, fontweight="bold")

    plt.suptitle(
        f"Biometric Identification of {total} Participants from GazeBaseVR\n"
        f"1D CNN (ResNet) · 25 Epochs · Binocular Gaze · 250 Hz",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out = config.FIGURES_DIR / "cohort_identification_demo.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nVisualization saved → {out}")


# ------------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Biometric identification demo across 407 participants")
    parser.add_argument("--mode", choices=["single", "full"], default="full",
                        help="'single': one random identification  |  'full': sweep all 407 participants")
    parser.add_argument("--random", action="store_true", help="Pick a random recording (single mode)")
    parser.add_argument("--index",       type=int,  default=None, help="Test recording index (0–908) for single mode")
    parser.add_argument("--participant", type=str,  default=None, help="Participant ID e.g. P_004 for single mode")
    parser.add_argument("--checkpoints", nargs="+",
                        default=["results/models/id_cnn_binocular_best.pt",
                                 "results/models/id_cnngru_binocular_best.pt",
                                 "results/models/id_transformer_binocular_best.pt"],
                        help="One or more checkpoint paths (ensemble if multiple)")
    args = parser.parse_args()

    dm      = GazeDataManager()
    test_df = dm.df[dm.df["mc_split"] == "test"].copy().reset_index(drop=True)

    print(f"\nBuilding model ensemble from {len(args.checkpoints)} checkpoint(s):")
    ensemble = build_ensemble(args.checkpoints, dm)

    if not ensemble:
        raise RuntimeError("No valid checkpoints found.")

    if args.mode == "single":
        run_single_demo(ensemble, dm, test_df, rec_index=args.index, participant=args.participant)
    else:
        run_full_cohort(ensemble, dm, test_df, save_plot=True)
