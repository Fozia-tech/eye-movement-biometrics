import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src import config
from src.dataset import GazeDataManager
from src.models import build_model
from src.metrics import compute_classification_metrics, compute_cmc_curve

def evaluate_checkpoint(checkpoint_path, full_recording_eval=True):
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"\n{'='*60}")
    print(f"Evaluating Checkpoint: {ckpt_path.name}")
    print(f"{'='*60}")

    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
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

    dm = GazeDataManager()

    # 1. Window-level test evaluation using cached test bank
    print("\n--- 1. Evaluating Window-Level Test Performance ---")
    test_loader = dm.get_loader("test", channel_mode=channels, batch_size=config.BATCH_SIZE, shuffle=False)
    
    all_win_probs = []
    all_win_targets = []
    all_win_recs = []

    with torch.no_grad():
        for x, y, r in test_loader:
            x = x.to(config.DEVICE)
            probs = F.softmax(model(x), dim=1).cpu().numpy()
            all_win_probs.append(probs)
            all_win_targets.append(y.numpy())
            all_win_recs.append(r.numpy())

    all_win_probs = np.concatenate(all_win_probs, axis=0)
    all_win_targets = np.concatenate(all_win_targets, axis=0)
    all_win_recs = np.concatenate(all_win_recs, axis=0)

    win_metrics = compute_classification_metrics(all_win_targets, all_win_probs)
    print("Window-Level Results (Sampled Test Windows):")
    for k, v in win_metrics.items():
        print(f"  {k:18s}: {v*100:.2f}%" if "Acc" in k or "Top" in k or "Macro" in k else f"  {k:18s}: {v:.4f}")

    # 2. Recording-level test evaluation
    print("\n--- 2. Evaluating Recording-Level Test Performance ---")
    test_rows = dm.df[dm.df["mc_split"] == "test"].copy().reset_index(drop=True)
    print(f"Total test recordings: {len(test_rows)}")

    rec_targets = []
    rec_probs = []
    rec_tasks = []
    rec_sessions = []
    rec_participants = []

    t0 = time.time()
    with torch.no_grad():
        for i, row in enumerate(test_rows.itertuples()):
            rec_id = row.rec_id
            if full_recording_eval:
                x_full, y_target, meta = dm.load_full_recording_windows(rec_id, channel_mode=channels)
                if x_full is None or len(x_full) == 0:
                    continue
                x_full = x_full.to(config.DEVICE)
                probs = F.softmax(model(x_full), dim=1).cpu().numpy()
                avg_prob = np.mean(probs, axis=0)
            else:
                mask = (all_win_recs == rec_id)
                if not np.any(mask):
                    continue
                avg_prob = np.mean(all_win_probs[mask], axis=0)
                y_target = row.y
                meta = row

            rec_probs.append(avg_prob)
            rec_targets.append(y_target)
            rec_tasks.append(row.task)
            rec_sessions.append(row.session)
            rec_participants.append(row.participant)

            if (i + 1) % 200 == 0 or (i + 1) == len(test_rows):
                print(f"  Processed {i+1}/{len(test_rows)} test recordings ({(time.time()-t0):.1f}s)")

    rec_probs = np.array(rec_probs)
    rec_targets = np.array(rec_targets)
    rec_tasks = np.array(rec_tasks)
    rec_sessions = np.array(rec_sessions)

    rec_metrics = compute_classification_metrics(rec_targets, rec_probs)
    print("\nRecording-Level Results:")
    for k, v in rec_metrics.items():
        print(f"  {k:18s}: {v*100:.2f}%" if "Acc" in k or "Top" in k or "Macro" in k else f"  {k:18s}: {v:.4f}")

    # 3. Visual Task breakdown
    print("\n--- 3. Task-Wise Breakdown (Recording Level) ---")
    task_results = []
    for task_name in sorted(np.unique(rec_tasks)):
        t_mask = (rec_tasks == task_name)
        t_res = compute_classification_metrics(rec_targets[t_mask], rec_probs[t_mask], k_list=(1, 5))
        t_res["Task"] = task_name
        t_res["N_Recordings"] = int(np.sum(t_mask))
        task_results.append(t_res)
        print(f"  Task {task_name:4s} (N={t_res['N_Recordings']}): Top-1 = {t_res['Top-1']*100:.2f}%, Top-5 = {t_res['Top-5']*100:.2f}%")
    task_df = pd.DataFrame(task_results)

    # 4. Session breakdown
    print("\n--- 4. Session-Wise Breakdown (Recording Level) ---")
    session_results = []
    for s_idx in sorted(np.unique(rec_sessions)):
        s_mask = (rec_sessions == s_idx)
        s_res = compute_classification_metrics(rec_targets[s_mask], rec_probs[s_mask], k_list=(1, 5))
        s_res["Session"] = f"Session {s_idx}"
        s_res["N_Recordings"] = int(np.sum(s_mask))
        session_results.append(s_res)
        print(f"  Session {s_idx} (N={s_res['N_Recordings']}): Top-1 = {s_res['Top-1']*100:.2f}%, Top-5 = {s_res['Top-5']*100:.2f}%")
    session_df = pd.DataFrame(session_results)

    # 5. CMC Curve
    cmc = compute_cmc_curve(rec_targets, rec_probs, max_rank=20)
    print(f"\nCMC Rank-1: {cmc[0]*100:.2f}% | Rank-5: {cmc[4]*100:.2f}% | Rank-10: {cmc[9]*100:.2f}% | Rank-20: {cmc[19]*100:.2f}%")

    # Save summary tables
    exp_stem = ckpt_path.stem.replace("_best", "")
    summary_df = pd.DataFrame([
        {"Level": "Window (2s sample)", "N": len(all_win_targets), **win_metrics},
        {"Level": "Recording (Full voting)", "N": len(rec_targets), **rec_metrics}
    ])
    summary_path = config.REPORTS_DIR / f"{exp_stem}_test_evaluation.csv"
    task_path = config.REPORTS_DIR / f"{exp_stem}_task_breakdown.csv"
    session_path = config.REPORTS_DIR / f"{exp_stem}_session_breakdown.csv"
    cmc_path = config.REPORTS_DIR / f"{exp_stem}_cmc.csv"

    summary_df.to_csv(summary_path, index=False)
    task_df.to_csv(task_path, index=False)
    session_df.to_csv(session_path, index=False)
    pd.DataFrame({"Rank": np.arange(1, 21), "Recognition_Rate": cmc}).to_csv(cmc_path, index=False)

    print(f"\nSaved evaluation reports:")
    print(f"  - {summary_path}")
    print(f"  - {task_path}")
    print(f"  - {session_path}")

    # Generate Figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Plot CMC
    axes[0].plot(np.arange(1, 21), cmc * 100, marker='o', color="#2a7f62", linewidth=2)
    axes[0].set_title(f"Cumulative Match Characteristic ({exp_stem})")
    axes[0].set_xlabel("Rank (k)")
    axes[0].set_ylabel("Identification Rate (%)")
    axes[0].set_xticks(range(1, 21, 2))
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Plot Task Top-1
    task_names = [r["Task"] for r in task_results]
    task_top1 = [r["Top-1"] * 100 for r in task_results]
    axes[1].bar(task_names, task_top1, color="#3b6ea5", width=0.5)
    axes[1].set_title("Identification Rate by Visual Task (Top-1 %)")
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    for i, v in enumerate(task_top1):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig_path = config.FIGURES_DIR / f"{exp_stem}_evaluation_plots.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Saved evaluation figure to: {fig_path}")

    return summary_df

def main():
    parser = argparse.ArgumentParser(description="Evaluate Gaze Identification Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--fast", action="store_true", help="Use fast evaluation on sampled windows rather than full recording files")
    args = parser.parse_args()

    evaluate_checkpoint(args.checkpoint, full_recording_eval=not args.fast)

if __name__ == "__main__":
    main()
