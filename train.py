import argparse
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.dataset import GazeDataManager
from src.models import build_model
from src.metrics import compute_classification_metrics

def evaluate_fast(model, Xva, yva, rva, mu, sd, channel_idx, batch_size, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(Xva), batch_size):
            bx = torch.from_numpy(Xva[i:i + batch_size][:, channel_idx, :].astype(np.float32)).to(device)
            bx = (bx - mu) / sd
            probs = F.softmax(model(bx), dim=1).cpu().numpy()
            all_preds.append(probs)

    all_preds = np.concatenate(all_preds, axis=0)
    win_top1 = float(np.mean(np.argmax(all_preds, axis=1) == yva))

    # Recording-level evaluation (averaging probabilities across windows of each recording)
    unique_recs = np.unique(rva)
    rec_correct = 0
    for rec in unique_recs:
        mask = (rva == rec)
        rec_prob = np.mean(all_preds[mask], axis=0)
        rec_target = yva[mask][0]
        if np.argmax(rec_prob) == rec_target:
            rec_correct += 1
    rec_top1 = float(rec_correct / len(unique_recs))

    return win_top1, rec_top1

def main():
    parser = argparse.ArgumentParser(description="Train Gaze Multiclass Identification Model")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "cnngru", "transformer"], help="Model type")
    parser.add_argument("--channels", type=str, default="binocular", choices=["binocular", "left", "right"], help="Channel mode")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--split_mode", type=str, default="standard", choices=["standard", "unseen_rounds"],
                        help="'standard' (all rounds mixed) or 'unseen_rounds' (train Round 1, test unseen Round 2 & 3)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing best checkpoint")
    parser.add_argument("--name", type=str, default=None, help="Experiment name")
    args = parser.parse_args()

    exp_name = args.name or f"id_{args.model}_{args.channels}"
    print(f"\n{'='*60}")
    print(f"Starting Training: {exp_name}")
    print(f"Model: {args.model.upper()} | Channels: {args.channels} | Epochs: {args.epochs} | Split: {args.split_mode}")
    print(f"Device: {config.DEVICE} | Threads: {config.NUM_THREADS}")
    print(f"{'='*60}\n")
    sys.stdout.flush()

    dm = GazeDataManager(split_mode=args.split_mode)
    if args.channels == "binocular":
        channel_idx = [0, 1, 2, 3, 4, 5]
    elif args.channels == "left":
        channel_idx = [0, 1]
    elif args.channels == "right":
        channel_idx = [2, 3]

    in_channels = len(channel_idx)
    mu = dm.mu[:, channel_idx, :].to(config.DEVICE)
    sd = dm.sd[:, channel_idx, :].to(config.DEVICE)

    Xtr, ytr, rtr = dm.get_split_data("train")
    Xva, yva, rva = dm.get_split_data("validation")

    print(f"Train windows: {len(Xtr):,} | Val windows: {len(Xva):,} | Classes: {config.NUM_CLASSES}")
    sys.stdout.flush()

    model = build_model(args.model, in_channels=in_channels, num_classes=config.NUM_CLASSES).to(config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_rec_acc = 0.0
    history = []
    best_checkpoint_path = config.MODELS_DIR / f"{exp_name}_best.pt"
    start_epoch = 1
    if args.resume and best_checkpoint_path.exists():
        ckpt = torch.load(best_checkpoint_path, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_rec_acc = ckpt.get("val_rec_acc", 0.0)
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"Resumed from {best_checkpoint_path.name} (Epoch {start_epoch - 1}, Val Rec Acc: {best_val_rec_acc*100:.2f}%)")
    rng = np.random.default_rng(42)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_samples = 0

        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), args.batch_size):
            j = np.sort(perm[i:i + args.batch_size])
            bx = torch.from_numpy(Xtr[j][:, channel_idx, :].astype(np.float32)).to(config.DEVICE)
            bx = (bx - mu) / sd
            bx = bx + 0.05 * torch.randn_like(bx)  # Data augmentation jitter
            by = torch.from_numpy(ytr[j]).to(config.DEVICE)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(by)
            n_samples += len(by)

        scheduler.step()
        epoch_loss = total_loss / n_samples

        win_acc, rec_acc = evaluate_fast(model, Xva, yva, rva, mu, sd, channel_idx, args.batch_size * 2, config.DEVICE)
        elapsed = (time.time() - t0) / 60.0

        is_best = rec_acc > best_val_rec_acc
        flag = ""
        if is_best:
            best_val_rec_acc = rec_acc
            flag = " <- BEST"
            torch.save({
                "model_state": model.state_dict(),
                "model_type": args.model,
                "channels": args.channels,
                "in_channels": in_channels,
                "num_classes": config.NUM_CLASSES,
                "split_mode": args.split_mode,
                "epoch": epoch,
                "val_win_acc": win_acc,
                "val_rec_acc": rec_acc,
                "mu": mu.cpu(),
                "sd": sd.cpu()
            }, best_checkpoint_path)

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {epoch_loss:.4f} | Val Win Acc: {win_acc*100:.2f}% | Val Rec Acc: {rec_acc*100:.2f}% | {elapsed:.1f}m{flag}")
        sys.stdout.flush()

        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_window_acc": win_acc,
            "val_recording_acc": rec_acc
        })

    # Save history CSV
    history_df = pd.DataFrame(history)
    history_df.to_csv(config.REPORTS_DIR / f"{exp_name}_history.csv", index=False)
    print(f"\nTraining Complete. Best Validation Recording Acc: {best_val_rec_acc*100:.2f}%")
    print(f"Best checkpoint saved at: {best_checkpoint_path}")
    print(f"History report saved at: {config.REPORTS_DIR / f'{exp_name}_history.csv'}")

if __name__ == "__main__":
    main()
