import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from src import config

def to_channels(X):
    """
    Convert raw sequence array (windows, 500, 7) into 6 gaze dynamic channels:
    - 0, 1: Left eye velocities (vx, vy)
    - 2, 3: Right eye velocities (vx, vy)
    - 4, 5: Binocular disparities (dx, dy)
    Output shape: (windows, 6, 500)
    """
    pos = X[:, :, :4]
    vel = np.clip(np.diff(pos, axis=1, prepend=pos[:, :1]), -5.0, 5.0)
    disp = X[:, :, 4:6]
    disp = disp - disp.mean(axis=1, keepdims=True)
    return np.concatenate([vel, disp], axis=2).transpose(0, 2, 1)

class GazeWindowDataset(Dataset):
    def __init__(self, X, y, rec_ids, mu, sd, channel_mode="binocular", augment=False):
        """
        Fast in-memory/memmap PyTorch Dataset.
        channel_mode: "binocular" (6 channels), "left" (2 channels: 0,1), "right" (2 channels: 2,3)
        """
        self.X = X
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.rec_ids = torch.as_tensor(rec_ids, dtype=torch.long)
        self.augment = augment

        if channel_mode == "binocular":
            self.channel_idx = [0, 1, 2, 3, 4, 5]
        elif channel_mode == "left":
            self.channel_idx = [0, 1]
        elif channel_mode == "right":
            self.channel_idx = [2, 3]
        else:
            raise ValueError(f"Unknown channel_mode: {channel_mode}")

        self.mu = mu[:, self.channel_idx, :]
        self.sd = sd[:, self.channel_idx, :]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx, self.channel_idx, :].astype(np.float32))
        x = (x - self.mu.squeeze(0)) / self.sd.squeeze(0)

        if self.augment:
            # Subtle jitter for training regularization
            x = x + 0.05 * torch.randn_like(x)

        return x, self.y[idx], self.rec_ids[idx]

class GazeDataManager:
    def __init__(self, cache_file=None, split_file=None, split_mode="standard"):
        self.split_file = split_file or config.SPLIT_FILE
        self.cache_file = cache_file or (config.CACHE_DIR / "mc_all_20_v1.npz")
        self.split_mode = split_mode
        
        self.df = pd.read_csv(self.split_file)
        self.df["sequence_path"] = self.df["sequence_path"].astype(str).str.replace(
            r"C:\Users\FARIA\Desktop\Minor Project", str(config.ROOT_DIR), regex=False
        )
        self.df["round"] = self.df["source_file"].astype(str).str[2].astype(int)

        if split_mode == "unseen_rounds":
            # Train/Val strictly on Round 1 (80/20 per participant); Round 2 & Round 3 are 100% unseen
            rng_split = np.random.default_rng(42)
            new_splits = np.full(len(self.df), "", dtype=object)
            for _, grp in self.df[self.df["round"] == 1].groupby("participant"):
                idx = grp.index.to_numpy().copy()
                rng_split.shuffle(idx)
                n_val = max(1, int(round(0.2 * len(idx))))
                new_splits[idx[:n_val]] = "validation"
                new_splits[idx[n_val:]] = "train"
            new_splits[self.df["round"] == 2] = "round2"
            new_splits[self.df["round"] == 3] = "round3"
            self.df["mc_split"] = new_splits
        elif split_mode != "standard":
            raise ValueError(f"Unknown split_mode: {split_mode}")

        if not self.cache_file.exists():
            raise FileNotFoundError(f"Cache file not found: {self.cache_file}")

        self.cache = np.load(self.cache_file, mmap_mode="r")
        self.XB = self.cache["X"]    # (100321, 6, 500)
        self.RB = self.cache["rec"]  # (100321,)

        rec2y = self.df.set_index("rec_id")["y"].to_dict()
        rec2split = self.df.set_index("rec_id")["mc_split"].to_dict()

        self.YB = np.array([rec2y[r] for r in self.RB], dtype=np.int64)
        self.SB = np.array([rec2split[r] for r in self.RB])

        # Compute normalization stats from training split
        train_mask = self.SB == "train"
        train_indices = np.where(train_mask)[0]
        sample_idx = np.random.default_rng(42).choice(
            train_indices, size=min(6000, len(train_indices)), replace=False
        )
        sample = self.XB[sample_idx].astype(np.float32)
        self.mu = torch.from_numpy(sample.mean(axis=(0, 2), keepdims=True))
        self.sd = torch.from_numpy(sample.std(axis=(0, 2), keepdims=True) + 1e-6)

    def get_split_data(self, split_name):
        mask = self.SB == split_name
        return self.XB[mask], self.YB[mask], self.RB[mask]

    def get_loader(self, split_name, channel_mode="binocular", batch_size=config.BATCH_SIZE, shuffle=None):
        if shuffle is None:
            shuffle = (split_name == "train")
        X, y, r = self.get_split_data(split_name)
        dataset = GazeWindowDataset(
            X, y, r, self.mu, self.sd,
            channel_mode=channel_mode,
            augment=(split_name == "train")
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=False
        )

    def load_full_recording_windows(self, rec_id, channel_mode="binocular"):
        """Load all windows of a recording directly from its sequence .npz file."""
        row = self.df.loc[self.df["rec_id"] == rec_id].iloc[0]
        seq_path = Path(row["sequence_path"])
        if not seq_path.exists():
            raise FileNotFoundError(f"Missing sequence file: {seq_path}")

        with np.load(seq_path, allow_pickle=False) as d:
            raw_X = d["X"]

        if len(raw_X) == 0:
            return None, row["y"], row

        ch = to_channels(raw_X).astype(np.float32)
        if channel_mode == "binocular":
            idx = [0, 1, 2, 3, 4, 5]
        elif channel_mode == "left":
            idx = [0, 1]
        elif channel_mode == "right":
            idx = [2, 3]

        ch = ch[:, idx, :]
        mu = self.mu[:, idx, :].numpy()
        sd = self.sd[:, idx, :].numpy()
        norm_ch = (ch - mu) / sd
        return torch.from_numpy(norm_ch), row["y"], row
