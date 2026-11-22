import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock1D(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1, pool=True):
        super().__init__()
        self.c1 = nn.Conv1d(in_c, out_c, k, padding=p, bias=False)
        self.b1 = nn.BatchNorm1d(out_c)
        self.c2 = nn.Conv1d(out_c, out_c, k, padding=p, bias=False)
        self.b2 = nn.BatchNorm1d(out_c)
        self.skip = nn.Sequential(
            nn.Conv1d(in_c, out_c, 1, bias=False),
            nn.BatchNorm1d(out_c)
        )
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        out = F.relu(self.b2(self.c2(h)) + self.skip(x))
        return self.pool(out)

# -------------------------------------------------------------
# 1. 1D CNN (ResNet Baseline)
# -------------------------------------------------------------
class GazeCNN(nn.Module):
    def __init__(self, in_channels=6, num_classes=407, emb_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.body = nn.Sequential(
            ResBlock1D(32, 64, k=5, p=2, pool=True),
            ResBlock1D(64, 128, k=3, p=1, pool=True),
            ResBlock1D(128, 192, k=3, p=1, pool=False)
        )
        self.emb = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(192 * 2, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def extract_features(self, x):
        h = self.body(self.stem(x))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.emb(pooled)

    def forward(self, x):
        return self.head(self.extract_features(x))

# -------------------------------------------------------------
# 2. CNN-GRU (Spatio-Temporal Model)
# -------------------------------------------------------------
class GazeCNNGRU(nn.Module):
    def __init__(self, in_channels=6, num_classes=407, emb_dim=128, hidden_dim=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3, bias=False),  # 500 -> 250
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),           # 250 -> 125
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 3, stride=2, padding=1, bias=False),          # 125 -> 63
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.emb = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def extract_features(self, x):
        h = self.stem(x).transpose(1, 2)  # (B, L, 128)
        gru_out, _ = self.gru(h)
        pooled = gru_out.mean(dim=1)
        return self.emb(pooled)

    def forward(self, x):
        return self.head(self.extract_features(x))

# -------------------------------------------------------------
# 3. Temporal Transformer
# -------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class GazeTransformer(nn.Module):
    def __init__(self, in_channels=6, num_classes=407, d_model=64, nhead=4, num_layers=2, emb_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, d_model // 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )
        self.pos_encoder = PositionalEncoding(d_model, max_len=150)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="relu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.emb = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(d_model, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def extract_features(self, x):
        h = self.stem(x).transpose(1, 2)  # (B, 125, d_model)
        h = self.pos_encoder(h)
        out = self.transformer(h)
        pooled = out.mean(dim=1)
        return self.emb(pooled)

    def forward(self, x):
        return self.head(self.extract_features(x))

def build_model(model_name="cnn", in_channels=6, num_classes=407):
    name = model_name.lower().replace("-", "").replace("_", "")
    if name == "cnn":
        return GazeCNN(in_channels=in_channels, num_classes=num_classes)
    elif name in ["cnngru", "gru"]:
        return GazeCNNGRU(in_channels=in_channels, num_classes=num_classes)
    elif name in ["transformer", "trans"]:
        return GazeTransformer(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Supported: 'cnn', 'cnngru', 'transformer'")
