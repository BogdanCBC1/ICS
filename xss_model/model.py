from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

class CharCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        num_filters: int,
        kernel_sizes: Sequence[int],
        dropout: float,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=emb_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        # x: (B, L)
        # B = batch size; L = sequence length; E = embedding dimension
        emb = self.embedding(x)        # (B, L, E)
        emb = emb.transpose(1, 2)      # (B, E, L)
        feats = []
        for conv in self.convs:
            z = F.relu(conv(emb))     # (B, F, L-k+1)
            z = F.max_pool1d(z, z.size(2)).squeeze(2)  # (B, F)
            feats.append(z)
        h = torch.cat(feats, dim=1)   # (B, F*K)
        h = self.dropout(h)
        logits = self.fc(h).squeeze(1)
        return logits
