"""SeqCTR architecture copied unchanged from the supplied benchmark.py."""
import numpy as np
import torch
from torch import nn

class SeqCTR(nn.Module):
    def __init__(self, sizes, hist_cols, length, dim=32):
        super().__init__()
        self.register_buffer("offsets", torch.tensor(np.cumsum([0]+sizes[:-1])))
        self.register_buffer("hist_cols", torch.tensor(hist_cols))
        self.embedding = nn.Embedding(sum(sizes), dim)
        self.position = nn.Embedding(length, dim)
        self.current = nn.Sequential(nn.Linear(len(sizes)*dim, dim*2), nn.ReLU(),
                                     nn.Linear(dim*2, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, dim*2, dropout=.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.attention = nn.Sequential(nn.Linear(dim*4, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.head = nn.Sequential(nn.Linear(dim*3, dim*2), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(dim*2, 1))

    def forward(self, x, hist, valid):
        q = self.current(self.embedding(x+self.offsets).flatten(1))
        seq = self.embedding(hist+self.offsets[self.hist_cols]).mean(dim=2)
        seq = seq + self.position(torch.arange(seq.shape[1], device=x.device))
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        safe = valid.clone()
        safe[:, 0] = True
        causal = torch.ones(seq.shape[1], seq.shape[1], device=x.device,
                            dtype=torch.bool).triu(1)
        seq = self.encoder(seq, mask=causal, src_key_padding_mask=~safe)
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        expanded = q.unsqueeze(1).expand_as(seq)
        score = self.attention(torch.cat((expanded, seq, expanded-seq, expanded*seq), -1))
        weights = score.squeeze(-1).masked_fill(~safe, -1e9).softmax(1)
        pooled = (seq*weights.unsqueeze(-1)).sum(1)
        idx = (valid.sum(1)-1).clamp_min(0)
        last = seq[torch.arange(len(x), device=x.device), idx]
        return self.head(torch.cat((q, pooled, last), 1)).squeeze(-1)

