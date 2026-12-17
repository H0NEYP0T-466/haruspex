import torch
from torch import nn


class URLNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 24, padding_idx=0)
        self.conv = nn.Sequential(nn.Conv1d(24, 64, 5, padding=2), nn.BatchNorm1d(64),
                                  nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(64, 96, 5, padding=2),
                                  nn.BatchNorm1d(96), nn.ReLU())
        self.attention = nn.Conv1d(96, 1, 1)
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(192, 4))

    def forward(self, x):
        h = self.conv(self.embedding(x.long()).transpose(1, 2))
        weights = self.attention(h).softmax(-1)
        return self.head(torch.cat([h.amax(-1), (h * weights).sum(-1)], dim=1))
