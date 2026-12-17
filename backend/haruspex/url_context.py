"""Contextual URL classifiers for the V2 experiment."""
import torch
from torch import nn


class ContextNet(nn.Module):
    def __init__(self, hybrid=True):
        super().__init__()
        self.embedding = nn.Embedding(256, 32, padding_idx=0)
        self.stem = (nn.Sequential(nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64),
                                   nn.GELU(), nn.MaxPool1d(2), nn.Conv1d(64, 64, 5, padding=2),
                                   nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(2))
                     if hybrid else nn.Conv1d(32, 64, 4, stride=4))
        self.position = nn.Parameter(torch.randn(1, 48, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=.12, activation='gelu', batch_first=True)
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(128, 96), nn.BatchNorm1d(96), nn.GELU(),
                                  nn.Dropout(.25), nn.Linear(96, 4))

    def forward(self, x):
        h = self.stem(self.embedding(x.long()).transpose(1, 2)).transpose(1, 2)
        h = self.context(h + self.position)
        return self.head(torch.cat([h.amax(1), h.mean(1)], 1))
