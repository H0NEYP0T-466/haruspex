"""Restore the validation-selected neural URL ensemble from the Kaggle bundle."""
from math import isfinite

import torch
from torch import nn

from haruspex.url_context import ContextNet
from haruspex.url_net import URLNet


class URLEnsemble(nn.Module):
    def __init__(self, directory, metadata):
        super().__init__()
        members = metadata['members']
        bias = float(metadata['bias'])
        if (not members or len(set(members)) != len(members)
                or not set(members) <= {'cnn', 'hybrid', 'byte'}
                or not isfinite(bias) or bias <= 0):
            raise ValueError('Invalid V2 ensemble metadata')
        self.models = nn.ModuleList()
        for kind in members:
            model = URLNet() if kind == 'cnn' else ContextNet(kind == 'hybrid')
            weights = torch.load(directory / f'{kind}.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(weights)
            self.models.append(model)
        self.register_buffer('adjustment', torch.tensor([1., 1., 1., bias]))

    def forward(self, inputs):
        scores = torch.stack([model(inputs).softmax(1) for model in self.models]).mean(0)
        adjusted = scores * self.adjustment
        return adjusted / adjusted.sum(1, keepdim=True)
