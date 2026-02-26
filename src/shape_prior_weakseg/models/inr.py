from __future__ import annotations

import math

import torch
from torch import nn


class LipschitzLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty((out_features,)))
        self.c = nn.Parameter(torch.empty((1,)))
        self.softplus = nn.Softplus()
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)
        row_sum = torch.abs(self.weight.data).sum(1)
        self.c.data = row_sum.max().clamp(min=1e-6)

    def get_lipschitz_constant(self) -> torch.Tensor:
        return self.softplus(self.c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lipc = self.softplus(self.c)
        row_sum = torch.abs(self.weight).sum(1).clamp(min=1e-12)
        scale = lipc / row_sum
        scale = torch.clamp(scale, max=1.0)
        weight = self.weight * scale.unsqueeze(1)
        return torch.nn.functional.linear(x, weight, self.bias)


def positional_encoding(x: torch.Tensor, num_freqs: int) -> torch.Tensor:
    if num_freqs <= 0:
        return x
    freqs = 2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype) * math.pi
    x_exp = x.unsqueeze(-1) * freqs  # (N, 3, F)
    enc = torch.cat([torch.sin(x_exp), torch.cos(x_exp)], dim=-1)
    return enc.view(x.shape[0], -1)


class INRDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_freqs: int = 6,
        lipschitz: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_freqs = num_freqs
        self.lipschitz = lipschitz

        in_dim = 3 if num_freqs <= 0 else 3 * 2 * num_freqs
        in_dim = in_dim + latent_dim

        self.hidden = nn.ModuleList()
        dim = in_dim
        for _ in range(num_layers - 1):
            if lipschitz:
                layer = LipschitzLinear(dim, hidden_dim)
            else:
                layer = nn.Linear(dim, hidden_dim)
            self.hidden.append(layer)
            dim = hidden_dim
        if lipschitz:
            self.out = LipschitzLinear(dim, 1)
        else:
            self.out = nn.Linear(dim, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, coords: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords must have shape (N, 3)")
        if latent.ndim == 1:
            lat = latent.unsqueeze(0).expand(coords.shape[0], -1)
        elif latent.ndim == 2 and latent.shape[0] == coords.shape[0]:
            lat = latent
        else:
            raise ValueError("latent must have shape (D,) or (N, D)")
        coords_enc = positional_encoding(coords, self.num_freqs)
        x = torch.cat([coords_enc, lat], dim=1)
        for layer in self.hidden:
            x = self.act(layer(x))
        return self.out(x).squeeze(1)

    def get_lipschitz_loss(self, mode: str = "product") -> torch.Tensor:
        if not self.lipschitz:
            return torch.zeros((), device=next(self.parameters()).device)
        constants = [layer.get_lipschitz_constant() for layer in self.hidden]
        constants.append(self.out.get_lipschitz_constant())
        stacked = torch.stack(constants)
        if mode == "logsum":
            return torch.log(stacked).sum()
        return stacked.prod()


class LatentCodebook(nn.Module):
    def __init__(self, num_instances: int, latent_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_instances, latent_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.embedding(index)
