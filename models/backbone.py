"""Crossformer backbone for the fixed eight-plant protocol.

See Zhang and Yan, Crossformer (ICLR 2023). This implementation keeps the
state names and module construction order used by the paper checkpoints.
"""

from math import sqrt

import torch
from torch import nn

WIDTH = 256
HEADS = 4
P = 0.2


def mlp(hidden):
    return nn.Sequential(nn.Linear(WIDTH, hidden), nn.GELU(), nn.Linear(hidden, WIDTH))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(P)
        self.query_projection = nn.Linear(WIDTH, WIDTH)
        self.key_projection = nn.Linear(WIDTH, WIDTH)
        self.value_projection = nn.Linear(WIDTH, WIDTH)
        self.out_projection = nn.Linear(WIDTH, WIDTH)

    def forward(self, query, memory, bias=None):
        batch, steps = query.shape[:2]
        q = self.query_projection(query).view(batch, steps, HEADS, -1)
        k = self.key_projection(memory).view(batch, memory.size(1), HEADS, -1)
        v = self.value_projection(memory).view_as(k)
        logits = (1.0 / sqrt(q.size(-1))) * torch.einsum("blhe,bshe->bhls", q, k)
        if bias is not None:
            logits = logits + bias
        weights = self.dropout(logits.softmax(dim=-1))
        out = torch.einsum("bhls,bshd->blhd", weights, v)
        return self.out_projection(out.contiguous().view(batch, steps, WIDTH))


class TSA(nn.Module):
    """Time attention followed by variable exchange via shared routers."""

    def __init__(self, steps):
        super().__init__()
        self.time_attention = Attention()
        self.dim_sender = Attention()
        self.dim_receiver = Attention()
        self.router = nn.Parameter(torch.randn(steps, 10, WIDTH))
        # Retain the unused buffer for strict loading of archived checkpoints.
        # There is no private router or station-specific trainable branch.
        self.register_buffer("spar_station_keep_mask", torch.ones(8))
        self.dropout = nn.Dropout(P)
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.norm3, self.norm4 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.MLP1, self.MLP2 = mlp(512), mlp(512)

    def forward(self, x):
        batch, channels, steps, width = x.shape
        t = x.reshape(batch * channels, steps, width)
        t = self.norm1(t + self.dropout(self.time_attention(t, t)))
        t = self.norm2(t + self.dropout(self.MLP1(t)))
        v = t.view(batch, channels, steps, width).transpose(1, 2).reshape(-1, channels, width)
        shared = self.router.repeat(batch, 1, 1)
        message = self.dim_sender(shared, v)
        v = self.norm3(v + self.dropout(self.dim_receiver(v, message)))
        v = self.norm4(v + self.dropout(self.MLP2(v)))
        return v.view(batch, steps, channels, width).transpose(1, 2)


class DSW(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, WIDTH)

    def forward(self, x):
        segments = x.transpose(1, 2).reshape(-1, 4)
        return self.linear(segments).view(x.size(0), 7, 24, WIDTH)


class Merge(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_trans = nn.Linear(2 * WIDTH, WIDTH)
        self.norm = nn.LayerNorm(2 * WIDTH)

    def forward(self, x):
        pairs = torch.cat([x[:, :, ::2], x[:, :, 1::2]], dim=-1)
        return self.linear_trans(self.norm(pairs))


class Scale(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.merge_layer = Merge() if steps < 24 else None
        self.encode_layers = nn.ModuleList([TSA(steps)])

    def forward(self, x):
        if self.merge_layer is not None:
            x = self.merge_layer(x)
        return self.encode_layers[0](x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode_blocks = nn.ModuleList(Scale(n) for n in (24, 12, 6))

    def forward(self, x):
        memories = [x]
        for layer in self.encode_blocks:
            memories.append(layer(memories[-1]))
        return memories


class Readout(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.self_attention = TSA(steps)
        self.cross_attention = Attention()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(P)
        self.MLP1 = mlp(WIDTH)
        self.linear_pred = nn.Linear(WIDTH, 4)

    def forward(self, x, memory, bias):
        batch, channels, steps, width = x.shape
        q = self.self_attention(x).reshape(-1, steps, width)
        features = memory.reshape(-1, memory.size(2), width)
        z = self.norm1(q + self.dropout(self.cross_attention(q, features, bias)))
        state = self.norm2(z + self.MLP1(z)).view(batch, channels, steps, width)
        power = self.linear_pred(state).reshape(batch, channels, steps * 4)[:, 6]
        return state, power


class Decoder(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.decode_layers = nn.ModuleList(Readout(steps) for _ in range(4))

    def forward(self, q, memories, phase_bias):
        heads = []
        for i, layer in enumerate(self.decode_layers):
            q, prediction = layer(q, memories[i], phase_bias if i == 1 else None)
            heads.append(prediction)
        return heads
