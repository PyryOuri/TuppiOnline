"""Encoder-row actors for the architecture experiment and their checkpoint format."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import symmetry
from tuppi_ai import native
from tuppi_ai.model import QNet


def token_columns() -> tuple[np.ndarray, np.ndarray]:
    """Exclusive raw input columns for the 52 card tokens and the context token."""
    cards = symmetry.card_columns(2)
    context = np.setdiff1d(np.arange(native.feature_dim(2)), cards)
    return cards, context


class _EncoderLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        n, tokens, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(n, tokens, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, tokens, width)
        x = x + self.attn_out(h)
        return x + self.ff(self.ff_norm(x))


class Cardformer(nn.Module):
    """One token per card ID, followed by a context token. Encoder 2 only."""

    forward_batch_size = 512  # portable cap for callers without a device-specific limit

    def __init__(self, width: int = 256, blocks: int = 4, heads: int = 8, encoder: int = 2):
        super().__init__()
        if encoder != 2 or min(width, blocks, heads) < 1 or width % heads:
            raise ValueError("cardformer requires encoder 2, positive width/blocks/heads, and width divisible by heads")
        self.encoder = encoder
        self.config = dict(arch="cardformer", width=width, blocks=blocks, heads=heads, encoder=encoder)

        cards, context = token_columns()
        suits = np.arange(52)[:, None] // 13
        # These seat/suit features belong to the context token. Also provide card-local
        # signals derived from that context and the corresponding card's show bits.
        void = np.searchsorted(context, symmetry._F_VOID + 4 * np.arange(3) + suits)
        shown_held = np.searchsorted(context, symmetry._F_SHOWN_HELD + np.arange(4))
        show = np.flatnonzero((cards[0] >= symmetry._F_SHOW) & (cards[0] < symmetry._F_SHOWN_HELD))
        for name, columns in (("card_index", cards), ("context_index", context),
                              ("void_index", void), ("held_index", shown_held), ("show_index", show)):
            self.register_buffer(name, torch.from_numpy(columns), persistent=False)

        self.card_in = nn.Linear(cards.shape[1] + void.shape[1] + len(shown_held), width)
        self.context_in = nn.Linear(len(context), width)
        self.card_id = nn.Parameter(torch.empty(52, width))
        nn.init.normal_(self.card_id, std=0.02)
        self.blocks = nn.Sequential(*[_EncoderLayer(width, heads) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.play_out = nn.Linear(width, 1)
        self.show_out = nn.Linear(width, native.NUM_ACTIONS - 52)

    def batch_limit(self, dev: torch.device, *, training: bool = False) -> int:
        if dev.type != "cuda":
            return self.forward_batch_size
        # Budget for fp32 activations and unfused attention. Backward retains
        # intermediates from every layer plus space for their gradients.
        tokens = 53
        channels = tokens * self.config["width"]
        attention = self.config["heads"] * tokens ** 2
        memory = torch.cuda.get_device_properties(dev).total_memory
        if training:
            bytes_per_row = 4 * len(self.blocks) * (16 * channels + 2 * attention)
            rows = min(4096, memory // (4 * bytes_per_row))
        else:
            bytes_per_row = 4 * (8 * channels + 2 * attention)
            rows = min(8192, memory // (6 * bytes_per_row))
        return 2 ** (max(1, rows).bit_length() - 1)

    def forward(self, x):
        x = x.float()
        cards, context = x[:, self.card_index], x[:, self.context_index]
        held = cards[:, :, self.show_index] * context[:, None, self.held_index]
        cards = self.card_in(torch.cat((cards, context[:, self.void_index], held), dim=-1))
        cards = cards + self.card_id.to(cards.dtype)
        tokens = self.norm(self.blocks(torch.cat((cards, self.context_in(context)[:, None]), dim=1)))
        # 0..51: play card c. 52 + 52 * contract + c: show card c as NOLO (0) or RAMI (1).
        return torch.cat((self.play_out(tokens[:, :-1]).squeeze(-1), self.show_out(tokens[:, -1])), dim=1)


def model_config(config: dict) -> dict:
    """Resolve defaults, retaining QNet's legacy configuration for MLP checkpoints."""
    config = dict(config)
    kind = config.pop("arch", "mlp")
    if kind == "mlp":
        return {**dict(width=768, blocks=4, encoder=2), **config}
    if kind == "cardformer":
        return {**dict(arch=kind, width=256, blocks=4, heads=8, encoder=2), **config}
    raise ValueError(f"unknown actor architecture {kind!r}")


def build(config: dict) -> nn.Module:
    """Build a fresh actor. An absent `arch` denotes a QNet-compatible MLP."""
    config = model_config(config)
    if config.pop("arch", "mlp") == "mlp":
        return QNet(**config)
    return Cardformer(**config)


def load(path, device="cpu") -> nn.Module:
    """Load a legacy QNet or experiment actor checkpoint onto `device` in eval mode."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    config = blob["config"]
    if "arch" not in config:
        config = {"encoder": 1, **config}  # QNet's original default for older files
    net = build(config)
    net.load_state_dict(blob["state"])
    return net.to(device).eval()
