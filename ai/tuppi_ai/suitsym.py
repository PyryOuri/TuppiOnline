"""Suit relabellings of a feature row and of the action ids, for root-only SymK averaging (LiteOptions.sym).

The definitions are copied verbatim (numpy only, no PyTorch) from the Colab bundle's
training/tuppi_train/symmetry.py and symavg_bundle.py (TuppiOnline branch bundle/colab-symavg-20261207,
runner ffa23cd), so K = 2, 4, 8 and 24 name exactly the bundle's view sets:

- K = 2: {identity, swap both colour pairs} on every decision;
- K = 4: the four exact suit symmetries of the rules (identity, swap the reds, swap the blacks, both);
- K = 8: card play over the stabiliser of the colour partition, showing rows over the exact 4;
- K = 24: card play over all 24 arrangements, showing rows over the exact 4.

SymK averages the network's logits over its views, each mapped back to the original action ids, exactly as
`symmetry.Symmetric` does: averaged[a] = mean over views v of net(x[:, src_v])[action_perm_v(a)].
"""
from __future__ import annotations

import itertools

import numpy as np

NUM_ACTIONS = 156

#: new suit of each old suit, for the four colour-preserving relabellings (the first is the identity)
SUIT_PERMS = ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2))
#: all 24 arrangements; the first four are SUIT_PERMS (the exact symmetries)
ALL_PERMS = SUIT_PERMS + tuple(p for p in itertools.permutations(range(4)) if p not in SUIT_PERMS)
EXACT = (0, 1, 2, 3)
PAIR = (0, 3)
COLOUR_BLOCKS = tuple(i for i, p in enumerate(ALL_PERMS) if {p[0], p[1]} in ({0, 1}, {2, 3}))
ALL24 = tuple(range(24))
#: show: views on showing (bidding) rows; play: views on card-play rows (symavg_bundle.VIEW_SETS).
VIEW_SETS = {
    2: dict(show=PAIR, play=PAIR),
    4: dict(show=EXACT, play=EXACT),
    8: dict(show=EXACT, play=COLOUR_BLOCKS),
    24: dict(show=EXACT, play=ALL24),
}

# encoder layout (native/tuppi_core.c, the F_* enum and encoder v2)
_CARD_BLOCKS_V1 = ((0, 1), (52, 4), (260, 4), (468, 4), (676, 3))   # hand; played, led, discard x4; trick x3
_F_LED_SUIT, _F_VOID, _F_SHOW, _F_SHOWN_HELD, _F_UNSEEN, _F_DIM = 832, 836, 848, 1072, 1076, 1223
_F_SHOW_POS = 1215   # 4 columns, one of them set exactly in the showing phase
_F2_TRICK_OF, _F2_WON, _F2_DIM = 1223, 1223 + 52 * 13, 1223 + 52 * 13 + 52


def card_columns(encoder: int = 2) -> np.ndarray:
    """Row per card, with the encoder columns that identify that card explicitly."""
    cards = np.arange(52)[:, None]
    blocks = [start + cards + 52 * np.arange(n) for start, n in _CARD_BLOCKS_V1]
    blocks.extend((_F_SHOW + cards + 56 * np.arange(4), _F_UNSEEN + cards))
    if encoder == 2:
        blocks.extend((_F2_TRICK_OF + 13 * cards + np.arange(13), _F2_WON + cards))
    return np.concatenate(blocks, axis=1)


def card_perm(suits) -> np.ndarray:
    """card id -> card id under the suit relabelling `suits` (new suit of each old suit)."""
    return np.array([suits[c // 13] * 13 + c % 13 for c in range(52)], np.int64)


def action_perm(suits) -> np.ndarray:
    """action id -> action id: card plays 0..51, shows 52 + 52 * contract + card."""
    cp, a = card_perm(suits), np.arange(NUM_ACTIONS)
    return np.where(a < 52, cp[a % 52], 52 + 52 * ((a - 52) // 52) + cp[(a - 52) % 52])


def feature_image(suits, encoder: int = 2) -> np.ndarray:
    """Column j of a position's features is column image[j] of the relabelled position's."""
    if encoder not in (1, 2):
        raise ValueError("encoder 1 or 2")
    cp = card_perm(suits)
    image = np.arange(_F2_DIM if encoder == 2 else _F_DIM)
    columns = card_columns(encoder)
    image[columns] = columns[cp]
    image[_F_LED_SUIT + np.arange(4)] = _F_LED_SUIT + np.asarray(suits)
    for r in range(3):
        image[_F_VOID + 4 * r + np.arange(4)] = _F_VOID + 4 * r + np.asarray(suits)
    return image


def feature_perm(suits, encoder: int = 2) -> np.ndarray:
    """src with relabelled_features = features[:, src]."""
    image = feature_image(suits, encoder)
    src = np.empty_like(image)
    src[image] = np.arange(len(image))
    return src


def is_showing_row(row: np.ndarray) -> bool:
    """A showing (bid) decision: the encoder sets one of the F_SHOW_POS columns exactly then."""
    return bool(row[_F_SHOW_POS:_F_SHOW_POS + 4].any())


class SymViews:
    """The view tables of one K for one encoder: per view set, the feature gather (src) and the action
    map back (back), as `symmetry.Symmetric` registers them."""

    def __init__(self, k: int, encoder: int):
        if k not in VIEW_SETS:
            raise ValueError(f"SymK needs K in {sorted(VIEW_SETS)}, not {k}")
        self.k, self.encoder = k, encoder
        self.tables = {}
        for kind in ("show", "play"):
            views = VIEW_SETS[k][kind]
            src = np.stack([feature_perm(ALL_PERMS[v], encoder) for v in views])
            back = np.stack([action_perm(ALL_PERMS[v]) for v in views])
            self.tables[kind] = (views, src, back)

    def averaged(self, mlp, row: np.ndarray) -> np.ndarray:
        """The averaged logits (float32, original action ids) of one encoded row: one batched forward of
        the K views, then mean over views of each view's logits mapped back."""
        views, src, back = self.tables["show" if is_showing_row(row) else "play"]
        q = mlp.forward(row[src])                                   # [views, 156]
        mapped = np.take_along_axis(q, back, axis=1)                # view v's logit of action_perm_v(a)
        return (mapped.sum(axis=0, dtype=np.float32) / np.float32(len(views))).astype(np.float32)
