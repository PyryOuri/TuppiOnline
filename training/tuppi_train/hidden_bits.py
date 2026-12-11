"""The critic's hidden-hand bits, packed without per-bit temporaries.

`tuppi_ai.vrpo.pack_hidden` (hosted tree, unchanged) builds one uint8 per bit through two
uint64 temporaries: about 9 GB at the 3.55M rows of one VRPO iteration, inside the counted
learn time. `pack_hidden` here returns the same bytes (tests/test_pack_hidden.py): the three
52-bit hands are concatenated into one little-endian 192-bit word per row, whose first 20
bytes hold bit k (= 52 * seat + card) at position k % 8 of byte k // 8; a table then reverses
the bits of each byte, which gives np.packbits' most-significant-bit-first order.
"""

from __future__ import annotations

import numpy as np

from tuppi_ai.vrpo import pack_hidden as pack_hidden_reference  # noqa: F401  (the original, for tests)

_CARDS = np.uint64((1 << 52) - 1)
_BIT_REVERSE = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], np.uint8)


def pack_hidden(hidden: np.ndarray) -> np.ndarray:
    """uint64 [n, 3] hands -> packed bits uint8 [n, 20], bit-identical to tuppi_ai.vrpo.pack_hidden."""
    h = np.asarray(hidden, dtype=np.uint64)
    if h.ndim != 2 or h.shape[1] != 3:
        raise ValueError("hidden must be [n, 3]")
    h0, h1, h2 = (h[:, s] & _CARDS for s in range(3))
    words = np.empty((len(h), 3), dtype="<u8")
    words[:, 0] = h0 | (h1 << np.uint64(52))
    words[:, 1] = (h1 >> np.uint64(12)) | (h2 << np.uint64(40))
    words[:, 2] = h2 >> np.uint64(24)
    return _BIT_REVERSE[words.view(np.uint8)[:, :20]]
