"""The browser's W1024/PIB8 controller, without PyTorch or hidden-hand input.

One serial worker owns the native globals. Its immutable networks are loaded
once; callers restore each seat's three-word context before every decision.

The directory holds three networks (models.json, tools/export_compact.py):
role 0 rollouts (VRPO1), role 1 anchor (VRPO3) and role 2 the Heidi 1.2
network. Mode 2 is Heidi 1.0/1.1 (anchor and likelihood role 1), mode 4 is
Heidi 1.2 (the same controller with role 2 as the anchor only; likelihood
role 1); rollouts are role 0 in both.

A second directory, models/compact_sym (tools/export_compact_sym.py), holds the
networks of modes 5 and 6, the look-ahead of training/SEARCH_SPEC.md section 2
(TuppiOnline claude/colab-pro-compute-eval-nu8in4): role 0 the small network
vrpo4sym_small_v1 (play-outs and play-inference likelihood), role 2 the anchor
vrpo4sym_v1, role 1 VRPO3 (unused by modes 5 and 6). A controller serves the
modes of its directory: (2, 4) or (5, 6, 7, 8).

Modes 7 and 8 are the release candidates of 2026-11-30 on the same networks
(native/tuppi_browser.c choose_rc2c and tb_look_choose): 7 (RC2c, Heidi) is
mode 5 plus a complete late-trick shortlist (tricks 10-13) and a 256-world
re-check (tricks 5-13); 8 (RC1 v2, Nelli) is the lite C1H bot on vrpo4sym_v1
(mode 3) plus the 64-world look-ahead over every class of equivalent cards in
tricks 10-13. Mode 7 keeps mode 5's three-word context. Mode 8's context has
nine words: the lite cursor and sooli word (as mode 3), the safety net's gate and
belief cursors, and the look-ahead cursor (initial_context(seat, 8)).

Product names (owner, 30 November 2026): mode 7 is Heidi 1.6 and mode 8 Nelli 1.6. The
hosted server serves Heidi 1.6 from its Heidi worker (one controller per process, switching
directories for saved Heidi 1.1/1.2 tables) and Nelli 1.6 from a separate worker whose one
controller stays on mode 8 (TuppiProject docs/HEIDI16_SERVER.md). tb_configure turns the
showing fix on for the worker process only, so hosted Nelli 1.6 plays as the browser and the
research arm nelliplus_h5 do, while the server process's lite bots keep their sampling.

Nelli 1.7 (owner, 1 December 2026) is Nelli 1.6 with the large network P4 (vrpo4sym_p4, 768x4,
encoder 2) instead of vrpo4sym_v1. Its directory models/compact_nelli17
(tools/export_compact_sym.py --anchor vrpo4sym_p4.pt --out models/compact_nelli17) is
models/compact_sym with only role 2 replaced; CompactController(NELLI17_DIRECTORY, mode=8) is the
browser's Nelli 1.7 (the same native mode 8). Heidi 1.6 and Nelli 1.6 keep models/compact_sym.
The hosted server runs Nelli 1.7 as a lite bot in its own process (tuppi_ai.lite.MODEL_P4).

Nelli 1.8 (8 December 2026; working name) is Nelli 1.7 plus root-only Sym2:
CompactController(NELLI17_DIRECTORY, mode=8, sym=2) calls tb_configure_sym(2) after every
tb_configure_bot (the native mode 8's greedy bid/card and look-ahead ranking use P4's logits
averaged over {identity, swap both colour pairs}); it is the browser's Nelli 1.8 and the hosted
LiteAgent(C1H_LOOK_SYM2, MODEL_P4) (tuppi_ai.lite.NELLI_PROFILES["nelli18"]). Same nine-word context.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np

from . import native
from .bridge import action_id, obs_from_player_observation

ROOT = Path(__file__).resolve().parents[1]
WORLDS, INFERENCE = 1024, 8
#: The controller's search modes (tb_configure_bot): Heidi 1.0/1.1 and Heidi 1.2.
MODES = (2, 4)
#: (role, file, width, blocks, flat parameter count) of every network, in order.
NETWORKS = ((0, "vrpo1_actor_0504.f32", 256, 2, 804508),
            (1, "vrpo3_final.f32", 512, 4, 3185820),
            (2, "vrpo4_final.f32", 768, 4, 6351516))
#: Modes 5 (64 worlds), 6 (16 worlds), 7 (RC2c) and 8 (RC1 v2) of the look-ahead, their
#: directory and networks.
SYM_MODES = (5, 6, 7, 8)
#: Modes whose context carries the lite bot's cursors (nine words).
LITE_SYM_MODES = (8,)
SYM_DIRECTORY = ROOT / "models/compact_sym"
SYM_NETWORKS = ((0, "vrpo4sym_small_v1.f32", 256, 2, 804508),
                (1, "vrpo3_final.f32", 512, 4, 3185820),
                (2, "vrpo4sym_v1.f32", 768, 4, 6351516))
#: Nelli 1.7's directory: models/compact_sym with P4 (vrpo4sym_p4) as role 2.
NELLI17_DIRECTORY = ROOT / "models/compact_nelli17"
NELLI17_NETWORKS = (SYM_NETWORKS[0], SYM_NETWORKS[1], (2, "vrpo4sym_p4.f32", 768, 4, 6351516))
#: Play-inference candidates per world (tb_configure_inference) by mode family.
SYM_INFERENCE = 4
#: tb_configure's world count for modes 5 and 6 (64 * 26 game slots per seat, enough for
#: 64 worlds x 4 candidates; mode 6 uses 16 of them).
SYM_WORLDS = 64


def model_identity(directory: Path | None = None, networks=NETWORKS) -> dict:
    directory = ROOT / "models/compact" if directory is None else Path(directory)
    blob = (directory / "models.json").read_bytes()
    manifest = json.loads(blob)
    if (manifest.get("schema") != "tuppi.browser.assets.v1" or manifest.get("api_version") != 1
            or manifest.get("ruleset") != "project_target_v3"
            or [r.get("file") for r in manifest.get("models", [])] != [n[1] for n in networks]
            or manifest.get("equity", {}).get("file") != "equity.f64"):
        raise ValueError("invalid compact model manifest")
    for record, (role, _, width, blocks, count) in zip(manifest["models"], networks):
        if (record["role"] != role or record["config"] != {"width": width, "blocks": blocks, "encoder": 2}
                or record["in_dim"] != 1951 or record["out_dim"] != 156 or record["count"] != count
                or record["bytes"] != count * 4):
            raise ValueError("unsupported compact model dimensions")
    for record in [*manifest["models"], manifest["equity"]]:
        data = (directory / record["file"]).read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError("compact model hash mismatch")
    if manifest["equity"]["bytes"] != 400:
        raise ValueError("invalid compact equity table")
    return {"manifest": manifest, "sha256": hashlib.sha256(blob).hexdigest()}


def _words(value: int) -> list[int]:
    return [value & 0xffffffff, value >> 32]


def initial_context(seat: int, mode: int | None = None) -> list[int]:
    """A seat's context at the start of a game: three words, or nine for mode 8 (the lite
    cursors of tuppi_ai.lite and the look-ahead cursor, which starts as the three-word one)."""
    if type(seat) is not int or seat not in range(4):
        raise ValueError("invalid controller seat")
    rng = (2 * seat) * 2654435761 + 1
    if mode in LITE_SYM_MODES:
        lite = (0x9E3779B97F4A7C15 * (seat + 1)) & 0xFFFFFFFFFFFFFFFF
        return [*_words(lite), 0, *_words(0x5AFE0000 + seat), *_words(0xBE11EF00 + seat), *_words(rng)]
    return [rng & 0xffffffff, rng >> 32, 0]


def validate_context(context, mode: int | None = None) -> list[int]:
    words = 9 if mode in LITE_SYM_MODES else 3
    if (type(context) not in (list, tuple) or len(context) != words
            or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in context)
            or context[2] > 2):
        raise ValueError("invalid compact controller context")
    return list(context)


def _mode(mode, modes=MODES) -> int:
    if type(mode) is not int or mode not in modes:
        if modes == SYM_MODES:
            raise ValueError("compact look-ahead controller mode must be 5 (64 worlds), 6 (16 worlds), "
                             "7 (RC2c) or 8 (RC1 v2)")
        raise ValueError("compact controller mode must be 2 (Heidi 1.0/1.1) or 4 (Heidi 1.2)")
    return mode


def _networks(directory: Path):
    """The network layout of a look-ahead directory: compact_sym's, or Nelli 1.7's (P4 as role 2)."""
    files = [r.get("file") for r in json.loads((Path(directory) / "models.json").read_bytes()).get("models", [])]
    return NELLI17_NETWORKS if files == [n[1] for n in NELLI17_NETWORKS] else SYM_NETWORKS


class CompactController:
    def __init__(self, directory: Path | None = None, mode: int = 2, sym: int = 0):
        """`sym` 2: mode 8 with root-only Sym2 (Nelli 1.8); 0 off. Applies whenever mode 8 is selected."""
        self.modes = SYM_MODES if type(mode) is int and mode in SYM_MODES else MODES
        mode = _mode(mode, self.modes)
        if type(sym) is not int or sym not in (0, 2) or (sym and mode != 8):
            raise ValueError("compact controller sym must be 0, or 2 with mode 8")
        self.sym = sym
        sym = self.modes == SYM_MODES
        directory = (SYM_DIRECTORY if sym else ROOT / "models/compact") if directory is None else Path(directory)
        identity = model_identity(directory, _networks(directory) if sym else NETWORKS)
        self.model_sha256 = identity["sha256"]
        self.lib = lib = native.lib
        lib.tb_load_model.argtypes = [C.c_int] * 6 + [C.POINTER(C.c_float)]
        lib.tb_configure.argtypes = [C.c_int, C.POINTER(C.c_double)]
        lib.tb_configure_bot.argtypes = [C.c_int, C.c_int]
        lib.tb_configure_inference.argtypes = [C.c_int, C.c_int]
        lib.tb_set_human_seats.argtypes = [C.c_int]
        lib.tb_restore_context.argtypes = [C.c_int, C.c_uint32, C.c_uint32, C.c_int]
        lib.tb_restore_net_context.argtypes = [C.c_int] + [C.c_uint32] * 4
        lib.tb_restore_look_context.argtypes = [C.c_int, C.c_uint32, C.c_uint32]
        if sym:
            lib.tb_configure_sym.argtypes = [C.c_int]
        lib.tb_context.argtypes = [C.c_int, C.c_int]
        lib.tb_context.restype = C.c_uint32
        lib.tb_choose_observation.argtypes = [C.POINTER(native.TcObs), C.POINTER(C.c_int32), C.c_int]
        lib.tb_values.argtypes = [C.POINTER(C.c_int32), C.POINTER(C.c_double)]
        lib.tb_dispose.argtypes = []
        lib.tb_dispose.restype = None
        if lib.tb_observation_size() != C.sizeof(native.TcObs):
            raise RuntimeError("compact observation ABI mismatch")
        try:
            for r in identity["manifest"]["models"]:
                flat = np.fromfile(directory / r["file"], dtype="<f4")
                if not np.isfinite(flat).all() or lib.tb_load_model(r["role"], r["in_dim"],
                        r["config"]["width"], r["config"]["blocks"], r["config"]["encoder"],
                        len(flat), flat.ctypes.data_as(C.POINTER(C.c_float))):
                    raise RuntimeError("compact model load failed")
            equity = np.fromfile(directory / "equity.f64", dtype="<f8")
            if not np.isfinite(equity).all() or lib.tb_configure(SYM_WORLDS if sym else WORLDS, equity.ctypes.data_as(C.POINTER(C.c_double))):
                raise RuntimeError("compact controller configuration failed")
            self._configure(mode, 0)
        except BaseException:
            lib.tb_dispose()
            raise

    def _configure(self, mode: int, people: int) -> None:
        """Select the bot; the per-decision state is restored by choose as before."""
        self.mode = None
        inference = SYM_INFERENCE if mode in SYM_MODES else INFERENCE
        if self.lib.tb_configure_bot(mode, people) or self.lib.tb_configure_inference(inference, 1):
            raise RuntimeError("compact inference configuration failed")
        if mode == 8 and self.sym and self.lib.tb_configure_sym(self.sym):
            raise RuntimeError("compact Sym2 configuration failed")
        self.mode = mode

    def choose(self, observation, context, human_seats=(), mode=None):
        """`mode` None keeps the current mode; another mode of this controller's
        directory ((2, 4) or (5, 6, 7, 8)) switches to it when it differs. Mode 8 takes and
        returns a nine-word context, every other mode three words."""
        people = frozenset(human_seats)
        if any(type(s) is not int or s not in range(4) for s in people):
            raise ValueError("invalid human seats")
        mode = self.mode if mode is None else _mode(mode, self.modes)
        if mode is None:
            raise RuntimeError("compact controller mode is not configured")
        context = validate_context(context, mode)
        mask = sum(1 << s for s in people)
        if mode != self.mode:
            self._configure(mode, mask)
        obs = obs_from_player_observation(observation)
        seat = observation.observing_seat
        legal = list(observation.legal_actions)
        ids = [action_id(a) for a in legal]
        ordered = (C.c_int32 * len(ids))(*ids)
        if (self.lib.tb_set_human_seats(mask) or self.lib.tb_restore_context(seat, *context[:3])
                or (len(context) == 9 and (self.lib.tb_restore_net_context(seat, *context[3:7])
                                           or self.lib.tb_restore_look_context(seat, *context[7:])))):
            raise RuntimeError("compact controller restore failed")
        selected = self.lib.tb_choose_observation(C.byref(obs), ordered, len(ids))
        if selected not in ids:
            raise RuntimeError(f"compact controller failed ({selected})")
        next_context = [int(self.lib.tb_context(seat, f)) for f in range(len(context))]
        value_ids, values = (C.c_int32 * 210)(), (C.c_double * 210)()
        count = self.lib.tb_values(value_ids, values)
        return legal[ids.index(selected)], next_context, {int(value_ids[i]): values[i] for i in range(count)}

    def close(self):
        self.lib.tb_dispose()
