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
#: Research option H3 (2026-12-12, audit_deliverables/tuppi_p4anchor_20261212; off unless a caller passes this
#: directory): the matched P4 pair, P4 as role 2 (anchor) and p4small_seed3 (a 256x2 student distilled from P4 with
#: vrpo4sym_small_v1's recipe) as role 0 (play-outs and play-inference likelihood). Product defaults unchanged.
P4M_DIRECTORY = ROOT / "models/compact_p4m"
P4M_NETWORKS = ((0, "p4small_seed3.f32", 256, 2, 804508), SYM_NETWORKS[1], NELLI17_NETWORKS[2])
#: Research option HA0 (2026-12-13, audit_deliverables/tuppi_heidi_a0_20261213; off unless a caller passes this
#: directory): Heidi 1.7 with the VRPO A0 actor (architecture run 2026-12-05, iteration 390, checkpoint 842999fd) as
#: role 2 (the anchor); roles 0 and 1 are compact_sym's. Product defaults unchanged.
HA0_DIRECTORY = ROOT / "models/compact_ha0"
HA0_NETWORKS = (SYM_NETWORKS[0], SYM_NETWORKS[1], (2, "vrpo4sym_a0.f32", 768, 4, 6351516))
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
    """The network layout of a look-ahead directory: compact_sym's, Nelli 1.7's (P4 as role 2) or the H3 research
    directory's (P4 as role 2, p4small as role 0) or the HA0 research directory's (A0 as role 2)."""
    files = [r.get("file") for r in json.loads((Path(directory) / "models.json").read_bytes()).get("models", [])]
    for layout in (NELLI17_NETWORKS, P4M_NETWORKS, HA0_NETWORKS):
        if files == [n[1] for n in layout]:
            return layout
    return SYM_NETWORKS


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
        self.sooli_search = None  # research: set_sooli_search
        self.sooli_play = None  # research: set_sooli_play
        self.early_search = None  # research: set_early_search
        self.early_search8 = None  # research: set_early_search8
        self.early_search13 = None  # research: set_early_search13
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

    def set_sooli_search(self, worlds: int, margin: float = 0.02, z: float = 2.0) -> None:
        """Searched sooli acceptance (modes 5-8; Heidi 1.7 / 1.8 / 2.0 in mode 7, Nelli 2.0 in mode 8; off by default; native
        tb_configure_sooli_search): at a sooli offer the heuristic answers on the seat's cursor as
        before; the other answer replaces it iff its mean paired gain over `worlds` worlds (searched
        from a copy of the cursor) exceeds `margin` and `z` standard errors. worlds 0: off."""
        lib = self.lib
        lib.tb_configure_sooli_search.argtypes = [C.c_int, C.c_double, C.c_double]
        lib.tb_configure_sooli_search.restype = C.c_int
        if lib.tb_configure_sooli_search(int(worlds), float(margin), float(z)):
            raise RuntimeError("sooli search configuration failed")
        self.sooli_search = (int(worlds), float(margin), float(z)) if worlds else None

    def sooli_search_stats(self, reset: bool = False) -> dict:
        """Offers searched, switches to accept / decline, offers without a world, last gain and se."""
        lib = self.lib
        lib.tb_sooli_search_stats.argtypes = [C.POINTER(C.c_double), C.c_int]
        out = (C.c_double * 6)()
        lib.tb_sooli_search_stats(out, int(reset))
        return dict(zip(("searched", "to_accept", "to_decline", "no_world", "last_gain", "last_se"), list(out)))

    def set_sooli_play(self, worlds: int, kinds: int = 7, budget: int = 0, mode_rami: int = 25,
                       mode_return: int = 19, lam: float = 0.3) -> None:
        """Searched sooli play (modes 7 and 8: Heidi 1.7 / 1.8 / 2.0, Nelli 2.0; off by default; native tb_configure_sooli_play):
        at sooli decisions of the enabled `kinds` (1 the RAMI pair's cards, 2 the soolaaja's
        cards, 4 the return, 8 the give) the heuristic's action is compared with the other
        candidates over `worlds` worlds (tc_sample_world_sooli with `mode_rami` / `mode_return`
        and `lam`, from a separate stream) by perfect-information solves of at most `budget`
        lead nodes (0: no limit); the most successes wins, the heuristic's on ties. The seat's
        cursor and context are never changed. worlds 0: off."""
        lib = self.lib
        lib.tb_configure_sooli_play.argtypes = [C.c_int, C.c_int, C.c_long, C.c_int, C.c_int, C.c_double]
        lib.tb_configure_sooli_play.restype = C.c_int
        if lib.tb_configure_sooli_play(int(worlds), int(kinds), int(budget), int(mode_rami), int(mode_return), float(lam)):
            raise RuntimeError("sooli play search configuration failed")
        self.sooli_play = (int(worlds), int(kinds), int(budget), int(mode_rami), int(mode_return), float(lam)) if worlds else None

    def sooli_play_stats(self, reset: bool = False) -> dict:
        """Decisions searched, switched, without a world; worlds used, solves, aborted solves; the
        last searched decision's candidate count, the heuristic's index and the chosen index."""
        lib = self.lib
        lib.tb_sooli_play_stats.argtypes = [C.POINTER(C.c_double), C.c_int]
        out = (C.c_double * 9)()
        lib.tb_sooli_play_stats(out, int(reset))
        return dict(zip(("searched", "switched", "no_world", "worlds", "solves", "aborted", "last_n", "last_h",
                         "last_choice"), list(out)))

    EARLY_KEYS = ("worlds", "k", "floor", "dd_left", "stage1", "race_c", "race_switch", "candidates", "showing_fix")

    def set_early_search(self, worlds: int, k: float = 0.5, floor: float = 0.001, dd_left: int = 0, stage1: int = 0,
                         race_c: float = 0.0, race_switch: float = 0.0, candidates: int = 0,
                         showing_fix: int = 0) -> None:
        """Early-game search (mode 7; research, off by default; native tb_configure_early_search, the
        port of tools/earlyheidi/early.py): at unforced card decisions of ordinary play with 1..15
        cards played, mode 7's card j is replaced by the best candidate b iff its mean gain over
        `worlds` play-inference worlds exceeds `floor` and `k` standard errors. dd_left: exact tail
        tricks; stage1/race_c/race_switch: racing; candidates 0 all legal cards, 1 one per H5 class;
        showing_fix 0 as step 2's search, 1 as the controller. worlds 0: off."""
        lib = self.lib
        lib.tb_configure_early_search.argtypes = [C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_search.restype = C.c_int
        p = [float(worlds), float(k), float(floor), float(dd_left), float(stage1), float(race_c), float(race_switch),
             float(candidates), float(showing_fix)]
        if lib.tb_configure_early_search((C.c_double * 9)(*p), 9):
            raise RuntimeError("early search configuration failed")
        self.early_search = dict(zip(self.EARLY_KEYS, p)) if worlds else None

    def early_search_stats(self, reset: bool = False) -> dict:
        lib = self.lib
        lib.tb_early_search_stats.argtypes = [C.POINTER(C.c_double), C.c_int]
        out = (C.c_double * 12)()
        lib.tb_early_search_stats(out, int(reset))
        return dict(zip(("searched", "switched", "stage2", "no_world", "last_gain", "last_se", "last_neff", "last_best",
                         "last_n", "worlds", "stop_keep", "stop_switch"), list(out)))

    def set_early_search8(self, worlds: int, k: float = 0.5, floor: float = 0.001, dd_left: int = 0, stage1: int = 0,
                          race_c: float = 0.0, race_switch: float = 0.0, candidates: int = 0,
                          showing_fix: int = 0) -> None:
        """Research (early8, 2026-12-11; off by default; native tb_configure_early_search8): the early search of
        set_early_search with its own settings, environment and stats at unforced card decisions of ordinary play
        with 16..31 cards played (tricks 5-8). Independent of set_early_search (tricks 1-4). worlds 0: off."""
        lib = self.lib
        lib.tb_configure_early_search8.argtypes = [C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_search8.restype = C.c_int
        p = [float(worlds), float(k), float(floor), float(dd_left), float(stage1), float(race_c), float(race_switch),
             float(candidates), float(showing_fix)]
        if lib.tb_configure_early_search8((C.c_double * 9)(*p), 9):
            raise RuntimeError("early search (tricks 5-8) configuration failed")
        self.early_search8 = dict(zip(self.EARLY_KEYS, p)) if worlds else None

    def early_search8_stats(self, reset: bool = False) -> dict:
        lib = self.lib
        lib.tb_early_search8_stats.argtypes = [C.POINTER(C.c_double), C.c_int]
        out = (C.c_double * 12)()
        lib.tb_early_search8_stats(out, int(reset))
        return dict(zip(self.EARLY_STAT_KEYS, list(out)))

    def set_early_pair8(self, a: dict | None, b: dict | None) -> None:
        """Research (early8; native tb_configure_early_pair8): the early-pair settings used by early_pair at decisions
        with 16..31 cards played (tricks 5-8), each answer equal to that of a controller configured with that setting
        by set_early_search8 alone; set_early_pair's pair is used at 1..15. None/None: off."""
        lib = self.lib
        lib.tb_configure_early_pair8.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_pair8.restype = C.c_int
        pa = [0.0] * 9 if a is None else [float(a[k]) for k in self.EARLY_KEYS]
        pb = [0.0] * 9 if b is None else [float(b[k]) for k in self.EARLY_KEYS]
        if lib.tb_configure_early_pair8((C.c_double * 9)(*pa), (C.c_double * 9)(*pb), 9):
            raise RuntimeError("early pair (tricks 5-8) configuration failed")
        self.early_pair8_settings = None if a is None and b is None else (a, b)

    def set_early_search13(self, worlds: int, k: float = 0.5, floor: float = 0.001, dd_left: int = 0, stage1: int = 0,
                           race_c: float = 0.0, race_switch: float = 0.0, candidates: int = 0,
                           showing_fix: int = 0) -> None:
        """Research (early13, 2026-12-11; off by default; native tb_configure_early_search13): the early search of
        set_early_search with its own settings, environment and stats at unforced card decisions of ordinary play
        with 32..51 cards played (tricks 9-13). Independent of the tricks 1-4 / 5-8 scopes. worlds 0: off."""
        lib = self.lib
        lib.tb_configure_early_search13.argtypes = [C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_search13.restype = C.c_int
        p = [float(worlds), float(k), float(floor), float(dd_left), float(stage1), float(race_c), float(race_switch),
             float(candidates), float(showing_fix)]
        if lib.tb_configure_early_search13((C.c_double * 9)(*p), 9):
            raise RuntimeError("early search (tricks 9-13) configuration failed")
        self.early_search13 = dict(zip(self.EARLY_KEYS, p)) if worlds else None

    def early_search13_stats(self, reset: bool = False) -> dict:
        lib = self.lib
        lib.tb_early_search13_stats.argtypes = [C.POINTER(C.c_double), C.c_int]
        out = (C.c_double * 12)()
        lib.tb_early_search13_stats(out, int(reset))
        return dict(zip(self.EARLY_STAT_KEYS, list(out)))

    def set_early_pair13(self, a: dict | None, b: dict | None) -> None:
        """Research (early13; native tb_configure_early_pair13): the early-pair settings used by early_pair at
        decisions with 32..51 cards played (tricks 9-13), each answer equal to that of a controller configured with
        that setting by set_early_search13 alone. None/None: off."""
        lib = self.lib
        lib.tb_configure_early_pair13.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_pair13.restype = C.c_int
        pa = [0.0] * 9 if a is None else [float(a[k]) for k in self.EARLY_KEYS]
        pb = [0.0] * 9 if b is None else [float(b[k]) for k in self.EARLY_KEYS]
        if lib.tb_configure_early_pair13((C.c_double * 9)(*pa), (C.c_double * 9)(*pb), 9):
            raise RuntimeError("early pair (tricks 9-13) configuration failed")
        self.early_pair13_settings = None if a is None and b is None else (a, b)

    def set_early_pair(self, a: dict | None, b: dict | None) -> None:
        """Research (speed work 2026-12-11; native tb_configure_early_pair): two early-search settings (dicts with
        EARLY_KEYS, as set_early_search) answered together by early_pair at a decision this controller (mode 7) has
        just made, each answer equal to that of a controller configured with that setting alone. Shares the worlds
        and the play-outs when the settings differ only in the rule and in dd_left. None/None: off. The
        controller's own decisions are unchanged (its set_early_search stays as it is)."""
        lib = self.lib
        lib.tb_configure_early_pair.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_double), C.c_int]
        lib.tb_configure_early_pair.restype = C.c_int
        pa = [0.0] * 9 if a is None else [float(a[k]) for k in self.EARLY_KEYS]
        pb = [0.0] * 9 if b is None else [float(b[k]) for k in self.EARLY_KEYS]
        if lib.tb_configure_early_pair((C.c_double * 9)(*pa), (C.c_double * 9)(*pb), 9):
            raise RuntimeError("early pair configuration failed")
        self.early_pair_settings = None if a is None and b is None else (a, b)

    EARLY_STAT_KEYS = ("searched", "switched", "stage2", "no_world", "last_gain", "last_se", "last_neff", "last_best",
                       "last_n", "worlds", "stop_keep", "stop_switch")

    def early_pair(self, observation, action, mask: int = 3):
        """The answers of the two early-pair settings at `observation`, where this controller has just chosen
        `action` (choose on the same observation and context). Returns (action_a, action_b, stats_a, stats_b);
        out of scope, or not in `mask` (bit 0 a, bit 1 b), an answer is `action`."""
        lib = self.lib
        lib.tb_early_pair.argtypes = [C.c_int, C.POINTER(native.TcObs), C.POINTER(C.c_int32), C.c_int, C.c_int,
                                      C.c_int, C.POINTER(C.c_int32), C.POINTER(C.c_double)]
        lib.tb_early_pair.restype = C.c_int
        obs = obs_from_player_observation(observation)
        legal = list(observation.legal_actions)
        ids = [action_id(a) for a in legal]
        out, stats = (C.c_int32 * 2)(), (C.c_double * 24)()
        status = lib.tb_early_pair(observation.observing_seat, C.byref(obs), (C.c_int32 * len(ids))(*ids), len(ids),
                                   action_id(action), int(mask), out, stats)
        if status:
            raise RuntimeError(f"early pair failed ({status})")
        st = list(stats)
        return (legal[ids.index(out[0])], legal[ids.index(out[1])], dict(zip(self.EARLY_STAT_KEYS, st[:12])),
                dict(zip(self.EARLY_STAT_KEYS, st[12:])))

    def set_dedup_worlds(self, on: bool) -> None:
        """Research and evaluation (speed work 2026-12-11): repeated-world reuse (tc_set_dedup_worlds) in this
        controller's library image, process-wide in that image. Each distinct resampled trick-play world is played
        once and its value added once per drawn copy, in order: exact where the matrix kernel is row-independent
        (WASM; Mac Accelerate, checked on Heidi 1.7's null trace and values). The product default is unchanged
        (tb_configure turns it on only in WASM; the hosted OpenBLAS library is not qualified with it)."""
        self.lib.tc_set_dedup_worlds(int(bool(on)))
        self.dedup_worlds = bool(on)

    def close(self):
        self.lib.tb_dispose()
