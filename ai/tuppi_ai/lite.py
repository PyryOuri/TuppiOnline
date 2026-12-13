"""The hosted lite bot ("L0"): the VRPO3 actor playing greedily, without search.

Qualified in audit_deliverables/tuppi_lite_bot_20261014: about 1/11,000 of
the W1024 search bot's CPU; level with it at W128 and -0.0031 equity per deal
against it at W1024. Owner's decision 2026-10-14: the hosted bot level.

No PyTorch at run time. The weights come from `models/vrpo3_final.lite.npz`,
written by tools/export_lite_model.py in tc_mlp_new's layout. Sooli phases use
the native observation-only heuristics (tuppi_sooli_policy.c), whose only
randomness is the agent's 64-bit cursor `rng`; everything else is deterministic.

Options (off by default; `LiteOptions`, audit_deliverables/tuppi_faceup_improvements_20261020):

- ``net``: the face-up safety net with play-inference layouts (C1,
  native/tuppi_lite_net.c). In card play with at most ``tricks`` tricks left
  it may replace the network's card; it draws from two more cursors,
  ``gate_rng`` and ``belief_rng``.
- ``sooli_need``: accept a sooli offer when this many of the heuristic's 8
  sampled layouts survive (the heuristic: 4); ``sooli_need_ahead`` and
  ``sooli_need_behind`` override it while the bot's team leads or trails.

C1H reads the moves of seats the host marks as people more loosely
(LiteAgent.set_human_seats); with no person marked it plays exactly as C1.
C1 (the net alone) is the candidate: it gains against the plain lite bot,
older networks and the W128 search bot. D1 (C1 plus ``sooli_need=2``) gains
against the lite bot's own family but loses its sooli part against the search
bot. The options reproduce the research harness's decisions.

``LiteAgent(model=MODEL_V4)`` plays the same bot on the Heidi 1.2 network
(Nelli 1.1 is C1H on it) and ``LiteAgent(model=MODEL_SYM)`` on the
suit-symmetric network vrpo4sym_v1 (Nelli 1.5 is C1H on it); with
``model=None`` the agent uses ``MODEL`` exactly as before. Each network file is loaded once per process (``shared_mlp``).

``look`` (``C1H_LOOK``, release candidate RC1 v2 of 2026-11-30, TuppiExplore arm
``nelliplus_h5``): in ordinary card play at tricks 10-13 the agent first runs the
64-world look-ahead of native ``tb_look_choose`` (every class of equivalent
cards, play-outs and play inference by the small network ``MODEL_SYM_SMALL``,
the agent's network ranking the cards) and plays its card when it differs from
the network's; otherwise C1H decides as before. The look-ahead draws from a
fourth cursor, ``look_rng``. Native controller mode 8 is the same bot (the same
C function), for the browser. Nelli 1.6 is ``LiteAgent(options=C1H_LOOK, model=MODEL_SYM)``.

Nelli 1.7 (owner, 1 December 2026) is Nelli 1.6 with the large network P4
(``MODEL_P4``, vrpo4sym_p4: the Colab bundle's P4 best actor, 768x4, encoder 2):
``LiteAgent(options=C1H_LOOK, model=MODEL_P4)``. The look-ahead's small network, the
options and the cursors are Nelli 1.6's (``NELLI_PROFILES``). Heidi 1.6 keeps vrpo4sym_v1.

``sym`` (research, 7 December 2026; off by default): root-only SymK averaging. With ``sym`` = K in
{2, 4, 8, 24}, wherever the agent's own network picks or ranks the agent's own action at the root -- the
greedy bid or card, and the look-ahead's class representatives and their ranking (``tb_look_choose_q``) --
it uses the network's logits averaged over the K suit relabellings of the Colab bundle symavg_20261207
(``tuppi_ai.suitsym``: K = 2 is {identity, swap both colour pairs}, K = 4 the exact suit symmetries).
The look-ahead's play-outs and play inference (small network) and the safety net's play inference (this
network) stay plain. ``sym`` 0 or 1 is exactly the agent without it (the same calls in the same order).
``C1H_LOOK_SYM2`` with ``MODEL_P4`` is Nelli 1.7 + Sym2.

Sooli searches (research, 9 December 2026, "Nelli 1.9" candidate; off by default): the two sooli options of
Heidi 1.7 (native mode 7, ``CompactController.set_sooli_search`` / ``set_sooli_play``), through the same C
functions (``tb_sooli_offer_choose``, ``tb_sooli_play_choose``):

- ``sooli_search_worlds`` > 0: searched sooli acceptance. At a sooli offer the heuristic answers first on the
  agent's cursor ``rng`` (which advances exactly as without the option); the other answer replaces it iff its
  mean paired gain over that many worlds exceeds ``sooli_search_margin`` and ``sooli_search_z`` standard
  errors. The worlds are searched from a copy of the cursor: play inference and the RAMI card play of the
  play-outs by the small network ``MODEL_SYM_SMALL`` (PIB4, T2, eps 0.5; people's moves read loosely as in the
  look-ahead), sooli exchange and sooli tricks in the play-outs by the heuristics -- Heidi's tested setup
  (Heidi's role 0 is the same network; Nelli already loads it for the look-ahead).
- ``sooli_play_worlds`` > 0: searched sooli play. At a give / return / sooli-trick decision of an enabled
  kind (``sooli_play_kinds``: 1 the RAMI pair's cards, 2 the soolaaja's cards, 4 the return, 8 the give) the
  heuristic's action is compared with the other candidates over that many worlds of the sooli-conditioned
  sampler (``sooli_play_mode_rami`` / ``sooli_play_mode_return``, ``sooli_play_lambda``) by perfect-information
  sooli solves (at most ``sooli_play_budget`` lead nodes); the most successes wins, the heuristic's on ties.
  The cursors are never changed.

With both at 0 the agent makes exactly the calls it made before (Nelli 1.8 is unchanged). The searches share
one process-wide scratch (``shared_sooli``: an environment of 2 x worlds game slots and the solver table) under
a lock, as the look-ahead does. Each agent accumulates the native counters in ``sooli_search_stats`` (searched,
to accept, to decline, no world, last gain, last se) and ``sooli_play_stats`` (searched, switched, no world,
worlds, solves, aborted, last candidates, last heuristic index, last choice).

Nelli 1.8 (owner's go, 8 December 2026; working name) is Nelli 1.7 + Sym2: ``NELLI_PROFILES["nelli18"]``
= (``C1H_LOOK_SYM2``, ``MODEL_P4``). The browser's Nelli 1.8 is native mode 8 with ``tb_configure_sym(2)``
(``CompactController(NELLI17_DIRECTORY, mode=8, sym=2)``), the same rule in C. ``LiteAgent(sym_stats=True)``
counts SymK's changed greedy choices with an extra plain forward (research instrumentation, off by default).
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import native, suitsym
from .bridge import action_id, obs_from_player_observation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "vrpo3_final.lite.npz"
#: The Heidi 1.2 network (768x4, encoder 2), exported by tools/export_lite_model.py.
MODEL_V4 = ROOT / "models" / "vrpo4_final.lite.npz"
#: The suit-symmetric network vrpo4sym_v1 (768x4, encoder 2; Nelli 1.5 and the
#: anchor of Heidi 1.5's look-ahead), exported by tools/export_lite_model.py.
MODEL_SYM = ROOT / "models" / "vrpo4sym_v1.lite.npz"
#: The small suit-symmetric network vrpo4sym_small_v1 (256x2): the look-ahead's play-outs
#: and play-inference likelihood (Heidi 1.5's role 0; LiteOptions.look).
MODEL_SYM_SMALL = ROOT / "models" / "vrpo4sym_small_v1.lite.npz"
#: P4 (vrpo4sym_p4, 768x4, encoder 2; TuppiExplore Colab bundle 2026-11-29 part P4 best actor),
#: exported by tools/export_lite_model.py: Nelli 1.7's network (NELLI_PROFILES).
MODEL_P4 = ROOT / "models" / "vrpo4sym_p4.lite.npz"
#: The A0 actor (Colab bundle VRPO A0, iteration 390; models/vrpo4sym_a0.pt 842999fd), exported by
#: tools/export_lite_model.py: Nelli 2.0's network (release 13 December 2026, NELLI_PROFILES["nelli20"]).
MODEL_A0 = ROOT / "models" / "vrpo4sym_a0.lite.npz"
#: LiteOptions.look's worlds and maximum candidates (game slots = their product).
LOOK_WORLDS, LOOK_CANDIDATES = 64, 4
EQUITY = ROOT / "models" / "equity_incumbent.json"
_shared: dict[Path, native.Mlp] = {}
_equity: np.ndarray | None = None


@dataclass(frozen=True)
class LiteOptions:
    net: bool = False
    worlds: int = 16
    tricks: int = 9
    rami_tricks: int = 0
    belief_mult: int = 4
    sooli_need: int = 0
    sooli_need_ahead: int = 0
    sooli_need_behind: int = 0
    #: Read the moves of seats known to be people more loosely in the net's
    #: play inference (people's games: T 4, eps 0.8 predicted the cards best;
    #: audit_deliverables/tuppi_human_games). The host names those seats with
    #: LiteAgent.set_human_seats before each decision.
    human_aware: bool = False
    human_t: float = 4.0
    human_eps: float = 0.8
    #: RC1 v2: the endgame look-ahead (tricks 10-13) before the network and the net.
    look: bool = False
    #: Root-only SymK averaging of the agent's own network (0 or 1: off; 2, 4, 8 or 24: K views).
    sym: int = 0
    #: Searched sooli acceptance (Heidi 1.7's set_sooli_search; 0: off): worlds, margin, z.
    sooli_search_worlds: int = 0
    sooli_search_margin: float = 0.02
    sooli_search_z: float = 2.0
    #: Searched sooli play (Heidi 1.7's set_sooli_play; 0: off): worlds, kinds, solver budget, sampler modes, lambda.
    sooli_play_worlds: int = 0
    sooli_play_kinds: int = 7
    sooli_play_budget: int = 20000
    sooli_play_mode_rami: int = 25
    sooli_play_mode_return: int = 19
    sooli_play_lambda: float = 0.3
    #: Broad search (research 2026-12-11, audit_deliverables/tuppi_nelli_broad_20261211; 0: off): every legal card
    #: valued on that many play-inference worlds after the agent has decided (native tb_broad_choose = the early
    #: search's core): switch to the best card iff its gain over the agent's card > broad_floor and > broad_k se.
    broad_worlds: int = 0
    broad_k: float = 0.5
    broad_floor: float = 0.0005
    #: racing: stage-1 worlds (0: none), stop-with-the-agent's-card constant, early-switch constant (0: none)
    broad_stage1: int = 0
    broad_race_c: float = 0.0
    broad_race_switch: float = 0.0
    #: exact face-up tail of the play-outs (tricks left); 0 = none
    broad_dd_left: int = 0
    #: tricks (1-based, inclusive) where the search runs (ordinary play only)
    broad_first_trick: int = 5
    broad_last_trick: int = 10
    #: play-out network: "small" (MODEL_SYM_SMALL, as Heidi's early search) or "own" (the agent's network);
    #: play inference is always by the small network (PIB4, T2, eps 0.5; people at T4, eps 0.8)
    broad_rollout: str = "small"


#: The research candidate C1: the safety net with play inference (robust against the
#: lite bot, two older networks and the W128 search bot).
C1 = LiteOptions(net=True)
#: C1 reading people's moves loosely (human_aware).
C1H = LiteOptions(net=True, human_aware=True)
#: D1: C1 plus sooli at 2 of 8. The sooli part lost against the search bot; kept for reference.
D1 = LiteOptions(net=True, sooli_need=2)
#: RC1 v2 (with model=MODEL_SYM): C1H plus the endgame look-ahead (native mode 8).
C1H_LOOK = LiteOptions(net=True, human_aware=True, look=True)
#: Research arms (7 December 2026): Nelli 1.7 with root-only Sym2 / Sym4 (with model=MODEL_P4).
C1H_LOOK_SYM2 = LiteOptions(net=True, human_aware=True, look=True, sym=2)
C1H_LOOK_SYM4 = LiteOptions(net=True, human_aware=True, look=True, sym=4)
#: Research arm (9 December 2026, "Nelli 1.9" candidate): Nelli 1.8 (with model=MODEL_P4) plus Heidi 1.7's two
#: sooli searches at Heidi's settings (512-world acceptance, 64-world play). The confirmation
#: (audit_deliverables/tuppi_nelli19_confirm_20261209) chooses the world counts by its timing rule.
C1H_LOOK_SYM2_SOOLI = LiteOptions(net=True, human_aware=True, look=True, sym=2, sooli_search_worlds=512,
                                  sooli_play_worlds=64)
#: The released look-ahead Nelli bots: (options, network). Nelli 1.7 differs from Nelli 1.6
#: only in its network (tests/test_nelli17.py); Nelli 1.8 (8 December 2026) is Nelli 1.7 with
#: root-only Sym2 (tests/test_nelli18.py).
#: Nelli 2.0 (release 13 December 2026; names: the owner) is Nelli 1.9 -- Nelli 1.8 plus searched sooli acceptance
#: at 128 worlds and searched sooli play at 64 worlds (audit_deliverables/tuppi_nelli19b_confirm_20261209) -- on the
#: A0 network (audit_deliverables/tuppi_a0_vs_p4_20261213; tests/test_release20.py).
C1H_LOOK_SYM2_SOOLI128 = LiteOptions(net=True, human_aware=True, look=True, sym=2, sooli_search_worlds=128,
                                     sooli_play_worlds=64)
NELLI_PROFILES = {"nelli16": (C1H_LOOK, MODEL_SYM), "nelli17": (C1H_LOOK, MODEL_P4),
                  "nelli18": (C1H_LOOK_SYM2, MODEL_P4), "nelli20": (C1H_LOOK_SYM2_SOOLI128, MODEL_A0)}

_P = C.POINTER
native.lib.tc_lite_net_applies.argtypes = [_P(native.TcObs), C.c_int, C.c_int]
native.lib.tc_lite_net.argtypes = [C.c_void_p, C.c_void_p, _P(native.TcObs), C.c_int, C.c_int, C.c_int,
                                   _P(C.c_uint64), _P(C.c_uint64)]
native.lib.tc_lite_net_h.argtypes = [C.c_void_p, C.c_void_p, _P(native.TcObs), C.c_int, C.c_int, C.c_int,
                                     C.c_int, C.c_double, C.c_double, _P(C.c_uint64), _P(C.c_uint64)]
native.lib.tc_sooli_offer_need.argtypes = [_P(native.TcObs), _P(C.c_uint64), C.c_int]
if hasattr(native.lib, "tb_look_choose"):  # LiteOptions.look needs a library with it
    native.lib.tb_look_choose.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, _P(native.TcObs), _P(C.c_int32),
                                          C.c_int, _P(C.c_uint64)]
if hasattr(native.lib, "tb_look_choose_q"):  # LiteOptions.look with LiteOptions.sym
    native.lib.tb_look_choose_q.argtypes = [C.c_void_p, C.c_void_p, _P(native.TcObs), C.c_void_p, _P(C.c_int32),
                                            C.c_int, _P(C.c_uint64)]
if hasattr(native.lib, "tb_broad_choose"):  # LiteOptions.broad_worlds
    native.lib.tb_broad_choose.argtypes = [C.c_void_p, C.c_void_p, _P(native.TcObs), _P(C.c_int32), C.c_int, C.c_int,
                                           C.c_void_p, C.c_int, C.c_int, C.c_void_p]
if hasattr(native.lib, "tb_sooli_offer_choose"):  # LiteOptions.sooli_search_worlds / sooli_play_worlds
    native.lib.tb_sooli_offer_choose.argtypes = [C.c_void_p, C.c_void_p, _P(native.TcObs), _P(C.c_uint64), C.c_int,
                                                 C.c_double, C.c_double, C.c_void_p]
    native.lib.tb_sooli_play_choose.argtypes = [_P(native.TcObs), _P(C.c_int32), C.c_int, _P(C.c_uint64), C.c_int,
                                                C.c_int, C.c_long, C.c_int, C.c_int, C.c_double, C.c_void_p, C.c_void_p]
    native.lib.tb_sooli_play_table.argtypes = []
    native.lib.tb_sooli_play_table.restype = C.c_void_p


def shared_equity() -> np.ndarray:
    """The bot's team-0 match-equity table (25 x 2), as the native code reads it."""
    global _equity
    if _equity is None:
        table = np.ascontiguousarray(json.loads(EQUITY.read_text())["table"], dtype=np.float64)
        if table.shape != (25, 2):
            raise ValueError("unexpected equity table shape")
        _equity = table
    return _equity


def load_mlp(path: Path = MODEL) -> native.Mlp:
    with np.load(path, allow_pickle=False) as blob:
        width, blocks, encoder = (int(x) for x in blob["shape"])
        return native.Mlp.from_flat(blob["weights"], width, blocks, encoder)


def shared_mlp(path: Path = MODEL) -> native.Mlp:
    """One immutable network per file for every lite agent in the process."""
    key = Path(path).resolve()
    mlp = _shared.get(key)
    if mlp is None:
        mlp = _shared[key] = load_mlp(key)
    return mlp


def initial_cursor(seat: int) -> int:
    return (0x9E3779B97F4A7C15 * (seat + 1)) & 0xFFFFFFFFFFFFFFFF


def initial_net_cursors(seat: int) -> tuple[int, int]:
    """The safety net's gate and belief cursors at the start."""
    return 0x5AFE0000 + seat, 0xBE11EF00 + seat


def initial_look_cursor(seat: int) -> int:
    """The look-ahead's cursor at the start (the compact controller's initial search cursor)."""
    return (2 * seat) * 2654435761 + 1


class _Look:
    """The process's look-ahead scratch: the small network and one native environment
    (4 x 64 game slots), configured as native mode 8's. Decisions take the lock."""

    def __init__(self):
        import threading
        self.small = shared_mlp(MODEL_SYM_SMALL)
        self.env = native.Env(LOOK_CANDIDATES * LOOK_WORLDS, 1, shared_equity(), single_deal=True,
                              encoder=self.small.encoder)
        self.env.set_exact_speed(True)
        self.env.set_sooli(0, False, True, 0.0)
        native.set_belief(self.env, self.small, mult=4, temperature=2.0, eps=0.5, all_seats=True)
        self.lock = threading.Lock()

    def choose(self, mlp: native.Mlp, obs: native.TcObs, ids, people_mask: int, rng: C.c_uint64) -> int:
        actions = (C.c_int32 * len(ids))(*ids)
        with self.lock:
            native.set_belief_humans(self.env, [s for s in range(4) if people_mask >> s & 1 and s != obs.seat])
            action = native.lib.tb_look_choose(self.env._h, self.small._h, mlp._h, C.byref(obs), actions,
                                               len(ids), C.byref(rng))
        if action not in ids:
            raise RuntimeError(f"look-ahead failed ({action})")
        return action

    def choose_q(self, q: np.ndarray, obs: native.TcObs, ids, people_mask: int, rng: C.c_uint64) -> int:
        """`choose` with the root ranking given (`q`: 156 float32 logits, e.g. SymK's)."""
        actions = (C.c_int32 * len(ids))(*ids)
        q = np.ascontiguousarray(q, dtype=np.float32)
        with self.lock:
            native.set_belief_humans(self.env, [s for s in range(4) if people_mask >> s & 1 and s != obs.seat])
            action = native.lib.tb_look_choose_q(self.env._h, self.small._h, C.byref(obs), q.ctypes.data, actions,
                                                 len(ids), C.byref(rng))
        if action not in ids:
            raise RuntimeError(f"look-ahead failed ({action})")
        return action


_look: _Look | None = None


class _Sooli:
    """The process's sooli-search scratch for one offer world count: the small network, one native
    environment of 2 x `worlds` game slots configured as Heidi's mode-7 search environments (and as _Look's:
    play inference PIB4 T2 eps 0.5 on the small network, sooli exchange and tricks by the heuristics, exact
    speed, single deal) and the searched sooli play's solver table. Decisions take the lock."""

    def __init__(self, worlds: int):
        import threading
        self.small = shared_mlp(MODEL_SYM_SMALL)
        self.worlds = worlds
        self.env = None
        if worlds:
            self.env = native.Env(2 * worlds, 1, shared_equity(), single_deal=True, encoder=self.small.encoder)
            self.env.set_exact_speed(True)
            self.env.set_sooli(0, False, True, 0.0)
            native.set_belief(self.env, self.small, mult=4, temperature=2.0, eps=0.5, all_seats=True)
        self.table = native.lib.tb_sooli_play_table()
        if not self.table:
            raise MemoryError("sooli play table")
        self.lock = threading.Lock()

    def offer(self, obs: native.TcObs, rng: C.c_uint64, o: LiteOptions, people_mask: int, stats: np.ndarray) -> int:
        if o.sooli_search_worlds > self.worlds:
            raise ValueError("this scratch has too few game slots")
        with self.lock:
            native.set_belief_humans(self.env, [s for s in range(4) if people_mask >> s & 1 and s != obs.seat])
            action = native.lib.tb_sooli_offer_choose(self.env._h, self.small._h, C.byref(obs), C.byref(rng),
                                                      o.sooli_search_worlds, o.sooli_search_margin,
                                                      o.sooli_search_z, stats.ctypes.data)
        if action not in (native.ACT_SOOLI_DECLINE, native.ACT_SOOLI_ACCEPT):
            raise RuntimeError(f"sooli offer search failed ({action})")
        return action

    def play(self, obs: native.TcObs, ids, rng: C.c_uint64, o: LiteOptions, stats: np.ndarray) -> int:
        actions = (C.c_int32 * len(ids))(*ids)
        with self.lock:
            action = native.lib.tb_sooli_play_choose(C.byref(obs), actions, len(ids), C.byref(rng),
                                                     o.sooli_play_worlds, o.sooli_play_kinds, o.sooli_play_budget,
                                                     o.sooli_play_mode_rami, o.sooli_play_mode_return,
                                                     o.sooli_play_lambda, self.table, stats.ctypes.data)
        if action not in ids:
            raise RuntimeError(f"sooli play search failed ({action})")
        return action


_sooli: dict[int, _Sooli] = {}


class _Broad:
    """The process's broad-search scratch for one world count: one native environment of 13 x `worlds` game slots
    configured as the controller's early-search environment (tb_configure_early_search: play inference PIB4 T2 eps 0.5
    on the small network, sooli exchange and tricks by the heuristics, exact speed, single deal). Decisions take the
    lock."""

    def __init__(self, worlds: int):
        import threading
        self.small = shared_mlp(MODEL_SYM_SMALL)
        self.worlds = worlds
        self.env = native.Env(13 * worlds, 1, shared_equity(), single_deal=True, encoder=self.small.encoder)
        self.env.set_exact_speed(True)
        self.env.set_sooli(0, False, True, 0.0)
        native.set_belief(self.env, self.small, mult=4, temperature=2.0, eps=0.5, all_seats=True)
        self.lock = threading.Lock()

    def choose(self, rollout: native.Mlp, obs: native.TcObs, ids, ref: int, o: LiteOptions, people_mask: int,
               stats: np.ndarray) -> int:
        p = np.array([o.broad_worlds, o.broad_k, o.broad_floor, o.broad_dd_left, o.broad_stage1, o.broad_race_c,
                      o.broad_race_switch, 0, 0], dtype=np.float64)
        actions = (C.c_int32 * len(ids))(*ids)
        with self.lock:
            action = native.lib.tb_broad_choose(self.env._h, rollout._h, C.byref(obs), actions, len(ids), ref,
                                                p.ctypes.data, len(p), people_mask, stats.ctypes.data)
        if action not in ids:
            raise RuntimeError(f"broad search failed ({action})")
        return action


_broad: dict[int, _Broad] = {}


def shared_broad(worlds: int) -> _Broad:
    """One broad-search scratch per process and world count (built on first use)."""
    scratch = _broad.get(worlds)
    if scratch is None:
        scratch = _broad[worlds] = _Broad(worlds)
    return scratch


def broad_applies(obs: native.TcObs, o: LiteOptions) -> bool:
    """Ordinary card play in tricks broad_first_trick..broad_last_trick (1-based)."""
    return (obs.phase == native.PH_PLAY and obs.soolaaja < 0
            and o.broad_first_trick - 1 <= obs.n_played // 4 <= o.broad_last_trick - 1)


def shared_sooli(worlds: int) -> _Sooli:
    """One sooli-search scratch per process and offer world count (built on first use)."""
    scratch = _sooli.get(worlds)
    if scratch is None:
        scratch = _sooli[worlds] = _Sooli(worlds)
    return scratch


def shared_look() -> _Look:
    """One look-ahead scratch per process (built on first use)."""
    global _look
    if _look is None:
        _look = _Look()
    return _look


def look_applies(obs: native.TcObs) -> bool:
    """Ordinary card play at tricks 10-13 (LiteOptions.look's window)."""
    return obs.phase == native.PH_PLAY and obs.soolaaja < 0 and 9 <= obs.n_played // 4 < 13


class LiteAgent:
    handles_sooli = True

    def __init__(self, seat: int, mlp: native.Mlp | None = None, rng: int | None = None,
                 options: LiteOptions | None = None, net_rng: tuple[int, int] | None = None,
                 model: Path | str | None = None, sym_stats: bool = False):
        """`model`: a network file (e.g. MODEL_V4), loaded once through shared_mlp; None keeps MODEL.
        `sym_stats`: count SymK's changed greedy choices (an extra plain forward; no cursor is touched)."""
        if mlp is not None and model is not None:
            raise ValueError("pass either mlp or model, not both")
        self.seat = seat
        self.mlp = mlp or (shared_mlp() if model is None else shared_mlp(model))
        self.rng = C.c_uint64(initial_cursor(seat) if rng is None else rng)
        self._feat = np.zeros((1, native.feature_dim(self.mlp.encoder)), dtype=np.uint8)
        self.options = options or LiteOptions()
        gate, belief = initial_net_cursors(seat) if net_rng is None else net_rng
        self.gate_rng, self.belief_rng = C.c_uint64(gate), C.c_uint64(belief)
        self.look_rng = C.c_uint64(initial_look_cursor(seat))
        if self.options.net:
            self._equity = shared_equity()
        if self.options.look:
            self._look = shared_look()
        if self.options.sym not in (0, 1):
            self._sym = suitsym.SymViews(self.options.sym, self.mlp.encoder)
            if self.options.look and not hasattr(native.lib, "tb_look_choose_q"):
                raise RuntimeError("LiteOptions.sym with look needs a native library with tb_look_choose_q")
        self._sym_q = None
        o = self.options
        if o.sooli_search_worlds or o.sooli_play_worlds:
            if not hasattr(native.lib, "tb_sooli_offer_choose"):
                raise RuntimeError("LiteOptions sooli searches need a native library with tb_sooli_offer_choose")
            if o.sooli_search_worlds and (o.sooli_need or o.sooli_need_ahead or o.sooli_need_behind):
                raise ValueError("sooli_search_worlds and sooli_need exclude each other")
            if o.sooli_search_worlds == 1 or o.sooli_search_worlds < 0 or o.sooli_play_worlds < 0:
                raise ValueError("invalid sooli search worlds")
            self._sooli = shared_sooli(o.sooli_search_worlds)
        # native counters of the sooli searches (instrumentation; no decision depends on them)
        self.sooli_search_stats = np.zeros(6, dtype=np.float64)
        self.sooli_play_stats = np.zeros(9, dtype=np.float64)
        # native counters of the broad search (12 doubles as tb_early_search_stats; instrumentation only)
        self.broad_stats = np.zeros(12, dtype=np.float64)
        if o.broad_worlds:
            if not hasattr(native.lib, "tb_broad_choose"):
                raise RuntimeError("LiteOptions.broad_worlds needs a native library with tb_broad_choose")
            if o.broad_worlds < 2 or o.broad_rollout not in ("small", "own"):
                raise ValueError("invalid broad search options")
            self._broad = shared_broad(o.broad_worlds)
        # SymK root decisions and changed greedy choices (instrumentation only)
        self.sym_stats = {"decisions": 0, "changed": 0} if sym_stats else None
        self.human_mask = 0  # seats played by people (bit s = seat s); set by the host

    def set_human_seats(self, seats) -> None:
        """The seats currently played by people (only human_aware options use it)."""
        self.human_mask = sum(1 << s for s in seats if s != self.seat)

    def _sooli_need(self, obs: native.TcObs) -> int:
        o = self.options
        ours, theirs = obs.score[obs.seat & 1], obs.score[(obs.seat & 1) ^ 1]
        if ours > theirs and o.sooli_need_ahead:
            return o.sooli_need_ahead
        if theirs > ours and o.sooli_need_behind:
            return o.sooli_need_behind
        return o.sooli_need

    def greedy_action(self, obs: native.TcObs, ids) -> int:
        """The network's action: the first maximum of its Q over the legal network ids. With
        LiteOptions.sym (K > 1) the Q is SymK's average, kept for the look-ahead's ranking."""
        native.encode(obs, self._feat[0], self.mlp.encoder)
        if self.options.sym in (0, 1):
            q = self.mlp.forward(self._feat)[0]
            return max(ids, key=lambda a: (q[a], -a))  # first maximum, as an argmax over the mask
        q = self._sym_q = self._sym.averaged(self.mlp, self._feat[0])
        action = max(ids, key=lambda a: (q[a], -a))
        if self.sym_stats is not None:  # instrumentation: the plain network's choice (no cursor is touched)
            plain = self.mlp.forward(self._feat)[0]
            self.sym_stats["decisions"] += 1
            self.sym_stats["changed"] += int(max(ids, key=lambda a: (plain[a], -a)) != action)
        return action

    def choose_action(self, observation):
        legal = observation.legal_actions
        if len(legal) == 1:
            return legal[0]
        obs = obs_from_player_observation(observation)
        ids = [action_id(a) for a in legal]
        if obs.phase in native.SOOLI_PHASES:
            o = self.options
            if obs.phase == native.PH_SOOLI_OFFER:
                need = self._sooli_need(obs)
                if need:
                    return legal[ids.index(native.lib.tc_sooli_offer_need(C.byref(obs), C.byref(self.rng), need))]
                if o.sooli_search_worlds:
                    people = self.human_mask if o.human_aware else 0
                    return legal[ids.index(self._sooli.offer(obs, self.rng, o, people, self.sooli_search_stats))]
            elif o.sooli_play_worlds:
                return legal[ids.index(self._sooli.play(obs, ids, self.rng, o, self.sooli_play_stats))]
            return legal[ids.index(native.sooli_policy(obs, self.rng))]
        action = self.greedy_action(obs, ids)
        o = self.options
        if o.look and look_applies(obs):
            people = self.human_mask if o.human_aware else 0
            if o.sym in (0, 1):
                look = self._look.choose(self.mlp, obs, ids, people, self.look_rng)
            else:
                look = self._look.choose_q(self._sym_q, obs, ids, people, self.look_rng)
            if look != action:
                return legal[ids.index(look)]
        if o.net and native.lib.tc_lite_net_applies(C.byref(obs), o.tricks, o.rami_tricks):
            if o.human_aware and self.human_mask:
                action = native.lib.tc_lite_net_h(self.mlp._h, self._equity.ctypes.data, C.byref(obs), action,
                                                  o.worlds, o.belief_mult, self.human_mask, o.human_t, o.human_eps,
                                                  C.byref(self.gate_rng), C.byref(self.belief_rng))
            else:
                action = native.lib.tc_lite_net(self.mlp._h, self._equity.ctypes.data, C.byref(obs), action,
                                                o.worlds, o.belief_mult, C.byref(self.gate_rng),
                                                C.byref(self.belief_rng))
        if o.broad_worlds and broad_applies(obs, o):
            people = self.human_mask if o.human_aware else 0
            rollout = self._broad.small if o.broad_rollout == "small" else self.mlp
            action = self._broad.choose(rollout, obs, ids, action, o, people, self.broad_stats)
        return legal[ids.index(action)]


def lite_agents(seats=range(4)) -> dict:
    return {s: LiteAgent(s) for s in seats}
