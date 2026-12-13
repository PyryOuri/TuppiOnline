"""Hosted bots. Only trusted server observations enter them.

TUPPI_HOSTED_BOT_LEVEL selects the bot:

- ``full``: the W1024 search bot in a bounded, spawned process. Four reusable
  native controllers are kept in that process. Each room owns its per-seat RNG
  cursor, restored before every decision, so controllers are never shared
  logically between rooms and a process restart can repeat a decision.
- ``lite``: the VRPO3 policy without search (tuppi_ai.lite), in the server
  process and without PyTorch. Each room's agents own their sooli cursor;
  the network is shared and immutable. About 1/11,000 of the full bot's CPU
  (audit_deliverables/tuppi_lite_bot_20261014).

TUPPI_HOSTED_LITE_OPTIONS (lite only) selects the lite bot's options:
``off`` (the default); ``c1``, the face-up safety net with play inference
(tuppi_ai.lite.C1, the research candidate); ``c1h``, c1 reading the moves of
seats played by people more loosely (tuppi_ai.lite.C1H; the runner names
those seats before each decision); or ``d1``, c1 plus sooli at 2 of 8
(audit_deliverables/tuppi_faceup_improvements_20261020). c1, c1h and d1 add
two cursors to each agent's checkpoint (schema lite.v2); off keeps the v1
checkpoint. Every setting restores both schemas.

Per-room profiles (match_runner.py) choose a lite network and a search mode:
``HostedLiteAgent(seat, options="c1h", model="v4")`` is Nelli 1.1 (the C1H
bot on tuppi_ai.lite.MODEL_V4; ``model="sym"`` is Nelli 1.5, the C1H bot on
tuppi_ai.lite.MODEL_SYM; ``model="v3"``, the default, is Nelli 1.0 and
TuppiAI). The checkpoint does not name the network: the room's profile key
does. ``HostedHeidiAgent(seat, mode=2)`` is Heidi 1.1, ``mode=4`` Heidi 1.2 and
``mode=5`` Heidi 1.5 (the look-ahead around vrpo4sym_v1, 64 worlds, PIB4, read
from models/compact_sym). The one spawned compact worker serves all three: each
decision names its mode (CompactController.choose(..., mode=)); a controller
serves the modes of its directory, so the worker replaces its controller when a
decision needs the other directory (modes 2/4 or 5). TUPPI_HOSTED_HEIDI10=1
enables the search profiles (docs/HEIDI12_SERVER.md, docs/HEIDI15_SERVER.md).
``mode=7`` is Heidi 1.6 (RC2c: mode 5 plus a complete late-trick shortlist and a
256-world re-check, models/compact_sym), served by the same worker and slot.

``HostedLiteAgent(seat, options="c1h_look", model="sym")`` is Nelli 1.6 (RC1 v2:
Nelli 1.5's C1H bot plus the 64-world endgame look-ahead in tricks 10-13,
tuppi_ai.lite.C1H_LOOK), in this process like every lite bot, with the
process-wide showing fix off as for hosted Nelli 1.5 (owner, 30 November 2026;
the browser's controller mode 8 has it on). Its checkpoint (lite.v3) adds the
look-ahead cursor (docs/HEIDI16_SERVER.md).

``HostedLiteAgent(seat, options="c1h_look", model="p4")`` is Nelli 1.7 (owner, 1 December
2026): Nelli 1.6 with the large network P4 (tuppi_ai.lite.MODEL_P4) instead of vrpo4sym_v1,
the same look-ahead, cursors and lite.v3 checkpoint; the room's profile key names the network
(docs/NELLI17_SERVER.md).

``HostedLiteAgent(seat, options="c1h_look_sym2", model="p4")`` is Nelli 1.8 (owner's go, 8 December
2026; working name): Nelli 1.7 plus root-only Sym2 (tuppi_ai.lite.C1H_LOOK_SYM2 on MODEL_P4), the same
network, cursors and lite.v3 checkpoint, whose "options" field names c1h_look_sym2 (docs/NELLI18_SERVER.md).

Release of 13 December 2026 (docs/REL20_SERVER.md):

- ``HostedLiteAgent(seat, options="c1h_look_sym2_sooli128", model="a0")`` is Nelli 2.0: Nelli 1.8 plus searched
  sooli acceptance (128 worlds) and searched sooli play (64 worlds) on the A0 network
  (``tuppi_ai.lite.LiteAgent(C1H_LOOK_SYM2_SOOLI128, MODEL_A0)`` = ``tuppi_ai.lite.NELLI_PROFILES["nelli20"]``), in
  this process on the one lite thread with the showing fix off. The sooli searches draw from the agent's ``rng``
  cursor, so the lite.v3 checkpoint (four cursors, ``"options": "c1h_look_sym2_sooli128"``) is complete.
- ``HostedHeidiAgent(seat, mode=7, profile="heidi18")`` is Heidi 1.8 and ``profile="heidi20"`` Heidi 2.0
  (``tuppi_ai.release20``): controller mode 7 on models/compact_ha0 configured by
  ``tuppi_ai.release20.configure_heidi``. Heidi 1.8, the default Heidi, runs in the main compact worker (started
  on it by warm()) and shares its one-table slot with the older search profiles; the worker keys its controller
  by directory (compact, compact_sym, compact_ha0) and on compact_ha0 re-applies ``configure_heidi`` only when the
  requested profile differs from the last one applied. Heidi 2.0 runs in a second spawned worker of its own
  (heidi20_pool: started lazily by its first decision, which checks the worker's networks and profile; stopped by
  hosted.HostedBoundary when no unfinished Heidi 2.0 table remains) with its own one-table slot, so it never
  blocks Heidi 1.8; its decisions time out after HEIDI_PROFILE_TIMEOUTS["heidi20"] (600 s) instead of 90 s.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import copy
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
import threading
import resource
import sys
import time

LEVELS = ("lite", "full")
LITE_OPTIONS = ("off", "c1", "c1h", "d1")
#: Options a room's profile may choose besides LITE_OPTIONS (not a server-wide
#: setting): "c1h_look" is Nelli 1.6 (tuppi_ai.lite.C1H_LOOK, model "sym") and Nelli 1.7
#: (model "p4"); "c1h_look_sym2" is Nelli 1.8 (tuppi_ai.lite.C1H_LOOK_SYM2, model "p4" only);
#: "c1h_look_sym2_sooli128" is Nelli 2.0 (tuppi_ai.lite.C1H_LOOK_SYM2_SOOLI128, model "a0" only).
ROOM_LITE_OPTIONS = LITE_OPTIONS + ("c1h_look", "c1h_look_sym2", "c1h_look_sym2_sooli128")
#: The look-ahead options (checkpoint lite.v3).
LOOK_OPTIONS = ("c1h_look", "c1h_look_sym2", "c1h_look_sym2_sooli128")
#: Lite networks: "v3" is tuppi_ai.lite.MODEL (VRPO3), "v4" tuppi_ai.lite.MODEL_V4, "sym"
#: tuppi_ai.lite.MODEL_SYM (vrpo4sym_v1), "p4" tuppi_ai.lite.MODEL_P4 (Nelli 1.7 and 1.8 only),
#: "a0" tuppi_ai.lite.MODEL_A0 (Nelli 2.0 only).
LITE_MODELS = ("v3", "v4", "sym", "p4", "a0")
#: The options each of the large networks serves exclusively, and the reverse.
P4_OPTIONS = ("c1h_look", "c1h_look_sym2")
A0_OPTIONS = ("c1h_look_sym2_sooli128",)
#: Nelli 2.0's sooli-acceptance world count (tuppi_ai.lite.shared_sooli scratch built at startup).
NELLI20_SOOLI_WORLDS = 128
#: The networks of the look-ahead options "c1h_look": Nelli 1.6 and Nelli 1.7.
LOOK_MODELS = ("sym", "p4")
#: Compact controller mode -> (checkpoint schema, display name). Mode 2 is
#: Heidi 1.1 (anchor and likelihood VRPO3), mode 4 Heidi 1.2 (the VRPO4
#: network as anchor only), mode 5 Heidi 1.5 (the look-ahead, models/compact_sym).
HEIDI_MODES = {2: ("tuppi.hosted.controller.heidi10.v1", "Heidi 1.1"),
               4: ("tuppi.hosted.controller.heidi12.v1", "Heidi 1.2"),
               5: ("tuppi.hosted.controller.heidi15.v1", "Heidi 1.5"),
               7: ("tuppi.hosted.controller.heidi16.v1", "Heidi 1.6")}
#: The (worlds, play-inference candidates) each mode's checkpoint records.
HEIDI_BUDGETS = {2: (1024, 8), 4: (1024, 8), 5: (64, 4), 7: (64, 4)}
#: The compact controller modes of models/compact_sym (Heidi 1.5 and 1.6).
SYM_SEARCH_MODES = (5, 7)
#: Heidi profiles of tuppi_ai.release20 (mode 7 on models/compact_ha0): profile -> (checkpoint schema, display
#: name). Each has its own schema, so a saved table never changes bot.
HEIDI_PROFILES = {"heidi18": ("tuppi.hosted.controller.heidi18.v1", "Heidi 1.8"),
                  "heidi20": ("tuppi.hosted.controller.heidi20.v1", "Heidi 2.0")}
#: (worlds, play-inference candidates) a Heidi 1.8 / 2.0 checkpoint records.
HEIDI_PROFILE_BUDGET = (64, 4)
#: Per-decision worker timeout (seconds) by profile; every other search profile keeps HostedHeidiAgent._timeout
#: (90 s). Heidi 2.0's broad searches cost about 6-11 native Mac CPU-seconds per deal for four seats, about 25x that
#: at 0.5 CPU hosted.
HEIDI_PROFILE_TIMEOUTS = {"heidi18": 90, "heidi20": 600}
#: The profile the main worker starts on (the default Heidi).
HEIDI_START_PROFILE = "heidi18"
#: The profiles served by the second, lazily started worker (heidi20_pool) instead of the main one.
HEIDI_OWN_WORKER_PROFILES = ("heidi20",)
_pool: ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()
_agents = None
HEIDI_PROFILE = "tuppi_ai_heidi10_pib8_v1"
_heidi_pool: ProcessPoolExecutor | None = None
_heidi_pool_lock = threading.Lock()
_heidi_controller = None
_dan_pool: ProcessPoolExecutor | None = None
_dan_pool_lock = threading.Lock()
#: Heidi 2.0's worker (lazily started, stopped when no Heidi 2.0 table is unfinished).
_heidi20_pool: ProcessPoolExecutor | None = None
_heidi20_pool_lock = threading.Lock()
#: Inside a compact worker process: "main" or "heidi20" (None in the server process).
_worker_role: str | None = None
#: The native solvers keep per-thread caches: the face-up (double-dummy) solver's
#: transposition table and move lists (tuppi_dd_wr.c: 2**table_bits buckets of 128
#: bytes, 2**20 by default, about 150 MB once touched), the sooli solver's and the
#: sampler's. asyncio.to_thread spreads tables' decisions over the default
#: executor's threads, so every thread that ran a C1H safety net or Nelli 1.6
#: look-ahead kept its own copy: about 150 MB per thread after a match, 199 ->
#: ~800 MB with four concurrent Nelli tables (audit_deliverables/
#: tuppi_heidi16_release_20261130/memory). Every in-process lite decision
#: therefore runs on one dedicated thread, and that process uses 2**16 buckets
#: (about 9 MB). The caches only store exact bounds (and the sooli solver's
#: budgeted first pass falls back to a full solve), so the values, actions and
#: cursors are those of any table size and any thread; only the node count changes.
LITE_DD_TABLE_BITS = 16
#: Lite networks loaded on first use, not at startup (only saved rooms use them; see warm()).
LAZY_LITE_MODELS = ("v4", "sym", "p4")
_lite_build_lock = threading.Lock()
_lite_executor: ThreadPoolExecutor | None = None
_lite_executor_lock = threading.Lock()
_lite_thread_ident: int | None = None


def _initialise_lite_thread() -> None:
    global _lite_thread_ident
    from tuppi_ai import native
    native.lib.tc_dd_wr_set_table_bits(LITE_DD_TABLE_BITS)
    _lite_thread_ident = threading.get_ident()


def lite_call(function, *args):
    """Run an in-process lite decision on the one lite thread (see LITE_DD_TABLE_BITS)."""
    global _lite_executor
    if threading.get_ident() == _lite_thread_ident:
        return function(*args)
    with _lite_executor_lock:
        if _lite_executor is None:
            _lite_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tuppi-lite",
                                                initializer=_initialise_lite_thread)
        executor = _lite_executor
    return executor.submit(function, *args).result()


def dan_enabled() -> bool:
    value = os.environ.get("TUPPI_HOSTED_DAN11", "0")
    if value not in ("0", "1"):
        raise ValueError("TUPPI_HOSTED_DAN11 must be 0 or 1")
    return value == "1" and level() == "lite"


def _initialise_dan() -> None:
    from tuppi_ai import native
    native.set_parallel(False)


def _warm_dan():
    from tuppi_ai.dan import DanAgent
    if "torch" in sys.modules:
        raise RuntimeError("Dan worker must not import PyTorch")
    agent = DanAgent(0)
    try:
        return agent.profile
    finally:
        agent.close()


def dan_pool() -> ProcessPoolExecutor:
    global _dan_pool
    with _dan_pool_lock:
        if _dan_pool is None:
            _dan_pool = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context("spawn"), initializer=_initialise_dan)
        return _dan_pool


def _stop_dan_pool(expected=None) -> None:
    global _dan_pool
    with _dan_pool_lock:
        current = _dan_pool
        if current is None or (expected is not None and current is not expected):
            return
        _dan_pool = None
        if hasattr(current, "terminate_workers"):
            current.terminate_workers()
        else:
            processes = list((current._processes or {}).values())
            for process in processes:
                process.terminate()
            current.shutdown(wait=False, cancel_futures=True)
            for process in processes:
                process.join(timeout=2)


def _dan_decision(observation, checkpoint):
    from tuppi_ai.dan import DanAgent
    started, cpu = time.perf_counter(), time.process_time()
    agent = DanAgent(observation.observing_seat) if checkpoint is None else DanAgent.from_checkpoint(checkpoint)
    try:
        decision = agent.propose_action(observation)
        agent.commit_action(decision)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return decision.action, agent.checkpoint(), {
            "decision_seconds": time.perf_counter() - started,
            "decision_cpu_seconds": time.process_time() - cpu,
            "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}
    finally:
        agent.close()


def _current_dan_controller(controller):
    """Rebind a Dan 1.1 checkpoint saved by an earlier build to this one.

    Room records replay engine actions, not bot decisions, so a saved room only
    needs the controller's cursors and remaining allowance. A different native
    binary, guard source or RAMI margin (14.0 before 27 October 2026) must not
    stop the server from loading its rooms; any other configuration still fails.
    """
    from tuppi_ai.dan import CHECKPOINT_SCHEMA, DanAgent
    if (type(controller) is not dict or controller.get("schema") != CHECKPOINT_SCHEMA
            or type(controller.get("seat")) is not int or controller["seat"] not in range(4)
            or type(controller.get("config")) is not dict):
        return controller
    current = DanAgent(controller["seat"])
    try:
        if controller.get("profile") == current.profile and controller.get("runtime") == current.runtime:
            return controller
        config = asdict(current.config)
        if {k: v for k, v in controller["config"].items() if k != "rami_margin"} != \
                {k: v for k, v in config.items() if k != "rami_margin"}:
            return controller
        return {**controller, "config": config, "profile": current.profile, "runtime": current.runtime}
    finally:
        current.close()


def heidi_enabled() -> bool:
    value = os.environ.get("TUPPI_HOSTED_HEIDI10", "0")
    if value not in ("0", "1"):
        raise ValueError("TUPPI_HOSTED_HEIDI10 must be 0 or 1")
    return value == "1" and level() == "lite"


def heidi20_enabled() -> bool:
    """Hosted Heidi 2.0 (TUPPI_HOSTED_HEIDI20=1; off by default). Its own worker (about 140 MiB) does not fit beside
    the server, the main Heidi worker and the Dan worker at 0.5 CPU / 512 MiB (the release's service fixture thrashed
    within seconds; audit_deliverables/tuppi_rel20_release_20261213/RELEASE.md), so the 512 MiB plan offers Heidi 2.0
    in the browser only. The code path stays qualified (the image's qualify_hosted_compact --profile heidi20)."""
    value = os.environ.get("TUPPI_HOSTED_HEIDI20", "0")
    if value not in ("0", "1"):
        raise ValueError("TUPPI_HOSTED_HEIDI20 must be 0 or 1")
    return value == "1" and heidi_enabled()


@lru_cache(maxsize=1)
def heidi_identity() -> str:
    from tuppi_ai.compact import model_identity
    return model_identity()["sha256"]


@lru_cache(maxsize=1)
def heidi15_identity() -> str:
    """The sha256 of models/compact_sym/models.json (Heidi 1.5's networks)."""
    from tuppi_ai.compact import SYM_DIRECTORY, SYM_NETWORKS, model_identity
    return model_identity(SYM_DIRECTORY, SYM_NETWORKS)["sha256"]


@lru_cache(maxsize=1)
def heidi_a0_identity() -> str:
    """The sha256 of models/compact_ha0/models.json (Heidi 1.8's and 2.0's networks); computing it verifies every
    file's hash."""
    from tuppi_ai.compact import HA0_DIRECTORY, HA0_NETWORKS, model_identity
    return model_identity(HA0_DIRECTORY, HA0_NETWORKS)["sha256"]


def search_identity(mode: int, profile: str | None = None) -> str:
    """The compact manifest a search profile's checkpoints name: models/compact_ha0 for
    the Heidi 1.8 / 2.0 profiles, models/compact_sym for modes 5 and 7 (Heidi 1.5/1.6),
    models/compact otherwise."""
    if profile is not None:
        if profile not in HEIDI_PROFILES:
            raise ValueError("unknown hosted Heidi profile")
        return heidi_a0_identity()
    return heidi15_identity() if mode in SYM_SEARCH_MODES else heidi_identity()


@lru_cache(maxsize=1)
def heidi11_previous_identity() -> str:
    """The identity a Heidi 1.1 checkpoint saved by the previous release names.

    That release's compact manifest listed only the rollout (role 0) and
    anchor (role 1) networks, and checkpoints name the manifest's sha256.
    This release adds the Heidi 1.2 network (role 2), which changes
    heidi_identity(). Without it, the manifest written as the export tools
    write it (two-space JSON and a newline) has the previous sha256 exactly
    when every file Heidi 1.1 uses and the controller settings are unchanged,
    so those saved tables restore and play on (mode 2 is bit-identical).
    """
    from tuppi_ai.compact import model_identity
    manifest = model_identity()["manifest"]
    previous = {**manifest, "models": [r for r in manifest["models"] if r.get("role") != 2]}
    return hashlib.sha256((json.dumps(previous, indent=2) + "\n").encode()).hexdigest()


def _initialise_heidi() -> None:
    """Start with Heidi 1.8's controller (models/compact_ha0), the one new rooms use."""
    global _worker_role
    _worker_role = "main"
    _heidi_controller_for(7, HEIDI_START_PROFILE)


def _initialise_heidi20() -> None:
    """Heidi 2.0's own worker: one controller, models/compact_ha0 with Heidi 2.0's settings."""
    global _worker_role
    _worker_role = "heidi20"
    _heidi_controller_for(7, "heidi20")


def _heidi_directory(mode: int, profile: str | None) -> str:
    if profile is not None:
        if profile not in HEIDI_PROFILES or mode != 7:
            raise ValueError("unknown hosted Heidi profile")
        return "compact_ha0"
    return "compact_sym" if mode in SYM_SEARCH_MODES else "compact"


def _heidi_controller_for(mode: int, profile: str | None = None):
    """This worker's controller for ``mode`` (and a tuppi_ai.release20 ``profile``).
    The native controller is one per process, keyed by its directory: a decision
    for another directory (compact: modes 2/4; compact_sym: 5/7; compact_ha0:
    Heidi 1.8/2.0) closes the current controller (tb_dispose clears every search
    setting) and loads that directory's networks. On compact_ha0 the profile's
    settings are re-applied only when they differ from the last profile applied
    (configure_heidi sets every setting, and no decision depends on an earlier one's
    settings: the early searches seed from the observation, the sooli searches from
    copies of the seat cursor)."""
    global _heidi_controller
    directory = _heidi_directory(mode, profile)
    current = _heidi_controller
    if (current is None or mode not in getattr(current, "modes", (mode,))
            or getattr(current, "hosted_directory", directory) != directory):
        import tuppi_ai.compact as compact
        if current is not None:
            _heidi_controller = None
            current.close()
        if directory == "compact_ha0":
            current = compact.CompactController(compact.HA0_DIRECTORY, mode=mode)
        else:
            current = compact.CompactController(mode=mode)
        current.hosted_directory, current.hosted_profile = directory, None
        _heidi_controller = current
    if profile is not None and getattr(current, "hosted_profile", None) != profile:
        from tuppi_ai.release20 import configure_heidi
        current.hosted_profile = None
        configure_heidi(current, profile)
        current.hosted_profile = profile
    return current


def _terminate_pool(pool) -> None:
    """Stop one of our own process pools, including a search still running in it."""
    if hasattr(pool, "terminate_workers"):
        pool.terminate_workers()
    else:  # Python <3.14 development hosts; these are our own child processes.
        processes = list((pool._processes or {}).values())
        for process in processes:
            process.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            process.join(timeout=2)


def heidi20_pool() -> ProcessPoolExecutor:
    """Heidi 2.0's worker, started on first use: its start is checked (the compact_ha0 manifest and Heidi 2.0's
    settings applied) before any decision is sent; a mismatch stops it and fails the decision."""
    global _heidi20_pool
    with _heidi20_pool_lock:
        if _heidi20_pool is None:
            pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_initialise_heidi20)
            try:
                answer = pool.submit(_warm_heidi20).result(timeout=90)
                if answer != (heidi_a0_identity(), "heidi20"):
                    raise RuntimeError("compact Heidi 2.0 model identity mismatch")
            except BaseException:
                _terminate_pool(pool)
                raise
            _heidi20_pool = pool
        return _heidi20_pool


def heidi20_running() -> bool:
    return _heidi20_pool is not None


def _stop_heidi20_pool(expected=None) -> bool:
    """Stop Heidi 2.0's worker (only ``expected`` if given); the next Heidi 2.0 decision starts a new one."""
    global _heidi20_pool
    with _heidi20_pool_lock:
        current = _heidi20_pool
        if current is None or (expected is not None and current is not expected):
            return False
        _heidi20_pool = None
    _terminate_pool(current)
    return True


def heidi_pool() -> ProcessPoolExecutor:
    global _heidi_pool
    with _heidi_pool_lock:
        if _heidi_pool is None:
            _heidi_pool = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context("spawn"), initializer=_initialise_heidi)
        return _heidi_pool


def _stop_heidi_pool(expected=None) -> None:
    """Stop only our compact worker, including a search that exceeded its deadline."""
    global _heidi_pool
    with _heidi_pool_lock:
        current = _heidi_pool
        if current is None or (expected is not None and current is not expected):
            return
        _heidi_pool = None
        _terminate_pool(current)


def _warm_heidi() -> tuple[str, str | None]:
    """The worker's controller after start: (its manifest sha256, the profile applied)."""
    if 'torch' in sys.modules:
        raise RuntimeError('compact Heidi worker must not import PyTorch')
    controller = _heidi_controller_for(7, HEIDI_START_PROFILE)
    return controller.model_sha256, controller.hosted_profile


def _warm_heidi20() -> tuple[str, str | None]:
    """Heidi 2.0's worker after start: (its manifest sha256, the profile applied)."""
    if 'torch' in sys.modules:
        raise RuntimeError('compact Heidi worker must not import PyTorch')
    controller = _heidi_controller_for(7, "heidi20")
    return controller.model_sha256, controller.hosted_profile


def _heidi_decision(observation, context, people, mode=2, profile=None):
    started, cpu = time.perf_counter(), time.process_time()
    # Heidi 2.0 runs only in its own worker, and that worker serves only Heidi 2.0.
    if _worker_role is not None and (_worker_role == "heidi20") != (profile in HEIDI_OWN_WORKER_PROFILES):
        raise RuntimeError("hosted Heidi request sent to the wrong worker")
    # The worker serves every search profile: always name the mode (and the Heidi 1.8 / 2.0 profile).
    action, cursor, _ = _heidi_controller_for(mode, profile).choose(observation, context, people, mode=mode)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return action, cursor, {"decision_seconds": time.perf_counter() - started,
        "decision_cpu_seconds": time.process_time() - cpu,
        "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}


def _initialise() -> None:
    global _agents
    import torch
    torch.set_num_threads(1)
    from tuppi_ai.best import best_agents
    _agents = best_agents(worlds=1024)


def _decision(observation, rng_state):
    started = time.perf_counter()
    agent = _agents[observation.observing_seat]
    agent.searcher.rng.value = (
        (2 * observation.observing_seat) * 2654435761 + 1
        if rng_state is None else rng_state
    )
    action = agent.choose_action(observation)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return action, agent.searcher.rng.value, {"decision_seconds": time.perf_counter()-started,
        "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}


def pool() -> ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context("spawn"), initializer=_initialise)
        return _pool


def _warm() -> bool:
    return _agents is not None


def level() -> str:
    value = os.environ.get("TUPPI_HOSTED_BOT_LEVEL", "full")
    if value not in LEVELS:
        raise ValueError("TUPPI_HOSTED_BOT_LEVEL must be lite or full")
    return value


def lite_options() -> str:
    value = os.environ.get("TUPPI_HOSTED_LITE_OPTIONS", "off")
    if value not in LITE_OPTIONS:
        raise ValueError("TUPPI_HOSTED_LITE_OPTIONS must be off, c1, c1h or d1")
    return value


def hosted_agents(seats, *, options: str | None = None, model: str = "v3") -> dict:
    if options is not None:
        if (level() != "lite" or options not in ROOM_LITE_OPTIONS or model not in LITE_MODELS
                or (options == "c1h_look" and model not in LOOK_MODELS)
                or (options == "c1h_look_sym2" and model != "p4")
                or (model == "p4" and options not in P4_OPTIONS)
                or ((model == "a0") != (options in A0_OPTIONS))):
            raise ValueError("unsupported hosted bot option")
        return {seat: HostedLiteAgent(seat, options=options, model=model) for seat in seats}
    if model != "v3":
        raise ValueError("unsupported hosted bot option")
    kind = HostedLiteAgent if level() == "lite" else HostedSearchAgent
    return {seat: kind(seat) for seat in seats}


def warm() -> None:
    if level() == "lite":
        from tuppi_ai.lite import MODEL_A0, shared_look, shared_mlp, shared_sooli
        # Memory (release 13 December 2026): the networks new rooms use are loaded here; those only saved
        # rooms use (vrpo4_final: Nelli 1.1; vrpo4sym_v1: Nelli 1.5/1.6; P4: Nelli 1.7/1.8; about 23 MiB each)
        # are loaded on first use by such a room (LAZY_LITE_MODELS). Every file is still verified against the
        # hosted manifest at startup (hosted.verify_bot_identity), and a lazily loaded network is the same
        # file, so decisions are unchanged.
        shared_mlp()  # TuppiAI (plain lite)
        shared_mlp(MODEL_A0)  # Nelli 2.0
        shared_look()  # Nelli 1.6's look-ahead: the small network vrpo4sym_small_v1 and its environment
        shared_sooli(NELLI20_SOOLI_WORLDS)  # Nelli 2.0's sooli searches: environment and solver table
        if heidi_enabled():
            heidi_identity()  # Heidi 1.1/1.2 rooms: a damaged models/compact manifest fails at startup
            heidi15_identity()  # Heidi 1.5/1.6 rooms: likewise models/compact_sym
            if heidi_pool().submit(_warm_heidi).result(timeout=90) != (heidi_a0_identity(), HEIDI_START_PROFILE):
                raise RuntimeError("compact Heidi model identity mismatch")
        if dan_enabled():
            dan_pool().submit(_warm_dan).result(timeout=30)
        return
    if not pool().submit(_warm).result(timeout=120):
        raise RuntimeError("hosted bot did not initialise")


def shutdown() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)
        _pool = None
    _stop_heidi_pool()
    _stop_heidi20_pool()
    _stop_dan_pool()


class HostedDanAgent:
    """One serial Dan worker; accept its proposed cursor only after engine apply."""
    handles_sooli = True
    schema = "tuppi.hosted.controller.dan11.v1"

    def __init__(self, seat: int) -> None:
        if type(seat) is not int or seat not in range(4) or not dan_enabled():
            raise ValueError("hosted Dan 1.1 is unavailable")
        self.seat = seat
        self._committed = None
        self._pending = None

    def choose_action(self, observation):
        if observation.observing_seat != self.seat:
            raise ValueError("bot observation seat mismatch")
        if self._pending is not None and self._pending[0] == observation:
            return self._pending[1]
        worker = dan_pool()
        try:
            action, checkpoint, self.last_stats = worker.submit(
                _dan_decision, observation, self._committed).result(timeout=30)
        except (TimeoutError, BrokenProcessPool):
            _stop_dan_pool(worker)
            raise
        if action not in observation.legal_actions:
            raise RuntimeError("hosted Dan returned an illegal action")
        self._pending = (observation, action, checkpoint)
        return action

    def commit_accepted_action(self, action):
        if self._pending is not None and action == self._pending[1]:
            self._committed = self._pending[2]
        self._pending = None

    def checkpoint(self):
        return {"schema": self.schema, "seat": self.seat, "controller": copy.deepcopy(self._committed)}

    def restore(self, record):
        if (type(record) is not dict or set(record) != {"schema", "seat", "controller"}
                or record["schema"] != self.schema or type(record["seat"]) is not int or record["seat"] != self.seat):
            raise ValueError("invalid hosted Dan checkpoint")
        controller = record["controller"]
        if controller is not None:
            from tuppi_ai.dan import DanAgent, DanConfig
            controller = _current_dan_controller(controller)
            agent = DanAgent.from_checkpoint(controller)
            try:
                if agent.seat != self.seat or asdict(agent.config) != asdict(DanConfig()):
                    raise ValueError("hosted Dan profile mismatch")
            finally:
                agent.close()
        self._committed, self._pending = copy.deepcopy(controller), None


class HostedHeidiAgent:
    """The budget (worlds, PIB) is part of the saved profile; a missing worker is
    never a lite fallback.

    ``mode`` 2 is Heidi 1.1, 4 Heidi 1.2 (W1024, PIB8), 5 Heidi 1.5 and 7 Heidi
    1.6 (64 worlds, PIB4); the room's profile key chooses it and each mode has
    its own checkpoint schema, so a saved table never changes bot. ``profile``
    "heidi18" / "heidi20" (mode 7 only) is Heidi 1.8 / 2.0 (tuppi_ai.release20 on
    models/compact_ha0), each with its own schema; ``profile=None`` keeps the
    meaning of ``mode`` alone.
    """
    handles_sooli = True
    context_words = 3

    def __init__(self, seat: int, *, mode: int = 2, profile: str | None = None) -> None:
        if type(mode) is not int or mode not in HEIDI_MODES:
            raise ValueError("unsupported hosted Heidi mode")
        if profile is not None and (profile not in HEIDI_PROFILES or mode != 7):
            raise ValueError("unsupported hosted Heidi profile")
        self.mode = mode
        self.profile = profile
        self.schema, name = HEIDI_MODES[mode] if profile is None else HEIDI_PROFILES[profile]
        if profile is not None:
            self._timeout = HEIDI_PROFILE_TIMEOUTS[profile]
        if profile in HEIDI_OWN_WORKER_PROFILES:  # Heidi 2.0: its own worker; a timeout stops only that one
            self._pool, self._stop = (lambda: heidi20_pool()), (lambda worker: _stop_heidi20_pool(worker))
        if level() != "lite" or type(seat) is not int or seat not in range(4):
            raise ValueError(f"hosted {name} is unavailable")
        self.seat = seat
        rng = (2 * seat) * 2654435761 + 1
        self.context = [rng & 0xffffffff, rng >> 32, 0]
        self.people = frozenset()

    def set_human_seats(self, seats) -> None:
        seats = frozenset(seats)
        if any(type(s) is not int or s not in range(4) for s in seats):
            raise ValueError("invalid human seats")
        self.people = seats

    def choose_action(self, observation):
        if observation.observing_seat != self.seat:
            raise ValueError("bot observation seat mismatch")
        worker = self._pool()
        try:
            action, context, stats = self._submit(worker, observation).result(timeout=self._timeout)
        except (TimeoutError, BrokenProcessPool):
            self._stop(worker)
            raise
        if action not in observation.legal_actions:
            raise RuntimeError("hosted Heidi returned an illegal action")
        self.context, self.last_stats = context, stats
        return action

    _timeout = 90
    _pool = staticmethod(lambda: heidi_pool())
    _stop = staticmethod(lambda worker: _stop_heidi_pool(worker))

    def _submit(self, worker, observation):
        # Mode 2 sends the same request as before (the worker's default is 2); Heidi 1.8 / 2.0 name their profile.
        request = ((observation, self.context, self.people) + ((self.mode,) if self.mode != 2 else ())
                   + ((self.profile,) if self.profile is not None else ()))
        return worker.submit(_heidi_decision, *request)

    def _budget(self):
        return HEIDI_BUDGETS[self.mode] if self.profile is None else HEIDI_PROFILE_BUDGET

    def checkpoint(self):
        worlds, inference = self._budget()
        return {"schema": self.schema, "worlds": worlds, "inference": inference,
                "models": search_identity(self.mode, self.profile), "context": list(self.context)}

    def _known_models(self, models) -> bool:
        """This worker's networks; for Heidi 1.1 also a previous release's
        manifest whose role-0/1 networks and settings are the ones here."""
        if models == search_identity(self.mode, self.profile):
            return True
        return self.mode == 2 and isinstance(models, str) and models == heidi11_previous_identity()

    def restore(self, record) -> None:
        worlds, inference = self._budget()
        if (type(record) is not dict or set(record) != {"schema", "worlds", "inference", "models", "context"}
                or record["schema"] != self.schema
                or type(record["worlds"]) is not int or record["worlds"] != worlds
                or type(record["inference"]) is not int or record["inference"] != inference
                or not self._known_models(record["models"]) or type(record["context"]) is not list
                or len(record["context"]) != self.context_words
                or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in record["context"])
                or record["context"][2] > 2):
            raise ValueError("invalid hosted Heidi checkpoint")
        self.context = list(record["context"])


class HostedSearchAgent:
    handles_sooli = True

    def __init__(self, seat: int) -> None:
        self.seat = seat
        self.rng_state: int | None = None

    def choose_action(self, observation):
        if observation.observing_seat != self.seat:
            raise ValueError("bot observation seat mismatch")
        action, cursor, self.last_stats = pool().submit(_decision, observation, self.rng_state).result(timeout=90)
        if action not in observation.legal_actions:
            raise RuntimeError("hosted bot returned an illegal action")
        self.rng_state = cursor
        return action

    def checkpoint(self):
        return {"schema": "tuppi.hosted.controller.v1", "worlds": 1024, "rng": self.rng_state}

    def restore(self, record) -> None:
        if (type(record) is not dict or set(record) != {"schema", "worlds", "rng"}
                or record["schema"] != "tuppi.hosted.controller.v1" or record["worlds"] != 1024
                or (record["rng"] is not None and (type(record["rng"]) is not int
                    or not 0 <= record["rng"] < 2**64))):
            raise ValueError("invalid hosted controller checkpoint")
        self.rng_state = record["rng"]


class HostedLiteAgent:
    """``model`` "v3" (the default) is the VRPO3 lite bot as before; "v4" the
    VRPO4 base network (tuppi_ai.lite.MODEL_V4, Nelli 1.1); "sym" the
    suit-symmetric network (tuppi_ai.lite.MODEL_SYM, Nelli 1.5). Checkpoints do
    not name the network (the room's profile key does), so all restore alike.
    ``options="c1h_look"`` is Nelli 1.6 (tuppi_ai.lite.C1H_LOOK, model "sym") or
    Nelli 1.7 (model "p4", tuppi_ai.lite.MODEL_P4; "p4" serves only the look-ahead options);
    ``options="c1h_look_sym2"`` (model "p4" only) is Nelli 1.8 (tuppi_ai.lite.C1H_LOOK_SYM2);
    ``options="c1h_look_sym2_sooli128"`` with ``model="a0"`` (each only with the other) is Nelli 2.0
    (tuppi_ai.lite.C1H_LOOK_SYM2_SOOLI128 on MODEL_A0; its sooli searches use the ``rng`` cursor).
    Their checkpoint is lite.v3, lite.v2's fields plus the look-ahead cursor, and only
    a lite.v3 record of the same options restores it (nor does lite.v3 restore any other
    lite bot)."""
    handles_sooli = True

    def __init__(self, seat: int, *, options: str | None = None, model: str = "v3") -> None:
        from tuppi_ai.lite import C1, C1H, C1H_LOOK, C1H_LOOK_SYM2, C1H_LOOK_SYM2_SOOLI128, D1, LiteAgent
        if model not in LITE_MODELS:
            raise ValueError("unsupported hosted lite model")
        if options in A0_OPTIONS and model != "a0":
            raise ValueError("Nelli 2.0 (c1h_look_sym2_sooli128) needs the a0 network")
        if model == "a0" and options not in A0_OPTIONS:
            raise ValueError("the a0 network is Nelli 2.0's (options c1h_look_sym2_sooli128) only")
        if options == "c1h_look" and model not in LOOK_MODELS:
            raise ValueError("Nelli 1.6's look-ahead needs the sym network (Nelli 1.7: p4)")
        if options == "c1h_look_sym2" and model != "p4":
            raise ValueError("Nelli 1.8 (c1h_look_sym2) needs the p4 network")
        if model == "p4" and options not in P4_OPTIONS:
            raise ValueError("the p4 network is Nelli 1.7's and 1.8's (options c1h_look, c1h_look_sym2) only")
        self.seat = seat
        self.model = model
        self.options = lite_options() if options is None else options
        chosen = {"off": None, "c1": C1, "c1h": C1H, "d1": D1, "c1h_look": C1H_LOOK,
                  "c1h_look_sym2": C1H_LOOK_SYM2, "c1h_look_sym2_sooli128": C1H_LOOK_SYM2_SOOLI128}[self.options]
        with _lite_build_lock:  # a saved room's network may load here (LAZY_LITE_MODELS): once per process
            self._agent = self._build(LiteAgent, seat, chosen, model)

    @staticmethod
    def _build(LiteAgent, seat, chosen, model):
        if model == "v3":
            return LiteAgent(seat, options=chosen)
        elif model == "v4":
            from tuppi_ai.lite import MODEL_V4
            return LiteAgent(seat, options=chosen, model=MODEL_V4)
        elif model == "sym":
            from tuppi_ai.lite import MODEL_SYM
            return LiteAgent(seat, options=chosen, model=MODEL_SYM)
        elif model == "p4":
            from tuppi_ai.lite import MODEL_P4
            return LiteAgent(seat, options=chosen, model=MODEL_P4)
        else:
            from tuppi_ai.lite import MODEL_A0
            return LiteAgent(seat, options=chosen, model=MODEL_A0)

    def set_human_seats(self, seats) -> None:
        """The seats people play now (the runner calls this before each decision; c1h reads their moves loosely)."""
        self._agent.set_human_seats(seats)

    @property
    def rng_state(self) -> int:
        return self._agent.rng.value

    @rng_state.setter
    def rng_state(self, value: int) -> None:
        self._agent.rng.value = value

    def choose_action(self, observation):
        if observation.observing_seat != self.seat:
            raise ValueError("bot observation seat mismatch")
        started = time.perf_counter()
        action = lite_call(self._agent.choose_action, observation)
        if action not in observation.legal_actions:
            raise RuntimeError("hosted bot returned an illegal action")
        self.last_stats = {"decision_seconds": time.perf_counter() - started}
        return action

    def checkpoint(self):
        if self.options == "off":
            return {"schema": "tuppi.hosted.controller.lite.v1", "rng": self.rng_state}
        if self.options in LOOK_OPTIONS:
            return {"schema": "tuppi.hosted.controller.lite.v3", "options": self.options, "rng": self.rng_state,
                    "gate_rng": self._agent.gate_rng.value, "belief_rng": self._agent.belief_rng.value,
                    "look_rng": self._agent.look_rng.value}
        return {"schema": "tuppi.hosted.controller.lite.v2", "options": self.options, "rng": self.rng_state,
                "gate_rng": self._agent.gate_rng.value, "belief_rng": self._agent.belief_rng.value}

    def restore(self, record) -> None:
        """A v1 record (no net cursors) leaves them at their start values."""
        cursor = lambda v: type(v) is int and 0 <= v < 2**64
        v1 = type(record) is dict and record.get("schema") == "tuppi.hosted.controller.lite.v1"
        v2 = type(record) is dict and record.get("schema") == "tuppi.hosted.controller.lite.v2"
        v3 = type(record) is dict and record.get("schema") == "tuppi.hosted.controller.lite.v3"
        look = self.options in LOOK_OPTIONS
        if not ((v1 and not look and set(record) == {"schema", "rng"} and cursor(record["rng"]))
                or (v2 and not look and set(record) == {"schema", "options", "rng", "gate_rng", "belief_rng"}
                    and record["options"] in LITE_OPTIONS and all(cursor(record[k]) for k in ("rng", "gate_rng",
                                                                                                "belief_rng")))
                or (v3 and look and set(record) == {"schema", "options", "rng", "gate_rng", "belief_rng", "look_rng"}
                    and record["options"] == self.options
                    and all(cursor(record[k]) for k in ("rng", "gate_rng", "belief_rng", "look_rng")))):
            raise ValueError("invalid hosted controller checkpoint")
        self.rng_state = record["rng"]
        if v2 or v3:
            self._agent.gate_rng.value, self._agent.belief_rng.value = record["gate_rng"], record["belief_rng"]
        if v3:
            self._agent.look_rng.value = record["look_rng"]
