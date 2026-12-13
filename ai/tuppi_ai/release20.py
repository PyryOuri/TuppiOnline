"""The bots of the release of 13 December 2026 (names: the owner, 13 December 2026).

- **Heidi 2.0** (``heidi20``): Heidi 1.7 (controller mode 7 with searched sooli acceptance and sooli play)
  with the A0 actor as anchor (``models/compact_ha0``), plus the broad searches FC (tricks 1-4, exact 6-trick
  tail), E8A_t58 (tricks 5-8) and T13 (tricks 9-13), showing fix on in all three, every legal card a candidate.
  Strong and slow: the browser on the device, at most one hosted table.
- **Heidi 1.8** (``heidi18``): Heidi 2.0 without the broad searches (Heidi 1.7 + A0 anchor). The default Heidi.
- **Nelli 2.0** (``nelli20``): Nelli 1.9 (Nelli 1.8 + searched sooli acceptance at 128 worlds and searched sooli
  play at 64 worlds) on the A0 large network. Hosted: ``tuppi_ai.lite.NELLI_PROFILES["nelli20"]``; natively and
  in the browser: controller mode 8 with Sym2 and the two sooli searches on ``models/compact_ha0``
  (``nelli_controller``). The default Nelli.

The settings are those of the release candidate (TuppiAI-rc-20261213 tools/rc/settings_rc.json, sha256 ca2d470c;
tests/test_release20.py checks that they agree). Repeated-world reuse is not part of a bot's decisions (it is
exact where it is used: WASM, Mac Accelerate), so it is left at each runtime's default here.
"""
from __future__ import annotations

from .compact import HA0_DIRECTORY, CompactController

#: Heidi 1.8 / 2.0: searched sooli acceptance (worlds, margin, z) and play (worlds, kinds, budget, mode_rami,
#: mode_return, lambda), as Heidi 1.7.
HEIDI_SOOLI_SEARCH = (512, 0.02, 2.0)
HEIDI_SOOLI_PLAY = (64, 7, 20000, 25, 19, 0.3)
#: Heidi 2.0's broad searches (CompactController.set_early_search / 8 / 13 keyword arguments).
HEIDI20_EARLY = {
    "early_search": dict(worlds=1024, k=0.5, floor=0.001, dd_left=6, stage1=256, race_c=0.0, race_switch=2.0,
                         candidates=0, showing_fix=1),
    "early_search8": dict(worlds=1024, k=0.5, floor=0.0005, dd_left=0, stage1=256, race_c=0.0, race_switch=0.0,
                          candidates=0, showing_fix=1),
    "early_search13": dict(worlds=1024, k=0.5, floor=0.0, dd_left=0, stage1=256, race_c=0.0, race_switch=0.0,
                           candidates=0, showing_fix=1),
}
HEIDI_PROFILES = ("heidi18", "heidi20")
HEIDI_DIRECTORY = HA0_DIRECTORY
HEIDI_MODE = 7
#: Nelli 2.0 natively (mode 8, Sym2): the hosted lite bot's sooli settings (LiteOptions defaults with
#: sooli_search_worlds 128 and sooli_play_worlds 64).
NELLI20_SOOLI_SEARCH = (128, 0.02, 2.0)
NELLI20_SOOLI_PLAY = (64, 7, 20000, 25, 19, 0.3)
NELLI_DIRECTORY = HA0_DIRECTORY


def configure_heidi(controller: CompactController, profile: str) -> CompactController:
    """Apply Heidi 1.8's or 2.0's settings to a mode-7 controller of models/compact_ha0. Every setting is
    applied (Heidi 1.8 turns the broad searches off), so one controller can serve either bot."""
    if profile not in HEIDI_PROFILES:
        raise ValueError(f"unknown Heidi profile {profile!r}")
    if controller.mode != HEIDI_MODE:
        raise RuntimeError("Heidi 1.8 / 2.0 need a mode-7 controller")
    controller.set_sooli_search(*HEIDI_SOOLI_SEARCH)
    controller.set_sooli_play(*HEIDI_SOOLI_PLAY)
    for key, setter in (("early_search", controller.set_early_search),
                        ("early_search8", controller.set_early_search8),
                        ("early_search13", controller.set_early_search13)):
        if profile == "heidi20":
            setter(**HEIDI20_EARLY[key])
        elif getattr(controller, key) is not None:
            setter(0)
    return controller


def heidi_controller(profile: str, directory=None) -> CompactController:
    """A native Heidi 1.8 / 2.0 (one controller per process: the native state is global)."""
    return configure_heidi(CompactController(HEIDI_DIRECTORY if directory is None else directory, mode=HEIDI_MODE),
                           profile)


def configure_nelli(controller: CompactController) -> CompactController:
    """Nelli 2.0's sooli searches on a mode-8 Sym2 controller of models/compact_ha0."""
    if controller.mode != 8 or controller.sym != 2:
        raise RuntimeError("Nelli 2.0 needs a mode-8 controller with sym 2")
    controller.set_sooli_search(*NELLI20_SOOLI_SEARCH)
    controller.set_sooli_play(*NELLI20_SOOLI_PLAY)
    return controller


def nelli_controller(directory=None) -> CompactController:
    """Nelli 2.0 as the browser runs it (mode 8, Sym2, sooli searches) natively."""
    return configure_nelli(CompactController(NELLI_DIRECTORY if directory is None else directory, mode=8, sym=2))
