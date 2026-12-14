# Browser source snapshot

The hosted AI package in `ai/` and the current browser runtime (Heidi 1.2 and Nelli 1.1,
runtime `d0ef4461...`) are both built from TuppiAI 593589d
(TuppiAI-heidi12-20261023: the Heidi 1.1 source with a third network role), with the build and
memory-glue tools of TuppiBrowser-heidi12-20261023. The hosted `ai/` therefore moves from the
release 1 hosted source (4a0d44e) to the same native controller the browser uses.

Retained runtimes keep their snapshots beside this one: Heidi 1.1 (31426bbf...) from
b30763c (TuppiAI-heidi11-20261023), Heidi 1.0 PIB8 (4341014e...) from c44dfbe
(TuppiAI-heidi-speed-20261022). These files preserve the workspace paths used in each
runtime's build manifest.

SOURCE.json records the browser AI commits and maps every compiler input into this
snapshot. Each runtime's build.json records the compiler version, commands and output
hashes. Rebuilding uses the pinned Emscripten 6.0.12 toolchain under toolchains/emsdk in
the restored workspace layout.

Dan 1.1 release (26 October 2026): the current runtime `72bd855d...` and the
hosted `ai/` are built from TuppiAI ac94273 (TuppiAI-dan11-product-20261026) with the tools of
TuppiBrowser-dan11-20261026. The Heidi 1.2 runtime (d0ef4461...) stays retained with its snapshot above.
The first Dan 1.1 runtime (ab2b37c6..., margin 14) used the same workspace paths; its
compiler inputs are in this repository's history at 3b9b8ae.

Heidi 1.5 release (28 November 2026): the current runtime `33ef8f37...` and the
hosted `ai/` are built from TuppiAI b229db7 (TuppiAI-symsearch-20261128, native controller with the
look-ahead modes 5 and 6) with the tools of TuppiBrowser-heidi20-20261128. The Dan 1.1 runtime (72bd855d...) and the
Heidi 1.2 runtime (d0ef4461...) stay retained with their snapshots above.

Heidi 1.6 release (30 November 2026): the current runtime `ffda458a...` and the
hosted `ai/` are built from TuppiAI 326f59b (TuppiAI-heidi16-20261130, native controller with the
release-candidate modes 7 (Heidi 1.6) and 8 (Nelli 1.6)) with the tools of TuppiBrowser-heidi16-20261130. The Heidi 1.5
runtime (33ef8f37...), the Dan 1.1 runtime (72bd855d...) and the Heidi 1.2 runtime (d0ef4461...) stay
retained with their snapshots above.

Nelli 1.7 release (1 December 2026): the current runtime `90b42ca7...` has the Heidi 1.6
runtime's WASM and build.json byte for byte (built from the native sources of TuppiAI-heidi16-20261130, which
TuppiAI 515dc40 (TuppiAI-nelli17-20261201) keeps unchanged); only models.json differs: it adds P4
(vrpo4sym_p4.f32, "set": "p4", Nelli 1.7's role 2). The hosted `ai/` is from TuppiAI-nelli17-20261201 with the tools of
TuppiBrowser-nelli17-20261201. The Heidi 1.6 runtime (ffda458a...) and the earlier ones stay retained.

Nelli 1.8 release (8 December 2026): the current runtime `737e128c...` is a WASM rebuild
from the native sources of TuppiAI d579d76 (TuppiAI-nelli18-20261208), snapshotted here; the only native
change since Nelli 1.7 is tuppi_browser.c (mode 8's root-only Sym2 option, tb_configure_sym). models.json is
unchanged. The hosted `ai/` is from TuppiAI-nelli18-20261208 with the tools of TuppiBrowser-nelli18-20261208. The Nelli 1.7 runtime
(90b42ca7...) and the earlier ones stay retained.

Release of 13 December 2026 (Heidi 2.0, Heidi 1.8, Nelli 2.0): the current runtime `02234444...` is a WASM rebuild
from the native sources of TuppiAI 4d2c8b2 (TuppiAI-rel20-20261213), snapshotted here. Native changes since
Nelli 1.8: the release-candidate line (Heidi 1.7's sooli searches, the broad searches of tricks 1-4 / 5-8 / 9-13 with the
showing fix, the speed work, the coach analysis export) and mode 8's opt-in sooli searches (Nelli 2.0). models.json gains
the role-2 record "a0" (the A0 actor). The hosted `ai/` is from TuppiAI-rel20-20261213 with the tools of TuppiBrowser-rel20-20261213. The Nelli 1.8
runtime (737e128c...) and the earlier ones stay retained.

Trainrank release (training tab with the Heidi 2.0 coach, ranked mode Tasokoe): the current runtime `f1dca2f4...` is a WASM rebuild
from the native sources of TuppiAI 9cc7906 (TuppiAI-trainrank-20261213), snapshotted here: tb_analyse
version 2 (Heidi 2.0's broad searches traced, their counters restored) and the face-up solver's table at 16 bits in the
browser build (-DTC_DD_WR_TABLE_BITS=16; exact). Every bot's decisions are unchanged. The hosted `ai/` and `engine/` are
those of the rel20 release (unchanged). The rel20 runtime (02234444...) and the earlier ones stay retained.
