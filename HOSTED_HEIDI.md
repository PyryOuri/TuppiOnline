# One hosted search table on the existing service

Release 3 offers Nelli 1.1 and Heidi 1.2 for new rooms (last section); the sections before it
describe the table as released in releases 1 and 2, and still hold for saved Heidi 1.1 rooms.

The image keeps `TUPPI_HOSTED_BOT_LEVEL=lite`. The old TuppiAI bot stays the
default in the browser menus. Nelli 1.0 remains available, and Heidi 1.1 is an
explicit online choice. Its profile is `tuppi_ai_heidi10_pib8_v1`: unchanged
W1024/PIB8, flat VRPO1/VRPO3 models, human T4/epsilon 0.8 and the existing tail
and bid rules. No PyTorch is installed in the final image.

The candidate adds fast-plan Stage 1: identical seat/holding history rows are
scored once and reused, with the same candidate and RNG streams. The hosted
OpenBLAS build is a new numerical identity because batching changes; fixed
reference qualification is required before release. No new model or reduced
search profile is introduced. Published browser WASM remains unchanged.

At most one unfinished Heidi 1.1 table is admitted. Paused and temporarily
human-only Heidi tables keep their slot until completion, closure or the
15-minute player-inactivity timeout (see the reservation section below). Other rooms use their selected lite bots. A busy table never silently
switches to a weaker bot.

The dedicated native worker holds shared weights and serves Heidi seats
serially. The server sends only the acting seat's legal observation, current
human seats and private RNG/sooli cursor. A move is acknowledged after it is
saved. The worker timeout is 90 seconds; a timeout preserves the last committed
cursor and restarts the owned worker on the next request.

`TUPPI_HOSTED_HEIDI10=0` disables new Heidi offers while allowing existing
rooms to recover. New Heidi rooms use room-record v7. Before rolling back to
a server that only supports v1-v6, finish/close those trial rooms; an old
server cannot read v7. Do not rewrite their controllers as lite or PIB4.

This release also includes the owner's website hardening: per-client limits,
Content-Security-Policy and report counts, threaded room saves, released viewer
runtimes and the pinned Python base image. The immutable browser runtimes from
earlier releases remain served.

Qualification scopes and measured local limits are in
`qualification/hosted-heidi.json`. The resource fixture uses 0.5 CPU, 512 MiB
and no swap; it is an engineering trial, not a prediction of Render hardware
latency or a playing-strength result. Render deployment and physical-device
acceptance remain owner-run. The Blueprint's existing instance, disk and paid
resource settings are unchanged; automatic deploy is off.

## Names (release 2, 23 October 2026)

The online search bot (`tuppi_ai_heidi10_pib8_v1`) is shown as Heidi 1.1 and the
lite bot (`tuppi_ai_lite_c1h_v1`) as Nelli 1.0, formerly Heidi 1.0 and Heidi 0.5.
Only display names changed: profile keys, room records, flags such as
`TUPPI_HOSTED_HEIDI10` and decisions are the same. Locally, new Heidi games are
Heidi 1.1 (bot id `heidi11`) on the faster browser engine; Heidi 1.0 saves
continue on their retained engine.

## Heidi 1.2 and Nelli 1.1 (release 3)

New rooms offer TuppiAI (default), Nelli 1.1 and Heidi 1.2; Nelli 1.0 and Heidi 1.1 are no
longer offered but every saved room keeps its bot and name, and `POST /v1/rooms` still
accepts their keys. The new base network is a 768x4 QNet (`vrpo4_final`); in this package it is
the final VRPO4 actor. Nelli 1.1 is Nelli 1.0 (lite C1H) with the new network as its policy and safety-net
belief. Heidi 1.2 is Heidi 1.1 with the new network as its anchor only (the keep rule for bids and
play): its play-inference likelihood model stays VRPO3 and its rollouts VRPO1, so it searches
exactly as Heidi 1.1 and differs only where the two anchors' argmax differs.

| Profile key | Shown as | Bot | New rooms |
|---|---|---|---|
| `tuppi_ai_search_v1` | TuppiAI | hosted plain lite | offered (default) |
| `tuppi_ai_lite_c1h_v2` | Nelli 1.1 | lite C1H on `vrpo4_final.lite.npz` | offered |
| `tuppi_ai_heidi12_pib8_v1` | Heidi 1.2 | compact worker mode 4 (new network as the anchor only), W1024, PIB8 | offered when `TUPPI_HOSTED_HEIDI10=1` |
| `tuppi_ai_lite_c1h_v1` | Nelli 1.0 | unchanged | saved rooms only |
| `tuppi_ai_heidi10_pib8_v1` | Heidi 1.1 | unchanged (compact worker mode 2) | saved rooms only |

Flags are unchanged. `TUPPI_HOSTED_HEIDI10=1` (set in the image) starts the one compact worker
and enables both search profiles; `0` stops offering Heidi 1.2 and refuses new rooms with either
search key while saved rooms stay readable. The worker serves Heidi 1.1 and Heidi 1.2 tables, one
decision at a time, and at most one unfinished search table of either key is admitted
(`heidi_busy`). Heidi 1.2 checkpoints are `tuppi.hosted.controller.heidi12.v1`; Heidi 1.1
checkpoints keep `tuppi.hosted.controller.heidi10.v1` and, saved by the previous release under
manifest `8cb282aa...`, restore when the present manifest without the new network has that hash.
Room records reuse v6 (lite) and v7 (search); a server older than this release refuses a room
with a new key, so finish or close Nelli 1.1 and Heidi 1.2 rooms before a rollback.

The hosted `ai/` now carries the same native controller as the browser (TuppiAI
593589d, three network roles), the compact directory has three networks
(manifest sha256 `7df039e64004...`) and the lite package lists
`vrpo4_final.lite.npz`. The image qualifies modes 2 and 4 of the compact controller and both
Nelli bots in the final, PyTorch-free filesystem. New browser games offer Nelli 1.1 and Heidi
1.2 (runtime `d0ef4461...`); the four earlier runtimes stay served byte-identical.
Render deployment and physical-device acceptance remain owner-run.


## Reservation release (26 October 2026)

Unfinished Heidi 1.1/1.2 tables close after 15 minutes without player activity,
even when paused or a tab stays connected. Heartbeats, reconnects, spectators
and bot moves do not renew the timer. Cleanup runs every 30 seconds and before
another table requests Heidi. In-flight decisions/saves finish safely first;
the one-table limit remains in force. The room checkpoint is archived and the
played-deal records retained; players cannot resume the closed room by code.

For manual release, add `TUPPI_ADMIN_KEY` as a separate Render Environment secret
(16–256 characters, no surrounding spaces; use a long random value), then open
`/v1/admin/heidi` on the site. Enter the key, review the room code, connected-player
count, idle time and pause state, then confirm “Sulje pöytä ja vapauta Heidi”.
This also closes a table with connected players. The key is sent in an
Authorization header, never in a URL, and is not saved by the page. The page/API
are disabled without the key; automatic expiry still works. Room creation and
research keys do not grant these controls. Wrong-key attempts are rate limited.
Archive failure keeps the slot reserved and activates the existing storage-error
mode. On restart, saved room modification times initialize the activity timer.

This patch changes server lifecycle and owner controls only. Bot budgets,
models, native sources, browser files, historical runtimes and hosting resource
settings are unchanged. Deployment remains owner-run; auto-deploy stays off.

## Dan 1.1 (26 October 2026)

New rooms can also choose Dan 1.1 (profile `tuppi_ai_dan11_v1`), and the browser offers
him locally (bot id `dan11`, runtime `72bd855d...`). Dan plays VRPO3 cards with a small
guarded preference for high cards in early NOLO tricks and bids with the Nelli 1.1 network,
declaring RAMI only when its actor-score advantage reaches 12 (14 until 27 October 2026). The image sets
`TUPPI_HOSTED_DAN11=1`; `0` stops offering him. A separate single-process worker serves Dan
rooms one decision at a time (30 s deadline, no PyTorch); Dan rooms do not use the Heidi
reservation. Checkpoints are `tuppi.hosted.controller.dan11.v1`; a server older than this
release refuses Dan rooms, so finish or close them before a rollback. A Dan room saved by
an earlier build (another native binary or guard source, or the 14 margin) continues under the
current Dan 1.1 instead of stopping the server at startup. Defaults, the other
bots and the reservation behaviour above are unchanged; earlier browser runtimes stay served
byte-identical. Details: engine docs `DAN11_SERVER.md` (TuppiProject 54e7cf0).
The Docker build runs `qualify_dan.py` in the final filesystem, so a mismatch there fails
the build before deploy.

## Heidi 1.5 and Nelli 1.5 (28 November 2026)

New rooms are offered Nelli 1.5 (profile `tuppi_ai_lite_c1h_v3`: Nelli's lite C1H bot on the
suit-symmetric network vrpo4sym_v1) and Heidi 1.5 (profile `tuppi_ai_heidi15_sym64_v1`: the
look-ahead of compact controller mode 5 around vrpo4sym_v1, its candidates played out in 64
worlds by the small network vrpo4sym_small_v1, PIB4, people's moves read at T4/eps 0.8) instead of
Nelli 1.1 and Heidi 1.2; the browser offers them locally (bot ids `nelli15`, `heidi15`, runtime
`33ef8f37...`). Heidi 1.5 reads `ai/models/compact_sym`; the one compact worker
(`TUPPI_HOSTED_HEIDI10=1`, unchanged) serves every search profile and replaces its controller
when a decision needs the other model directory (a native controller holds one table of networks
per process). Heidi 1.5 shares the one-table reservation (`heidi_busy`). Checkpoints are
`tuppi.hosted.controller.heidi15.v1` (worlds 64, inference 4); a server older than this release
refuses Heidi 1.5 and Nelli 1.5 rooms, so finish or close them before a rollback. Saved Heidi
1.1/1.2 and Nelli 1.0/1.1 rooms keep their bot and name (`ai/models/compact` is unchanged);
earlier browser runtimes stay served byte-identical. Details: engine docs `HEIDI15_SERVER.md`
(TuppiProject ccd52b7). The Docker build runs `qualify_compact.py --mode 5`
and `qualify_heidi.py` (Nelli 1.5) in the final filesystem, so a mismatch there fails the build
before deploy.

## Heidi 1.6 and Nelli 1.6 (30 November 2026)

New rooms are offered Nelli 1.6 (profile `tuppi_ai_nelli16_sym64_v1`: Nelli 1.5's lite C1H bot on
vrpo4sym_v1 plus the 64-world endgame look-ahead in tricks 10-13, `LiteAgent(C1H_LOOK, MODEL_SYM)`) and Heidi 1.6
(profile `tuppi_ai_heidi16_sym64_v1`: mode 7, Heidi 1.5 plus a complete late-trick shortlist and a
256-world re-check in tricks 5-13) instead of Nelli 1.5 and Heidi 1.5; the browser offers them locally
(bot ids `nelli16` = controller mode 8, `heidi16` = mode 7, runtime `ffda458a...`). Heidi 1.6 reads
`ai/models/compact_sym`, runs in the one compact (Heidi) worker and shares the one-table reservation
(`heidi_busy`). Hosted Nelli 1.6 is a lite bot of the server process, like hosted Nelli 1.5, with the
process-wide showing fix off (owner's choice, 30 November 2026: a separate mode-8 worker did not fit in
512 MiB); the browser's mode 8 has it on. Its look-ahead adds `ai/models/vrpo4sym_small_v1.lite.npz`
(listed in the lite manifest). A 4,096-deal duplicate of exactly this hosted variant against hosted Nelli
1.5 confirmed its gain before release (audit_deliverables/tuppi_heidi16_release_20261130/RELEASE.md).
Checkpoints: `tuppi.hosted.controller.heidi16.v1` (worlds 64, inference 4, the compact_sym manifest
sha256) and `tuppi.hosted.controller.lite.v3` (Nelli 1.6: lite.v2 plus the look-ahead cursor); room
records v7 (Heidi 1.6) and v6 (Nelli 1.6). A server older than this release refuses Heidi 1.6 and
Nelli 1.6 rooms, so finish or close them before a rollback. Saved Heidi 1.1/1.2/1.5 and Nelli 1.0-1.5
rooms keep their bot and name; earlier browser runtimes stay served byte-identical. Details: engine
docs `HEIDI16_SERVER.md` (TuppiProject 5815066). The Docker build runs
`qualify_compact.py --mode 7` and `--mode 8` and `qualify_heidi.py` (incl. hosted Nelli 1.6) in the final
filesystem.

## Nelli 1.7 (1 December 2026)

New rooms are offered Nelli 1.7 (profile `tuppi_ai_nelli17_p4sym64_v1`) instead of Nelli 1.6: Nelli 1.6 with the
large network P4 (`ai/models/vrpo4sym_p4.lite.npz`, `LiteAgent(C1H_LOOK, MODEL_P4)`), a lite bot of the server
process with the showing fix off like Nelli 1.6, on the one lite thread; the same lite.v3 checkpoint and room
record v6 (the profile key names the network). The browser offers it locally (bot id `nelli17`: controller
mode 8 with the "p4" role-2 record, runtime `90b42ca7...`). Heidi 1.6 is unchanged. Saved Nelli 1.6 rooms
and games keep Nelli 1.6; earlier browser runtimes stay served byte-identical. A 4,096-deal duplicate of hosted
Nelli 1.7 against hosted Nelli 1.6 confirmed its gain before release
(audit_deliverables/tuppi_nelli17_release_20261201/RELEASE.md). A server older than this release refuses Nelli 1.7
rooms, so finish or close them before a rollback. Details: engine docs `NELLI17_SERVER.md` (TuppiProject
268cfca). The Docker build also runs `qualify_compact.py --mode 8` on
`compact-reference-nelli17.json` (models/compact_nelli17) and `qualify_heidi.py` checks hosted Nelli 1.7.

## Nelli 1.8 (8 December 2026)

New rooms are offered Nelli 1.8 (profile `tuppi_ai_nelli18_p4sym2_v1`, working name) instead of Nelli 1.7: Nelli
1.7 plus root-only Sym2 (P4's logits averaged over {identity, swap both colour pairs} for the greedy bid or card
and the look-ahead's root ranking; `LiteAgent(C1H_LOOK_SYM2, MODEL_P4)`), a lite bot of the server process with the
showing fix off, on the one lite thread; lite.v3 checkpoint (options `c1h_look_sym2`) and room record v6. No new
model file. The browser offers it locally (bot id `nelli18`: controller mode 8 with `tb_configure_sym(2)`, rebuilt
WASM, runtime `737e128c...`). Heidi 1.6 is unchanged. Saved Nelli 1.7 rooms and games keep Nelli 1.7; earlier
browser runtimes stay served byte-identical. A pre-declared 15,360-deal duplicate of hosted Nelli 1.8 against
hosted Nelli 1.7 is recorded in audit_deliverables/tuppi_nelli18_release_20261208/RELEASE.md. A server older than
this release refuses Nelli 1.8 rooms, so finish or close them before a rollback. Details: engine docs
`NELLI18_SERVER.md` (TuppiProject 3252957). The Docker build also runs
`qualify_compact.py --mode 8` on `compact-reference-nelli18.json` and `qualify_heidi.py` checks hosted Nelli 1.8.

## Release of 13 December 2026: Heidi 2.0, Heidi 1.8, Nelli 2.0

New rooms are offered Nelli 2.0 (profile `tuppi_ai_nelli20_a0sooli_v1`) and Heidi 1.8 (`tuppi_ai_heidi18_a0sym64_v1`)
instead of Nelli 1.8 and Heidi 1.6; Dan 1.1 is unchanged. Heidi 2.0 (`tuppi_ai_heidi20_a0broad_v1`) is offered in the
browser; hosted it needs TUPPI_HOSTED_HEIDI20=1 (off: its own worker does not fit the 512 MiB plan).
- Nelli 2.0 = Nelli 1.8 plus searched sooli acceptance (128 worlds) and searched sooli play (64 worlds), on the A0
  network: `LiteAgent(C1H_LOOK_SYM2_SOOLI128, MODEL_A0)`, a lite bot of the server process (showing fix off, the one
  lite thread), lite.v3 checkpoint (options `c1h_look_sym2_sooli128`).
- Heidi 1.8 = Heidi 1.7 (Heidi 1.6 plus searched sooli acceptance and play) with the A0 actor as anchor
  (models/compact_ha0); Heidi 2.0 = Heidi 1.8 plus the broad searches of tricks 1-4 (exact 6-trick tail), 5-8 and 9-13.
  Heidi 1.8 runs in the main compact worker with one table (as Heidi 1.6, shared with saved older Heidi tables);
  Heidi 2.0, when enabled, runs in its own lazily started worker with one table of its own (decision timeout 600 s).
- Memory: the lite networks only saved rooms use (vrpo4_final, vrpo4sym_v1, P4) load on first use.
- Saved rooms and games keep their bots (Nelli 1.8, Heidi 1.6 and older); earlier browser runtimes stay served
  byte-identical. A server older than this release refuses the new rooms, so finish or close them before a rollback.
Details: engine docs `REL20_SERVER.md` (TuppiProject ec8dde4) and
audit_deliverables/tuppi_rel20_release_20261213/RELEASE.md.
