# Training tab ("Harjoittelu"): Heidi as coach in a match against bots

## Context

The app can already grade a finished deal ("Analysoi"), but that grading uses the old legacy W1024
search, not Heidi, runs only after the deal, and gives a single number with no reasoning. The goal
is a separate training tab in which the player plays a local match against bots and, after each of
their own moves, the latest Heidi (Heidi 1.6 today) states what it would have played, how the
player's move compares, and which calculation led to its choice.

Owner's decisions (10 Dec 2026): feedback after each move; extend the native AI so every move,
including the player's, gets a value; this document is a design only, implemented by the owner in
the TuppiAI / TuppiBrowser workspaces. On approval the only action in this repo is to commit this
text as `docs/TRAINING_TAB_PLAN.md` on `claude/tuppi-model-eval-training-0xvb09`.

## Facts the design rests on

- Local games run entirely in the browser: rules and bots are in WASM, driven by `LocalSession`
  in the engine worker (`web/session.mjs`, `web/worker.mjs`, `web/runtime.mjs`). The human is seat 0.
- Heidi 1.6 = mode 7 (`choose_rc2c` in `ai/native/tuppi_browser.c:597`, built on `choose_sym` :451):
  the policy network (role 2) gives an anchor and a shortlist of at most 4 moves (`SYM_TOP`, prior
  >= 0.01); each is played out to the end of the deal in 64 sampled worlds by the small network
  (role 0); a move replaces the anchor only if its paired gain exceeds 0.003 and 2 SE. In card play
  the worlds are weighted by how well they explain the other seats' past moves (PIB4). Later tricks
  add an H5 class search and a 256-world recheck at z = 3.5. Sooli decisions are heuristic
  (`tc_sooli_policy`), with no search.
- `tb_values` exposes only the shortlist means of the first search. The gains and standard errors
  (`sym_gain`, `sym_se`, `tb_sym_last` :755), the priors (`sym_logits`), the per-world table
  (`per_world`) and the sampled worlds (`tc_search_worlds`, `tc_belief_log_weights` in
  `tuppi_env.c`) exist but are not exported to WASM. A player's move outside the shortlist has no value.
- Decisions are deterministic given observation, cursor, mode, worlds and human mask. A query
  advances only the queried seat's cursor.
- The server is 0.5 CPU / 512 MiB with one serial Heidi worker; its analysis routes are disabled.
  Coaching therefore runs in the browser. **No server, protocol or room-record change.**
- `web/` here is an incomplete source copy; the packager (`package_offline.py`), Emscripten 6.0.12
  and the test suites are outside this repo. New client modules must be registered in the packager
  (bundle list, import-strip regex, cache paths) or the server returns 404 for them.

## Design

### 1. Native: one new export, `tb_analyse` (TuppiAI, `tuppi_browser.c`)

`int tb_analyse(int seat, int played_action, TbAnalysis *out)`

1. Save the seat's cursors (search, gate, belief, look-ahead), run the unmodified mode 7 decision,
   and record a trace of each stage instead of discarding it. Restore the cursors on exit, so the
   call has no side effect on any later decision.
2. If `played_action` differs from Heidi's choice, run one extra paired search from the saved
   cursor: candidates = shortlist + H5 representatives used + `played_action`, 256 worlds, same
   belief weighting. This prices the player's move on the same worlds as Heidi's.
3. Fill `TbAnalysis`:
   - `status`: searched / forced move / single candidate / sooli heuristic / no consistent world
   - `anchor`, `chosen`, `base_equity` (`equity0(score, dealer)`, the match-win probability before the move)
   - per candidate (max 8): `id`, `prior`, `mean` (change in match-win probability), `gain_vs_chosen`,
     `se` (paired), `in_shortlist`
   - per stage (first search, H5, recheck): ran or not, worlds, z, winner
   - `worlds`, `distinct_worlds` (after dedup), `belief_ess` (effective sample size of the PIB weights)
   - second increment (N2): `card_location[52][3]`, the share of kept worlds in which each unseen
     card sits with each other seat; per candidate the share of play-outs in which the contract side
     succeeds and the mean deal points (needs terminal scores passed out of `search_core`,
     `tuppi_env.c:1127`).
4. Constraints: `tb_choose`, `tb_values` and every existing mode must stay bit-identical; all
   current `qualification/compact-reference-*.json` fixtures must pass unchanged on the new build.
   Bidding: the local game takes the human's bid before their turn (locked bidding), so in phase 0
   `tb_analyse` must build the seat's observation without requiring `seat == game.cur`. Verify
   against how `tb_choose_observation` builds `TcObs`; if not clean, evaluate the bid when it is
   applied in turn order instead.
5. Sooli: report Heidi's heuristic choice with `status = sooli heuristic` and no values. Do not
   invent a value from a different evaluator and present it as Heidi's.
6. Build: add `_tb_analyse` to `EXPORTED_FUNCTIONS`, rebuild single and threads variants, new
   runtime directory `web/runtime/<identity>/`, older runtimes retained as in earlier releases.

### 2. Engine worker (TuppiBrowser: `runtime.mjs`, `session.mjs`, `worker.mjs`)

- `Runtime.analyse(seat, action)`: wraps `_tb_analyse`, returns a plain object. Feature-detect
  `_tb_analyse`; the training tab is hidden for retained runtimes without it.
- `coachBot = 'heidi16'` as a single constant beside `currentLocalBots` (`web/app.mjs:39`), so the
  next Heidi release changes one line. The UI label is derived from `heidiNames`.
- `TrainingSession` (subclass or option of `LocalSession`): holds a second `Runtime` in coach mode
  (bot `coachBot`, 64 worlds, **human mask empty**, since from the coach's view the other three
  seats are bots) and mirrors every applied action into it, as bot-vs-bot matches already do
  (`engine` bundle :761-803). The game runtime and its cursors are never touched by coaching.
- On a human `submit`: `coach.analyse(0, action)` at the pre-move state, then apply the action to
  both runtimes, post `view` with `coaching: {...}` and `waitingCoach: true`. Bots advance only
  after the client posts `coach-continue` (same gating pattern as `reveal-done`). Setting:
  continue automatically when the player's move equals Heidi's.
- Save: `schema 'tuppi.browser.training.v1'` = the local save plus `opponentBot`, `coachBot`,
  coach context and `coaching[]` (stored results per decision, so a restored match shows earlier
  feedback without recomputation). IndexedDB keys `training` and `training-previous` in
  `storage.mjs`, separate from `current`, so a training match never overwrites the normal match.
- Training matches are **not** written to the results outbox or the match-record outbox
  (`tuppi.results.v1`, `tuppi.matchrecords.v1`): coached play would bias the leaderboard and the
  bot-development corpus, and no privacy-notice change is then needed.

### 3. Client (TuppiBrowser: `index.html`, `styles.css`, `app.mjs`, `presentation.mjs`, new `coach.mjs`)

- Home screen: fourth `.home-option` card `#home-training` "Harjoittelu" (`index.html:21-23`), with
  an opponent select (Nelli 1.8 default, Heidi 1.6, Dan 1.1) and the fixed line "Valmentaja: Heidi 1.6".
  Enters `#game` with `mode = 'training'`; mode label in `showGame` (`app.mjs:140`).
- `coach.mjs` renders `#coach-panel` beside the table (not a modal: the trick stays visible):
  1. Verdict: same as Heidi / no clear difference / inaccuracy / mistake. Thresholds as in
     `analysisPresentation` (`presentation.mjs:71-85`: 0.01 and 0.04), but a difference under
     2 SE is always "no clear difference".
  2. "Heidi pelaisi: A♠", the gap in match-win percentage points with its SE.
  3. Candidate table: move, policy prior %, estimated change in match-win probability, difference
     to Heidi's move +- SE, a bar. The player's row is marked; off-shortlist moves are labelled so.
  4. "Miksi" (expandable), templated from the numbers in `presentation.mjs`, not free text:
     which stages ran and what each decided (anchor kept or replaced, recheck result), worlds and
     effective sample size, and with N2 the most informative card locations ("♠K: Länsi 71 %")
     and per-move contract success and expected deal points.
  5. "Jatka" button; a setting "pysähdy vain virheisiin".
- Deal end: summary row (good / inaccuracy / mistake counts, total estimated loss) built from the
  stored `coaching[]`; the existing analysis dialog lists them for training matches instead of
  re-running the legacy search.
- Fixed caveat in the panel and help dialog: the figures are estimates from 64 to 256 sampled
  deals played out by a small network; Heidi is a strong reference, not a solver. Finnish strings,
  hard-coded as elsewhere.
- Packager: register `coach.mjs` in the client module list, the import-strip regex and the cache paths.

### 4. Release steps (owner's workspace, existing practice)

1. TuppiAI: `tb_analyse` + N2, native tests, new fixture `qualification/training-reference-heidi16.json`
   (for the Heidi 1.6 reference roots: `chosen` equals the `tb_choose` action, cursors unchanged
   after the call, recorded candidate values).
2. WASM build, new runtime identity; snapshot sources to `browser-source/TuppiAI-<tag>/`.
3. TuppiBrowser: engine and client changes, tests, `package_offline.py --retain`.
4. This repo: `web/` release files, `ai/native` sync, `SOURCE.json` (`files`, `browser_build`,
   `release`), paragraph in `browser-source/README.md`, Docker build (runs all `qualify*.py`;
   `libtuppi.so` changes bytes because the native source is shared).

## Verification

- Existing compact fixtures pass byte for byte on the new WASM and in the Docker build.
- New fixture: `tb_analyse.chosen == tb_choose` on every root; context words identical before and after.
- Determinism: a training match and a normal local match from the same save produce identical bot
  moves (coaching must not perturb the game).
- Timing of `analyse` on the reference roots in Node and on one phone, threads on and off; target
  under 3 s per decision, measured, reported like `qualification/browser-speed.json`.
- Memory with two runtimes (2 x 64 MB heap plus about 29 MB of weights each) on a phone.
- Manual run with Playwright against the packaged site: start training, play a shortlist move, an
  off-shortlist move, a bid, a sooli decision, a forced move; reload mid-deal and check restored
  feedback; confirm the normal match save is intact and nothing is queued in the outboxes; repeat offline.

## Limits to state in the UI and release notes

- No human or exact-solver validation of the coach's verdicts exists; the SE shown is sampling
  error only and excludes play-out policy bias.
- Sooli decisions are shown without values.
- "Latest Heidi" means the newest Heidi in the installed runtime, selected by one constant.
