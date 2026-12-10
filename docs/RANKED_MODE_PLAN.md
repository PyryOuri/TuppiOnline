# Ranked mode ("Tasokoe"): level against Heidi with card luck removed

(The earlier training-tab plan is saved as `docs/TRAINING_TAB_PLAN.md` in the TuppiOnline working tree.)

## Context

A normal match to 52 says little about skill: the cards decide most of it. The owner wants a mode
in which one player (with a bot partner) or a pair of players is measured against the bot with
luck filtered out, probably through pre-played deals. Decisions (10 Dec 2026): the result is a
personal level estimate, not a public ranking; luck is removed by pre-played deals plus Heidi's
move valuation; play is in independent deals from a pool large enough that a person never meets
the same deal twice, with no fixed length, the estimate tightening as more deals are played.

As with the training tab, this is a design only; implementation is in the owner's TuppiAI /
TuppiBrowser workspaces. On approval the only action here is to save this text as
`docs/RANKED_MODE_PLAN.md` in TuppiOnline.

## Facts the design rests on

- Nothing ranked, rated or duplicate exists in `web/` or `tuppi_server`. Duplicate statistics exist
  only in research code (`engine/src/tuppi_eval`, `tuppi_match`: ruleset v1 only;
  `ai/tuppi_ai/evaluate.py`, `equity.py`: not in the hosted image).
- The browser can start any deal: `Runtime.init(cards, dealer, score)` (`web/runtime.mjs:231`),
  `LocalSession.start(cards, dealer, score)` (`web/session.mjs:28`). The human is seat 0.
- The match score is a "rising score" (`engine/src/tuppi_rules/match.py:53-69`), so results depend
  on order. The clean per-deal quantity is the change in match-win probability from the equity
  table the runtime already loads (`equity.f64`; `Equity.delta0` in `ai/tuppi_ai/equity.py`).
- Heidi 1.6 is deterministic given observation, per-seat context, mode, worlds and human mask.
  Three things break comparability unless controlled: the context carries over between deals; bots
  read a human seat's moves more loosely than a bot seat's (human mask, T = 4, eps 0.8); conceding
  alters trick counts.
- There are no accounts, only unverified nicknames. The offline match id is a hash of the first
  deal (`web/presentation.mjs:28-33`), so shared fixed deals would collide in the results dedup.
- Two humans can already sit as partners (seats 0 and 2) against two bots in an online room, but
  the server deals with `SystemRandom`, always from dealer 0 at 0-0, and admits one Heidi table.

## Design

### 1. The deal pool

- A pool is defined by a seed, not by stored cards. Deal `i` = SHA-256 counter Fisher-Yates from
  `pool_seed|i` (the scheme of `engine/src/tuppi_eval/deals.py:351-389`, reimplemented identically
  in JS and in the pre-play tool), in a fixed canonical hand order (hand order affects the bots'
  tie-breaking). Dealer and starting score are derived from the same hash: dealer uniform over the
  four seats, score drawn from a fixed table of score states weighted as they occur in Heidi
  self-play matches (measured once by the tool).
- First pool: 5 000 deals per mode. A player draws indices at random without replacement; played
  indices are stored locally. At roughly 3 minutes a deal this is some 250 hours of play.
- Every deal is independent: bot contexts are reset per deal from `hash(pool_seed, i, replica)`
  through the existing `restoreContext`, so nothing carries over.

### 2. Pre-play: the par value

- Tool in the TuppiBrowser workspace, run in Node on the released WASM runtime (same code the
  browser runs): `tools/build_ranked_pool.mjs --seed --count 5000 --replicas 8 --mode single|pair`.
- For each deal, Heidi 1.6 plays all four seats K = 8 times with different replica seeds, with the
  **same human mask the real game will use** ({0} for single, {0,2} for pair), so the three other
  seats behave exactly as they will against the person. Par = mean change in match-win probability
  for team {0,2} over the replicas; the tool also stores par deal points and the replica SD.
- Calibration in the same run, which fixes what may be claimed:
  - Null check: a ninth Heidi replica scored against par must give a mean difference of zero
    within its interval. Its SD is the per-deal noise a player of exactly Heidi's level shows.
  - Anchors: Nelli 1.8, Dan 1.1, legacy TuppiAI and a random-legal player each play seat 0 (pair
    mode: seats 0 and 2) on a subset; their mean difference to par becomes the scale.
- Output `ranked-pool-<mode>.<hash16>.json`: schema, pool id, seed, runtime identity, reference
  bot, K, score table, per-deal par (two floats and an SD), null SD, anchors with intervals. About
  100 kB; content-hashed and registered in the packager's cache paths so it works offline.
- A pool is bound to its reference bot and runtime identity. A new Heidi means a new pool and a
  new result series; old series are kept and labelled.

### 3. Single-player ranked play (browser only, no server change)

- New home card "Tasokoe" (fifth `.home-option`, `index.html:21-23`); own IndexedDB key `ranked`
  (`storage.mjs`), separate from `current` and `training`.
- `RankedSession` (variant of `LocalSession`, `web/session.mjs`): partner and both opponents are
  Heidi 1.6; each deal is `start(cards, dealer, score)` from the pool with a fresh random replica
  seed. One deal at a time; the summary shows only the deal's own result, never "you beat par",
  until the running estimate is opened (to avoid steering play).
- Rules that protect the estimate: no concede; a dealt deal always counts, leaving only pauses it
  and it resumes from the save; no hints or coaching during the deal; the estimate can be reset,
  but played indices are not reissued.
- Per deal the session stores: pool id, index, replica seed, actions, deal points, equity change,
  par. Ranked deals are **not** sent to the results or match-record outboxes (id collision, and a
  new data purpose under `docs/PRIVACY_ASSESSMENT.md:14`). An "export my results" button writes JSON.

### 4. The two measures

1. **Duplicate difference (primary, unbiased).** `D_i` = the player's equity change on deal `i`
   minus par. Level = mean of `D_i` in percentage points of match-win probability per deal, with
   SE = SD / sqrt(n) and a 95 % interval. It can show a player to be better than Heidi.
2. **Move valuation (secondary, precise, model-dependent).** After each deal a background
   analysis worker replays it and calls `tb_analyse` (the export specified in the training-tab
   plan) at each of the player's decisions; `L_i` = sum of the paired gains against Heidi's move.
   Reported per deal and per decision, split into bidding, card play and sooli (sooli has no
   values in Heidi 1.6 and is reported as agreement rate only). It converges with far fewer deals
   but is judged by Heidi's own evaluator, so it is shown beside, never merged into, measure 1.
3. Display: both means with intervals; the player's position on the anchor scale ("between
   Nelli 1.8 and Heidi 1.6"); deals played; no verdict below 30 deals, only "too few deals".
   Because play is open-ended and the player may look at any time, the interval is labelled as
   descriptive; a confidence sequence (valid under continuous looking) is the stricter option if
   a pass/fail level badge is ever added.
- No Elo or rating number is invented: the scale is the measured bot anchors.

### 5. Pair mode (second stage: needs the server)

Two people cannot share one device, so a pair plays in an online room, which the server must deal.

- `Room` gets a kind `ranked_pair`; host seat 0, partner seat 2, Heidi 1.6 on seats 1 and 3.
- The server derives deals from the pool seed with the same function (Python port) and runs each
  as its own one-deal segment: `LiveMatchRunner(initial_dealer=, initial_score=)` with the deal
  preloaded into `_deals` (`match_runner.py:1403-1421`), bot context reset per deal
  (`hosted_bot.py:505-506` gives the context layout), concede disabled.
- Touches: room and match record versions (`persistence.py:21-34`, `rooms.py:1273-1353`),
  `create_room` / `mark_ready`, `FEATURES` (`app.py:31`), admission (the room uses the single
  hosted Heidi slot, `hosted.py:290-313`), and `record_finished_match` must skip the leaderboard.
- Scoring stays in the browsers: each player's client holds the pair pool file, computes `D_i` for
  the pair from the completed deal, and runs the move valuation for its own seat with the existing
  online-deal analysis path (`networkDealForAnalysis`, `web/network.mjs:63-77`). The pair estimate
  is stored locally under the partner's nickname.
- The pair pool is pre-played with human mask {0,2} and Heidi on all seats.

### 6. Order of work

1. Pool derivation function (JS) with test vectors; `build_ranked_pool.mjs`; null check and
   anchors for the single pool. **Stop here if the null check fails or the per-deal SD makes the
   test impractical; report the measured number of deals needed before building any UI.**
2. `RankedSession`, storage, "Tasokoe" card, measure 1. Works on the current runtime.
3. Measure 2, after the training-tab runtime with `tb_analyse` is released.
4. Pair mode on the server, pair pool.

## Verification

- Derivation: identical cards, dealer and score for given `(seed, i)` in JS, the Node tool and the
  Python port (test vectors committed with the tool).
- Reproducibility: replaying a stored ranked deal (index, replica seed, actions) gives the same
  bot moves and result in Node and in the browser.
- Null check and anchors as in section 2; anchors must order as Heidi > Nelli > ... > random, or
  the measure is not valid and is not shipped.
- Simulation of the display: feed 10 000 synthetic players of known offset through the estimator
  and check interval coverage near 95 % at n = 30, 100, 300.
- Playwright run of the packaged site: play three ranked deals, reload mid-deal and resume, try to
  concede (must be unavailable), confirm no deal index repeats, the normal and training saves are
  intact, nothing is queued in the outboxes, and the mode works offline.
- Pair stage: server restart mid-deal recovers the same deal; a finished ranked pair deal does not
  change the nickname leaderboard.

## Limits to state in the UI and release notes

- The level is relative to Heidi 1.6 as partner and opponent in this pool; it is not a rating
  against people and not comparable across pools except through the anchors.
- How many deals a useful estimate needs is not known until step 1 measures the per-deal SD.
  Expect it to be large: duplicate scoring removes the luck of the deal, not the luck of the
  opponents' and partner's sampled decisions.
- Nothing prevents a player from analysing a deal outside the app; the result is personal and
  makes no claim of supervision.
- Move valuation measures agreement with Heidi's evaluation, including its errors.
