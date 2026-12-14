import {rankedSaveSchema, rankedDelta0, rankedDifference} from './ranked.mjs';

// The deal's result is already 0-0: in the rising score a deal won by the team
// behind resets the match, and that is certain once, in NOLO (contract 0), the
// team ahead has 7 tricks or, in RAMI (1), the team behind has 7. Normal trick
// play (phase 1) only. The server's rule is match_runner.concede_available;
// network.mjs keeps the same rule for online views (separate bundles).
// Heidi 1.0, 1.1, 1.2, 1.5, 1.6, 1.8 and 2.0 and Nelli 1.6, 1.7, 1.8 and 2.0: the search bots, whose saves bind the inference count
// (as runtime.mjs's list; not imported here, to keep the engine out, and
// named differently because release bundles concatenate the modules). The lite
// bots' saves (heidi05, nelli11, nelli15) carry their network cursors in the context
// (runtime.mjs, seven words per seat; nelli16, nelli17, nelli18 and nelli20 nine, with the look-ahead cursor).
const inferenceBoundBots = ['heidi10', 'heidi11', 'heidi12', 'heidi15', 'heidi16', 'nelli16', 'nelli17', 'nelli18', 'heidi18', 'heidi20', 'nelli20'];
// A normal local match's save; training matches (TrainingSession) use their own schema and storage keys.
export const localSaveSchema = 'tuppi.browser.save.v1';

export function decidedForZero({phase, contract, tricks0, tricks1, score0, score1}) {
  if (phase !== 1 || (!score0 && !score1)) return false;
  const tricks = [tricks0, tricks1], ahead = score0 > 0 ? 0 : 1;
  return contract === 1 ? tricks[1 - ahead] >= 7 : tricks[ahead] >= 7;
}

/* LocalSession is independent of DOM, workers and persistence adapters. */
export class LocalSession {
  constructor(runtime, {checkpoint = () => {}, update = () => {}, pause = async () => {}, reveal = async () => {}} = {}) {
    this.runtime = runtime; this.checkpoint = checkpoint; this.update = update; this.pause = pause;
    this.reveal = reveal; this.revealing = false;
    this.completed = []; this.humanBid = null; this.actions = []; this.archived = false;
    this.concession = null;
  }

  start(cards, dealer = 0, score = [0, 0]) {
    this.cards = [...cards]; this.dealer = dealer; this.score = [...score];
    this.actions = []; this.humanBid = null; this.archived = false; this.revealing = false;
    this.runtime.init(cards, dealer, score); this.captureStartingHand(); this.emit();
  }

  captureStartingHand() {
    // Capture only the human's dealt hand, before play or a sooli exchange.
    // Restore derives this again from the existing deal, without changing saves.
    const suitLengths = [0, 0, 0, 0]; let highCardPoints = 0;
    for (const card of this.runtime.hand(0)) {
      suitLengths[Math.floor(card / 13)]++;
      highCardPoints += Math.max(0, card % 13 - 8);
    }
    this.startingHandSummary = {suitLengths, highCardPoints};
  }

  save() {
    return {schema: 'tuppi.browser.save.v1', identity: this.runtime.identity, worlds: this.runtime.worlds,
      ...(this.runtime.bot && this.runtime.bot !== 'legacy' ? {bot: this.runtime.bot} : {}),
      ...(inferenceBoundBots.includes(this.runtime.bot) ? {inference: this.runtime.inferenceCandidates ?? 4} : {}),
      ...(this.runtime.bidMode ? {bids: this.runtime.bidMode} : {}),
      cards: [...this.cards], dealer: this.dealer, score: [...this.score], actions: [...this.actions],
      context: this.runtime.context(), humanBid: this.humanBid, completed: structuredClone(this.completed),
      archived: this.archived};
  }

  restore(save, schema = localSaveSchema) {
    if (save?.schema !== schema || save.identity !== this.runtime.identity ||
        save.worlds !== this.runtime.worlds || (save.bot ?? 'legacy') !== (this.runtime.bot ?? 'legacy') ||
        (inferenceBoundBots.includes(save.bot) && (save.inference ?? 4) !== (this.runtime.inferenceCandidates ?? 4)) ||
        (save.bids ?? 0) !== (this.runtime.bidMode ?? 0))
      throw new Error('Tallennus tarvitsee sen alkuperäisen peliversion ja bottiasetuksen.');
    if (!Array.isArray(save.cards) || save.cards.length !== 52 || !Array.isArray(save.score) || save.score.length !== 2 ||
        !Number.isInteger(save.dealer) || !Array.isArray(save.actions) || save.actions.length > 64 ||
        !Array.isArray(save.completed) || save.completed.length > 500 || typeof save.archived !== 'boolean')
      throw new Error('Tallennuksen rakenne on virheellinen.');
    const completed = save.completed.map(deal => {
      if (!Array.isArray(deal.cards) || deal.cards.length !== 52 || !Array.isArray(deal.score) || deal.score.length !== 2 ||
          !Number.isInteger(deal.dealer) || !Array.isArray(deal.actions) || deal.actions.length > 64)
        throw new Error('Jaon tallennus on virheellinen.');
      this.runtime.init(deal.cards, deal.dealer, deal.score);
      deal.actions.forEach(action => this.runtime.apply(action));
      if (this.runtime.state().phase !== 2) throw new Error('Historian jako ei ole valmis.');
      // Optional (older saves have none): a deal finished by concession.
      if (deal.conceded !== undefined && (deal.conceded === null || !Number.isInteger(deal.conceded.afterTricks) ||
          deal.conceded.afterTricks < 0 || deal.conceded.afterTricks > 12)) throw new Error('Jaon tallennus on virheellinen.');
      return {cards: [...deal.cards], dealer: deal.dealer, score: [...deal.score], actions: [...deal.actions],
        result: this.runtime.state(), history: this.runtime.history(),
        ...(deal.conceded ? {conceded: {afterTricks: deal.conceded.afterTricks}} : {})};
    });
    this.runtime.init(save.cards, save.dealer, save.score);
    this.captureStartingHand();
    save.actions.forEach(action => this.runtime.apply(action));
    this.runtime.restoreContext(save.context);
    if (save.humanBid !== null && (this.runtime.state().phase !== 0 ||
        !this.runtime.legalActions(0).includes(save.humanBid))) throw new Error('Tallennuksen lukittu tarjous on virheellinen.');
    this.cards = [...save.cards]; this.dealer = save.dealer; this.score = [...save.score];
    this.actions = [...save.actions]; this.humanBid = save.humanBid;
    this.completed = completed; this.archived = save.archived; this.revealing = false;
    if (this.archived !== (this.runtime.state().phase === 2)) throw new Error('Tallennuksen lopputila ei täsmää.');
    this.emit();
  }

  view(thinking = false) {
    const snapshot = this.runtime.snapshot(0);
    return {...snapshot, bot: this.runtime.bot ?? 'legacy', thinking, revealing: this.revealing, humanBidLocked: this.humanBid !== null,
      concedeAvailable: !thinking && this.concedeAvailable(),
      startingHandSummary: structuredClone(this.startingHandSummary),
      waitingHuman: !thinking && !this.revealing && snapshot.phase !== 2 &&
        (snapshot.phase === 0 ? this.humanBid === null : snapshot.actor === 0),
      dealNumber: this.completed.length + (this.archived ? 0 : 1),
      completed: this.completed.map((deal, i) => ({index: i, result: deal.result, history: deal.history,
        conceded: deal.conceded ?? null}))};
  }

  emit(thinking = false) { this.checkpoint(this.save()); this.update(this.view(thinking)); }

  apply(action) {
    const wasShowing = this.runtime.state().phase === 0;
    this.runtime.apply(action); this.actions.push(action);
    if (wasShowing && this.runtime.state().phase !== 0) this.revealing = true;
    if (this.runtime.state().phase !== 0) this.humanBid = null;
    this.archiveIfComplete();
    this.emit();
  }

  archiveIfComplete() {
    if (this.runtime.state().phase !== 2 || this.archived) return;
    this.completed.push({cards: [...this.cards], dealer: this.dealer, score: [...this.score],
      actions: [...this.actions], result: this.runtime.state(), history: this.runtime.history(),
      ...(this.concession ? {conceded: this.concession} : {})});
    this.archived = true; this.concession = null;
  }

  async submit(action) {
    if (this.revealing) throw new Error('Odota tarjousten paljastamista.');
    if (!Number.isInteger(action) || !this.runtime.legalActions(0).includes(action)) throw new Error('Siirto ei ole sallittu.');
    if (this.runtime.state().phase === 0) {
      if (this.humanBid !== null) throw new Error('Tarjous on jo lukittu.');
      this.humanBid = action; this.emit(true);
    } else {
      if (this.runtime.state().actor !== 0) throw new Error('Odota omaa vuoroasi.');
      this.apply(action);
    }
    await this.advance();
  }

  concedeAvailable() {
    const state = this.runtime.state();
    return !this.revealing && !this.archived && decidedForZero({...state, score0: this.score[0], score1: this.score[1]});
  }

  // Finish a decided deal at once: every seat plays its first legal card. The
  // bots are not asked, so their random state (the saved context) is unchanged;
  // the plays are ordinary saved actions, so a restore replays them exactly.
  concede() {
    if (!this.concedeAvailable()) throw new Error('Jakoa ei voi luovuttaa nyt.');
    const state = this.runtime.state();
    this.concession = {afterTricks: state.tricks0 + state.tricks1};
    while (this.runtime.state().phase === 1) {
      const action = this.runtime.legalActions(this.runtime.state().actor)[0];
      this.runtime.apply(action); this.actions.push(action);
    }
    this.archiveIfComplete(); this.emit();
  }

  async advance() {
    for (;;) {
      // The UI acknowledges the full Swift-style reveal before any player can act.
      if (this.revealing) {
        await this.reveal(this.runtime.bids());
        this.revealing = false; this.emit();
      }
      const state = this.runtime.state();
      if (state.phase === 2) break;
      if (state.phase === 0) {
        if (this.humanBid === null) break;
        if (state.actor === 0) { this.apply(this.humanBid); continue; }
      } else if (state.actor === 0) break;
      this.emit(true);
      await this.pause();
      const choice = this.runtime.choose(state.actor);
      this.apply(choice.action);
    }
    this.update(this.view(false));
  }

  next(cards) {
    const state = this.runtime.state();
    if (state.phase !== 2 || state.terminal) throw new Error('Uutta jakoa ei voi aloittaa vielä.');
    this.start(cards, (this.dealer + 1) % 4, [state.score0, state.score1]);
  }
}

// Analysis of a finished deal: replay it and, at each of one seat's decisions
// with more than one legal option, run the bot's search from that seat's view
// (what it could see then; others' locked bids stay hidden) and compare the
// move made with the bot's choice. Use a runtime that plays no game: its random
// state is reset from `context` so the same deal always gets the same answer.
// Plays made automatically after a concession (`stopAfterPlayed`) are not judged.
export function analyseDeal(runtime, deal, seat, {context = null, stopAfterPlayed = 52, expectedTricks = null, progress = () => {}} = {}) {
  if (!Array.isArray(deal?.cards) || deal.cards.length !== 52 || !Array.isArray(deal.actions) || !Number.isInteger(seat))
    throw new Error('Jaon tiedot ovat puutteelliset.');
  runtime.init(deal.cards, deal.dealer, deal.score);
  if (context) runtime.restoreContext(context);
  const decisions = [], mine = deal.actions.length;
  deal.actions.forEach((action, index) => {
    const state = runtime.state();
    if (state.actor === seat && state.phase !== 2 && state.playedCount < stopAfterPlayed) {
      const legal = runtime.legalActions(seat);
      if (legal.length > 1 && legal.includes(action)) {
        const {action: best, values} = runtime.choose(seat);
        const known = values[action] !== undefined && values[best] !== undefined;
        decisions.push({index, phase: state.phase, played: state.playedCount, trickSize: state.trickSize, options: legal.length,
          chosen: action, best, loss: action === best ? 0 : known ? Math.max(0, values[best] - values[action]) : null,
          value: known ? values[action] : null, bestValue: known ? values[best] : null});
      }
      progress(index + 1, mine);
    }
    runtime.apply(action);
  });
  const end = runtime.state();
  if (end.phase !== 2 || (expectedTricks && (end.tricks0 !== expectedTricks[0] || end.tricks1 !== expectedTricks[1])))
    throw new Error('Jakoa ei voitu toistaa analyysia varten.');
  return {seat, worlds: runtime.worlds, decisions};
}

export function shuffledDeck() {
  const cards = Array.from({length: 52}, (_, i) => i), buffer = new Uint32Array(1);
  for (let i = 51; i > 0; i--) {
    const limit = Math.floor(0x100000000 / (i + 1)) * (i + 1);
    do { crypto.getRandomValues(buffer); } while (buffer[0] >= limit);
    const j = buffer[0] % (i + 1);
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  return cards;
}

// The training tab (Harjoittelu): a local match in which, after each of the player's (seat 0) decisions,
// the coach (Heidi 2.0, coachBot of coach.mjs; a look-ahead runtime that answers tb_analyse) states its own
// choice and values the player's move against it on fresh worlds. Every decision is analysed on the coach
// runtime rewound to it, after the move is applied, so the move shows at once (non-blocking feedback):
// a card or sooli decision just before the next bot move (the time it takes counts against the pacing
// delay; the bots then wait for 'coach-continue' when the move differs from Heidi's), or at the end of the
// bots' turn when the player acts next; a bid only after the remaining bots have bid (during the reveal).
// `coach` is the game runtime itself when the opponents are the coach's bot (seat 0's cursor is never
// used by the game and tb_analyse restores every cursor), otherwise a second runtime that follows
// every action. Coaching never changes a bot's move: the game runtime's cursors are restored after a
// rewind exactly as a save's are. Saves: tuppi.browser.training.v1 (storage keys training /
// training-previous), never the normal match's.
export const trainingSaveSchema = 'tuppi.browser.training.v1';
export const trainingCoachBots = ['heidi20'];
// tb_analyse's output version the coach needs: 2 traces Heidi 2.0's broad searches and leaves their counters as
// they were (TuppiAI-trainrank-20261213); a runtime with version 1 cannot coach as Heidi 2.0.
const trainingAnalysisVersion = {heidi20: 2};
// Pending analyses kept in a save: the player's bid plus at most a few cards not yet analysed.
const trainingMaxPending = 6;
const coachRound = value => value === null || value === undefined ? null : Math.round(value * 1e6) / 1e6;
// The analysis as stored per decision (numbers rounded to 1e-6; four most telling card locations).
export function coachRecord(result, {deal, index, played, playedCount = 0, trickSize = 4}) {
  const locations = result.locations.map(({card, shares}) => {
    const best = shares.indexOf(Math.max(...shares));
    return {card, seat: best + 1, share: coachRound(shares[best])};
  }).filter(item => item.share >= 0.5 && item.share < 1).sort((a, b) => b.share - a.share || b.card % 13 - a.card % 13).slice(0, 4);
  return {deal, index, phase: result.phase, playedCount, trickSize, status: result.status, played, chosen: result.chosen, anchor: result.anchor,
    agree: played === result.chosen, legal: result.legal, gain: coachRound(result.gain), gainSe: coachRound(result.gainSe),
    gainSePerWorld: coachRound(result.gainSePerWorld), baseEquity: coachRound(result.baseEquity), worlds: result.worldsUsed,
    distinct: result.distinct, ess: coachRound(result.ess),
    candidates: result.candidates.map(c => ({action: c.action, prior: coachRound(c.prior), flags: c.flags, mean: coachRound(c.mean),
      gain: coachRound(c.gain), se: coachRound(c.se)})),
    stages: {firstSearched: result.stages.firstSearched, firstWinner: result.stages.firstWinner, h5: result.stages.h5,
      h5Winner: result.stages.h5Winner, recheck: result.stages.recheck, recheckWinner: result.stages.recheckWinner,
      shortlist: result.stages.shortlist.map(r => ({action: r.action, gain: coachRound(r.gain), se: coachRound(r.se)})),
      ...(result.broad?.scope ? {broad: {scope: result.broad.scope, candidates: result.broad.candidates, best: result.broad.best,
        gain: coachRound(result.broad.gain), se: coachRound(result.broad.se), worlds: result.broad.worlds,
        switched: result.broad.switched, stage1: result.broad.stage1, tail: result.broad.tail, base: result.broad.base}} : {})},
    sooli: {searched: result.sooli.searched, gain: coachRound(result.sooli.gain), se: coachRound(result.sooli.se)},
    locations, milliseconds: Math.round(result.milliseconds)};
}

export class TrainingSession extends LocalSession {
  constructor(runtime, {coach = runtime, coachBot, worlds = 128, waitCoach = async () => {}, ...hooks} = {}) {
    super(runtime, hooks);
    if (!trainingCoachBots.includes(coachBot) || coach.bot !== coachBot || !coach.canAnalyse())
      throw new Error('Tämä peliversio ei tue harjoittelua.');
    if (!Number.isInteger(worlds) || worlds < 2 || worlds > 512) throw new Error('Analyysin asetus on virheellinen.');
    this.coach = coach; this.separate = coach !== runtime; this.coachBot = coachBot; this.coachWorlds = worlds;
    this.waitCoach = waitCoach; this.coaching = []; this.pendingCoach = []; this.waitingCoach = false;
    const reveal = this.reveal, pause = this.pause;
    // The remaining bids are in: value the player's bid while the reveal is shown.
    this.reveal = async bids => { this.runPendingCoach(); return reveal(bids); };
    // Before a bot moves: value the player's last card or sooli decision first (its time counts against the
    // pacing delay), and wait for the player when the move differs from Heidi's.
    this.pause = async () => {
      const t0 = performance.now(), entries = this.runPendingCoach({bids: false});
      const spent = performance.now() - t0;
      const entry = entries.at(-1);
      if (entry && !entry.agree && entry.status !== 'forced' && this.runtime.state().phase !== 2) {
        this.waitingCoach = true; this.emit(true);
        try { await this.waitCoach(entry); } finally { this.waitingCoach = false; }
        this.emit(true);
        return pause(0);
      }
      return pause(spent);
    };
  }

  start(cards, dealer = 0, score = [0, 0]) {
    this.pendingCoach = []; this.waitingCoach = false;
    if (this.separate) this.coach.init(cards, dealer, score);
    super.start(cards, dealer, score);
  }

  save() {
    return {...super.save(), schema: trainingSaveSchema, coachBot: this.coachBot, coachWorlds: this.coachWorlds,
      ...(this.separate ? {coachContext: this.coach.context()} : {}),
      coaching: structuredClone(this.coaching), pendingCoach: structuredClone(this.pendingCoach)};
  }

  restore(save) {
    if (save?.schema !== trainingSaveSchema || save.coachBot !== this.coachBot || save.coachWorlds !== this.coachWorlds ||
        !Array.isArray(save.coaching) || save.coaching.length > 20000 || !Array.isArray(save.pendingCoach) ||
        save.pendingCoach.length > trainingMaxPending || Boolean(save.coachContext) !== this.separate)
      throw new Error('Harjoitusottelun tallennus ei sovi tähän peliversioon.');
    if (save.pendingCoach.some(p => !Number.isInteger(p?.index) || p.index < 0 || p.index >= (save.actions?.length ?? 0) ||
        save.actions[p.index] !== p.played)) throw new Error('Harjoitusottelun tallennus on virheellinen.');
    if (this.separate) {
      this.coach.init(save.cards, save.dealer, save.score);
      save.actions.forEach(action => this.coach.apply(action));
      this.coach.restoreContext(save.coachContext);
    }
    this.coaching = structuredClone(save.coaching); this.pendingCoach = structuredClone(save.pendingCoach);
    this.waitingCoach = false;
    super.restore(save, trainingSaveSchema);
  }

  view(thinking = false) {
    const view = super.view(thinking), deal = this.completed.length - (this.archived ? 1 : 0);
    if (this.waitingCoach) view.waitingHuman = false;
    view.training = {coachBot: this.coachBot, opponentBot: this.runtime.bot ?? 'legacy', worlds: this.coachWorlds,
      deal, coaching: this.coaching.filter(entry => entry.deal === deal), pending: this.pendingCoach.length > 0,
      pendingBid: this.pendingCoach.some(entry => entry.bid), waitingCoach: this.waitingCoach};
    return view;
  }

  apply(action) {
    const state = this.runtime.state(), locked = this.humanBid, deal = this.completed.length;
    // The player's locked bid, applied in turn order: analysed after the bidding (runPendingCoach).
    if (state.phase === 0 && state.actor === 0)
      this.pendingCoach.push({deal, index: this.actions.length, played: action, bid: true});
    if (this.separate) this.coach.apply(action);
    super.apply(action);
    // An earlier seat's RAMI ended the bidding before the player's turn: the locked bid was never shown,
    // so there is no decision to value (tb_analyse answers only the seat to act).
    if (state.phase === 0 && this.runtime.state().phase !== 0 && locked !== null && !this.pendingCoach.length &&
        !this.coaching.some(entry => entry.deal === deal && entry.phase === 0)) {
      this.coaching.push({deal, index: this.actions.length - 1, phase: 0, playedCount: 0, trickSize: 4, status: 'bid-unused',
        played: locked, chosen: null, anchor: null, agree: null, legal: null, gain: null, gainSe: null, gainSePerWorld: null,
        baseEquity: null, worlds: 0, distinct: 0, ess: null, candidates: [], stages: {}, sooli: {}, locations: [], milliseconds: 0});
      this.emit();
    }
  }

  // A decision earlier in this deal: rewind the coach runtime to it, analyse, and replay to now; the
  // cursors are restored as a save's are (seat 0's never moves), so no later bot move changes.
  analyseAt(index, action, deal = this.completed.length - (this.archived ? 1 : 0)) {
    const coach = this.coach, context = coach.context();
    let result, playedCount, trickSize;
    try {
      coach.init(this.cards, this.dealer, this.score);
      this.actions.slice(0, index).forEach(a => coach.apply(a));
      coach.restoreContext(context);
      ({playedCount, trickSize} = coach.state());
      result = coach.analyse(0, action, this.coachWorlds);
    } finally {
      coach.init(this.cards, this.dealer, this.score);
      this.actions.forEach(a => coach.apply(a));
      coach.restoreContext(context);
    }
    if ((result.version ?? 0) < (trainingAnalysisVersion[this.coachBot] ?? 1)) throw new Error('Tämä peliversio ei tue harjoittelua.');
    return coachRecord(result, {deal, index, played: action, playedCount, trickSize});
  }

  // Analyse the pending decisions (bids only when `bids`: they wait for the reveal); returns the new records.
  runPendingCoach({bids = true} = {}) {
    const ready = this.pendingCoach.filter(entry => bids || !entry.bid);
    if (!ready.length) return [];
    this.pendingCoach = this.pendingCoach.filter(entry => !ready.includes(entry));
    const records = ready.map(({deal, index, played}) => this.analyseAt(index, played, deal));
    this.coaching.push(...records);
    this.emit(true);
    return records;
  }

  async submit(action) {
    if (this.revealing) throw new Error('Odota tarjousten paljastamista.');
    if (this.waitingCoach) throw new Error('Jatka valmentajan palautteesta.');
    if (!Number.isInteger(action) || !this.runtime.legalActions(0).includes(action)) throw new Error('Siirto ei ole sallittu.');
    const state = this.runtime.state();
    if (state.phase === 0) return super.submit(action);
    if (state.actor !== 0) throw new Error('Odota omaa vuoroasi.');
    // The move shows at once; the coach values it before the next bot move (pause) or after the bots' turn.
    if (this.pendingCoach.length >= trainingMaxPending) this.runPendingCoach({bids: false});
    this.pendingCoach.push({deal: this.completed.length, index: this.actions.length, played: action});
    this.apply(action);
    await this.advance();
  }

  async advance() {
    // A restored save whose bid was not yet analysed (its reveal has passed), then the bots' turn, then
    // whatever the player did last when no bot moved after it.
    if (this.pendingCoach.some(entry => entry.bid) && this.runtime.state().phase !== 0) this.runPendingCoach();
    await super.advance();
    if (this.pendingCoach.length && !this.revealing && this.runtime.state().phase !== 0) {
      this.runPendingCoach();
      this.update(this.view(false));
    }
  }

  concede() {
    if (!this.concedeAvailable()) throw new Error('Jakoa ei voi luovuttaa nyt.');
    const state = this.runtime.state();
    this.concession = {afterTricks: state.tricks0 + state.tricks1};
    while (this.runtime.state().phase === 1) {
      const action = this.runtime.legalActions(this.runtime.state().actor)[0];
      this.runtime.apply(action); this.actions.push(action);
      if (this.separate) this.coach.apply(action);
    }
    this.archiveIfComplete(); this.emit();
  }
}

// The ranked mode (Tasokoe; ranked.mjs): one pool deal at a time, seats 1-3 Heidi 2.0 from a random replica's
// contexts (the runtime is created with human mask {0}, as the pool was pre-played), no coaching. A dealt deal
// always counts: leaving only pauses it (the save resumes it), and a played index is never drawn again. At the
// deal's end the player's equity change d0 and D (IND) are stored; the view shows only the deal's own result
// (the estimate is shown when the player opens it, app.mjs). Saves: tuppi.browser.ranked.v1 (keys ranked /
// ranked-previous). Ranked deals are never terminal matches (the view's terminal is false) and never enter the
// results or match-record outboxes.
export class RankedSession extends LocalSession {
  constructor(runtime, {pool, poolId, random = rankedRandom, ...hooks} = {}) {
    super(runtime, hooks);
    if (runtime.bot !== pool?.bot || !Array.isArray(runtime.equity) || runtime.equity.length !== 50)
      throw new Error('Tämä peliversio ei tue tasokoetta.');
    this.pool = pool; this.poolId = poolId; this.random = random;
    this.played = []; this.results = []; this.resetAt = 0; this.deal = null; this.exhausted = false;
  }

  // A new series: the first deal.
  begin() { this.drawDeal(); }

  drawDeal() {
    const free = this.pool.deals.length - this.played.length;
    // Every deal played: the last deal stays shown and nothing new is drawn.
    if (free <= 0) { this.exhausted = true; this.emit(); return; }
    const used = new Set(this.played);
    let pick = this.random(free);
    let i = 0;
    for (; i < this.pool.deals.length; i++) if (!used.has(i) && pick-- === 0) break;
    const deal = this.pool.deals[i], j = 1 + this.random(this.pool.K);
    this.played.push(i); this.deal = {i, j};
    this.completed = []; this.concession = null;
    this.start(deal.cards, deal.dealer, deal.score);
  }

  start(cards, dealer, score) {
    this.cards = [...cards]; this.dealer = dealer; this.score = [...score];
    this.actions = []; this.humanBid = null; this.archived = false; this.revealing = false;
    this.runtime.init(cards, dealer, score);
    this.runtime.restoreContext(this.pool.deals[this.deal.i].ctx[this.deal.j - 1]);
    this.captureStartingHand(); this.emit();
  }

  archiveIfComplete() {
    const wasArchived = this.archived;
    super.archiveIfComplete();
    if (wasArchived || !this.archived || !this.deal) return;
    const state = this.runtime.state(), poolDeal = this.pool.deals[this.deal.i];
    const after = [state.score0, state.score1];
    const d0 = rankedDelta0(this.runtime.equity, this.score, after, this.dealer);
    const {par, difference} = rankedDifference(poolDeal, this.deal.j, d0);
    const conceded = this.completed.at(-1)?.conceded ?? null;
    this.results.push({i: this.deal.i, j: this.deal.j, cls: poolDeal.cls, w: poolDeal.w, dealer: this.dealer,
      score: [...this.score], after, d0, par, difference, points: state.points, winnerTeam: state.winnerTeam,
      actions: [...this.actions], ...(conceded ? {conceded} : {})});
    this.completed = this.completed.slice(-1);
  }

  save() {
    return {...super.save(), schema: rankedSaveSchema, pool: this.poolId, K: this.pool.K, n: this.pool.deals.length,
      deal: this.deal ? {...this.deal} : null, played: [...this.played], results: structuredClone(this.results),
      resetAt: this.resetAt};
  }

  restore(save) {
    if (save?.schema !== rankedSaveSchema || save.pool !== this.poolId || save.K !== this.pool.K ||
        save.n !== this.pool.deals.length || !Array.isArray(save.played) || !Array.isArray(save.results) ||
        save.results.length > save.played.length || !Number.isInteger(save.resetAt) || save.resetAt < 0 ||
        save.resetAt > save.results.length || new Set(save.played).size !== save.played.length ||
        save.played.some(i => !Number.isInteger(i) || i < 0 || i >= this.pool.deals.length))
      throw new Error('Tasokokeen tallennus ei sovi tähän jakopakettiin.');
    if ((!Number.isInteger(save.deal?.i) || save.deal.i !== save.played.at(-1) ||
        !Number.isInteger(save.deal.j) || save.deal.j < 1 || save.deal.j > this.pool.K))
      throw new Error('Tasokokeen tallennus on virheellinen.');
    const poolDeal = this.pool.deals[save.deal.i];
    if ((JSON.stringify(save.cards) !== JSON.stringify(poolDeal.cards) || save.dealer !== poolDeal.dealer ||
        JSON.stringify(save.score) !== JSON.stringify(poolDeal.score))) throw new Error('Tasokokeen jako ei täsmää jakopakettiin.');
    this.played = [...save.played]; this.results = structuredClone(save.results); this.resetAt = save.resetAt;
    this.deal = {...save.deal};
    this.exhausted = save.played.length >= this.pool.deals.length && save.archived;
    super.restore(save, rankedSaveSchema);
  }

  view(thinking = false) {
    const view = super.view(thinking);
    view.terminal = false;  // a ranked deal never ends a match: the next pool deal follows
    view.dealNumber = this.results.length + (this.archived ? 0 : 1);
    view.ranked = this.rankedView();
    return view;
  }

  rankedView() {
    const last = this.archived ? this.results.at(-1) : null;
    return {pool: this.poolId, n: this.pool.deals.length, played: this.played.length, results: this.results.length,
      sinceReset: this.results.length - this.resetAt, deal: this.deal ? {...this.deal, startScore: [...this.score], dealer: this.dealer} : null,
      last: last ? {d0: last.d0, score: last.score, after: last.after} : null, exhausted: this.exhausted};
  }

  // Reset the estimate (played deals are not reissued).
  resetEstimate() { this.resetAt = this.results.length; this.emit(); }

  next() {
    if (this.runtime.state().phase !== 2 || !this.archived) throw new Error('Jako on vielä kesken.');
    this.drawDeal();
  }
}

// A uniform integer in [0, n) from the browser's cryptographic generator (rejection sampling).
export function rankedRandom(n) {
  const buffer = new Uint32Array(1), limit = Math.floor(0x100000000 / n) * n;
  do { crypto.getRandomValues(buffer); } while (buffer[0] >= limit);
  return buffer[0] % n;
}
