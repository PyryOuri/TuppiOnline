import {Runtime} from './runtime.mjs';
import {LocalSession, TrainingSession, RankedSession, trainingSaveSchema, trainingCoachBots, analyseDeal, shuffledDeck} from './session.mjs';
import {rankedPool, rankedSaveSchema, rankedValidatePool} from './ranked.mjs';
import {buildTimeline, TimelineBuilder} from './timeline.mjs';

let session, generation = 0, delay = 350, running = false, finishReveal, finishCoach;
let checkpointId = 0, durableCheckpoint = Promise.resolve();
const checkpoints = new Map();
const send = (type, payload) => postMessage({type, generation, ...payload});

// A separate instance of this worker analyses finished deals with the best
// bot (full search, 1024 worlds); it never plays a game.
let analysisRuntime = null, analysisContext = null, analysisQueue = Promise.resolve();
async function runAnalysis(data) {
  const report = payload => postMessage({type: 'analysis-progress', id: data.id, ...payload});
  try {
    if (!analysisRuntime) {
      analysisRuntime = await Runtime.create({worlds: 1024, progress: message => report({message})});
      analysisContext = analysisRuntime.context();
    }
    const result = analyseDeal(analysisRuntime, data.deal, data.seat, {context: analysisContext,
      stopAfterPlayed: data.stopAfterPlayed ?? 52, expectedTricks: data.expectedTricks ?? null,
      progress: (done, total) => report({done, total})});
    postMessage({type: 'analysis', id: data.id, result});
  } catch (error) { postMessage({type: 'analysis', id: data.id, error: error.message}); }
}

// A separate instance of this worker builds the game viewer's timelines
// (round 16: replays of recorded games); it never plays a game.
let viewerRuntime = null, viewerQueue = Promise.resolve();
async function runTimeline(data) {
  try {
    if (!viewerRuntime) viewerRuntime = await Runtime.create({worlds: 128,
      progress: message => postMessage({type: 'timeline-progress', id: data.id, message})});
    postMessage({type: 'timeline', id: data.id, timeline: buildTimeline(viewerRuntime, data.match)});
  } catch (error) { postMessage({type: 'timeline', id: data.id, error: error.message}); }
}

// Bot-only games for the viewer (round 16): four bots play a match to 52 on
// this device, and every move goes to the viewer as a timeline step. Each team
// has its own bot (legacy W128/W1024, Nelli 1.0-2.0, Dan 1.1, Heidi 1.0-2.0); a
// runtime per profile follows every move, and the actor's team runtime chooses.
// One game at a time; `delay` paces the moves and can change while it plays.
const botProfiles = {fast: {worlds: 128, bot: 'legacy'}, full: {worlds: 1024, bot: 'legacy'},
  heidi05: {worlds: 128, bot: 'heidi05'}, nelli11: {worlds: 128, bot: 'nelli11'}, dan11: {worlds: 64, bot: 'dan11'},
  heidi10: {worlds: 1024, bot: 'heidi10'}, heidi11: {worlds: 1024, bot: 'heidi11'}, heidi12: {worlds: 1024, bot: 'heidi12'},
  nelli15: {worlds: 128, bot: 'nelli15'}, heidi15: {worlds: 64, bot: 'heidi15'},
  nelli16: {worlds: 64, bot: 'nelli16'}, heidi16: {worlds: 64, bot: 'heidi16'}, nelli17: {worlds: 64, bot: 'nelli17'},
  nelli18: {worlds: 64, bot: 'nelli18'}, heidi18: {worlds: 64, bot: 'heidi18'}, heidi20: {worlds: 64, bot: 'heidi20'},
  nelli20: {worlds: 64, bot: 'nelli20'}};
// Profile -> runtime being created or ready. Each holds its own models and
// WASM memory, so only the current game's (at most two) stay loaded, and
// stopping the game releases them.
const botRuntimes = new Map();
let botGame = null;
function releaseBotRuntimes(keep = []) {
  for (const [name, created] of botRuntimes) if (!keep.includes(name)) {
    botRuntimes.delete(name);
    created.then(runtime => runtime.close(), () => {});
  }
}
async function runBotMatch(data) {
  const game = {id: data.id, stopped: false, delay: Math.max(0, Math.min(5000, data.delay ?? 1000))};
  if (botGame) botGame.stopped = true;
  botGame = game;
  const post = (type, payload) => postMessage({type, id: game.id, ...payload});
  try {
    const teams = Array.isArray(data.teams) && data.teams.length === 2 && data.teams.every(name => name in botProfiles) ? data.teams : ['fast', 'fast'];
    const names = [...new Set(teams)];
    releaseBotRuntimes(names);
    for (const name of names) if (!botRuntimes.has(name)) {
      const created = Runtime.create({...botProfiles[name], humanSeats: [], progress: message => post('botmatch-progress', {message})});
      created.catch(() => { if (botRuntimes.get(name) === created) botRuntimes.delete(name); });
      botRuntimes.set(name, created);
    }
    const runtimes = await Promise.all(names.map(name => botRuntimes.get(name)));
    // A newer game or a stop may have released these runtimes meanwhile.
    if (game.stopped) return;
    const team = teams.map(name => runtimes[names.indexOf(name)]);
    const runtime = runtimes[0], others = runtimes.slice(1), builder = new TimelineBuilder(runtime);
    // An optional starting score (tests start near the end): one side up, in fours, below 52.
    const start = data.score, valid = Array.isArray(start) && start.length === 2 && start.every(v => Number.isInteger(v) && v >= 0 && v < 52 && v % 4 === 0) && !(start[0] && start[1]);
    let score = valid ? [...start] : [0, 0], dealer = crypto.getRandomValues(new Uint8Array(1))[0] % 4;
    // An optional deal limit (tests): the match ends after that many deals.
    const limit = Number.isInteger(data.deals) && data.deals > 0 ? Math.min(data.deals, 500) : 500;
    for (let d = 0; d < limit && !game.stopped; d++) {
      const deal = {cards: shuffledDeck(), dealer, score: [...score], actions: []};
      for (const r of runtimes) r.init(deal.cards, dealer, score);
      post('botmatch-step', {step: builder.beginDeal(deal), info: builder.deals.at(-1), deal: {cards: deal.cards, dealer, score: [...score]}});
      while (!game.stopped && runtime.state().phase !== 2) {
        await new Promise(resolve => setTimeout(resolve, game.delay));
        if (game.stopped) break;
        const actor = runtime.state().actor, {action} = team[actor % 2].choose(actor);
        post('botmatch-step', {step: builder.step(action, 'bot'), info: builder.deals.at(-1)});
        for (const r of others) r.apply(action);
      }
      if (game.stopped) break;
      score = builder.deals.at(-1).result.scoreAfter; dealer = (dealer + 1) % 4;
      if (score[0] >= 52 || score[1] >= 52 || d === limit - 1) { post('botmatch-end', {score}); break; }
      await new Promise(resolve => setTimeout(resolve, game.delay * 2));
    }
  } catch (error) { post('botmatch-error', {error: error.message}); }
  finally { if (botGame === game) botGame = null; }
}

// The ranked mode's deal pool (ranked.mjs rankedPool): fetched once, checked against its SHA-256 and structure.
let rankedPoolLoaded = null;
async function loadRankedPool() {
  if (!rankedPoolLoaded) rankedPoolLoaded = (async () => {
    const response = await fetch(new URL('./' + rankedPool.file, import.meta.url));
    if (!response.ok) throw new Error('Tasokokeen jakopaketin lataus epäonnistui.');
    const bytes = new Uint8Array(await response.arrayBuffer());
    const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (digest !== rankedPool.sha256) throw new Error('Tasokokeen jakopaketin tarkistus epäonnistui.');
    return rankedValidatePool(JSON.parse(new TextDecoder().decode(bytes)));
  })().catch(error => { rankedPoolLoaded = null; throw error; });
  return rankedPoolLoaded;
}

self.onmessage = async ({data}) => {
  if (data.type === 'analyse') { analysisQueue = analysisQueue.then(() => runAnalysis(data)); return; }
  if (data.type === 'botmatch-start') { runBotMatch(data); return; }
  if (data.type === 'botmatch-delay') { if (botGame?.id === data.id && Number.isFinite(data.delay)) botGame.delay = Math.max(0, Math.min(5000, data.delay)); return; }
  if (data.type === 'botmatch-stop') {
    if (botGame?.id === data.id) botGame.stopped = true;
    if (!botGame || botGame.stopped) releaseBotRuntimes();
    return;
  }
  if (data.type === 'timeline') { viewerQueue = viewerQueue.then(() => runTimeline(data)); return; }
  if (data.type === 'checkpoint-saved' && data.generation === generation) {
    const pending = checkpoints.get(data.checkpointId);
    if (pending) { checkpoints.delete(data.checkpointId); data.error ? pending.reject(new Error(`Tallennus keskeytyi: ${data.error}`)) : pending.resolve(); }
    return;
  }
  if (data.type === 'reveal-done' && data.generation === generation && finishReveal) {
    const finish = finishReveal; finishReveal = null; finish(); return;
  }
  // The player has read the coach's feedback (training matches).
  if (data.type === 'coach-continue' && data.generation === generation) {
    const finish = finishCoach; finishCoach = null; finish?.(); return;
  }
  if (data.type === 'delay' && session && data.generation === generation) {
    if (Number.isFinite(data.delay)) delay = Math.max(0, Math.min(3000, data.delay));
    return;
  }
  if (running) { send('error', {message: 'Odota botin vuoroa.'}); return; }
  running = true;
  try {
    if (data.type === 'init') {
      generation = data.generation; delay = data.delay ?? 350;
      const training = data.mode === 'training', ranked = data.mode === 'ranked';
      const schema = training ? trainingSaveSchema : ranked ? rankedSaveSchema : 'tuppi.browser.save.v1';
      if (data.save && data.save.schema !== schema) throw new Error('Tallennus ei sovi tähän pelitapaan.');
      const pool = ranked ? await loadRankedPool() : null;
      // Ranked: Heidi 2.0 at the pool's configuration (64 worlds, PIB4, the person at seat 0).
      if (ranked && (data.save?.bot ?? data.bot) !== pool.bot) throw new Error('Tasokokeen botti ei täsmää jakopakettiin.');
      send('loading', {message: 'Ladataan paikallinen botti…'});
      const runtime = await Runtime.create({worlds: data.worlds, bot: data.save?.bot ?? data.bot ?? 'legacy',
        inference: data.save ? (data.save.inference ?? 4) : (data.inference ?? 8),
        bids: data.save ? (data.save.bids ?? 0) : (data.bids ?? 0),
        singleInference: data.save ? null : (data.singleInference ?? null),
        progress: message => send('loading', {message})});
      // Training: the coach analyses in the game runtime when the opponents are its own bot, otherwise
      // in a second runtime (64 worlds, the person at seat 0) that follows the game.
      let coach = null;
      const coachBot = data.save?.coachBot ?? data.coachBot;
      if (training) {
        if (!trainingCoachBots.includes(coachBot)) throw new Error('Valmentajaa ei tunnisteta.');
        // Feature detection: runtimes built before the coach have no tb_analyse.
        if (typeof runtime.m._tb_analyse !== 'function') throw new Error('Tämä peliversio ei tue harjoittelua.');
        send('loading', {message: 'Ladataan valmentaja…'});
        coach = runtime.bot === coachBot ? runtime : await Runtime.create({worlds: 64, bot: coachBot, humanSeats: [0],
          progress: message => send('loading', {message})});
      }
      const Session = training ? TrainingSession : ranked ? RankedSession : LocalSession;
      session = new Session(runtime, {
        ...(training ? {coach, coachBot, worlds: data.save?.coachWorlds ?? data.coachWorlds ?? 128,
          waitCoach: () => new Promise(resolve => { finishCoach = resolve; })} : {}),
        ...(ranked ? {pool, poolId: rankedPool.sha256} : {}),
        checkpoint: save => {
          const id = ++checkpointId;
          durableCheckpoint = new Promise((resolve, reject) => checkpoints.set(id, {resolve, reject}));
          durableCheckpoint.catch(() => {});
          send('checkpoint', {save, checkpointId: id});
        },
        update: view => send('view', {view}),
        // `spent`: milliseconds the session already used before this bot move (the coach's analysis), taken
        // off the pacing delay.
        pause: async (spent = 0) => { await durableCheckpoint; await new Promise(resolve => setTimeout(resolve, Math.max(0, delay - spent))); },
        reveal: () => {
          const shown = new Promise(resolve => { finishReveal = resolve; });
          return Promise.all([durableCheckpoint, shown]);
        },
      });
      if (data.save) { session.restore(data.save); await session.advance(); }
      else if (ranked) { session.begin(); await session.advance(); }
      else session.start(shuffledDeck());
      await durableCheckpoint; send('ready', {});
    } else if (!session || data.generation !== generation) {
      throw new Error('Peli ei ole vielä valmis.');
    } else if (data.type === 'submit') {
      await session.submit(data.action);
    } else if (data.type === 'concede') {
      session.concede();
    } else if (data.type === 'next') {
      if (session instanceof RankedSession) { session.next(); await session.advance(); }
      else session.next(shuffledDeck());
    } else if (data.type === 'ranked-reset' && session instanceof RankedSession) {
      session.resetEstimate();
    }
    await durableCheckpoint;
  } catch (error) { send('error', {message: error.message}); }
  finally { running = false; }
};
