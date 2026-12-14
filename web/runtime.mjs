import createModule from './assets/tuppi.mjs';

const fields = ['phase', 'actor', 'dealer', 'contract', 'declarer', 'bidCount', 'playedCount',
  'tricks0', 'tricks1', 'score0', 'score1', 'points', 'winnerTeam', 'soolaaja', 'trickSize',
  'terminal', 'given', 'returned'];
export const assetsBase = new URL('./assets/', import.meta.url);

export async function readAsset(name) {
  const response = await fetch(new URL(name, assetsBase));
  if (!response.ok) throw new Error(`Tiedoston lataus epäonnistui: ${name}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function sha256(bytes) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
    .map(b => b.toString(16).padStart(2, '0')).join('');
}

// Heidi 1.0 and Heidi 1.1 are the same W1024 search and decisions; 1.1 names
// games played on the faster engine (distinct-hand scoring, worker lanes).
// Heidi 1.2 is that search with the new base network (model role 2) as its
// anchor only: the play-inference likelihood model stays VRPO3 (role 1) and the
// rollouts VRPO1 (role 0). Nelli 1.1 is Nelli 1.0 (heidi05, the lite C1H bot) on
// the new network (its policy and its safety net).
// Heidi 1.5 (heidi15) is the look-ahead of controller mode 5 around the
// suit-symmetric network vrpo4sym_v1 (role 2, its anchor): its candidates are
// played out in 64 worlds by the small network vrpo4sym_small_v1 (role 0, also
// its play-inference likelihood model, PIB4). Nelli 1.5 (nelli15) is Nelli 1.1's
// lite C1H bot (mode 3) on vrpo4sym_v1.
export const heidiSearchBots = ['heidi10', 'heidi11', 'heidi12'];
const heidiSearch = bot => heidiSearchBots.includes(bot);
// The look-ahead bots: 64 worlds, PIB4 (tb_configure_inference accepts only 4), lanes
// as the search bots, no anchor-bid option.
// Heidi 1.6 (heidi16) is controller mode 7: Heidi 1.5 plus a complete late-trick
// shortlist (tricks 10-13) and a 256-world re-check (tricks 5-13). Nelli 1.6 (nelli16)
// is mode 8: Nelli 1.5's lite C1H bot plus the 64-world endgame look-ahead in tricks
// 10-13, played out by the small network vrpo4sym_small_v1 (role 0). Both load the sym
// records of roles 0 and 2, run at 64 worlds and PIB4, and use the worker lanes.
// Nelli 1.7 (nelli17) is Nelli 1.6 (mode 8) with the large network P4 (the "p4" role-2
// record, vrpo4sym_p4) instead of vrpo4sym_v1; everything else is Nelli 1.6's.
// Nelli 1.8 (nelli18) is Nelli 1.7 plus root-only Sym2: after tb_configure_bot(8) the runtime
// calls tb_configure_sym(2), so P4's logits are averaged over {identity, swap both colour pairs}
// for the greedy bid or card and the look-ahead's root ranking; same networks, cursors and saves.
// Release of 13 December 2026: Heidi 1.8 (heidi18) is controller mode 7 with the A0 actor as its
// anchor (the "a0" role-2 record, vrpo4sym_a0; role 0 the "sym" small network) and Heidi 1.7's
// searched sooli acceptance and sooli play (tb_configure_sooli_search / _play). Heidi 2.0 (heidi20,
// strong and slow) is Heidi 1.8 plus the three broad searches FC (tricks 1-4, exact 6-trick tail),
// E8A (tricks 5-8) and T13 (tricks 9-13) (tb_configure_early_search / 8 / 13, every legal card a
// candidate, showing fix on). Nelli 2.0 (nelli20) is mode 8 + Sym2 (as Nelli 1.8) on A0 with searched
// sooli acceptance at 128 worlds and searched sooli play at 64. The settings are those of
// tuppi_ai.release20 (TuppiAI-rel20-20261213); none of them draws from a saved cursor, so the save
// formats are Heidi 1.6's (three words) and Nelli 1.8's (nine words).
export const lookaheadBots = ['heidi15', 'heidi16', 'nelli16', 'nelli17', 'nelli18', 'heidi18', 'heidi20', 'nelli20'];
const lookahead = bot => lookaheadBots.includes(bot);
const inferenceBot = bot => heidiSearch(bot) || lookahead(bot);
// The lite bots' saves carry their network cursors (seven context words).
export const liteNetBots = ['heidi05', 'nelli11', 'nelli15', 'nelli16', 'nelli17', 'nelli18', 'nelli20'];
// Nelli 1.6's, 1.7's, 1.8's and 2.0's saves also carry the look-ahead cursor (nine context words).
const contextWords = bot => ['nelli16', 'nelli17', 'nelli18', 'nelli20'].includes(bot) ? 9 : liteNetBots.includes(bot) ? 7 : 3;
// Mode 8's root-only suit averaging (tb_configure_sym): Nelli 1.8 and 2.0.
export const runtimeBotSym = {nelli18: 2, nelli20: 2};
// Searched sooli acceptance (worlds, margin, z) and sooli play (worlds, kinds, budget, mode_rami,
// mode_return, lambda): tuppi_ai.release20.HEIDI_SOOLI_SEARCH / _PLAY and NELLI20_SOOLI_SEARCH / _PLAY.
const heidiSooli = {search: [512, 0.02, 2.0], play: [64, 7, 20000, 25, 19, 0.3]};
export const runtimeBotSooli = {heidi18: heidiSooli, heidi20: heidiSooli,
  nelli20: {search: [128, 0.02, 2.0], play: [64, 7, 20000, 25, 19, 0.3]}};
// Heidi 2.0's broad searches (tuppi_ai.release20.HEIDI20_EARLY), each tb_configure_early_search*'s
// nine doubles: worlds, k, floor, dd_left, stage1, race_c, race_switch, candidates, showing_fix.
export const runtimeBotEarly = {heidi20: {
  _tb_configure_early_search: [1024, 0.5, 0.001, 6, 256, 0.0, 2.0, 0, 1],
  _tb_configure_early_search8: [1024, 0.5, 0.0005, 0, 256, 0.0, 0.0, 0, 1],
  _tb_configure_early_search13: [1024, 0.5, 0.0, 0, 256, 0.0, 0.0, 0, 1]}};
// Controller mode (tb_configure_bot) and the model roles each bot loads: 0 rollouts,
// 1 VRPO3 (anchor and likelihood of the older bots, likelihood of Heidi 1.2), 2 the new
// network. Legacy keeps tb_configure's mode 0.
export const runtimeBotModes = {legacy: 0, heidi05: 1, heidi10: 2, heidi11: 2, nelli11: 3, heidi12: 4, dan11: 0,
  nelli15: 3, heidi15: 5, heidi16: 7, nelli16: 8, nelli17: 8, nelli18: 8, heidi18: 7, heidi20: 7, nelli20: 8};
const modeRoles = {3: [0, 2], 4: [0, 1, 2], 5: [0, 2], 7: [0, 2], 8: [0, 2]};
export const runtimeBotRoles = bot => bot === 'dan11' ? [0, 1, 2] : modeRoles[runtimeBotModes[bot]] ?? [0, 1];
// The native controller has one table of networks per runtime and does not know
// which file is in which role, so every bot names the record of each role it reads:
// models.json's records without a "set" are the VRPO1/VRPO3/VRPO4 networks of the
// older bots, those with "set": "sym" the networks of Heidi 1.5/1.6 and Nelli 1.6 (roles
// 0 and 2) and Nelli 1.5 (role 2), "set": "p4" Nelli 1.7's and 1.8's role 2 (P4; their role 0
// is the "sym" small network), and "set": "a0" the role 2 of Heidi 1.8 / 2.0 and Nelli 2.0 (the A0
// actor; role 0 the "sym" small network). A runtime is created for one bot and never changes it.
const botSets = {heidi15: {0: 'sym', 2: 'sym'}, nelli15: {2: 'sym'}, heidi16: {0: 'sym', 2: 'sym'}, nelli16: {0: 'sym', 2: 'sym'},
  nelli17: {0: 'sym', 2: 'p4'}, nelli18: {0: 'sym', 2: 'p4'},
  heidi18: {0: 'sym', 2: 'a0'}, heidi20: {0: 'sym', 2: 'a0'}, nelli20: {0: 'sym', 2: 'a0'}};
export const runtimeBotRecords = (manifest, bot) => runtimeBotRoles(bot).map(role =>
  manifest.models.filter(record => record.role === role && (record.set ?? null) === (botSets[bot]?.[role] ?? null)));
export const runtimeBotWorlds = bot => bot === 'dan11' || lookahead(bot) ? [64] : [128, 1024];

// The searches of Heidi 1.8 / 2.0 and Nelli 2.0, after tb_configure_bot (and _inference, _sym):
// searched sooli acceptance and play, and Heidi 2.0's broad searches (mode 7 only). A WASM without
// the exports refuses the bot instead of silently playing another one.
export function configureBotSearches(runtime, bot) {
  const module = runtime.m, sooli = runtimeBotSooli[bot];
  if (sooli && (!module._tb_configure_sooli_search || !module._tb_configure_sooli_play ||
      module._tb_configure_sooli_search(...sooli.search) !== 0 || module._tb_configure_sooli_play(...sooli.play) !== 0))
    throw new Error('Tämä peliversio ei tue valittua bottia.');
  for (const [name, values] of Object.entries(runtimeBotEarly[bot] ?? {})) {
    if (!module[name]) throw new Error('Tämä peliversio ei tue valittua bottia.');
    const pointer = runtime.alloc(Float64Array.from(values), 'HEAPF64');
    try { if (module[name](pointer, values.length) !== 0) throw new Error('Tämä peliversio ei tue valittua bottia.'); }
    finally { module._free(pointer); }
  }
}

export function inferenceLanes() {
  if (globalThis.crossOriginIsolated !== true || typeof SharedArrayBuffer !== 'function') return 1;
  return Math.max(1, Math.min(4, (globalThis.navigator?.hardwareConcurrency ?? 2) - 1));
}

export class Runtime {
  // Profile options off by default (the owner's decision to enable): bids 1 takes Heidi 1.0's
  // anchor bid in the show phase without search; singleInference 4 runs a new game at PIB4
  // when it ends up on the single-thread backend. Saves record both (session.mjs).
  static async create({worlds = 1024, bot = 'legacy', humanSeats = [0], inference = 8,
      backend = 'auto', lanes = inferenceLanes(), read = readAsset, progress = () => {},
      bids = 0, singleInference = null} = {}) {
    if (!Object.hasOwn(runtimeBotModes, bot) || !runtimeBotWorlds(bot).includes(worlds)) throw new Error('Bottiasetus ei ole tuettu.');
    if (lookahead(bot)) inference = 4;  // the only budget of modes 5, 7 and 8 (saves record it)
    if (
        !Array.isArray(humanSeats) || humanSeats.some(seat => !Number.isInteger(seat) || seat < 0 || seat > 3) ||
        (inferenceBot(bot) && ![4, 8].includes(inference)) || !['auto', 'single', 'threads'].includes(backend) ||
        ![0, 1].includes(bids) || (bids && !heidiSearch(bot)) || ![null, 4, 8].includes(singleInference) ||
        !Number.isInteger(lanes) || lanes < 1 || lanes > 4)
      throw new Error('Bottiasetus ei ole tuettu.');
    progress('Ladataan bottipaketin tiedot…');
    const metadata = await read('models.json');
    const manifest = JSON.parse(new TextDecoder().decode(metadata));
    if (manifest.schema !== 'tuppi.browser.assets.v1' || manifest.ruleset !== 'project_target_v3')
      throw new Error('Bottipaketin versio ei ole tuettu.');
    const buildMetadata = await read('build.json');
    const build = JSON.parse(new TextDecoder().decode(buildMetadata));
    progress('Ladataan paikallinen pelimoottori…');
    const load = async threaded => {
      const name = threaded ? 'tuppi-thread' : 'tuppi';
      const verified = async file => {
        const record = build.outputs.find(record => record.file === file), bytes = await read(file);
        if (!record || bytes.byteLength !== record.bytes || await sha256(bytes) !== record.sha256)
          throw new Error('Pelimoottorin tarkistus epäonnistui.');
        return bytes;
      };
      const wasm = await verified(name + '.wasm');
      let factory = createModule;
      if (threaded) {
        await verified(name + '.mjs');
        factory = (await import(new URL(name + '.mjs', assetsBase).href)).default;
      }
      const options = {wasmBinary: wasm};
      const pending = Promise.resolve().then(() => factory(options));
      let timer;
      try {
        return await (threaded ? Promise.race([pending, new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('Pelimoottorin käynnistys kesti liian kauan.')), 8000);
        })]) : pending);
      } catch (error) {
        options.PThread?.terminateAllThreads();
        pending.then(module => module.PThread?.terminateAllThreads(), () => {});
        throw error;
      } finally { clearTimeout(timer); }
    };
    let module, threaded = inferenceBot(bot) && backend !== 'single' && (backend === 'threads' || lanes > 1);
    try { module = await load(threaded); }
    catch (error) {
      if (!threaded || backend !== 'auto') throw error;
      threaded = false; module = await load(false);
    }
    const identityBytes = new Uint8Array(metadata.length + buildMetadata.length);
    identityBytes.set(metadata); identityBytes.set(buildMetadata, metadata.length);
    const runtime = new Runtime(module, manifest, await sha256(identityBytes));
    runtime.backend = threaded ? 'threads' : 'single'; runtime.lanes = threaded ? lanes : 1;
    if (heidiSearch(bot) && !threaded && singleInference) inference = singleInference;
    runtime.inferenceCandidates = inferenceBot(bot) ? inference : 0;
    runtime.bidMode = bids;
    try {
      if (module._tb_api_version() !== manifest.api_version) throw new Error('Pelin ja botin versiot eivät täsmää.');
      // Only the networks this bot uses: a Nelli 1.1 game never reads the VRPO3 file, a
      // Heidi 1.2 game reads all three, the older bots never read the new networks, and a
      // Heidi 1.5 game reads only the two suit-symmetric ones (exactly one record per role).
      const matches = runtimeBotRecords(manifest, bot);
      if (matches.some(found => found.length !== 1)) throw new Error('Bottipaketin versio ei ole tuettu.');
      const records = matches.map(([record]) => record);
      for (const record of records) {
        progress(`Ladataan botti ${records.indexOf(record) + 1}/${records.length}…`);
        const bytes = await read(record.file);
        if (!Number.isInteger(record.count) || bytes.byteLength !== record.count * 4 ||
            bytes.byteLength !== record.bytes || await sha256(bytes) !== record.sha256)
          throw new Error('Bottitiedoston tarkistus epäonnistui.');
        const pointer = runtime.alloc(bytes, 'HEAPU8');
        try {
          const result = module._tb_load_model(record.role, record.in_dim, record.config.width,
            record.config.blocks, record.config.encoder, record.count, pointer);
          if (result !== 0) throw new Error(`Botin lataus epäonnistui (${result}).`);
        } finally { module._free(pointer); }
      }
      progress('Valmistellaan pisteytys ja paikallinen haku…');
      const equity = await read(manifest.equity.file);
      if (equity.byteLength !== manifest.equity.bytes || await sha256(equity) !== manifest.equity.sha256)
        throw new Error('Pisteytyspaketin tarkistus epäonnistui.');
      const pointer = runtime.alloc(equity, 'HEAPU8');
      try {
        if (module._tb_configure(worlds, pointer) !== 0) throw new Error('Hakubudjetti ei ole tuettu.');
      } finally { module._free(pointer); }
      // The match-win table (50 doubles) for ranked deals' equity changes (ranked.mjs rankedDelta0).
      runtime.equity = Array.from(new Float64Array(equity.buffer.slice(equity.byteOffset, equity.byteOffset + equity.byteLength)));
      runtime.worlds = worlds;
      runtime.bot = bot;
      if (bot !== 'legacy') {
        const mask = [...new Set(humanSeats)].reduce((value, seat) => value | (1 << seat), 0);
        if (!module._tb_configure_bot || module._tb_configure_bot(runtimeBotModes[bot], mask) !== 0)
          throw new Error('Tämä peliversio ei tue valittua bottia.');
        if (inferenceBot(bot) && (!module._tb_configure_inference ||
            module._tb_configure_inference(inference, runtime.lanes) !== 0))
          throw new Error('Tämä peliversio ei tue valittua bottia.');
        if (bids && (!module._tb_configure_bids || module._tb_configure_bids(bids) !== 0))
          throw new Error('Tämä peliversio ei tue valittua bottia.');
        if (runtimeBotSym[bot] && (!module._tb_configure_sym || module._tb_configure_sym(runtimeBotSym[bot]) !== 0))
          throw new Error('Tämä peliversio ei tue valittua bottia.');
        configureBotSearches(runtime, bot);
      }
      if (bot === 'dan11') {
        if (module._tb_dan_context_words?.() !== 8) throw new Error('Dan 1.1 ei ole tuettu tässä peliversiossa.');
        runtime.danContexts = Array.from({length: 4}, (_, seat) => runtime.buffer(8, (p, read) => {
          if (module._tb_dan_initial_context(seat, p)) throw new Error('Danin tallennustila ei ole tuettu.');
          return Array.from(read(), n => n >>> 0);
        }));
      }
      return runtime;
    } catch (error) { runtime.close(); throw error; }
  }

  constructor(module, manifest, identity) {
    this.m = module; this.manifest = manifest; this.identity = identity;
  }

  // The numerical profile a save is bound to (the execution backend is not part of it).
  profile() {
    return `${this.bot ?? 'legacy'} W${this.worlds}` + (heidiSearch(this.bot) ?
      ` PIB${this.inferenceCandidates ?? 4} bids:${this.bidMode ? 'anchor' : 'search'}` :
      lookahead(this.bot) ? ` PIB${this.inferenceCandidates}` : '');
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.m._tb_dispose?.();
    this.m.PThread?.terminateAllThreads();
  }

  alloc(data, heap = 'HEAP32') {
    const pointer = this.m._malloc(data.byteLength);
    if (!pointer) throw new Error('Laitteen muisti ei riitä.');
    this.m.refreshHeap?.();
    this.m[heap].set(data, pointer / data.BYTES_PER_ELEMENT);
    return pointer;
  }

  buffer(length, callback, heap = 'HEAP32') {
    const bytes = heap === 'HEAPU8' ? 1 : heap === 'HEAPF64' ? 8 : 4;
    const pointer = this.m._malloc(length * bytes);
    if (!pointer) throw new Error('Laitteen muisti ei riitä.');
    try { return callback(pointer, () => {
      this.m.refreshHeap?.();
      return this.m[heap].slice(pointer / bytes, pointer / bytes + length);
    }); }
    finally { this.m._free(pointer); }
  }

  init(cards, dealer = 0, score = [0, 0]) {
    if (!Array.isArray(cards) || cards.length !== 52 || new Set(cards).size !== 52 ||
        cards.some(card => !Number.isInteger(card) || card < 0 || card > 51) ||
        !Number.isInteger(dealer) || dealer < 0 || dealer > 3 || !Array.isArray(score) || score.length !== 2 ||
        score.some(value => !Number.isInteger(value) || value < 0 || value >= 52 || value % 4) ||
        (score[0] && score[1])) throw new Error('Jaon tiedot ovat virheelliset.');
    const pointer = this.alloc(Int32Array.from(cards));
    try {
      if (this.m._tb_init(pointer, dealer, ...score) !== 0) throw new Error('Jaon tiedot ovat virheelliset.');
    } finally { this.m._free(pointer); }
    this.danPending = null; this.danRevision = 0;
    if (this.bot === 'dan11') this.danContexts = this.danContexts.map(row => {
      const p = this.alloc(Int32Array.from(row));
      try {
        if (this.m._tb_dan_reset_deal(p)) throw new Error('Danin tallennustila on virheellinen.');
        return Array.from(this.m.HEAP32.subarray(p / 4, p / 4 + 8), n => n >>> 0);
      } finally { this.m._free(p); }
    });
  }

  legalActions(seat) {
    return this.buffer(210, (pointer, read) => {
      const count = this.m._tb_legal(seat, pointer);
      return Array.from(read().slice(0, count));
    });
  }

  apply(action) {
    if (!Number.isInteger(action) || this.m._tb_apply(action) !== 0) throw new Error('Siirto ei ole sallittu.');
    if (this.bot === 'dan11') {
      if (this.danPending && this.danPending.revision === this.danRevision && this.danPending.action === action)
        this.danContexts[this.danPending.seat] = [...this.danPending.context];
      this.danPending = null; this.danRevision++;
    }
  }

  state() { return Object.fromEntries(fields.map((field, i) => [field, this.m._tb_state(i)])); }
  hand(seat) {
    return this.buffer(14, (pointer, read) => {
      const count = this.m._tb_hand(seat, pointer);
      return Array.from(read().slice(0, count));
    });
  }

  history() {
    return this.buffer(52, (cards, readCards) => this.buffer(52, (seats, readSeats) => {
      const count = this.m._tb_history(cards, seats), c = readCards(), s = readSeats();
      return Array.from({length: count}, (_, i) => ({card: c[i], seat: s[i]}));
    }));
  }

  bids() {
    return this.buffer(4, (cards, readCards) => this.buffer(4, (seats, readSeats) =>
      this.buffer(4, (contracts, readContracts) => {
        const count = this.m._tb_bids(cards, seats, contracts);
        const c = readCards(), s = readSeats(), k = readContracts();
        return Array.from({length: count}, (_, i) => ({card: c[i], seat: s[i], contract: k[i]}));
      })));
  }

  context() { if (this.bot === 'dan11') return this.danContexts.map(row => [...row]);
    return Array.from({length: 4}, (_, seat) =>
    Array.from({length: contextWords(this.bot)}, (_, field) => this.m._tb_context(seat, field) >>> 0)); }
  restoreContext(context) {
    if (this.bot === 'dan11') {
      if (!Array.isArray(context) || context.length !== 4 || context.some(row => !Array.isArray(row) || row.length !== 8 ||
          row.some(v => !Number.isInteger(v) || v < 0 || v > 0xffffffff))) throw new Error('Danin tallennustila on virheellinen.');
      for (const row of context) {
        const p = this.alloc(Int32Array.from(row));
        try { if (this.m._tb_dan_validate_context(p)) throw new Error('Danin tallennustila ei ole tuettu.'); }
        finally { this.m._free(p); }
      }
      this.danContexts = context.map(row => [...row]); this.danPending = null;
      return;
    }
    const lite = liteNetBots.includes(this.bot), words = contextWords(this.bot);
    if (!Array.isArray(context) || context.length !== 4 || context.some(row =>
      !Array.isArray(row) || row.length !== words || row.some(v => !Number.isInteger(v) || v < 0 || v > 0xffffffff)))
      throw new Error('Botin tallennustila on virheellinen.');
    context.forEach((row, seat) => {
      if (this.m._tb_restore_context(seat, ...row.slice(0, 3)) !== 0 ||
          (lite && this.m._tb_restore_net_context(seat, ...row.slice(3, 7)) !== 0) ||
          (words === 9 && this.m._tb_restore_look_context(seat, ...row.slice(7, 9)) !== 0))
        throw new Error('Botin tallennustila ei ole tuettu.');
    });
  }

  choose(seat) {
    if (this.bot === 'dan11' && this.danPending?.seat === seat && this.danPending.revision === this.danRevision)
      return {action: this.danPending.action, values: {...this.danPending.values}, milliseconds: 0};
    const start = performance.now(); let action, proposed = null;
    if (this.bot === 'dan11') {
      if (!Number.isInteger(seat) || seat < 0 || seat > 3) throw new Error('Bottipaikka on virheellinen.');
      const before = this.alloc(Int32Array.from(this.danContexts[seat]));
      try { action = this.buffer(8, (after, read) => {
        const a = this.m._tb_dan_choose_context(seat, before, after);
        if (a >= 0) proposed = Array.from(read(), n => n >>> 0);
        return a;
      }); } finally { this.m._free(before); }
    } else action = this.m._tb_choose(seat);
    if (action < 0 || !this.legalActions(seat).includes(action)) throw new Error(`Botin siirto epäonnistui (${action}).`);
    const values = this.buffer(210, (ids, readIds) => this.buffer(210, (values, readValues) => {
      const count = this.m._tb_values(ids, values), actions = readIds(), prices = readValues();
      return Object.fromEntries(Array.from({length: count}, (_, i) => [actions[i], prices[i]]));
    }, 'HEAPF64'));
    if (proposed) this.danPending = {seat, revision: this.danRevision, action, context: proposed, values: {...values}};
    return {action, values, milliseconds: performance.now() - start};
  }

  // The training tab's coach (tb_analyse): runtimes built before it have no _tb_analyse, and only the look-ahead
  // modes 5-7 answer it. The coach is Heidi 2.0 (heidi20) since the trainrank release; runtimes whose tb_analyse
  // predates version 2 do not trace or protect its broad searches (session.mjs checks the version).
  canAnalyse() {
    return typeof this.m._tb_analyse === 'function' && typeof this.m._tb_analysis_size === 'function' &&
      [5, 6, 7].includes(runtimeBotModes[this.bot]);
  }

  // Heidi's decision for the seat to act (bids in turn order) and the played action valued against it on
  // `worlds` fresh worlds; changes no cursor and no later decision. played: a legal action or -1.
  analyse(seat, played = -1, worlds = 128) {
    if (!this.canAnalyse()) throw new Error('Valmentaja ei ole käytettävissä tässä peliversiossa.');
    if (!Number.isInteger(seat) || !Number.isInteger(played) || !Number.isInteger(worlds) || worlds < 2 || worlds > 512)
      throw new Error('Analyysin asetus on virheellinen.');
    const start = performance.now();
    return this.buffer(this.m._tb_analysis_size(), (pointer, read) => {
      const status = this.m._tb_analyse(seat, played, worlds, pointer);
      if (status < 0) throw new Error(`Valmentajan analyysi epäonnistui (${status}).`);
      return {...parseAnalysis(read(), status), milliseconds: performance.now() - start};
    }, 'HEAPF64');
  }

  features(seat, encoder = 2) {
    return this.buffer(2048, (pointer, read) => {
      const count = this.m._tb_features(seat, encoder, pointer);
      return read().slice(0, count);
    }, 'HEAPU8');
  }

  inference(role, features, rows = 1) {
    const input = this.alloc(features, 'HEAPU8');
    try {
      return this.buffer(rows * 156, (output, read) => {
        if (this.m._tb_inference(role, input, rows, output) !== 0) throw new Error('Mallin arvio epäonnistui.');
        return read();
      }, 'HEAPF32');
    } finally { this.m._free(input); }
  }

  snapshot(seat = 0) {
    const state = this.state();
    return {...state, hand: this.hand(seat), counts: [0, 1, 2, 3].map(s => this.hand(s).length),
      legal: this.legalActions(seat), history: this.history(), bids: this.bids(),
      heapBytes: this.m.HEAPU8.byteLength, worlds: this.worlds};
  }
}

// tb_analyse's output (native/tuppi_browser.c, 320 doubles; NaN = not applicable) as a plain object. Version 2
// (TuppiAI-trainrank-20261213) adds Heidi 2.0's broad search (header 34-39 and 308-312). Values are changes in the analysed seat's team's match-win probability (0…1 scale).
export const analysisStatuses = ['searched', 'forced', 'single', 'sooli-heuristic', 'sooli-offer', 'no-world', 'sooli-play'];
export function parseAnalysis(vector, status = vector[1]) {
  const at = i => Number.isFinite(vector[i]) ? vector[i] : null;
  const integer = i => at(i) === null ? null : Math.round(vector[i]);
  const rows = (offset, stride, count, map) => Array.from({length: Math.max(0, Math.min(count, 8))}, (_, j) => map(offset + stride * j))
    .filter(row => row.action !== null);
  const ncand = integer(11) ?? 0, shortN = integer(13) ?? 0, h5N = integer(17) ?? 0;
  const locations = [];
  for (let card = 0; card < 52; card++) {
    const shares = [0, 1, 2].map(j => at(152 + 3 * card + j) ?? 0);
    if (shares.some(share => share > 0)) locations.push({card, shares});
  }
  return {status: analysisStatuses[status] ?? 'unknown', statusCode: status, version: integer(0), seat: integer(2), phase: integer(3),
    chosen: integer(4), played: integer(5), anchor: integer(6), baseEquity: at(7), worlds: integer(8), worldsUsed: integer(9),
    distinct: integer(10), playedIndex: integer(12), legal: integer(25), agree: at(24) === null ? null : at(24) === 1,
    gain: at(26), gainSe: at(27), gainSePerWorld: at(31), ess: at(30), mode: integer(29), seed: [integer(32), integer(33)],
    candidates: rows(40, 8, ncand, i => ({action: integer(i), prior: at(i + 1), flags: integer(i + 2) ?? 0, mean: at(i + 3),
      gain: at(i + 4), se: at(i + 5), firstMean: at(i + 6), firstGain: at(i + 7)})),
    stages: {firstSearched: at(14) === 1, firstWinner: integer(15), h5: at(16) === 1, h5Winner: integer(18),
      recheck: at(19) === 1, recheckWinner: integer(20),
      shortlist: rows(104, 5, Math.min(shortN, 4), i => ({action: integer(i), prior: at(i + 1), mean: at(i + 2), gain: at(i + 3), se: at(i + 4)})),
      h5Rows: rows(124, 3, Math.min(h5N, 4), i => ({action: integer(i), gain: at(i + 1), se: at(i + 2)})),
      recheckRows: rows(136, 3, 4, i => ({action: integer(i), gain: at(i + 1), se: at(i + 2)}))},
    sooli: {searched: at(21) === 1, gain: at(22), se: at(23),
      play: at(148) === null ? null : {candidates: integer(148), heuristic: integer(149), chosen: integer(150)}},
    // scope 0 none, 1 tricks 1-4 (FC, exact tail), 2 tricks 5-8 (E8A), 3 tricks 9-13 (T13); best / gain / se on the
    // search's own worlds (null after a stage-1 stop that kept mode 7's card); base = mode 7's card before it.
    broad: {scope: integer(34) ?? 0, candidates: integer(35), best: integer(36), gain: at(37), se: at(38), worlds: integer(39),
      switched: at(308) === 1, neff: at(309), stage1: integer(310), tail: integer(311), base: integer(312)},
    locations};
}
