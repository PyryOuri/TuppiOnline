// Source: runtime.mjs
import createModule from './runtime/f1dca2f433e4ae66f17380756ba42ef9ac88c214fdf235adeeffc0c17a67179d/tuppi.mjs';

const fields = ['phase', 'actor', 'dealer', 'contract', 'declarer', 'bidCount', 'playedCount',
  'tricks0', 'tricks1', 'score0', 'score1', 'points', 'winnerTeam', 'soolaaja', 'trickSize',
  'terminal', 'given', 'returned'];
const assetsBase = new URL('./runtime/f1dca2f433e4ae66f17380756ba42ef9ac88c214fdf235adeeffc0c17a67179d/', import.meta.url);

async function readAsset(name) {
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
const heidiSearchBots = ['heidi10', 'heidi11', 'heidi12'];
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
const lookaheadBots = ['heidi15', 'heidi16', 'nelli16', 'nelli17', 'nelli18', 'heidi18', 'heidi20', 'nelli20'];
const lookahead = bot => lookaheadBots.includes(bot);
const inferenceBot = bot => heidiSearch(bot) || lookahead(bot);
// The lite bots' saves carry their network cursors (seven context words).
const liteNetBots = ['heidi05', 'nelli11', 'nelli15', 'nelli16', 'nelli17', 'nelli18', 'nelli20'];
// Nelli 1.6's, 1.7's, 1.8's and 2.0's saves also carry the look-ahead cursor (nine context words).
const contextWords = bot => ['nelli16', 'nelli17', 'nelli18', 'nelli20'].includes(bot) ? 9 : liteNetBots.includes(bot) ? 7 : 3;
// Mode 8's root-only suit averaging (tb_configure_sym): Nelli 1.8 and 2.0.
const runtimeBotSym = {nelli18: 2, nelli20: 2};
// Searched sooli acceptance (worlds, margin, z) and sooli play (worlds, kinds, budget, mode_rami,
// mode_return, lambda): tuppi_ai.release20.HEIDI_SOOLI_SEARCH / _PLAY and NELLI20_SOOLI_SEARCH / _PLAY.
const heidiSooli = {search: [512, 0.02, 2.0], play: [64, 7, 20000, 25, 19, 0.3]};
const runtimeBotSooli = {heidi18: heidiSooli, heidi20: heidiSooli,
  nelli20: {search: [128, 0.02, 2.0], play: [64, 7, 20000, 25, 19, 0.3]}};
// Heidi 2.0's broad searches (tuppi_ai.release20.HEIDI20_EARLY), each tb_configure_early_search*'s
// nine doubles: worlds, k, floor, dd_left, stage1, race_c, race_switch, candidates, showing_fix.
const runtimeBotEarly = {heidi20: {
  _tb_configure_early_search: [1024, 0.5, 0.001, 6, 256, 0.0, 2.0, 0, 1],
  _tb_configure_early_search8: [1024, 0.5, 0.0005, 0, 256, 0.0, 0.0, 0, 1],
  _tb_configure_early_search13: [1024, 0.5, 0.0, 0, 256, 0.0, 0.0, 0, 1]}};
// Controller mode (tb_configure_bot) and the model roles each bot loads: 0 rollouts,
// 1 VRPO3 (anchor and likelihood of the older bots, likelihood of Heidi 1.2), 2 the new
// network. Legacy keeps tb_configure's mode 0.
const runtimeBotModes = {legacy: 0, heidi05: 1, heidi10: 2, heidi11: 2, nelli11: 3, heidi12: 4, dan11: 0,
  nelli15: 3, heidi15: 5, heidi16: 7, nelli16: 8, nelli17: 8, nelli18: 8, heidi18: 7, heidi20: 7, nelli20: 8};
const modeRoles = {3: [0, 2], 4: [0, 1, 2], 5: [0, 2], 7: [0, 2], 8: [0, 2]};
const runtimeBotRoles = bot => bot === 'dan11' ? [0, 1, 2] : modeRoles[runtimeBotModes[bot]] ?? [0, 1];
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
const runtimeBotRecords = (manifest, bot) => runtimeBotRoles(bot).map(role =>
  manifest.models.filter(record => record.role === role && (record.set ?? null) === (botSets[bot]?.[role] ?? null)));
const runtimeBotWorlds = bot => bot === 'dan11' || lookahead(bot) ? [64] : [128, 1024];

// The searches of Heidi 1.8 / 2.0 and Nelli 2.0, after tb_configure_bot (and _inference, _sym):
// searched sooli acceptance and play, and Heidi 2.0's broad searches (mode 7 only). A WASM without
// the exports refuses the bot instead of silently playing another one.
function configureBotSearches(runtime, bot) {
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

function inferenceLanes() {
  if (globalThis.crossOriginIsolated !== true || typeof SharedArrayBuffer !== 'function') return 1;
  return Math.max(1, Math.min(4, (globalThis.navigator?.hardwareConcurrency ?? 2) - 1));
}

class Runtime {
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
const analysisStatuses = ['searched', 'forced', 'single', 'sooli-heuristic', 'sooli-offer', 'no-world', 'sooli-play'];
function parseAnalysis(vector, status = vector[1]) {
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

// Source: ranked.mjs
// The ranked mode (Tasokoe): a personal level estimate against Heidi 2.0 with card luck removed by pre-played
// deals (audit_deliverables/tuppi_training_ranked_20261210/RANKED_MODE_PLAN_v2.md; pool and estimator:
// audit_deliverables/tuppi_ranked_pool_20261213, schema tuppi.ranked.pool.v1). Pure helpers shared by the engine
// (session.mjs RankedSession) and the client (app.mjs), so both bundles include this module.
//
// A pool deal i holds the 52 cards in dealt order, dealer, start score, score class, weight w = 1 / r_k of the
// importance-sampled start states, and K replicas: ctx[j-1] (the four seats' Heidi context words of replica j)
// and par[j-1] = [d0, pts0, score0 after, score1 after] of Heidi 2.0 in all four seats. The player gets a random
// unplayed deal and a random replica j: seats 1-3 are Heidi 2.0 from replica j's contexts (human mask {0}).
// D_i = the player's d0 - mean of par[k].d0 over k != j (IND, the pilot's selection); level = mean of w_i D_i;
// interval mean +- 1.96 sd(w D) / sqrt(n), descriptive (the player may look at any time).

// The pool shipped with this release (web/ranked/; the packager caches it for offline play). Replaced only
// together with its bot: a new pool starts a new result series (the old one is kept as the recovery copy).
// Pool: audit_deliverables/tuppi_ranked_pool_20261213 (seed 333683621, K 10, n 1,656 complete deals, verdict POOL_VALID:
// G1 replay, G2 native == WASM on runtime 02234444, G3 nulls); replayed exactly on this release's runtime by
// tests/check_pool_replay.mjs (36 games, traces / scores / contexts / d0).
const rankedPool = {file: 'ranked/ranked_pool_heidi20_94d1f3f924e63964.json',
  sha256: '94d1f3f924e63964a69ac6c2115ae20f3f05a0676cc5712fec9dfff550fc302e', bytes: 2627855, bot: 'heidi20', test: false};
const rankedSaveSchema = 'tuppi.browser.ranked.v1';
// Below this many deals the estimate is not shown as a level (plan section 4.3).
const rankedMinimumDeals = 30;

// Team 0's match-win probability (tuppi_ai.equity.Equity.team0 on the runtime's equity.f64: 25 rows x 2,
// column 1 when team 0 deals) and a deal's change (Equity.delta0: the next deal is dealt by dealer + 1).
function rankedTeam0(equity, score0, score1, dealer) {
  if (score0 >= 52) return 1;
  if (score1 >= 52) return 0;
  const row = score0 === 0 && score1 === 0 ? 0 : score0 > 0 ? Math.floor(score0 / 4) : 12 + Math.floor(score1 / 4);
  return equity[2 * row + (dealer % 2 === 0 ? 1 : 0)];
}
function rankedDelta0(equity, before, after, dealer) {
  return rankedTeam0(equity, after[0], after[1], dealer + 1) - rankedTeam0(equity, before[0], before[1], dealer);
}

// A pool file's structural check (the engine also checks its SHA-256 against rankedPool).
function rankedValidatePool(pool) {
  if (pool?.schema !== 'tuppi.ranked.pool.v1' || pool.bot !== 'heidi20' || !Number.isInteger(pool.K) || pool.K < 2 ||
      !Array.isArray(pool.deals) || pool.deals.length !== pool.n || pool.n < 1 || pool.config?.mode !== 7 ||
      JSON.stringify(pool.config?.humanSeats) !== '[0]')
    throw new Error('Tasokokeen jakopaketti on virheellinen.');
  pool.deals.forEach((deal, index) => {
    const cards = new Set(deal.cards);
    if (deal.i !== index || !Array.isArray(deal.cards) || deal.cards.length !== 52 || cards.size !== 52 ||
        deal.cards.some(c => !Number.isInteger(c) || c < 0 || c > 51) || ![0, 1, 2, 3].includes(deal.dealer) ||
        !Array.isArray(deal.score) || deal.score.length !== 2 || !(deal.w > 0) ||
        !Array.isArray(deal.ctx) || deal.ctx.length !== pool.K || !Array.isArray(deal.par) || deal.par.length !== pool.K ||
        deal.ctx.some(rows => rows.length !== 4 || rows.some(row => row.length !== 3)) ||
        deal.par.some(row => row.length !== 4 || !Number.isFinite(row[0])))
      throw new Error('Tasokokeen jakopaketti on virheellinen.');
  });
  return pool;
}

// The player's D on deal i with replica j (1-based) and the player's own equity change d0.
function rankedDifference(deal, j, d0) {
  const others = deal.par.filter((_, k) => k !== j - 1).map(row => row[0]);
  const par = others.reduce((sum, value) => sum + value, 0) / others.length;
  return {par, difference: d0 - par};
}

// The running estimate over the results since the last reset (results[k].w, .difference).
function rankedEstimate(results, since = 0) {
  const values = results.slice(since).map(result => result.w * result.difference);
  const n = values.length;
  if (!n) return {n, level: null, se: null, low: null, high: null, enough: false};
  const level = values.reduce((sum, value) => sum + value, 0) / n;
  const variance = n > 1 ? values.reduce((sum, value) => sum + (value - level) ** 2, 0) / (n - 1) : null;
  const se = variance === null ? null : Math.sqrt(variance / n);
  return {n, level, se, low: se === null ? null : level - 1.96 * se, high: se === null ? null : level + 1.96 * se,
    enough: n >= rankedMinimumDeals};
}

// Percentage points with a sign, Finnish decimal comma (estimate display).
function rankedPoints(value) {
  if (value === null || value === undefined) return '–';
  const text = Math.abs(value * 100).toFixed(2).replace('.', ',');
  return `${value < -0.000005 ? '−' : value > 0.000005 ? '+' : '±'}${text}`;
}

// Source: session.mjs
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
const localSaveSchema = 'tuppi.browser.save.v1';

function decidedForZero({phase, contract, tricks0, tricks1, score0, score1}) {
  if (phase !== 1 || (!score0 && !score1)) return false;
  const tricks = [tricks0, tricks1], ahead = score0 > 0 ? 0 : 1;
  return contract === 1 ? tricks[1 - ahead] >= 7 : tricks[ahead] >= 7;
}

/* LocalSession is independent of DOM, workers and persistence adapters. */
class LocalSession {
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
function analyseDeal(runtime, deal, seat, {context = null, stopAfterPlayed = 52, expectedTricks = null, progress = () => {}} = {}) {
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

function shuffledDeck() {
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
const trainingSaveSchema = 'tuppi.browser.training.v1';
const trainingCoachBots = ['heidi20'];
// tb_analyse's output version the coach needs: 2 traces Heidi 2.0's broad searches and leaves their counters as
// they were (TuppiAI-trainrank-20261213); a runtime with version 1 cannot coach as Heidi 2.0.
const trainingAnalysisVersion = {heidi20: 2};
// Pending analyses kept in a save: the player's bid plus at most a few cards not yet analysed.
const trainingMaxPending = 6;
const coachRound = value => value === null || value === undefined ? null : Math.round(value * 1e6) / 1e6;
// The analysis as stored per decision (numbers rounded to 1e-6; four most telling card locations).
function coachRecord(result, {deal, index, played, playedCount = 0, trickSize = 4}) {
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

class TrainingSession extends LocalSession {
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
class RankedSession extends LocalSession {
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
function rankedRandom(n) {
  const buffer = new Uint32Array(1), limit = Math.floor(0x100000000 / n) * n;
  do { crypto.getRandomValues(buffer); } while (buffer[0] >= limit);
  return buffer[0] % n;
}

// Source: timeline.mjs
// Timelines for the game viewer (round 16): every decision of a match as one
// step with the whole table after it, built by replaying the match on the
// engine, so the viewer never re-implements the rules.
//
// A match is {deals: [{cards, dealer, score, actions, who?, concededAfterTricks?}]}:
// each deal's 52 dealt cards (seat s holds cards[13s..13s+12]), dealer, the
// score before it, its engine action ids in order, optionally who made each
// move ('human', 'bot' or 'forced') and the tricks completed before a
// concession. A deal still in progress simply ends early.

const SHOW_NOLO = 52, SHOW_RAMI = 104, SOOLI_YES = 157, EXCHANGE = 158;

function validDeal(deal) {
  return deal && Array.isArray(deal.cards) && deal.cards.length === 52 && new Set(deal.cards).size === 52 &&
    deal.cards.every(card => Number.isInteger(card) && card >= 0 && card < 52) &&
    Number.isInteger(deal.dealer) && deal.dealer >= 0 && deal.dealer < 4 &&
    Array.isArray(deal.score) && deal.score.length === 2 && Array.isArray(deal.actions) && deal.actions.length <= 80 &&
    deal.actions.every(Number.isInteger) && (deal.who === undefined || (Array.isArray(deal.who) &&
      deal.who.length === deal.actions.length));
}

// The winning seat of a completed trick: the highest card of the suit led
// (ace lowest in sooli play).
function trickWinner(trick, aceLow = false) {
  const suit = Math.floor(trick[0].card / 13);
  const rank = card => aceLow && card % 13 === 12 ? -1 : card % 13;
  let best = trick[0];
  for (const play of trick.slice(1)) if (Math.floor(play.card / 13) === suit && rank(play.card) > rank(best.card)) best = play;
  return best.seat;
}

// The rising score after a deal (tc_next_score): with nobody up the winner
// goes up; the team up adds; the team down winning resets to 0-0.
function scoreAfter(score, winnerTeam, points) {
  const [s0, s1] = score;
  if (!s0 && !s1) return winnerTeam === 0 ? [points, 0] : [0, points];
  const up = s0 > 0 ? 0 : 1;
  if (winnerTeam !== up) return [0, 0];
  return up === 0 ? [s0 + points, 0] : [0, s1 + points];
}

function table(runtime) {
  return {hands: [0, 1, 2, 3].map(seat => runtime.hand(seat)), bids: runtime.bids(), state: runtime.state()};
}

/* One step at a time, for timelines that grow while a game is played (bot
   games): beginDeal after runtime.init, then step(action) for every move
   (applying it to the runtime). steps and deals are the timeline so far. */
class TimelineBuilder {
  constructor(runtime) { this.runtime = runtime; this.steps = []; this.deals = []; this.current = null; }

  beginDeal(deal) {
    const d = this.deals.length;
    this.current = {deal, d, conceded: deal.concededAfterTricks ?? null, index: 0};
    const step = {deal: d, index: -1, kind: 'start', seat: null, action: null, who: null, trick: [], winner: null,
      ...table(this.runtime)};
    this.steps.push(step);
    this.deals.push({start: this.steps.length - 1, end: this.steps.length - 1, dealer: deal.dealer, score: [...deal.score],
      complete: false, result: null, concededAfterTricks: this.current.conceded});
    return step;
  }

  step(action, who = null) {
    const {deal, d, conceded} = this.current, i = this.current.index++, runtime = this.runtime;
    const before = runtime.state(), seat = before.actor, phase = before.phase;
    try { runtime.apply(action); } catch { throw new Error(`Jaon ${d + 1} siirto ${i + 1} ei ole sallittu.`); }
    const after = table(runtime);
    const step = {deal: d, index: i, seat, action, who, trick: [], winner: null, ...after};
    if (phase === 0) {
      step.kind = 'bid'; step.card = (action - SHOW_NOLO) % 52; step.contract = action >= SHOW_RAMI ? 1 : 0;
      // The bids are revealed together once the last one is locked.
      step.revealed = after.state.phase !== 0;
    } else if (phase === 3) {
      step.kind = 'sooli'; step.accept = action === SOOLI_YES;
    } else if (phase === 4 || phase === 5) {
      step.kind = phase === 4 ? 'give' : 'return'; step.card = action - EXCHANGE;
    } else {
      step.kind = 'card'; step.card = action;
      const history = runtime.history(), size = before.trickSize, n = history.length;
      step.trick = history.slice(n - (n % size || size));
      if (n % size === 0) step.winner = trickWinner(step.trick, before.soolaaja >= 0);
      step.trickNumber = Math.ceil(n / size);
      if (conceded !== null && step.trickNumber > conceded) step.forced = true;
    }
    if (who === 'forced') step.forced = true;
    const info = this.deals[d];
    if (after.state.phase === 2) {
      const final = after.state;
      step.result = {winnerTeam: final.winnerTeam, points: final.points, tricks: [final.tricks0, final.tricks1],
        scoreAfter: scoreAfter(deal.score, final.winnerTeam, final.points)};
      info.complete = true; info.result = step.result;
    }
    this.steps.push(step);
    info.end = this.steps.length - 1;
    return step;
  }
}

function buildTimeline(runtime, match) {
  if (!Array.isArray(match?.deals) || !match.deals.length || match.deals.length > 500)
    throw new Error('Ottelun tiedot ovat puutteelliset.');
  const builder = new TimelineBuilder(runtime);
  match.deals.forEach((deal, d) => {
    if (!validDeal(deal)) throw new Error(`Jaon ${d + 1} tiedot ovat virheelliset.`);
    runtime.init(deal.cards, deal.dealer, deal.score);
    builder.beginDeal(deal);
    deal.actions.forEach((action, i) => builder.step(action, deal.who?.[i] ?? null));
  });
  return {steps: builder.steps, deals: builder.deals};
}

// Source: worker.mjs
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
