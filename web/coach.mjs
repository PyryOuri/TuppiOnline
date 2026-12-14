// The training tab (Harjoittelu): the coach's feedback as the player reads it. The engine side is
// session.mjs TrainingSession; each decision's stored record (coachRecord) holds Heidi's choice, the
// player's move valued against it on fresh worlds, and Heidi's own search trace.
// Units: changes in the player's team's match-win probability, shown in percentage points.
import {cardLabel, seatNames} from './table.mjs';

// The coach is one constant: Heidi 2.0 (owner 2026-12-13: 'use Heidi 2.0 for both'), the released browser bot
// (mode 7 on the A0 anchor, searched sooli acceptance and play, broad searches FC / E8A / T13). The label comes
// from app.mjs's bot names. 128 fresh worlds per analysis.
export const coachBot = 'heidi20';
export const coachWorlds = 128;
// Opponents a training match may have; the first is the default (the coach's own bot: one runtime). The others
// need a second runtime for the coach (Heidi 1.8 is the fast Heidi).
export const coachOpponents = ['heidi20', 'heidi18', 'nelli20', 'dan11'];
// Verdict thresholds on the loss (Heidi's move minus the player's) in match-win probability: 0.005 / 0.02
// equal the deal analysis's 0.01 / 0.04 in match value (value = 2p - 1), so both views grade alike
// (coordinator decision 2026-12-12; was 0.01 / 0.04 in probability = half as strict). A loss within
// 2 standard errors is never graded.
export const coachThresholds = {inaccuracy: 0.005, mistake: 0.02, z: 2};
export const coachGrades = {same: 'Sama kuin Heidi', unclear: 'Ei selvää eroa', inaccuracy: 'Epätarkka', mistake: 'Virhe',
  info: 'Heidin valinta', forced: 'Ainoa sallittu siirto', unused: 'Tarjous ei tullut voimaan'};

export function coachAction(id) {
  if (id === null || id === undefined) return '–';
  if (id >= 158) return `vaihtokortti ${cardLabel(id - 158)}`;
  if (id === 156) return 'ei soolia';
  if (id === 157) return 'sooli';
  if (id >= 52) return `${id >= 104 ? 'RAMI' : 'NOLO'} ${cardLabel(id % 52)}`;
  return cardLabel(id);
}
const coachPoints = (value, sign = true) => {
  const text = Math.abs(value * 100).toFixed(1).replace('.', ',');
  return sign ? `${value < -0.00005 ? '−' : value > 0.00005 ? '+' : '±'}${text}` : text;
};
export const coachPercent = value => `${Math.round(value * 100)} %`;
export function coachWhere(entry) {
  if (entry.phase === 0) return 'Tarjous';
  if (entry.phase === 3) return 'Soolitarjous';
  if ([4, 5].includes(entry.phase)) return 'Soolivaihto';
  return `Tikki ${Math.floor((entry.playedCount ?? 0) / (entry.trickSize || 4)) + 1}`;
}

export function coachVerdict(entry) {
  if (!entry) return null;
  if (entry.status === 'forced') return 'forced';
  if (entry.status === 'bid-unused') return 'unused';
  if (entry.agree) return 'same';
  if (entry.gain === null || entry.gainSe === null) return 'info';
  const loss = -entry.gain;
  if (loss < coachThresholds.inaccuracy || loss < coachThresholds.z * entry.gainSe) return 'unclear';
  return loss < coachThresholds.mistake ? 'inaccuracy' : 'mistake';
}
// Whether the bots wait for "Jatka" after this feedback (the engine waits only when the move differs).
export function coachShouldPause(entry, onlyMistakes = false) {
  const verdict = coachVerdict(entry);
  return onlyMistakes ? verdict === 'mistake' : !['same', 'forced', 'unused'].includes(verdict);
}

// "Why": templated from the record's numbers only.
function coachReasons(entry) {
  const lines = [], stages = entry.stages ?? {};
  if (entry.status === 'sooli-heuristic') lines.push('Tässä soolin vaiheessa Heidi käyttää sääntöä; arvoja ei lasketa.');
  if (entry.status === 'sooli-play') lines.push('Soolipelissä Heidi valitsee ratkaisijan avulla (onnistumisten määrä, ei voittotodennäköisyys); näytetään vain valinta.');
  if (entry.status === 'bid-unused') lines.push('Aiempi RAMI ratkaisi tarjoukset ennen vuoroasi, joten tarjoustasi ei paljastettu eikä sitä arvioitu.');
  if (entry.status === 'no-world') lines.push('Tilanteeseen ei löytynyt yhtään aiempien siirtojen kanssa sopivaa korttijakoa; näytetään vain Heidin valinta.');
  if (entry.status === 'sooli-offer' && entry.sooli?.searched && entry.sooli.gain !== null && !entry.agree)
    lines.push(`Heidin oma soolihaku (512 jakoa): toinen vastaus ${coachPoints(entry.sooli.gain)} %-yks. (± ${coachPoints(entry.sooli.se, false)}).`);
  if (stages.firstSearched && stages.shortlist?.length) {
    const anchor = stages.shortlist[0].action, kept = stages.firstWinner === anchor;
    lines.push(`Verkon ensisijainen ${entry.phase === 0 ? 'tarjous' : 'siirto'} oli ${coachAction(anchor)}. Heidin haku pelasi ` +
      `${stages.shortlist.length} vaihtoehtoa loppuun 64 jaossa ja ${kept ? 'piti sen' : `vaihtoi siirtoon ${coachAction(stages.firstWinner)}`}.`);
  } else if (['searched', 'single'].includes(entry.status) && entry.anchor !== null)
    lines.push(`Verkon ensisijainen ${entry.phase === 0 ? 'tarjous' : 'siirto'} ${coachAction(entry.anchor)} oli ainoa ehdokas.`);
  const broad = stages.broad;
  if (broad?.scope) {
    const scope = ['', 'tikit 1–4', 'tikit 5–8', 'tikit 9–13'][broad.scope] ?? '';
    const worlds = broad.worlds ? `${broad.worlds} jaossa` : '';
    const tail = broad.tail ? `, viimeiset ${broad.tail} tikkiä tarkasti ratkaisten` : '';
    if (broad.switched && broad.best !== null)
      lines.push(`Heidi 2.0:n laaja haku (${scope}) pelasi kaikki ${broad.candidates ?? ''} sallittua korttia loppuun ${worlds}${tail} ` +
        `ja vaihtoi siirtoon ${coachAction(broad.best)} (${coachPoints(broad.gain)} %-yks. ± ${coachPoints(broad.se ?? 0, false)} verrattuna ` +
        `siirtoon ${coachAction(broad.base)}).`);
    else if (broad.stage1 === 1)
      lines.push(`Heidi 2.0:n laaja haku (${scope}) pelasi kaikki sallitut kortit loppuun ${worlds}${tail}; mikään ei ollut selvästi ` +
        `parempi kuin ${coachAction(broad.base)}, joten haku päättyi ensimmäiseen vaiheeseen.`);
    else if (broad.best !== null)
      lines.push(`Heidi 2.0:n laaja haku (${scope}) pelasi kaikki sallitut kortit loppuun ${worlds}${tail} ja piti siirron ` +
        `${coachAction(broad.base)}` + (broad.best !== broad.base ? ` (paras muu ${coachAction(broad.best)} ${coachPoints(broad.gain)} %-yks. ` +
        `± ${coachPoints(broad.se ?? 0, false)}, ei riittävästi).` : '.'));
  }
  if (stages.h5) lines.push(`Loppupelin luokkahaku vertasi korttiluokkia${stages.h5Winner !== null ? ` ja valitsi ${coachAction(stages.h5Winner)}` : ''}.`);
  if (stages.recheck) lines.push(`256 jaon tarkistus ${stages.recheckWinner !== null && stages.recheckWinner !== entry.anchor ?
    `vaihtoi siirtoon ${coachAction(stages.recheckWinner)}` : 'piti valinnan'}.`);
  if (entry.worlds) lines.push(`Siirtosi arvio: ${entry.worlds} uutta arvottua jakoa (eri jakoja ${entry.distinct}, tehollinen otos ${Math.round(entry.ess ?? 0)}).`);
  if (entry.baseEquity !== null && entry.baseEquity !== undefined)
    lines.push(`Voittotodennäköisyytenne jaon alussa: ${coachPercent(entry.baseEquity)} (ottelutaulukon mukaan).`);
  if (entry.locations?.length) lines.push('Todennäköiset kortit: ' + entry.locations.map(item =>
    `${cardLabel(item.card)} ${seatNames[item.seat].split(' ')[0].toLowerCase()} ${coachPercent(item.share)}`).join(', ') + '.');
  return lines;
}

export function coachPresentation(entry) {
  if (!entry) return null;
  const verdict = coachVerdict(entry);
  const heidi = verdict === 'unused' ? `Lukittu tarjouksesi: ${coachAction(entry.played)}` :
    `Heidi ${entry.agree ? 'pelasi saman' : 'pelaisi'}: ${coachAction(entry.chosen)}`;
  let gap = '';
  if (verdict === 'forced' || verdict === 'unused') gap = '';
  else if (entry.agree) gap = 'Sama siirto kuin Heidillä.';
  else if (entry.gain !== null && entry.gainSe !== null)
    gap = `Siirtosi ${coachAction(entry.played)}: ${coachPoints(entry.gain)} %-yks. Heidin siirtoon verrattuna (± ${coachPoints(entry.gainSe, false)}, keskivirhe).`;
  else gap = `Siirtosi ${coachAction(entry.played)} poikkeaa Heidin valinnasta.`;
  const rows = (entry.candidates ?? []).map(candidate => ({action: candidate.action, label: coachAction(candidate.action),
    prior: candidate.prior === null ? '–' : coachPercent(candidate.prior),
    value: candidate.mean === null ? '–' : `${coachPoints(candidate.mean)}`,
    difference: candidate.gain === null ? '–' : candidate.flags & 1 ? 'Heidin valinta' : `${coachPoints(candidate.gain)} ± ${coachPoints(candidate.se ?? 0, false)}`,
    bar: candidate.gain === null ? 0 : Math.max(-1, Math.min(1, candidate.gain / coachThresholds.mistake)),
    player: Boolean(candidate.flags & 2) || candidate.action === entry.played, heidi: Boolean(candidate.flags & 1),
    offShortlist: !(candidate.flags & (1 | 4 | 16 | 32 | 64))}));
  return {verdict, label: coachGrades[verdict], where: coachWhere(entry), heidi, gap, rows, reasons: coachReasons(entry)};
}

// The deal's feedback in one line (deal end) and as the analysis dialog's list (finished deals).
export function coachDealSummary(entries) {
  const counted = entries.filter(entry => !['forced', 'bid-unused'].includes(entry.status));
  const verdicts = counted.map(coachVerdict);
  const count = (...grades) => verdicts.filter(verdict => grades.includes(verdict)).length;
  const loss = counted.reduce((sum, entry, i) => sum + (['inaccuracy', 'mistake'].includes(verdicts[i]) ? -entry.gain : 0), 0);
  return {decisions: counted.length, good: count('same', 'unclear'), inaccuracies: count('inaccuracy'), mistakes: count('mistake'), loss,
    text: counted.length ? `${counted.length} ${counted.length === 1 ? 'ratkaisu' : 'ratkaisua'}: ${count('same')} samaa kuin Heidi, ` +
      `${count('unclear')} ilman selvää eroa, ${count('inaccuracy')} epätarkkaa, ${count('mistake')} virhettä` +
      (loss > 0 ? `; arvioitu menetys ${coachPoints(loss, false)} %-yks.` : '.') : 'Tässä jaossa ei ollut valittavaa.'};
}
export function coachAnalysisPresentation(entries) {
  const grade = {same: 'good', unclear: 'good', inaccuracy: 'inaccuracy', mistake: 'mistake', info: 'unknown', unused: 'unknown'};
  const items = entries.filter(entry => entry.status !== 'forced').map(entry => {
    const shown = coachPresentation(entry);
    if (shown.verdict === 'unused') return {grade: 'unknown', label: shown.label, text: `${shown.where}: ${coachAction(entry.played)}; aiempi RAMI ratkaisi tarjoukset.`};
    return {grade: grade[shown.verdict], label: shown.label, text: `${shown.where}: ${coachAction(entry.played)}` +
      (entry.agree ? ', sama kuin Heidin valinta.' : `; Heidi valitsisi ${coachAction(entry.chosen)}` +
        (entry.gain !== null && entry.gainSe !== null ? ` (${coachPoints(entry.gain)} %-yks., ± ${coachPoints(entry.gainSe, false)}).` : '.'))};
  });
  return {items, summary: coachDealSummary(entries).text};
}

export const coachCaveat = 'Luvut ovat arvioita: Heidi arpoo jakoja, jotka sopivat siihen, mitä tiesit, ja pelaa ne loppuun pienellä ' +
  'verkolla. Siirtosi arvioidaan eri jaoissa kuin ne, joilla Heidi valitsi. Keskivirhe kertoo vain otantavaihtelusta. Heidi on vahva ' +
  'vertailukohta, ei ratkaisija.';

// The panel beside the table: the latest feedback of this deal, a pending bid note, the deal summary.
// Rebuilt only when its content changes, so an opened "Vaihtoehdot" stays open while the bots play.
let coachDetailsOpen = false;
export function renderCoachPanel(root, training, {onContinue, coachName = 'Heidi', phase = null} = {}) {
  const key = training ? JSON.stringify([training.deal, training.coaching?.length, training.coaching?.at(-1)?.index,
    training.pending, training.pendingBid, training.waitingCoach, phase === 2, coachName]) : '';
  if (root.dataset.key === key && (!training || !root.hidden)) return;
  root.dataset.key = key;
  const element = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className;
    if (text !== undefined) node.textContent = text; return node; };
  if (!training) { root.hidden = true; root.replaceChildren(); return; }
  root.hidden = false;
  const entries = training.coaching ?? [], latest = entries.at(-1), shown = coachPresentation(latest);
  const heading = element('div', 'coach-heading');
  heading.append(element('span', 'eyebrow', `VALMENTAJA · ${coachName.toUpperCase()}`));
  const children = [heading];
  if (training.pending) children.push(element('p', 'coach-pending', `${coachName} arvioi ${training.pendingBid ? 'tarjoustasi' : 'siirtoasi'}…`));
  if (!shown) children.push(element('p', 'muted', 'Palaute näkyy tässä jokaisen siirtosi jälkeen.'));
  else {
    const verdict = element('p', 'coach-verdict'); verdict.dataset.verdict = shown.verdict;
    verdict.append(element('strong', '', shown.label), element('span', 'muted', ` · ${shown.where}`));
    children.push(verdict, element('p', 'coach-heidi', shown.heidi));
    if (shown.gap) children.push(element('p', 'coach-gap', shown.gap));
    if (shown.rows.length > 1) {
      const details = element('details', 'coach-details'), summary = element('summary', '', 'Vaihtoehdot ja perustelut');
      details.open = coachDetailsOpen; details.addEventListener?.('toggle', () => { coachDetailsOpen = details.open; });
      const table = element('table', 'coach-table'), head = element('tr');
      for (const title of ['Siirto', 'Verkko', 'Muutos', 'Ero Heidin siirtoon']) head.append(element('th', '', title));
      const body = element('tbody');
      for (const row of shown.rows) {
        const tr = element('tr', [row.player ? 'player' : '', row.heidi ? 'heidi' : ''].filter(Boolean).join(' '));
        const label = element('td', '', row.label + (row.player ? ' (sinä)' : '') + (row.offShortlist && !row.heidi ? ' · ei Heidin ehdokas' : ''));
        const bar = element('span', row.bar < 0 ? 'coach-bar negative' : 'coach-bar'); bar.style.width = `${Math.round(Math.abs(row.bar) * 40)}px`;
        const difference = element('td', '', row.difference); difference.prepend(bar);
        tr.append(label, element('td', '', row.prior), element('td', '', row.value), difference); body.append(tr);
      }
      const thead = element('thead'); thead.append(head); table.append(thead, body);
      details.append(summary, table);
      const reasons = element('ul', 'coach-reasons');
      for (const line of shown.reasons) reasons.append(element('li', '', line));
      details.append(reasons, element('p', 'coach-note', 'Verkko = Heidin verkon ensivaikutelma. Muutos = arvioitu muutos voittotodennäköisyydessänne (%-yks.).'));
      children.push(details);
    } else if (shown.reasons.length) {
      const details = element('details', 'coach-details'); details.append(element('summary', '', 'Perustelut'));
      details.open = coachDetailsOpen; details.addEventListener?.('toggle', () => { coachDetailsOpen = details.open; });
      const reasons = element('ul', 'coach-reasons'); for (const line of shown.reasons) reasons.append(element('li', '', line));
      details.append(reasons); children.push(details);
    }
  }
  if (phase === 2 && entries.length) children.push(element('p', 'coach-summary', coachDealSummary(entries).text));
  if (training.waitingCoach) {
    const button = element('button', 'primary', 'Jatka'); button.id = 'coach-continue'; button.type = 'button';
    button.onclick = onContinue; children.push(button);
  }
  root.replaceChildren(...children);
}
