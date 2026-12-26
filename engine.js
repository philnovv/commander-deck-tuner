// The recommender, in the browser. Mirrors model.py and recommend.py; keep the constants in step.
const LIFT_WEIGHT = 0.5, NEED_WEIGHT = 0.35, STEPS = 400, ROOM_LINE = 0.25, LAND_LINE = 0.25, SHOW = 25, SHOW_LANDS = 5, UNUSUAL = 0.15, TWIN = 0.8, CLOSEST = 100;
const KINDS = ['ramp', 'draw', 'interaction', 'instant', 'wipe', 'protection'], TYPES = ['Creature', 'Instant', 'Sorcery', 'Enchantment', 'Artifact'], COUNTS = [...KINDS, 'counterspell', ...TYPES], CURVE = 8;
const BASICS = ['Plains', 'Island', 'Swamp', 'Mountain', 'Forest', 'Wastes'];

const key = n => n.split(/ \/{1,2} /)[0].trim();
const fold = n => key(n).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[\u2018\u2019]/g, "'");

function parseList(text) {
  const lead = [], cards = {}, raw = {}; let section = '';
  for (let line of text.split(/\r?\n/)) {
    line = line.trim();
    const head = line.match(/^\W*([A-Za-z ]+?)\W*(\(\d+\))?:?$/);
    if (head && /^(commanders?|main|deck|mainboard|companion|sideboard|maybeboard|considering)$/i.test(head[1])) { section = head[1].toLowerCase(); continue; }
    const m = line.match(/^(\d+)x?\s+(.+?)(?:\s+\([A-Za-z0-9]+\).*)?(?:\s+[*#^\[].*)?$/);
    if (!m || /^(sideboard|maybeboard|considering)$/.test(section)) continue;
    // Archidekt writes the card's category at the end, such as [Commander{top}] or [Maybeboard{noDeck}{noPrice}].
    const category = (line.match(/\[([^\]]+)\]/) || ['', ''])[1].split(',')[0];
    if (/^(sideboard|maybeboard|considering)\b|\{noDeck\}/i.test(category)) continue;
    raw[fold(m[2])] ??= line.replace(/^\d+x?\s+/, '');   // as written, so that a chosen printing isn't lost
    if (section.startsWith('commander') || /^commanders?\b/i.test(category)) lead.push(key(m[2])); else cards[key(m[2])] = (cards[key(m[2])] || 0) + +m[1];
  }
  return {lead, cards, raw};
}

function decode(b, T) { const s = atob(b), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return new T(a.buffer); }

// EASE over some of the decks. m holds their cards; on[u] says whether deck u counts; diag is diag(P) for those decks.
class Ease {
  constructor(m, on, diag) {
    this.m = m; this.on = on; this.diag = diag; this.N = 0; const p = this.p = new Float64Array(m.n);
    for (let u = 0; u < on.length; u++) if (on[u]) { this.N++; for (let k = m.start[u]; k < m.start[u + 1]; k++) p[m.items[k]]++; }
    for (let i = 0; i < m.n; i++) p[i] /= this.N;
  }
  // P z, by conjugate gradients on (Z'Z + diag(ridge)) w = z, where Z holds the centred decks.
  solve(z0) {
    const {m, on, p, N} = this, {n, start, items, ridge} = m, M = p.map((v, i) => N * v * (1 - v) + ridge[i]);
    const w = new Float64Array(n), r = z0.slice(), z = r.map((v, i) => v / M[i]), q = z.slice(), Aq = new Float64Array(n);
    let rz = 0, r0 = 0; for (let i = 0; i < n; i++) { rz += r[i] * z[i]; r0 += r[i] * r[i]; }
    for (let it = 0; it < 500; it++) {
      let pq = 0; for (let i = 0; i < n; i++) { pq += p[i] * q[i]; Aq[i] = ridge[i] * q[i]; }
      for (let u = 0; u < on.length; u++) if (on[u]) {
        let s = 0; for (let k = start[u]; k < start[u + 1]; k++) s += q[items[k]];
        for (let k = start[u]; k < start[u + 1]; k++) Aq[items[k]] += s;
      }
      let qA = 0; for (let i = 0; i < n; i++) { Aq[i] -= N * p[i] * pq; qA += q[i] * Aq[i]; }
      const a = rz / qA; let rr = 0, rz2 = 0;
      for (let i = 0; i < n; i++) { w[i] += a * q[i]; r[i] -= a * Aq[i]; rr += r[i] * r[i]; z[i] = r[i] / M[i]; rz2 += r[i] * z[i]; }
      if (rr < 1e-16 * r0) break;
      const be = rz2 / rz; rz = rz2; for (let i = 0; i < n; i++) q[i] = z[i] + be * q[i];
    }
    return w;
  }
  // The same model without deck u. Taking out one deck changes P by a rank-one term, so diag(P) updates exactly.
  without(u) {
    const {m, p, N} = this, z = p.map(v => -v); for (let k = m.start[u]; k < m.start[u + 1]; k++) z[m.items[k]]++;
    const w = this.solve(z), c = N / (N - 1); let h = 0; for (let i = 0; i < m.n; i++) h += w[i] * z[i];
    const on = this.on.slice(); on[u] = 0;
    return new Ease(m, on, this.diag.map((d, i) => d + c * w[i] * w[i] / (1 - c * h)));
  }
  // The prediction p + (x - p) B, written with P: B is EASE's zero-diagonal weights over the share of cards not hidden in training.
  fit(x) { const w = this.solve(x.map((v, i) => v - this.p[i])); return x.map((v, i) => this.p[i] + (v - this.p[i] - w[i] / this.diag[i]) / (1 - this.m.hidden)); }
}

// Nonland cards are scored without looking at the lands, which hint at what a deck cost: see weights() in model.py.
// Lands are scored from the whole deck. So there are two models, and each card's fit comes from its own.
class Pair {
  constructor(whole, spells, land) { this.whole = whole; this.spells = spells; this.land = land; this.on = whole.on; this.p = whole.p; this.N = whole.N; }
  without(u) { return new Pair(this.whole.without(u), this.spells.without(u), this.land); }
  fit(x) { const a = this.whole.fit(x), b = this.spells.fit(x.map((v, i) => this.land[i] ? 0 : v)); return a.map((v, i) => this.land[i] ? v : b[i]); }
  keep(f) { return f.map((v, i) => v + LIFT_WEIGHT * (v - this.p[i])); }
}

// The score of a nonland card: where its fit (v) falls among the cards of its type that real decks run, with the odds of
// that moved by the need for the type. See model.py.
function scored(v, scale, from, need) {
  const at = i => scale[from + i]; let q;
  if (v <= at(0)) q = 0; else if (v >= at(STEPS)) q = 1;
  else { let lo = 0, hi = STEPS; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (at(mid) <= v) lo = mid; else hi = mid; } q = (lo + (v - at(lo)) / (at(hi) - at(lo))) / STEPS; }
  q = Math.min(Math.max(q, .5 / STEPS), 1 - .5 / STEPS);
  const odds = q / (1 - q) * (need / (1 - need)) ** NEED_WEIGHT; return odds / (1 + odds);
}

class Model {
  constructor(d) {
    this.d = d; this.n = d.judged; this.start = decode(d.start, Uint32Array); this.items = decode(d.items, Uint16Array); this.stats = decode(d.stats, Uint16Array); this.ridge = decode(d.ridge, Float64Array); this.scales = decode(d.scales, Float32Array);
    this.cards = {}; this.byFold = {};
    d.rows.forEach(([name, ci, land, gc, legal, roles, pic, cost, instant, mv, group], i) => {
      this.cards[name] = {name, ci, land: !!land, gc: !!gc, legal: !!legal, roles: roles.split(' '), pic, cost, instant: !!instant, mv, group, i: i < this.n ? i : -1}; this.byFold[fold(name)] = name;
    });
    for (const b of BASICS) for (const s of [b, 'Snow-Covered ' + b]) { this.cards[s] = {name: s, ci: '', land: true, gc: false, legal: true, roles: ['land'], cost: '', mv: 0, group: 'Land', i: -1, basic: true}; this.byFold[fold(s)] = s; }
    const land = d.rows.slice(0, this.n).map(r => !!r[2]), all = new Uint8Array(d.scored).fill(1), diag = decode(d.diag, Float64Array), {n, start, items, ridge} = this, {hidden} = d;
    const from = new Uint32Array(start.length), spells = new Uint16Array(items.length); let k = 0;   // the same decks with their lands taken out
    for (let u = 0; u < d.scored; u++) { for (let j = start[u]; j < start[u + 1]; j++) if (!land[items[j]]) spells[k++] = items[j]; from[u + 1] = k; }
    this.main = new Pair(new Ease({n, start, items, ridge, hidden}, all, diag), new Ease({n, start: from, items: spells, ridge, hidden}, all, diag), land);
  }
  // Take in a card that no deck in the data runs, from Scryfall. It gets no fit, but it counts in the list and the curve.
  add(c) {
    const name = key(c.name), face = (c.card_faces || [c])[0], front = (c.type_line || '').split(' // ')[0];
    if (!this.cards[name]) this.cards[name] = {name, ci: c.color_identity.join(''), land: front.includes('Land'), gc: !!c.game_changer, legal: c.legalities.commander === 'legal', roles: ['other'],
      pic: [c.id, c.image_uris ? 1 : (c.card_faces || [c]).length], cost: c.mana_cost || face.mana_cost || '', instant: false, mv: Math.floor(c.cmc), i: -1,
      group: ['Land', 'Creature', 'Planeswalker', 'Battle', 'Instant', 'Sorcery', 'Artifact', 'Enchantment'].find(t => front.includes(t)) || 'Other'};
    this.byFold[fold(name)] ??= name; return name;
  }
  // Cards for a typed fragment: names that start with it, then a word in them, then anywhere. The best fits come first in each.
  search(text, fit, n = 8) {
    const t = fold(text.trimStart()); if (!t) return [];
    const at = Object.entries(this.byFold).flatMap(([f, name]) => {
      const i = f.indexOf(t), c = this.cards[name]; if (i < 0 || !c.legal || this.d.commander.includes(name) || [...c.ci].some(x => !this.d.identity.includes(x))) return [];
      return [[f === t ? 0 : i === 0 ? 1 : /[^a-z0-9]/.test(f[i - 1]) ? 2 : 3, c.i < 0 ? -1 : fit[c.i], c]];
    });
    return at.sort((a, b) => a[0] - b[0] || b[1] - a[1] || (a[2].name < b[2].name ? -1 : 1)).slice(0, n).map(a => a[2]);
  }
  // Decks at least TWIN similar to x.
  twins(x) {
    const out = [], size = x.reduce((a, b) => a + b, 0);
    for (let u = 0; u < this.d.scored; u++) { let both = 0; for (let k = this.start[u]; k < this.start[u + 1]; k++) both += x[this.items[k]]; if (both >= TWIN * (this.start[u + 1] - this.start[u] + size - both)) out.push(u); }
    return out;
  }
}

class Deck {
  constructor(model, list, rules, bracket = 3, locked = []) {
    this.m = model; this.rule = rules.brackets[bracket]; this.fast = new Set(rules.fast_mana); this.locked = new Set(locked);
    this.q = {}; this.unknown = [];
    for (const [c, n] of Object.entries(list)) {
      if (model.d.commander.some(k => fold(k) === fold(c))) continue;
      const name = model.byFold[fold(c)];
      if (name) this.q[name] = (this.q[name] || 0) + n; else this.unknown.push([c, n]);
    }
    this.x = new Float64Array(model.n); for (const c in this.q) { const i = model.cards[c].i; if (i >= 0) this.x[i] = 1; }
    this.names = model.d.rows.slice(0, model.n).map(r => r[0]);
  }
  gcs() { return Object.keys(this.q).filter(c => this.m.cards[c].gc); }
  allowed(c) {
    const k = this.m.cards[c];
    if (this.q[c] || this.m.d.commander.includes(c) || !k.legal || [...k.ci].some(x => !this.m.d.identity.includes(x))) return false;
    if (k.gc) {
      const g = this.gcs(), r = this.rule;
      if (this.fast.has(c) && r.fast_mana !== null && g.filter(x => this.fast.has(x)).length >= r.fast_mana) return false;
      if (r.game_changers !== null && g.length >= r.game_changers) return false;
    }
    return true;
  }
  row(i) { const k = this.m.cards[this.names[i]]; return {...k, score: this.score[i], fit: this.fit[i], popularity: this.p[i], keep: this.keep[i], precon: this.m.d.precon.includes(k.name), unusual: this.p[i] < UNUSUAL && !k.land}; }
  // See lists() in recommend.py: the keep score picks the cuts, and both lists are shown by score. type is one of TYPES, or left out.
  // Nonland adds are all of them, in order: the page shows the first SHOW that are within the price limit.
  lists(land, type) {
    const all = this.names.map((_, i) => i).filter(i => { const c = this.m.cards[this.names[i]]; return c.land === land && (!type || c.group === type); });
    const room = land ? LAND_LINE : ROOM_LINE, n = land ? SHOW_LANDS : SHOW, {score, fit} = this;
    return {adds: all.filter(i => !this.x[i] && this.allowed(this.names[i])).sort((a, b) => score[b] - score[a] || fit[b] - fit[a]).filter(i => !land || score[i] >= LAND_LINE).map(i => this.row(i)),
      cuts: all.filter(i => this.x[i] && !this.locked.has(this.names[i])).sort((a, b) => this.keep[a] - this.keep[b]).slice(0, n).sort((a, b) => score[a] - score[b] || fit[a] - fit[b]).map(i => ({...this.row(i), room: score[i] >= room}))};
  }
  // Like stats() in cards.py, for this deck, the average of the CLOSEST most similar decks by nonland cards, and the average of all decks in on.
  stats(on) {
    const {stats, cards} = this.m, {start, items} = this.m.main.spells.m, K = COUNTS.length, L = K + CURVE + 1, size = this.x.reduce((t, v, i) => t + (this.m.main.land[i] ? 0 : v), 0), all = [], own = new Array(L).fill(0);
    const average = row => { const out = [...row]; out[L - 1] /= Math.max(out.slice(K, L - 1).reduce((a, b) => a + b, 0), 1); return out; };   // total mana value to average
    for (let u = 0; u < on.length; u++) if (on[u]) { let both = 0; for (let k = start[u]; k < start[u + 1]; k++) both += this.x[items[k]]; all.push([both / Math.max(start[u + 1] - start[u] + size - both, 1), average(stats.subarray(u * L, u * L + L))]); }
    const near = [...all].sort((a, b) => b[0] - a[0]).slice(0, CLOSEST), mean = decks => own.map((_, i) => decks.reduce((t, d) => t + d[1][i], 0) / decks.length);
    const similar = mean(near), overall = mean(all);
    for (const [c, n] of Object.entries(this.q)) {
      const k = cards[c]; if (k.land) continue;
      const stops = k.roles.includes('removal') || k.roles.includes('counterspell'), has = [...k.roles, k.group, stops ? 'interaction' : '', stops && k.instant ? 'instant' : ''];
      COUNTS.forEach((r, i) => { if (has.includes(r)) own[i] += n; });
      own[K + Math.min(k.mv, CURVE - 1)] += n; own[L - 1] += n * k.mv;
    }
    // The middle half of the similar decks: what is usual for a deck like this one.
    const column = own.map((_, i) => near.map(d => d[1][i]).sort((a, b) => a - b)), last = near.length - 1;
    return {yours: average(own), similar, average: overall, need: Object.fromEntries(TYPES.map(t => { const i = COUNTS.indexOf(t); return [t, (near.reduce((s, d) => s + (d[1][i] > own[i] ? 1 : d[1][i] === own[i] ? .5 : 0), 0) + 1) / (near.length + 2)]; })), low: column.map(c => c[Math.floor(last / 4)]), high: column.map(c => c[Math.ceil(last * 3 / 4)]), closest: near.length};
  }
  report() {
    // A model that has seen this very deck finds that everything fits, so leave it and its near-copies out.
    let ease = this.m.main; const twins = this.m.twins(this.x);
    for (const u of twins) if (ease.on[u]) ease = ease.without(u);
    this.p = ease.p; this.fit = ease.fit(this.x); this.keep = ease.keep(this.fit);   // keep picks the cuts
    const stats = this.stats(ease.on), {cards: known, scales} = this.m, size = STEPS + 1; this.score = this.fit.slice();
    this.names.forEach((n, i) => {   // lands go by their fit
      const c = known[n]; if (c.land) return;
      const t = TYPES.indexOf(c.group), row = t < 0 ? TYPES.length : t, need = t < 0 ? .5 : stats.need[c.group];
      this.score[i] = scored(this.fit[i], scales, row * size, need); this.keep[i] = scored(this.keep[i], scales, (TYPES.length + 1 + row) * size, need);
    });
    const s = this.lists(false), l = this.lists(true), q = this.q, cards = this.m.cards;
    return {adds: s.adds, cuts: s.cuts, byType: Object.fromEntries(TYPES.map(t => [t, this.lists(false, t)])), landAdds: l.adds, landCuts: l.cuts,
      few: Object.keys(q).filter(n => cards[n].i < 0 && !cards[n].basic).sort(), unknown: this.unknown.map(u => u[0]),
      lands: Object.keys(q).reduce((t, n) => t + (cards[n].land ? q[n] : 0), 0),
      total: Object.values(q).reduce((t, n) => t + n, 0) + this.unknown.reduce((t, u) => t + u[1], 0),
      gameChangers: this.gcs(), fastMana: this.gcs().filter(c => this.fast.has(c)), scoredOn: ease.N, leftOut: twins.length, stats};
  }
}
if (typeof module !== 'undefined') module.exports = {Model, Deck, parseList};
