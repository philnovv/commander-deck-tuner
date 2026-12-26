// The recommender, in the browser. Mirrors model.py and recommend.py; keep the constants in step.
const STEPS = 400, ROOM_LINE = 0.25, LAND_LINE = 0.25, SHOW = 25, UNUSUAL = 0.15, TWIN = 0.8, CLOSEST = 100;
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

// EASE over some of the decks: see model.py. m holds their cards; on[u] says whether deck u counts; diag is diag(P) for
// those decks. group[u] is the deck's group, and blank[g] flags the cards left blank in group g, which items leaves out.
class Ease {
  constructor(m, on, diag) {
    this.m = m; this.on = on; this.diag = diag; this.N = 0; const {n, blank} = m, size = this.size = blank.map(() => 0), mean = this.mean = blank.map(() => new Float64Array(n)), p = this.p = new Float64Array(n), count = new Float64Array(n);
    for (let u = 0; u < on.length; u++) if (on[u]) { const g = m.group[u]; this.N++; size[g]++; for (let k = m.start[u]; k < m.start[u + 1]; k++) mean[g][m.items[k]]++; }
    for (let i = 0; i < n; i++) { blank.forEach((b, g) => { p[i] += mean[g][i]; if (!b[i]) count[i] += size[g]; if (size[g]) mean[g][i] /= size[g]; }); count[i] = Math.max(count[i], 1); p[i] /= count[i]; }
  }
  // P z, by conjugate gradients on (Z'Z + diag(ridge)) w = z, where Z holds the decks minus the average of their group.
  solve(z0) {
    const {m, on, size, mean} = this, {n, start, items, group, ridge} = m, M = ridge.map((v, i) => mean.reduce((t, a, g) => t + size[g] * a[i] * (1 - a[i]), v));
    const w = new Float64Array(n), r = z0.slice(), z = r.map((v, i) => v / M[i]), q = z.slice(), Aq = new Float64Array(n);
    let rz = 0, r0 = 0; for (let i = 0; i < n; i++) { rz += r[i] * z[i]; r0 += r[i] * r[i]; }
    for (let it = 0; it < 500; it++) {
      const mq = mean.map(a => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * q[i]; return s; });
      for (let i = 0; i < n; i++) Aq[i] = ridge[i] * q[i];
      for (let u = 0; u < on.length; u++) if (on[u]) {
        let s = -mq[group[u]]; for (let k = start[u]; k < start[u + 1]; k++) s += q[items[k]];
        for (let k = start[u]; k < start[u + 1]; k++) Aq[items[k]] += s;
      }
      // Each deck's share of its group's average adds up to nothing, because the centred products of a group sum to 0.
      let qA = 0; for (let i = 0; i < n; i++) qA += q[i] * Aq[i];
      const a = rz / qA; let rr = 0, rz2 = 0;
      for (let i = 0; i < n; i++) { w[i] += a * q[i]; r[i] -= a * Aq[i]; rr += r[i] * r[i]; z[i] = r[i] / M[i]; rz2 += r[i] * z[i]; }
      if (rr < 1e-16 * r0) break;
      const be = rz2 / rz; rz = rz2; for (let i = 0; i < n; i++) q[i] = z[i] + be * q[i];
    }
    return w;
  }
  // The same model without deck u. Taking out one deck changes P by a rank-one term, so diag(P) updates exactly.
  without(u) {
    const {m, size, mean} = this, g = m.group[u], on = this.on.slice(); on[u] = 0; if (size[g] < 2) return new Ease(m, on, this.diag);
    const z = mean[g].map(v => -v); for (let k = m.start[u]; k < m.start[u + 1]; k++) z[m.items[k]]++;
    const w = this.solve(z), c = size[g] / (size[g] - 1); let h = 0; for (let i = 0; i < m.n; i++) h += w[i] * z[i];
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
}

// The score of a nonland card: where its fit (v) falls among the cards of its type that real decks run, from 0 to 1. See model.py.
function scored(v, scale, from) {
  const at = i => scale[from + i]; if (v <= at(0)) return 0; if (v >= at(STEPS)) return 1;
  let lo = 0, hi = STEPS; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (at(mid) <= v) lo = mid; else hi = mid; }
  return (lo + (v - at(lo)) / (at(hi) - at(lo))) / STEPS;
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
    const group = decode(d.group, Uint8Array), blank = d.blank.map(b => { const a = new Uint8Array(n); for (const i of b) a[i] = 1; return a; }), kept = {n, group, blank, ridge, hidden};
    const only = keep => {   // the same decks with only some of their cards
      const from = new Uint32Array(start.length), some = new Uint16Array(items.length); let k = 0;
      for (let u = 0; u < d.scored; u++) { for (let j = start[u]; j < start[u + 1]; j++) if (keep(items[j], u)) some[k++] = items[j]; from[u + 1] = k; }
      return {start: from, items: some};
    };
    const seen = (i, u) => !blank[group[u]][i];
    this.spells = only(i => !land[i]);
    this.main = new Pair(new Ease({...kept, ...only(seen)}, all, diag), new Ease({...kept, ...only((i, u) => !land[i] && seen(i, u))}, all, diag), land);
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
  row(i) { const k = this.m.cards[this.names[i]]; return {...k, score: this.score[i], fit: this.fit[i], popularity: this.p[i], precon: this.m.d.precon.includes(k.name), unusual: this.p[i] < UNUSUAL && !k.land}; }
  // See lists() in recommend.py. type is one of TYPES, or left out. Both lists hold every card, in order: the page shows the
  // first SHOW, leaving out adds over the price limit and cards that are kept.
  lists(land, type) {
    const all = this.names.map((_, i) => i).filter(i => { const c = this.m.cards[this.names[i]]; return c.land === land && (!type || c.group === type); });
    const room = land ? LAND_LINE : ROOM_LINE, {score, fit} = this, up = (a, b) => score[a] - score[b] || fit[a] - fit[b];
    return {adds: all.filter(i => !this.x[i] && this.allowed(this.names[i])).sort((a, b) => up(b, a)).map(i => this.row(i)),
      cuts: all.filter(i => this.x[i] && !this.locked.has(this.names[i])).sort(up).map(i => ({...this.row(i), room: score[i] >= room}))};
  }
  // Like stats() in cards.py, for this deck, the average of the CLOSEST most similar decks by nonland cards, and the average of all decks in on.
  stats(on) {
    const {stats, cards} = this.m, {start, items} = this.m.spells, K = COUNTS.length, L = K + CURVE + 1, size = this.x.reduce((t, v, i) => t + (this.m.main.land[i] ? 0 : v), 0), all = [], own = new Array(L).fill(0);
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
    return {yours: average(own), similar, average: overall, low: column.map(c => c[Math.floor(last / 4)]), high: column.map(c => c[Math.ceil(last * 3 / 4)]), closest: near.length};
  }
  report() {
    // A model that has seen this very deck finds that everything fits, so leave it and its near-copies out.
    let ease = this.m.main; const twins = this.m.twins(this.x);
    for (const u of twins) if (ease.on[u]) ease = ease.without(u);
    this.p = ease.p; this.fit = ease.fit(this.x);
    const stats = this.stats(ease.on), {cards: known, scales} = this.m, size = STEPS + 1; this.score = this.fit.slice();
    this.names.forEach((n, i) => {   // lands go by their fit
      const c = known[n]; if (c.land) return;
      const t = TYPES.indexOf(c.group), row = t < 0 ? TYPES.length : t;
      this.score[i] = scored(this.fit[i], scales, row * size);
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
