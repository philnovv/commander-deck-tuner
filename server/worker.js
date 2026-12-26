// Loads one public Archidekt deck for the Tuned 99 page, since Archidekt's API doesn't answer other websites' pages.
// GET /archidekt/<deck number> gives the deck as text. Runs on Cloudflare Workers, which serves the page's own files first;
// the settings are in ../wrangler.jsonc.
const SITES = {
  async archidekt(id) {
    const r = await fetch(`https://archidekt.com/api/decks/${id}/`, {headers: {'User-Agent': 'deck-link-loader/1.0', Accept: 'application/json'}, cf: {cacheEverything: true, cacheTtlByStatus: {'200-299': 60, '400-599': 0}}});
    if ([401, 403, 404].includes(r.status)) return [404, 'not found'];
    if (!r.ok) return [502, 'Archidekt did not answer'];
    const deck = await r.json(), out = new Set((deck.categories || []).filter(c => !c.includedInDeck).map(c => c.name)), lead = [], main = [];
    for (const c of deck.cards) {
      const home = (c.categories || [])[0], k = c.card;   // the first category is where the card is kept
      if (c.deletedAt || !(c.quantity > 0) || out.has(home) || /^(sideboard|maybeboard)$/i.test(home || '')) continue;
      const line = `${c.quantity} ${k.oracleCard.name}${k.edition?.editioncode && k.collectorNumber ? ` (${k.edition.editioncode.toUpperCase()}) ${k.collectorNumber}${c.modifier === 'Foil' ? ' *F*' : ''}` : ''}`;
      (home === 'Commander' ? lead : main).push(line);
    }
    return [200, `${lead.length ? `Commander\n${lead.join('\n')}\n\n` : ''}Deck\n${main.join('\n')}\n`];
  },
};

export default {
  async fetch(request, env) {
    const answer = (status, text) => new Response(text, {status, headers: {'Content-Type': 'text/plain; charset=utf-8', 'Access-Control-Allow-Origin': env.PAGE, Vary: 'Origin'}});
    // Only for the page: a person pastes a link, and one deck is loaded. Not a way to read decks in bulk.
    // Browsers send no Origin from the page on this same address, but they do say that the request is same-origin.
    const [, site, id] = new URL(request.url).pathname.match(/^\/([a-z]+)\/(\d{1,12})$/) || [];
    if (!Object.hasOwn(SITES, site || '')) return answer(404, 'not found');
    if (request.method !== 'GET' || (request.headers.get('Origin') !== env.PAGE && request.headers.get('Sec-Fetch-Site') !== 'same-origin')) return answer(403, 'only for the Tuned 99 page');
    if (env.LIMIT && !(await env.LIMIT.limit({key: request.headers.get('CF-Connecting-IP') || 'none'})).success) return answer(429, 'too many decks at once');
    try { return answer(...await SITES[site](id)); } catch { return answer(502, 'the deck could not be read'); }
  },
};
