# Tuned 99

A Commander deck tuner. Paste a Commander decklist exported as plain text and get two ranked lists: cards to add and cards to cut. The page runs entirely in the browser.

Page: https://philnovv.github.io/commander-deck-tuner/

- `index.html` is the page and `engine.js` is the model (EASE, a linear item-to-item recommender).
- `data/` has one file per commander, built from public decklists. These files are generated, so don't edit them by hand.
- `brand/` has the logo, icons, link preview and mana symbols (a subset of the [Mana font](https://github.com/andrewgioia/mana), SIL OFL 1.1).
- Card pictures and US prices load on demand from Scryfall. Canadian prices and stock load from Face to Face Games through Shopify's public Storefront API. This page is not affiliated with the store.

Unofficial Fan Content permitted under the Fan Content Policy. Not approved or endorsed by Wizards. Card images are © Wizards of the Coast.
