# Spatial Sentiment

**Live 3D explorer:** https://maxwelldalrymple.github.io/spatial-sentiment/. Words, phrases, or both, placed by meaning; fly through them, open clumps, read why they group. **Phrase-scoring comparison:** https://maxwelldalrymple.github.io/spatial-sentiment/spans.html

Sentiment read from *where* text sits in an embedding space. Headline results on the Stanford Sentiment Treebank test set:

| method | SST-2 | SST-5 |
|---|---|---|
| adding up word scores (weighted mean) | 71.0% | 34.3% |
| position in the frozen MiniLM space | 81.5% | 43.2% |
| fine-tuned MiniLM (22.7M params, trained on a laptop in 16 min) | 92.0% | 55.2% |

Raw data, embeddings and model weights are not in the repo (several GB). The scripts in `src/` rebuild them; see the sections below. Setup: `pip install -r requirements.txt`.

## Project log

The original idea: tag each word in a sentence with its part of speech (noun, adjective, verb…), then run machine learning on the tags to work out the sentence's sentiment.
Started 2026-12-17.

## Pieces

| File | What it does |
|---|---|
| `src/lexicons.py` | Loads both word lists into `{word: [tags]}` (Penn Treebank tags) |
| `src/compare_lexicons.py` | Compares the two word lists |
| `src/hmm_tagger.py` | Bigram HMM tagger: candidate tags come from the word list, the tag before picks one (Viterbi) |
| `src/eval_tagger.py` | Tagging accuracy on held-out WSJ text |
| `src/sentiment.py` | Sentiment on SST-2 with each tag view, using TF-IDF 1-3 grams and logistic regression → `results.json` |

Run them with `.venv/bin/python src/<file>.py` (Python 3.13 venv, scikit-learn).

## Data (in `data/`, all downloaded 2026-12-17)

- **en-lexicon** (finnlp, MIT): 112k words, Penn tags.
- **Brill** (npm `brill` 3.1.0, MIT): 89.5k words. Its packed data has bugs: `.` is tagged `;`, `!` is tagged `#`, `(` is tagged `)`, and capital "I" is missing. It is used as-is.
- **Penn Treebank sample** (NLTK data): 3,900 tagged WSJ sentences. The tagger learns tag→tag transitions from it.
- **SST-2** (GLUE): 67k labelled movie-review phrases for training, plus 872 dev sentences for scoring.

## Results

**Word lists:** they share 89k words and agree on the top tag for 97.5% of them. en-lexicon looks like Brill plus 22k more words.

**Tagger** (5,784 held-out WSJ words):

| | first tag only | bigram HMM |
|---|---|---|
| en-lexicon, word list only | 94.2% | 94.7% |
| en-lexicon + learned word counts | 94.2% | **95.9%** |
| Brill, word list only | 86.1% | 86.4% |
| Brill + learned word counts | 86.1% | **95.7%** |

With the word list alone, looking at the tag before helps very little, because the list's tag order is too blunt ("a good run" comes out noun-verb).
Adding word→tag counts learned from the treebank fixes this. Both lists then land near 96%.
These scores are a bit flattering, since the lists were partly built from WSJ text.

**Sentiment** (SST-2 dev, 872 sentences; ±1.4% is noise):

| Input to the model | en-lexicon | Brill |
|---|---|---|
| words only, no tags | 81.7% | 81.7% |
| tags only (`DT NN VBZ RB JJ`) | 61.9% | 62.5% |
| `word_TAG` tokens | 81.2% | 81.4% |
| words + tags | 81.2% | 81.4% |
| only adj/adv/verb/noun words (+ negations) | 81.5% | 81.2% |
| only adj/adv words (+ negations) | 74.9% | 74.9% |

Takeaways:
- Tags alone carry a little signal (62% against 51% for always guessing positive), but most of the sentiment is in the words themselves.
- Adding tags to the words neither helps nor hurts, at least for a linear model.
- You can drop function words (the, of, is) for free. Keeping only adjectives and adverbs loses about 7 points, because verbs and nouns carry sentiment too.
- The two word lists tie.

## Next ideas

- Train the tagger on lowercase review-style text: in SST, "i love" gets tagged love/NN, because WSJ rarely says it.
- Trigram tagger (two tags back).
- Sentiment that uses tags for structure: negation scope ("not … good"), or adjective-noun pairs.

---

# Part 2: a sentiment score for every word, from word embeddings (2026-12-17)

Goal: give any word an accurate positive/negative strength from -1 to +1, using its position in an embedding space.

## Pieces

| File | What it does |
|---|---|
| `src/word_ratings.py` | Human word ratings, all rescaled to -1..+1 |
| `src/embed_words.py` | Embeds 52.9k words (rated words + SST vocabulary) with all-MiniLM-L6-v2 (384 numbers each), saved to `data/embeddings/minilm.npz` |
| `src/word_sentiment_bakeoff.py` | Compares the methods → `results_word_sentiment.json` |
| `src/score_words.py` | Trains the winner on all ratings and writes `word_scores.csv` |

## Data (downloaded 2026-12-17)

- **Warriner et al. 2013**: 13.8k words rated 1-9 by people (from a GitHub mirror of the original CSV).
- **NRC VAD v2.1** (2025): 44.7k words, -1..+1. Licensed for non-commercial research and education only, and must not be redistributed.
- **VADER** (MIT): 7.2k single words rated -4..+4 by people.
- **all-MiniLM-L6-v2**: a small modern embedding model, 87 MB, run locally through fastembed/onnxruntime.

## How accuracy is measured

Each method is scored on words it never saw (10-fold cross-validation), using two numbers:
- **r**: how closely the scores track the human ratings (1 = perfectly).
- **sign**: how often it gets positive or negative right on clearly polar words.

**Human ceiling:** the two independent human rating sets, Warriner and NRC, agree with each other at r = 0.81 on the 13.7k words both include. No method can be expected to match people more closely than people match each other.

## Results

| Method | Warriner | NRC VAD | VADER |
|---|---|---|---|
| seed axis (14 seed words, no training) | r .44 / 71% | .39 / 67% | .61 / 80% |
| SentProp (14 seeds spread over neighbours) | .13 / 67% | .09 / 63% | .18 / 72% |
| **kNN average** (k=10 nearest rated words) | .72 / 87% | .70 / 85% | .88 / 94% |
| ridge (one linear "sentiment direction") | .72 / 89% | .61 / 81% | .80 / 91% |
| MLP (Buechel & Hahn 2018) | .76 / 90% | .68 / 83% | .88 / 94% |
| **blend: kNN + MLP (winner)** | **.77 / 91%** | **.73 / 86%** | **.90 / 95%** |

On 3,390 VADER words that neither Warriner nor NRC has, after training on those two: the blend scores r = .80 and 92% sign, while kNN alone scores .80 and 92%.

Takeaways:
- The winner reaches r = .77 against people, about 95% of the human ceiling (.81).
- Spreading scores from a few seed words fails with this model. Its neighbours are about topic, not feeling: "good" and "bad" sit close together. You need thousands of human-rated words, not 14 seeds.
- kNN, the original idea, is nearly as good as the neural net and is the best on unseen words. Blending the two gives the best of both.

## The scale (`word_scores.csv`)

52.9k words, each with a `score` from -1 to +1 and a `band`:

| band | score | words |
|---|---|---|
| strong negative | < -0.5 | 4,134 |
| negative | -0.5 .. -0.15 | 11,983 |
| neutral | -0.15 .. 0.15 | 18,905 |
| positive | 0.15 .. 0.5 | 15,125 |
| strong positive | ≥ 0.5 | 2,754 |

For rated words, the kNN half skips the word's own rating (leave-one-out), but the MLP half was trained on it. Their scores therefore lean slightly toward the human score. The bake-off numbers above are the honest accuracy.
Known weak spots:
- Movie-review words get squashed toward neutral: "overlong" scores -.14 where people say -.67, and "riveting" scores -.13.
- People rate some plain words as pleasant ("movie" +.57).

## Next ideas

- Add movie-review signal: fine-tune the scores on SST-2 phrase labels, so "overlong" and "riveting" land where reviewers would put them.
- Counter-fitting (pushing opposites apart in the embedding) needs antonym and synonym lists.
- Try a bigger embedding model, and plug these word scores into sentence scoring together with the POS tagger (for example, flipping a word's score after "not").

## 3D map (`viz/`)

`src/build_3d_map.py` squashes each word's 384 numbers to 3D (PCA to 50, then t-SNE; about 7 minutes) and saves 50 true nearest neighbours per word → `viz/data.json` + `viz/nbrs.bin`.
`src/build_clusters.py` groups the 3D map into 60 bubbles (k-means) and labels each with its most typical common words → `viz/clusters.json` + `viz/cluster_of.bin`.
To view it, serve `viz/` (tmux session `word-space-server`: `python3 -m http.server 8797`) and open http://localhost:8797.

What you see depends on how far away you are:
- **Zoomed out:** 60 bubbles, each coloured by its words' average sentiment and titled with its 3 most typical words.
- **Flying into a bubble, or clicking it:** the bubble opens into dots. The words nearest you get labels, which never overlap (slider: 20–400 labels at once).
- **Neighbour bubble:** search a word, or click one. It shows that word's 1–50 nearest words (slider), always labelled and listed with their average score. Esc clears it.

- **Focus checkbox:** hides every word and bubble not connected to the selected word. The connected words stay exactly where they are on the map, and the camera doesn't move. The owner's spec, 2026-12-17: no re-layout.
- **Connection-strength checkbox:** writes each connection's strength (cosine similarity in 384-D, 0–1, from `viz/nbrs_sim.bin`) on its line and in the list, and brightens stronger lines.

Strength vs distance: in the full 384-D space, strength (cosine similarity) and distance carry the same information, since for unit vectors distance = √(2 − 2 × strength). In the normal 3D view, on-screen distance only roughly follows strength, because t-SNE warps distances. Read strength from the numbers, not from line length.

The bubbles mix meaning and spelling (one holds un-… words, another dis-… words), because MiniLM reads words in pieces.
The previous words-as-text viewer is kept in `viz/old/`.

### Layout modes

`src/build_layouts.py` → `viz/layouts.json`. The buttons morph the same words between layouts, and each layout has its own 60 bubbles:
- **t-SNE:** keeps neighbours together, but evens everything into a ball.
- **PCA:** the 3 strongest straight directions, unwarped. It's the true shape, but those directions hold only about 7% of the variation.
- **Meaning axes:** left to right = sentiment score; up and depth = the 2 strongest PCA directions.
- **UMAP** (umap-learn 0.6.0, installed 2026-12-18): keeps neighbours plus more of the big picture, giving visible clumps and outlying islands. Cached in `data/embeddings/umap3.npy` (delete it to recompute, about 1 min). It's scaled by the 98th percentile so the far islands don't shrink the main body.
- **Landscape:** a 2D UMAP map, with height = sentiment (hills positive, valleys negative); the grid is 0.
- **Part of speech:** floors for nouns, verbs, adjectives, adverbs and other (most likely en-lexicon tag), each spread by the 2D UMAP. Average |score| by floor: nouns .24, verbs .27, adjectives .28, adverbs .32, so adverbs carry the strongest sentiment.
- **Connection web:** a spring layout seeded from UMAP; lines show each word's 3 strongest connections.
- **PaCMAP** (pacmap 0.9.1, installed 2026-12-18).
- Neighbour tightness (avg distance to the 10 nearest words ÷ avg random-pair distance; lower = neighbours kept closer): UMAP .18, PaCMAP .21, landscape .25, web .26, t-SNE .36, POS .41, axes .48, PCA .49.
- Cached in `data/embeddings/` (umap3, umap2, web3, pacmap3 .npy files).
- The camera refits after a mode switch when nothing is selected.
- The morph is time-based (1.2 s), so it finishes on time even when the page runs at low frame rates.

### Clumps

- **Finding them:** `build_layouts.py` finds the small dense pockets in each layout using HDBSCAN at the finest "leaf" level (min 12 words). That's about 500–1,100 per layout. PCA and meaning axes have the fewest, because they're smooth clouds.
- **Drawn as shapes:** each clump is a soft glowing ellipsoid fitted to its own points (2 standard deviations), coloured by its average sentiment. Dots inside a clump are brighter, and loose dots are dimmer.
- **When they show:** they fade in as you approach (within 75 units), or everywhere with **Hide bubbles** on. Hovering shows the clump's 3 typical words; clicking flies in.
- **Zooming in:** words near the camera light up and get labels whatever their bubble is doing.
- **Click a clump** to open a card in the panel explaining what it is and why it groups. `describe()` in `build_layouts.py` picks one of four kinds:
  - **spelling family:** at least 60% share a starting or inner piece;
  - **shared ending:** at least 60% share an ending;
  - **feeling group:** strong shared tone;
  - **meaning group:** everything else.

  Each card also gives tightness, sentiment, word type and the 18 most typical words.
- **Macro clumps:** each layout's micro clumps are merged into 30 regions (Ward clustering of their centres), each drawn as a big faint rim. They're seen from afar and fade as you enter. Clicking one opens a card with why it groups, the mix of clump types, and every micro clump inside; click a row to open that clump. Micro and macro clumps each have their own on/off switch.
- **Macro notes:** `data/macro_notes/notes_<layout>.json` hold hand-written notes for all 240 macro clumps (theme, why the micro clumps are related, message). They were written 2026-12-18 by Claude helper agents from `input_<layout>.json`, which gives each region's typical words, distinctive common words and micro clumps. A note attaches only while the region's member clumps match `sig_<layout>.json`. If the layouts are recomputed, rerun the export and rewrite any notes that no longer attach. Some writers read only each region's 6–7 biggest micro clumps, so small clumps can be missing from a note.
- **Keyboard flying,** same keys as the hyperspace sim:
  - WASD or arrows: move
  - Space/R: up; C/F: down
  - Shift: faster
  - J/L: turn; I/K: look up and down

  There's no Q/E roll, because the orbit camera keeps up fixed.
- **Connection web:** a slider sets lines per word, from 0 (none) to 10 (every spring).
- **What they are:** many clumps are spelling families (curd · curdled · curdle), because MiniLM reads words as subword pieces. Others are topics (college · university · academic).

## Viewer rules (learned the hard way)

- **"See X" means draw it, not label it** (clumps, 2026-12-18). Text banners for every clump were rejected as ugly, so show structure with shapes, colour and brightness, and keep names in hover tooltips. The rejected version is in `viz/old/index-clump-banners-rejected.html`.

- **Check every new layout for outliers before calling it done** (connection web, 2026-12-18): print the max radius against the 98th percentile for each mode. A few islands at 24× pushed the camera so far out that the mode looked empty. Camera fit uses the 90th-percentile bubble, not the farthest one.

- Any three.js object whose geometry gets replaced after the first draw (neighbour lines, focus dots) must have `frustumCulled = false` or call `geometry.computeBoundingSphere()` after every change. Otherwise three.js keeps the first, empty bounding sphere and hides the object at some camera angles. This bug hit the neighbour lines on 2026-12-17.
- When the owner reports a problem, fix only that problem and keep the design they approved. On 2026-12-17, "lines disappear when rotating" (a culling bug) was followed by a redesign of focus mode into a flat radar chart nobody asked for. It was rejected and reverted, and so was a 3D star re-layout: focus mode must only hide words. Both rejected versions are kept in `viz/old/`. If a redesign seems worth it, ask first.
- Clicking works in screen space: a click on a word's label, or within 10 px of its dot, picks it. Bubble titles are clickable too. Raycasting the tiny dots alone missed clicks on the label text (owner report, 2026-12-17).

## Part 4: Spans — every word run in every sentence, scored many ways (2026-12-18)

**Data.** The Stanford Sentiment Treebank: 11,855 sentences and 239,232 phrases, each rated 0–1 by people. Stanford's server was unreachable, so it came from the Hugging Face copy (`stanfordnlp/sst`, parquet) and lives in `data/sst_full/`. Our older SST-2 copy only says positive or negative and drops neutral phrases, so it can't test strength.

**Pipeline:**
1. **`src/score_tokens.py`** gives every token a score:
   - our word score where we have one (15,772 tokens);
   - the same kNN + MLP model for unknown tokens (3,738: names, rare words, n't…);
   - nothing for punctuation (skipped).
2. **`src/build_spans.py`** takes every span `tokens[i:j]` of every sentence, deduplicated: **1,948,914 spans**. It drops spans that start or end on punctuation and scores each span 19 ways. Product, geometric mean and harmonic mean use score + 1, then shift back.
3. **`src/rank_methods.py`** compares each method with the human score on the 182,126 spans people rated.
4. **`src/embed_spans.py`** embeds every span whole with MiniLM into `data/spans/vecs.npy` (float16, resumable).

**Results** (Spearman rho with human ratings; single words top out at 0.54, our word scale vs Stanford's):

| method | rho | 1 word | 2 | 3–4 | 5–8 | 9–15 | 16+ |
|---|---|---|---|---|---|---|---|
| weighted mean (by word strength) | **.48** | .54 | .54 | .54 | .50 | .43 | .40 |
| midrange | .47 | .54 | .55 | .54 | .49 | .40 | .34 |
| mean | .47 | .54 | .55 | .54 | .49 | .43 | .39 |
| geometric mean | .46 | | | | | | |
| harmonic mean | .46 | | | | | | |
| weighted mean (later words more) | .43 | | | | | | |
| product | .42 | | | | | | |
| sum | .40 | .54 | .55 | .54 | .48 | .41 | .37 |
| median | .39 | | | | | | |
| min / max | .36 / .34 | | | | | | |
| mode (band) | .26 | | | | | | |
| count, range | ~0 | | | | | | |

**Trends:**
- **Averages beat sums.** Letting strong words count more beats everything else.
- **Every method gets worse as spans get longer** (about .54 → .40). Adding up word scores can't see how meaning combines: negation, "but", sarcasm.
- **Count and range carry no sentiment at all.**

Full table in `results_span_methods.json`.

### Test: does a phrase's position in the space beat adding up word scores? (2026-12-18)

`src/span_position_test.py`: each span's own MiniLM vector predicts its human score. Training uses spans from Stanford's train sentences (135,096). Testing uses spans from test sentences (31,391) whose exact text never appears in training. Spearman rho:

| method | all | 1 word | 2 | 3–4 | 5–8 | 9–15 | 16+ | sign right* |
|---|---|---|---|---|---|---|---|---|
| **position: small neural net** | **.63** | .48 | .65 | .68 | .66 | .60 | .56 | 83% |
| position: linear (one sentiment direction) | .61 | .46 | .60 | .63 | .64 | .60 | .56 | 83% |
| position: 10 nearest rated phrases | .53 | .51 | .63 | .61 | .55 | .44 | .35 | 77% |
| words: weighted mean (strength) | .49 | .51 | .55 | .55 | .51 | .43 | .42 | 77% |
| words: mean | .47 | | | | | | | 77% |
| words: sum | .41 | | | | | | | 73% |

\*sign right = positive or negative correct, on spans people clearly felt (|score| > 0.2).

**Result:** yes. The whole-phrase vector beats every word-combining method by a wide margin (.63 vs .49), and it holds up on long phrases (.56 vs .42 at 16+ words), where word sums fade. A single straight direction in the space already gets .61. On single words, though, our word scale is still as good or better (.51 vs .48).

**Caveat:** full sentences ending in "." are excluded, because spans ending on punctuation are dropped. Only 43 test spans are complete sentences, so the 16+ column is the long-text result.

### Phrase map (`viz/spans.html`, http://localhost:8797/spans.html)

- **Data:** `src/build_span_map.py` → `viz/spans/data.json` (79 MB). It's a sample of 120,000 phrases (70,000 that people rated plus 50,000 others) out of 1.95 million.
- **Layouts:** two UMAP layouts, phrases only, and phrases plus all 52,901 words in one shared space.
- **Colour by:**
  - people's rating;
  - position in the space (the neural net);
  - any of the 19 word-combining methods.

  All are shown as percentiles, so each method's colouring is a "separate map".
- **Disagreement view:** colours where a method is too negative or too positive compared with people.
- **Filters:** rated phrases only, and phrase length.
- **Interaction:** search, hover, and a click card with every score. WASD/IJKL flying as in the word map.

### Standard benchmark vs published models (2026-12-18)

`src/benchmark_sst.py`, Stanford test sentences, trained on train sentences plus their rated phrases (the usual setup).

| model | SST-2 (pos/neg) | SST-5 (5 levels) |
|---|---|---|
| **ours: words, weighted mean** | 71.0% | 34.3% |
| **ours: position in space (frozen MiniLM + logistic)** | 81.5% | 43.2% |
| Naive Bayes (Socher et al. 2013) | 81.8% | 41.0% |
| RNTN, Stanford's tree model (2013) | 85.4% | 45.7% |
| CNN (Kim 2014) | ~88% | ~48% |
| Tree-LSTM (Tai et al. 2015) | ~88% | ~51% |
| BERT-large, fine-tuned (2018) | ~95% | ~55% |
| RoBERTa-large, fine-tuned (2019) | ~96% | ~59% |

Published figures are from the papers as remembered, not rerun here. Our earlier TF-IDF baseline (Part 1) was 81.7% on SST-2 dev.

**Reading:** frozen MiniLM position matches 2013-era methods. The gap to modern models comes from fine-tuning: they train the whole network on sentiment, while ours only reads a space built for topic similarity.

### Phrases inside the word-space app (2026-12-18)

The main viewer (`viz/index.html`) has a **Words / Phrases / Words + phrases** switch at the top (`?set=phrases`, `?set=both`). Every feature works for all three sets: layouts, bubbles, micro/macro clumps, cards, neighbours, focus, web lines and flying.

- **phrases:** the 120,000-phrase sample, coloured by position score.
- **both:** all 52,901 words (italic, coloured by word score) plus the 111,729 phrases of 2+ words, in one space.
- **Build:**
  1. `src/make_sets.py`
  2. Then, for each set: `SET=<set> python src/build_3d_map.py && … build_clusters.py && … build_layouts.py`
  - Output goes to `viz/sets/<set>/`, with a cache in `data/sets/<set>/`.
  - `SET` unset = the original word map, unchanged.
- **Differences for phrase sets:**
  - The base layout is UMAP, because t-SNE is too slow at this size.
  - Part-of-speech floors use a phrase's last word.
  - Clump size settings scale with set size.
  - Clump cards skip the spelling analysis.
  - Macro clumps have automatic descriptions only. The hand-written theme notes exist only for words.
- **Macro notes for phrase sets (2026-12-18):** 420 notes in total (30 per layout, for 7 layouts × 2 sets), written by 7 Sonnet subagents.
  - Evidence: `src/make_macro_inputs.py` writes `data/sets/<set>/macro_notes/input_*.json` plus `sig_*.json`.
  - The notes are attached by `src/attach_notes.py`, without rebuilding the layouts.
  - Check: 3,788 quoted items, of which 1 false claim was found and removed (weather words in `both`/umap region 0).

### Fine-tuned MiniLM (2026-12-18)

`src/finetune_minilm.py`: all 22.7M weights of all-MiniLM-L6-v2 were trained on 143,000 treebank train sentences and phrases. Setup: 3 epochs, MSE loss on the 0–1 score, Apple MPS, 16 min. Cut points were picked on validation, and test was scored once.

| model | SST-2 | SST-5 |
|---|---|---|
| frozen MiniLM + logistic (before) | 81.5% | 43.2% |
| **fine-tuned MiniLM (ours)** | **92.0%** | **55.2%** |
| BERT-large (published) | ~95% | ~55% |
| RoBERTa-large (published) | ~96% | ~59% |

Weights are in `data/models/minilm-sst/`; results are in `results_finetune_minilm-sst.json`. Validation scores by epoch (SST-2 / SST-5): 90.5/51.0, 90.6/51.0, 90.7/52.0.

### Viewer redesign (2026-12-18)

The redesign is modelled on the common pattern in Nomic Atlas, Apple Embedding Atlas, TF Embedding Projector, WizMap and kepler.gl. The 3D engine and all its features are unchanged; the backup is `viz/old/index-before-redesign.html` (not in git).

- **Canvas and top bar:** the 3D canvas fills the whole screen. The floating top bar has the dataset switch and search with autocomplete. Search covers items and this layout's regions, and supports arrow keys and Enter.
- **Left rail:** four tabs:
  - Layout: numbered layouts with short descriptions.
  - Layers: regions, micro clumps and bubbles.
  - Display: labels, filters and flying keys.
  - Regions: a filterable list of the 30 regions.
- **Right inspector:** opens only on selection, with cards for a word or phrase, a clump, or a region.
  - The word card shows a sentiment meter (model ▮ vs people ○), score tiles, a link to the word's clump, the neighbour list, and neighbour, focus and strength controls.
- **Bottom of the screen:**
  - Legend with a sentiment histogram.
  - Status line with a Clear link.
  - Zoom in/out, reset and spin buttons.
- **Colours and help:**
  - Colour-blind-safe diverging scale: red, grey, teal.
  - A `?` shortcuts overlay, and a first-visit hint.
- **Shortcuts:** `/` search, `Esc` clear, `H` reset, `[` panel, `1`–`8` layouts, `+`/`-` zoom.
- **Sharing:** links remember the view as `#layout=…&item=…`.
- **Behaviour:** labels avoid the floating panels. On phones the panels become bottom sheets.
