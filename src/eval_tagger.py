"""Tagging accuracy of the bigram HMM tagger with each word list.

Transitions learn from WSJ files 1-179; tuning uses 160-179; the score is on files 180-199.
Caveat: both word lists were partly built from WSJ text, so these numbers flatter them a little.
"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hmm_tagger import read_treebank, BigramHMMTagger
from lexicons import load_en_lexicon, load_brill

tb = read_treebank()
files = sorted(tb)
train = [s for f in files[:160] for s in tb[f]]
tune = [s for f in files[160:180] for s in tb[f]]
test = [s for f in files[180:] for s in tb[f]]


def accuracy(tagger, sents, context=True):
    right = total = unk_right = unk = 0
    for s in sents:
        words = [w for w, _ in s]
        out = tagger.tag(words) if context else tagger.tag_no_context(words)
        for (w, gold), (_, guess) in zip(s, out):
            total += 1; right += gold == guess
            if not tagger.candidates(w)[1]:
                unk += 1; unk_right += gold == guess
    return right / total, unk, (unk_right / unk if unk else float("nan"))


print(f"train {len(train)} sents, tune {len(tune)}, test {len(test)} "
      f"({sum(map(len, test)):,} words)\n")
for name, lex in (("en-lexicon", load_en_lexicon()), ("brill", load_brill())):
  for learn in (False, True):
    best = max((accuracy(BigramHMMTagger(lex, decay=d, learn_counts=learn).train(train), tune)[0], d)
               for d in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8))
    d = best[1]
    tagger = BigramHMMTagger(lex, decay=d, learn_counts=learn).train(train + tune)
    acc, unk, unk_acc = accuracy(tagger, test)
    base, _, _ = accuracy(tagger, test, context=False)
    mode = "list + learned counts" if learn else "word list only"
    print(f"{name:11} {mode:22} first-tag only: {base:.1%}   bigram HMM: {acc:.1%}   "
          f"(decay {d}, unknown words {unk}, {unk_acc:.0%} right)")
    for sent in ("I run every morning .", "It was a good run .",
                 "I love this movie .", "I hate how long the run felt ."):
        print("   ", " ".join(f"{w}/{t}" for w, t in tagger.tag(sent.split())))
