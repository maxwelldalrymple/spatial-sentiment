"""Bigram HMM part-of-speech tagger.

Each word gets candidate tags from a word list (en-lexicon or Brill).
The tag before it picks the most likely one:
    score(tag_i) = log P(tag_i | tag_{i-1}) + log P(tag_i | word) - log P(tag_i)
P(tag | tag before) is learned from the Penn Treebank sample.
P(tag | word) comes from the word list's order (first tag = most common).
Viterbi finds the best tag sequence for the whole sentence.
"""
import math, re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
START, END = "<s>", "</s>"


def read_treebank():
    """Return {file_name: [[(word, tag), ...], ...]} from the tagged WSJ sample."""
    out = {}
    for f in sorted((DATA / "treebank" / "treebank" / "tagged").glob("wsj_*.pos")):
        sents, cur = [], []
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("====="):
                continue
            if not line:
                if cur and cur[-1][1] == ".":
                    sents.append(cur); cur = []
                continue
            for tok in line.strip("[] ").split():
                if "/" not in tok:
                    continue
                w, t = tok.rsplit("/", 1)
                w = w.replace("\\/", "/")
                t = t.split("|")[0]
                if t == "-NONE-":
                    continue
                cur.append((w, t))
        if cur:
            sents.append(cur)
        out[f.name] = sents
    return out


def guess_tags(word):
    """Candidate tags for a word missing from the word list, by its shape."""
    if re.fullmatch(r"[\d.,:/-]+", word) and any(c.isdigit() for c in word):
        return ["CD"]
    if word[:1].isupper():
        return ["NNP", "NN", "JJ"]
    w = word.lower()
    for suf, tags in (("ing", ["VBG", "NN", "JJ"]), ("ed", ["VBN", "VBD", "JJ"]),
                      ("ly", ["RB", "JJ"]), ("ous", ["JJ"]), ("ful", ["JJ"]),
                      ("able", ["JJ"]), ("ible", ["JJ"]), ("less", ["JJ"]),
                      ("ive", ["JJ", "NN"]), ("est", ["JJS", "NN"]), ("er", ["NN", "JJR"]),
                      ("tion", ["NN"]), ("ness", ["NN"]), ("ment", ["NN"]), ("ity", ["NN"]),
                      ("s", ["NNS", "VBZ"])):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return tags
    if "-" in w:
        return ["JJ", "NN"]
    return ["NN", "JJ", "VB", "RB"]


class BigramHMMTagger:
    def __init__(self, lexicon, decay=0.3, smooth=0.1, learn_counts=False, pseudo=1.0):
        self.lex = lexicon
        self.learn_counts = learn_counts  # also use word->tag counts seen in training text
        self.pseudo = pseudo              # how many 'counts' the word list's opinion is worth
        self.decay = decay      # weight of 2nd tag vs 1st, 3rd vs 2nd, ...
        self.smooth = smooth    # add-k smoothing for tag transitions

    def train(self, sentences):
        trans = defaultdict(Counter)
        tag_count = Counter()
        self.word_tags = defaultdict(Counter)
        for s in sentences:
            prev = START
            for w, t in s:
                self.word_tags[w.lower()][t] += 1
                trans[prev][t] += 1
                tag_count[t] += 1
                prev = t
            trans[prev][END] += 1
        self.tags = sorted(tag_count)
        n_tags = len(self.tags) + 1
        self.log_trans = {}
        for prev, c in trans.items():
            total = sum(c.values()) + self.smooth * n_tags
            self.log_trans[prev] = {t: math.log((c[t] + self.smooth) / total)
                                    for t in self.tags + [END]}
        unseen = math.log(1 / n_tags)
        self._unseen = unseen
        total = sum(tag_count.values())
        self.log_prior = {t: math.log(tag_count[t] / total) for t in self.tags}
        return self

    def candidates(self, word):
        for form in (word, word.lower(), word.capitalize()):
            if form in self.lex:
                tags = [t for t in self.lex[form] if t in self.log_prior]
                if tags:
                    return tags, True
        return guess_tags(word), False

    def _emission(self, word):
        tags, known = self.candidates(word)
        weights = {t: self.decay ** i for i, t in enumerate(tags)}
        if self.learn_counts and word.lower() in self.word_tags:
            seen = self.word_tags[word.lower()]
            z0 = sum(weights.values())
            weights = {t: self.pseudo * weights.get(t, 0) / z0 + seen.get(t, 0)
                       for t in set(weights) | set(seen)}
        z = sum(weights.values())
        return {t: math.log(w / z) - self.log_prior.get(t, -12.0)
                for t, w in weights.items() if w > 0}

    def _lt(self, prev, t):
        row = self.log_trans.get(prev)
        return row[t] if row and t in row else self._unseen

    def tag(self, words):
        """Viterbi over each word's candidate tags. Returns [(word, tag), ...]."""
        if not words:
            return []
        emis = [self._emission(w) for w in words]
        best = [{t: (self._lt(START, t) + e, None) for t, e in emis[0].items()}]
        for i in range(1, len(words)):
            col = {}
            for t, e in emis[i].items():
                p, s = max(((sc + self._lt(pt, t), pt) for pt, (sc, _) in best[-1].items()))
                col[t] = (p + e, s)
            best.append(col)
        last = max(best[-1], key=lambda t: best[-1][t][0] + self._lt(t, END))
        path = [last]
        for i in range(len(words) - 1, 0, -1):
            path.append(best[i][path[-1]][1])
        return list(zip(words, reversed(path)))

    def tag_no_context(self, words):
        """Baseline: each word's first-listed tag, ignoring the word before."""
        return [(w, self.candidates(w)[0][0]) for w in words]
