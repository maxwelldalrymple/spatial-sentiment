"""Sentiment on SST-2 movie-review sentences, using part-of-speech tags from the bigram HMM tagger.

Train: SST-2 train.tsv (67k phrases). Score: SST-2 dev.tsv (872 full sentences; test labels are hidden).
Model: TF-IDF of 1-3 grams + logistic regression, for each way of turning a sentence into tokens.
"""
import sys, time, json; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from hmm_tagger import read_treebank, BigramHMMTagger, DATA
from lexicons import load_en_lexicon, load_brill

ROOT = Path(__file__).resolve().parent.parent


def read_sst(name):
    rows = (DATA / "sst2" / "SST-2" / name).read_text(encoding="utf-8").splitlines()[1:]
    out = [r.rsplit("\t", 1) for r in rows]
    return [s.split() for s, _ in out], [int(y) for _, y in out]


KEEP = ("JJ", "RB", "VB", "UH", "NN")  # tag families kept by the "filtered" view
NEG = {"not", "n't", "no", "never", "nothing"}

VIEWS = {
    "tags only":            lambda tagged: [t for _, t in tagged],
    "word_TAG":             lambda tagged: [f"{w}_{t}" for w, t in tagged],
    "words + tags":         lambda tagged: [w for w, _ in tagged] + [f"#{t}" for _, t in tagged],
    "adj/adv/verb/noun only": lambda tagged: [w for w, t in tagged
                                              if t.startswith(KEEP) or w in NEG],
    "adj/adv only":         lambda tagged: [w for w, t in tagged
                                            if t.startswith(("JJ", "RB")) or w in NEG],
}


def score(train_docs, y_train, dev_docs, y_dev):
    vec = TfidfVectorizer(analyzer=lambda d: d_ngrams(d), sublinear_tf=True, min_df=2)
    Xtr, Xdv = vec.fit_transform(train_docs), vec.transform(dev_docs)
    clf = LogisticRegression(alpha=0.25, max_iter=3000).fit(Xtr, y_train)
    return accuracy_score(y_dev, clf.predict(Xdv))


def d_ngrams(tokens, n=3):
    return [" ".join(tokens[i:i + k]) for k in range(1, n + 1) for i in range(len(tokens) - k + 1)]


if __name__ == "__main__":
    Xtr, ytr = read_sst("train.tsv")
    Xdv, ydv = read_sst("dev.tsv")
    print(f"SST-2 train {len(Xtr):,} phrases, dev {len(Xdv)} sentences "
          f"({sum(ydv) / len(ydv):.0%} positive)\n")
    tb = [s for ss in read_treebank().values() for s in ss]

    results = {"words only (no tags)": score(Xtr, ytr, Xdv, ydv)}
    print(f"{'words only (no tags)':42} {results['words only (no tags)']:.1%}")
    for lname, lex in (("en-lexicon", load_en_lexicon()), ("brill", load_brill())):
        tagger = BigramHMMTagger(lex, decay=0.05, learn_counts=True).train(tb)
        t0 = time.time()
        tr_tagged = [tagger.tag(s) for s in Xtr]
        dv_tagged = [tagger.tag(s) for s in Xdv]
        print(f"  ({lname}: tagged {len(Xtr) + len(Xdv):,} phrases in {time.time() - t0:.0f}s)")
        for vname, view in VIEWS.items():
            acc = score([view(t) for t in tr_tagged], ytr, [view(t) for t in dv_tagged], ydv)
            results[f"{lname}: {vname}"] = acc
            print(f"{lname + ': ' + vname:42} {acc:.1%}")
        if lname == "en-lexicon":
            for s in ("this movie is not good", "a terribly fun ride", "i love how bad it is"):
                print("    e.g.", " ".join(f"{w}/{t}" for w, t in tagger.tag(s.split())))
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
