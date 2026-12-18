"""Human sentiment ratings for words, all put on one scale: -1 (very negative) .. +1 (very positive).

- Warriner et al. 2013: 13,915 words, valence 1-9 rated by people  -> (v - 5) / 4
- NRC VAD v2.1 (2025): ~44,700 words, valence already -1..+1
- VADER: ~7,500 words/emoticons, -4..+4 rated by people             -> v / 4 (single words only)
"""
import csv, re
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "data" / "ratings"
WORD = re.compile(r"[a-z][a-z'-]*")


def warriner():
    with open(R / "warriner" / "Ratings_Warriner_et_al.csv", encoding="utf-8") as f:
        return {row["Word"].lower(): (float(row["V.Mean.Sum"]) - 5) / 4
                for row in csv.DictReader(f) if WORD.fullmatch(row["Word"].lower())}


def nrc_vad():
    p = R / "nrc-vad" / "NRC-VAD-Lexicon-v2.1" / "Unigrams" / "unigrams-valence-NRC-VAD-Lexicon-v2.1.txt"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines()[1:]:
        w, v = line.rsplit("\t", 1)
        if WORD.fullmatch(w):
            out[w] = float(v)
    return out


def vader():
    out = {}
    for line in (R / "vader" / "vader_lexicon.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and WORD.fullmatch(parts[0]):
            out[parts[0]] = float(parts[1]) / 4
    return out


ALL = {"warriner": warriner, "nrc_vad": nrc_vad, "vader": vader}
