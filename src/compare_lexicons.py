import sys; sys.path.insert(0, __file__.rsplit("/",1)[0])
from lexicons import load_en_lexicon, load_brill
en, br = load_en_lexicon(), load_brill()
both = set(en) & set(br)
same_first = sum(en[w][0] == br[w][0] for w in both)
same_set = sum(set(en[w]) == set(br[w]) for w in both)
print(f"en-lexicon words: {len(en):,}   brill words: {len(br):,}")
print(f"in both: {len(both):,}   only en-lexicon: {len(set(en)-set(br)):,}   only brill: {len(set(br)-set(en)):,}")
print(f"same top tag: {same_first/len(both):.1%}   identical tag sets: {same_set/len(both):.1%}")
print(f"avg tags/word  en: {sum(map(len,en.values()))/len(en):.2f}  brill: {sum(map(len,br.values()))/len(br):.2f}")
for w in ["run","good","bad","the","love","hate","I","a","not","great","terrible","fast","well","like"]:
    print(f"  {w:9} en={'|'.join(en.get(w,['-'])):22} brill={'|'.join(br.get(w,['-']))}")
