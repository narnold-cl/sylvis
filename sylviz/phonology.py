"""IPA normalisation, code tables, syllable parsing, classes and sonority."""
import unicodedata
from collections import Counter

nfd = lambda s: unicodedata.normalize("NFD", s)

NASAL_MARK = "\u0303"
NONSYLLABIC = "\u032f"
VOWELS = set("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ")
GLIDES = set("jɥw")
SONORITY = [  # low -> high; order inside a class is only the plotting order
    ("plosive", "ptckqʔbdɟɡɢ"),
    ("fricative", "fθsʃçxχhvðzʒʝɣ"),
    ("nasal", "mɱnɲŋɴ"),
    ("liquid", "lʎʟrɾɹɻʀʁ"),  # ʁ: the French rhotic, ranked as a liquid
    ("glide", "jɥw"),
]

def _table(pairs: str) -> dict:
    return {k: nfd(v) for k, v in (p.split(":", 1) for p in pairs.split())}

# Lexique phonemic codes (Lexique manual, table 2) -> IPA
LEXIQUE = _table(
    "a:a i:i y:y u:u o:o O:ɔ e:e E:ɛ °:ə 2:ø 9:œ 5:ɛ̃ 1:œ̃ @:ɑ̃ §:ɔ̃ 3:ə "
    "p:p b:b t:t d:d k:k g:ɡ f:f v:v s:s z:z S:ʃ Z:ʒ m:m n:n N:ɲ l:l R:ʁ x:x G:ŋ "
    "j:j 8:ɥ w:w")
# SAMPA as used in the Rhapsodie tiers (note: @ is schwa here, not ɑ̃)
SAMPA = _table(
    "a:a A:ɑ e:e E:ɛ i:i o:o O:ɔ u:u y:y 2:ø 9:œ @:ə a~:ɑ̃ A~:ɑ̃ e~:ɛ̃ E~:ɛ̃ "
    "o~:ɔ̃ O~:ɔ̃ 9~:œ̃ p:p b:b t:t d:d k:k g:ɡ f:f v:v s:s z:z S:ʃ Z:ʒ m:m n:n "
    "J:ɲ N:ŋ l:l R:ʁ x:x h:h j:j w:w H:ɥ")

_REPLACE = {"g": "ɡ", "‿": ".", "ˈ": ".", "ˌ": "."}
_DROP = set("ːˑ()/[]|‖-'’")


def normalize(ipa: str) -> str:
    """The one standard form: NFD, IPA ɡ, no length marks or brackets."""
    return "".join(_REPLACE.get(c, c) for c in nfd(ipa.strip()) if c not in _DROP)


def segment(chunk: str) -> list[str]:
    """Split unspaced IPA; diacritics and tie bars stay on their base."""
    segs: list[str] = []
    for c in chunk:
        joins = unicodedata.combining(c) or unicodedata.category(c) == "Lm"
        if segs and (joins or segs[-1].endswith(("\u0361", "\u035c"))):
            segs[-1] += c
        else:
            segs.append(c)
    return segs


def is_vowel(seg: str) -> bool:
    return seg[0] in VOWELS and NONSYLLABIC not in seg


def is_glide(seg: str) -> bool:
    return seg[0] in GLIDES or (seg[0] in VOWELS and NONSYLLABIC in seg)


def sonority(seg: str) -> tuple[int, int]:
    if is_glide(seg):
        return 4, "jɥw".find(seg[0]) % 3
    for rank, (_, members) in enumerate(SONORITY):
        if seg[0] in members:
            return rank, members.index(seg[0])
    return len(SONORITY), 0


def parse_syllable(segs):
    """(onset, nucleus, coda), or None unless there is exactly one vowel."""
    nuclei = [i for i, s in enumerate(segs) if is_vowel(s)]
    if len(nuclei) != 1:
        return None
    i = nuclei[0]
    return tuple(segs[:i]), segs[i], tuple(segs[i + 1:])


def initial_clusters(words, min_count=2) -> set:
    """Word-initial consonant clusters attested in the data."""
    counts = Counter()
    for segs in words:
        first = next((i for i, s in enumerate(segs) if is_vowel(s)), None)
        if first:
            counts[tuple(segs[:first])] += 1
    return {c for c, n in counts.items() if n >= min_count}


def max_onset(segs, legal):
    """Maximal-onset split using the attested word onsets."""
    nuclei = [i for i, s in enumerate(segs) if is_vowel(s)]
    cuts = [0]
    for a, b in zip(nuclei, nuclei[1:]):
        start = a + 1
        while start < b - 1 and tuple(segs[start:b]) not in legal:
            start += 1
        cuts.append(start)
    cuts.append(len(segs))
    return [segs[i:j] for i, j in zip(cuts, cuts[1:])]
