"""Core data types: a Syllable and counted sets of syllables."""
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from . import phonology as ph

MEASURES = ("types", "tokens", "form", "lemma")


class Syllable(NamedTuple):
    onset: tuple          # IPA segments
    nucleus: str
    coda: tuple
    index: int            # 1-based position in the word (0 = unknown)
    n_syl: int            # syllables of the word (0 = unknown)
    band: int = 0         # frequency decile of the word, 1 = most frequent

    @property
    def ipa(self) -> str:
        return "".join(self.onset) + self.nucleus + "".join(self.coda)

    @property
    def form(self) -> tuple:
        """What makes a syllable type, independent of position."""
        return self.onset, self.nucleus, self.coda

    def classes(self, semivowel="own", consonant="C"):
        """Abstraction such as ('Cv', 'V', 'C'). semivowel: own|consonant|nucleus."""
        onset, coda = list(self.onset), list(self.coda)
        if semivowel == "nucleus":
            while onset and ph.is_glide(onset[-1]):
                onset.pop()
            while coda and ph.is_glide(coda[0]):
                coda.pop(0)
        cls = lambda s: "v" if semivowel == "own" and ph.is_glide(s) else consonant
        nucleus = "V" + (ph.NASAL_MARK if ph.NASAL_MARK in self.nucleus else "")
        return "".join(map(cls, onset)), nucleus, "".join(map(cls, coda))

    def without_glides(self):
        keep = lambda segs: tuple(s for s in segs if not ph.is_glide(s))
        return self._replace(onset=keep(self.onset), coda=keep(self.coda))


@dataclass
class SyllableSet:
    """Numbered sets of syllables of one source: one Counter per measure.

    tokens: every word entry (or spoken occurrence) counts 1; form / lemma:
    weighted by the frequency of the word the syllable belongs to.
    pairs: the same for (1st, 2nd) syllable of two-syllable words.
    words: one (syllables, weights) record per input word or occurrence.
    """
    source: str
    measures: tuple
    counts: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)
    words: list = field(default_factory=list)

    def __post_init__(self):
        for m in self.measures:
            self.counts.setdefault(m, Counter())
            self.pairs.setdefault(m, Counter())

    def add(self, syllables, weights: dict):
        syllables = tuple(syllables)
        self.words.append((syllables, dict(weights)))
        for m, w in weights.items():
            for s in syllables:
                self.counts[m][s] += w
            if len(syllables) == 2 and syllables[0].n_syl == 2:
                self.pairs[m][tuple(syllables)] += w

    @property
    def available(self):
        return ("types", *self.measures)

    def ipa_counter(self, measure="tokens") -> Counter:
        """The numbered set as normalised IPA strings."""
        out = Counter()
        for s, w in self.counts["tokens" if measure == "types" else measure].items():
            out[s.ipa] += w
        return out

    def items(self, measure, band=0, max_syl=0, glides="keep"):
        """[(Syllable, weight)] of one selection; types use weight 1 per entry."""
        base = self.counts["tokens" if measure == "types" else measure]
        out = []
        for s, w in base.items():
            if w <= 0 or (band and s.band != band) or (max_syl and not 0 < s.n_syl <= max_syl):
                continue
            out.append((s.without_glides() if glides == "exclude" else s, w))
        return out


def totals(items, key, measure) -> Counter:
    """Frequency of key(syllable). For types: number of distinct syllables."""
    out = Counter()
    if measure == "types":
        for form, syllable in {s.form: s for s, _ in items}.items():
            for k in _keys(key(syllable)):
                out[k] += 1
    else:
        for s, w in items:
            for k in _keys(key(s)):
                out[k] += w
    return out


def _keys(k):
    """A key function may return one key, several (list) or none (None)."""
    return [] if k is None else k if isinstance(k, list) else [k]
