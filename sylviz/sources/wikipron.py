"""Alternative backend: WikiPron TSV or a text/language/tag/pronunciation TSV."""
import csv

from .. import phonology as ph
from ..model import SyllableSet, Syllable


def _rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        spaced = "pronunciation" not in header
        if spaced:
            f.seek(0)
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not spaced:
                row = [row[header.index("text")], row[header.index("pronunciation")]] \
                    if len(row) >= len(header) else row[:1] + [""]
            if len(row) >= 2:
                yield row[0], row[1], spaced


def _chunks(ipa, spaced):
    s = ph.normalize(ipa)
    if spaced:  # space-separated segments, "." as its own token
        out, cur = [], []
        for tok in s.split():
            if tok == ".":
                out.append(cur)
                cur = []
            else:
                cur.extend(ph.segment(tok.replace(".", "")))
        out.append(cur)
    else:
        out = [ph.segment(c) for c in s.replace(" ", ".").split(".")]
    return [c for c in out if c]


def load(path, log, options):
    entries = []
    for word, ipa, spaced in _rows(path):
        log.stats["entries read"] += 1
        if " " in word and log.hit("multiword", word, "multiword"):
            continue
        chunks = _chunks(ipa, spaced)
        if not chunks:
            log.hit("empty_phonology", word)
            continue
        entries.append((word, ipa, chunks))
    legal = ph.initial_clusters([c[0] for _, _, c in entries])
    data = SyllableSet("wikipron", ("tokens",))
    for word, ipa, chunks in entries:
        vowels = sum(map(ph.is_vowel, chunks[0]))
        if len(chunks) == 1 and vowels > 1 and log.active["resyllabify_undotted"]:
            log.hit("resyllabify_undotted", word, f"{vowels} vowels, no '.'", drop=False)
            chunks = ph.max_onset(chunks[0], legal)
        parsed = []
        for chunk in chunks:
            syllable = ph.parse_syllable(chunk)
            if syllable is None and log.hit("not_one_vowel", word, "".join(chunk)):
                parsed = None
                break
            parsed.append(syllable)
        if not parsed:
            continue
        data.add([Syllable(*s, i + 1, len(parsed)) for i, s in enumerate(parsed) if s],
                 {"tokens": 1})
        log.stats["words used"] += 1
    return data
