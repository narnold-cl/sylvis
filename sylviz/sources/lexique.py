"""Lexique 4 (main backend). Reads the TSV directly; columns by numeric prefix.

10_FreqMot is the frequency of this form with this word class and may be summed.
(11_FreqOrtho is already summed over word classes and would double count.)
12_FreqLemme is repeated on every inflected form; by default it is only counted
on the lemma's own row (14_IsLem = 1).
"""
import csv

from .. import phonology as ph
from ..model import SyllableSet, Syllable

COLUMNS = {1: "word", 2: "phono", 3: "ipa", 5: "cgram", 10: "form", 12: "lemma",
           14: "islem", 25: "syll", 26: "nsyll", 27: "cv"}


def _rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        index = {int(h.split("_")[0]): i for i, h in enumerate(next(reader))
                 if h.split("_")[0].isdigit()}
        missing = [c for c in COLUMNS if c not in index]
        if missing:
            raise SystemExit(f"{path}: columns {missing} not found in header")
        for row in reader:
            yield {name: row[index[c]].strip() if index[c] < len(row) else ""
                   for c, name in COLUMNS.items()}


def _number(text):
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return 0.0


def _cv(parsed):
    """Lexique's notation: C consonant, V vowel, Y glide; '-' between syllables."""
    mark = lambda s: "Y" if ph.is_glide(s) else "C"
    return "-".join("".join(map(mark, o)) + "V" + "".join(map(mark, c))
                    for o, _, c in parsed)


def _parse(row, log):
    word = row["word"]
    if " " in word and log.hit("multiword", word, row["cgram"]):
        return None
    if not row["syll"]:
        log.hit("empty_phonology", word, row["cgram"])
        return None
    parts = [p for p in row["syll"].replace(" ", "-").split("-") if p]
    unknown = sorted({c for p in parts for c in p if c not in ph.LEXIQUE})
    if unknown:
        log.hit("unknown_symbol", word, " ".join(unknown))
        return None
    chunks = [[seg for c in p for seg in ph.segment(ph.LEXIQUE[c])] for p in parts]
    parsed = []
    for part, chunk in zip(parts, chunks):
        syllable = ph.parse_syllable(chunk)
        if syllable is None and log.hit("not_one_vowel", word, part):
            return None
        parsed.append(syllable)

    # validation columns
    if row["nsyll"].isdigit() and int(row["nsyll"]) != len(parts):
        if log.hit("syllable_count_mismatch", word, f"{row['syll']} / {row['nsyll']}"):
            return None
    if row["cv"] and None not in parsed and row["cv"] != _cv(parsed):
        if log.hit("cv_mismatch", word, f"{row['cv']} vs {_cv(parsed)}"):
            return None
    if row["ipa"]:
        ours = "".join("".join(c) for c in chunks)
        theirs = ph.normalize(row["ipa"]).replace(".", "").replace(" ", "")
        # compare the Phono column, which is what 3_Phono_IPA transcribes
        phono = "".join(ph.LEXIQUE.get(c, c) for c in row["phono"] if c not in " -")
        if theirs not in (ours, phono) and log.hit("ipa_mismatch", word, f"{phono} vs {theirs}"):
            return None
    return [(i + 1, s) for i, s in enumerate(parsed) if s], len(parts)


def _bands(records):
    """Frequency decile (1 = top 10 %) of each record by word form frequency."""
    ranked = sorted((r for r in records if r[2] > 0), key=lambda r: (-r[2], r[0]))
    return {id(r): 1 + 10 * i // len(ranked) for i, r in enumerate(ranked)}


def load(path, log, options):
    repeat = options.get("lemma_mode", "lemma-rows") == "repeat"
    records = []
    for row in _rows(path):
        log.stats["entries read"] += 1
        form = _number(row["form"])
        if form == 0 and log.hit("zero_frequency", row["word"], row["cgram"]):
            continue
        result = _parse(row, log)
        if result is None:
            continue
        lemma = _number(row["lemma"]) if repeat or row["islem"] == "1" else 0.0
        records.append((row["word"], result, form, lemma))
    bands = _bands(records)
    data = SyllableSet("lexique", ("tokens", "form", "lemma"))
    for r in records:
        word, (parsed, n), form, lemma = r
        syllables = [Syllable(*s, i, n, bands.get(id(r), 0)) for i, s in parsed]
        data.add(syllables, {"tokens": 1, "form": form, "lemma": lemma})
    log.stats["words used"] = len(records)
    log.stats["lemma rows used for lemma weighting"] = sum(1 for r in records if r[3] > 0)
    return data
