"""Spoken French: Rhapsodie TextGrids (tiers phone, syllabe, pivot/word; SAMPA).

Lacheret et al. (2014), LREC; licence CC BY-NC-SA 3.0 FR.
Syllables are split into phones by the phone tier. A syllable belongs to the
word in which its vowel lies, so liaison consonants go with the following word.
"""
import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from .. import phonology as ph
from ..model import SyllableSet, Syllable

_ITEM = re.compile(r'xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = "((?:[^"]|"")*)"')


def read_textgrid(path) -> dict:
    """{tier name: [(start, end, label)]} of a long-format TextGrid."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xfe\xff", b"\xff\xfe"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    tiers = {}
    for block in re.split(r"item \[\d+\]:", text)[1:]:
        name = re.search(r'name = "(.*?)"', block)
        if name:
            tiers[name.group(1).lower()] = [(float(a), float(b), c.replace('""', '"').strip())
                                            for a, b, c in _ITEM.findall(block)]
    return tiers


def _inside(intervals, starts, t):
    i = bisect_right(starts, t) - 1
    return i if i >= 0 and t < intervals[i][1] else None


def load(path, log, options):
    files = sorted(Path(path).rglob("*.TextGrid")) if Path(path).is_dir() else [Path(path)]
    if not files:
        raise SystemExit(f"no .TextGrid files under {path}")
    data = SyllableSet("rhapsodie", ("tokens",))
    for file in files:
        tiers = read_textgrid(file)
        words = tiers.get("pivot") or tiers.get("word")
        if "syllabe" not in tiers or "phone" not in tiers or not words:
            raise SystemExit(f"{file}: needs tiers phone, syllabe and pivot/word; "
                             f"found {list(tiers)}")
        phones = tiers["phone"]
        phone_starts = [p[0] for p in phones]
        word_starts = [w[0] for w in words]
        by_word = defaultdict(list)
        for start, end, label in tiers["syllabe"]:
            if label in ("", "_", "#"):
                continue
            log.stats["spoken syllables read"] += 1
            i = max(bisect_right(phone_starts, start + 1e-3) - 1, 0)
            labels = []
            while i < len(phones) and phones[i][0] < end - 1e-3:
                if phones[i][2] not in ("", "_"):
                    labels.append((phones[i][2], (phones[i][0] + phones[i][1]) / 2))
                i += 1
            unknown = [p for p, _ in labels if p not in ph.SAMPA]
            if unknown or not labels:
                log.hit("unknown_symbol", f"{file.stem}@{start:.2f}", " ".join(unknown) or label)
                continue
            segs, times = [], []
            for p, t in labels:
                for s in ph.segment(ph.SAMPA[p]):
                    segs.append(s)
                    times.append(t)
            syllable = ph.parse_syllable(segs)
            if syllable is None:
                log.hit("not_one_vowel", f"{file.stem}@{start:.2f}", label, drop=True)
                continue
            word = _inside(words, word_starts, times[len(syllable[0])])
            key = word if word is not None and words[word][2] not in ("", "_") \
                else f"unaligned{start}"
            by_word[key].append(syllable)
        for key, parsed in by_word.items():
            text = words[key][2] if isinstance(key, int) else ""
            if text.lower() == "euh" and log.hit("disfluency", text, "euh"):
                continue
            n = len(parsed) if isinstance(key, int) else 0
            data.add([Syllable(*s, i + 1 if n else 0, n) for i, s in enumerate(parsed)],
                     {"tokens": 1})
            log.stats["word occurrences"] += 1
        log.stats["files"] += 1
    return data
