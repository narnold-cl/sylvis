"""Record filters with switches, counts, examples and a full rejection log."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

# name -> (on by default, can be switched off, explanation)
RULES = {
    "empty_phonology": (True, False, "entry has no transcription"),
    "unknown_symbol": (True, False, "a symbol is missing from the code table"),
    "multiword": (True, True, "orthography contains a space"),
    "not_one_vowel": (True, True, "a syllable has no or several vowels; on: drop the "
                      "word, off: drop only that syllable"),
    "zero_frequency": (False, True, "word form frequency is 0"),
    "syllable_count_mismatch": (False, True, "26_SyllNb differs from 25_SyllPhono"),
    "cv_mismatch": (False, True, "27_SyllCV differs from the structure of the phonemes"),
    "ipa_mismatch": (False, True, "code table result differs from 3_Phono_IPA"),
    "resyllabify_undotted": (True, True, "WikiPron: split words without any '.' by "
                             "maximal onset instead of rejecting them"),
    "disfluency": (False, True, "spoken corpus: drop the hesitation word 'euh'"),
}


class FilterLog:
    def __init__(self, settings: dict):
        self.active = {n: settings.get(n, on) if can else on
                       for n, (on, can, _) in RULES.items()}
        self.hits = Counter()
        self.details = defaultdict(Counter)
        self.examples = {}
        self.rows = []
        self.stats = Counter()

    def hit(self, rule, word, detail="", drop=None):
        """Record a case. Returns True if the record must be dropped."""
        drop = self.active[rule] if drop is None else drop
        self.hits[rule] += 1
        self.details[rule][detail] += 1
        self.examples.setdefault((rule, detail), word)
        self.rows.append((rule, "dropped" if drop else "kept", word, detail))
        return drop

    def report(self, top=10) -> str:
        lines = ["", "Filters ([x] = drops/acts, [ ] = only logged):"]
        for name, (_, _, text) in RULES.items():
            lines.append(f"  [{'x' if self.active[name] else ' '}] {name:24} "
                         f"{self.hits[name]:>8,}  {text}")
        for name, details in self.details.items():
            lines.append(f"\n  top {top} cases of {name}:")
            lines += [f"    {n:>7,}x  {d[:50]:50} e.g. {self.examples[name, d]}"
                      for d, n in details.most_common(top)]
        lines.append("")
        lines += [f"  {k}: {v:,}" for k, v in self.stats.items()]
        return "\n".join(lines)

    def write(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            out = csv.writer(f, delimiter="\t")
            out.writerow(["rule", "action", "word", "detail"])
            out.writerows(self.rows)
