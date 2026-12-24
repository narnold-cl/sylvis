"""python -m unittest -q"""
import tempfile
import unittest
from pathlib import Path

from sylviz import phonology as ph
from sylviz.filters import FilterLog
from sylviz.model import Syllable, SyllableSet, totals
from sylviz.plots.base import Selection
from sylviz.plots.bars import nasals
from sylviz.plots.sonority import sonority, sonority_records
from sylviz.sources import lexique, rhapsodie

ROOT = Path(__file__).resolve().parent.parent

TEXTGRID = '''File type = "ooTextFile"
item []:
''' + "".join(f'''    item [{n}]:
        class = "IntervalTier"
        name = "{name}"
''' + "".join(f'''        intervals [{i}]:
            xmin = {a}
            xmax = {b}
            text = "{t}"
''' for i, (a, b, t) in enumerate(rows, 1)) for n, (name, rows) in enumerate([
    ("phone", [(0, 1, "l"), (1, 2, "e"), (2, 3, "z"), (3, 4, "a~")]),
    ("syllabe", [(0, 2, "le"), (2, 4, "za~")]),
    ("pivot", [(0, 2.5, "les"), (2.5, 4, "ans")])], 1))


class Pipeline(unittest.TestCase):
    def test_lexique_sample(self):
        data = lexique.load(ROOT / "data/sample/lexique_sample.tsv", FilterLog({}), {})
        ipa = data.ipa_counter("form")
        self.assertAlmostEqual(ipa[ph.nfd("taʁ")], 326.405)
        self.assertEqual(data.counts["lemma"][next(s for s in data.counts["lemma"]
                                                   if s.ipa == "pej")], 0)  # not a lemma row
        self.assertIn(ph.nfd("nɔ"), ipa)

    def test_classes_and_types(self):
        s = Syllable(("t", "w"), ph.nfd("ɑ̃"), ("ʁ",), 1, 1)
        self.assertEqual(s.classes(), ("Cv", "V\u0303", "C"))
        self.assertEqual(s.classes("nucleus")[0], "C")
        self.assertEqual(s.without_glides().onset, ("t",))
        twice = [(s, 5), (s._replace(index=2), 7)]
        self.assertEqual(totals(twice, lambda x: "k", "types")["k"], 1)
        self.assertEqual(totals(twice, lambda x: "k", "tokens")["k"], 12)

    def test_word_records(self):
        data = SyllableSet("x", ("tokens",))
        syllable = Syllable(("t",), "a", (), 1, 1)
        data.add([syllable], {"tokens": 1})
        self.assertEqual(data.words, [((syllable,), {"tokens": 1})])

    def test_sonority_profiles(self):
        data = SyllableSet("x", ("tokens",))
        data.add([
            Syllable(("p",), "a", (), 1, 3),
            Syllable(("j",), "i", ("s",), 2, 3),
            Syllable((), "a", (), 3, 3),
        ], {"tokens": 1})
        data.add([Syllable((), "a", (), 1, 1)], {"tokens": 1})
        sel = Selection(data, max_syl=2)
        records = sonority_records(sel, "tokens")
        self.assertEqual(len(records), 2)
        points = next(r for r in records if r["position"] == 2)["points"]
        self.assertEqual((points[0]["x"], points[0]["core"]), (-1, True))
        self.assertEqual((points[1]["x"], points[1]["y"], points[1]["core"]), (0, 5, True))
        self.assertEqual((points[2]["x"], points[2]["core"]), (1, False))
        self.assertEqual(len(sonority(sel, ["tokens"], "tokens").fig.axes), 2)
        self.assertEqual(len(sonority(sel, ["tokens"], "tokens", matrix=True).fig.axes), 4)

    def test_textgrid_encodings_and_liaison(self):
        with tempfile.TemporaryDirectory() as d:
            for encoding in ("utf-8", "utf-16"):
                path = Path(d) / f"{encoding}.TextGrid"
                path.write_text(TEXTGRID, encoding=encoding)
                data = rhapsodie.load(path, FilterLog({}), {})
                got = {s.ipa: (s.index, s.n_syl) for s in data.counts["tokens"]}
                self.assertEqual(got, {"le": (1, 1), ph.nfd("zɑ̃"): (1, 1)})

    def test_empty_plot_is_skipped(self):
        data = rhapsodie.SyllableSet("x", ("tokens",))
        self.assertIsNone(nasals(Selection(data), ["types"], "types"))


if __name__ == "__main__":
    unittest.main()
