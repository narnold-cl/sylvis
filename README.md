# sylviz

Sequential statistics of French syllable structure. Python 3.11+,
`pip install -r requirements.txt`, then `make help`.

    make load            # parse data/Lexique4.1/Lexique4.1.tsv, show the filter report
    make preferred       # recommended figures
    make all             # every plot family

## Sources
| source | data | tokens | form / lemma weights |
|---|---|---|---|
| lexique (main) | Lexique 4.1 TSV | lexicon entries | 10_FreqMot / 12_FreqLemme |
| wikipron | WikiPron or text/pronunciation TSV | entries | - |
| rhapsodie (spoken) | TextGrids in data/rhapsodie/ | spoken occurrences | - |

## Definitions
- types: each distinct syllable once. tokens: each entry once.
- Sorting reference (`--ref`, config [ref]): tokens and types for margins and
  adjacency; types, tokens and form for positions.
- Position plots merge V/Ṽ and glides by default (`--nasal-merge`, `--glide-merge`).
- Heatmap cells below 1: `--small color` (default), `label` or `hide`.
- Heatmap cells are per mille (‰); bar charts are percent.
- form: syllables weighted by the word form's frequency.
- lemma: weighted by lemma frequency, counted on the lemma's own row only, so it
  describes citation forms. `--lemma-mode repeat` gives every inflected form the
  full lemma frequency (counts the same lemma many times).
- All bar values are shares of their own measure's total.
- Frequency deciles rank entries with a non-zero form frequency; 1 = top 10 %.
- max_syl (default 2) is applied per plot, not when loading.
- Classes: C consonant, v glide (j ɥ w), V vowel, Ṽ nasal vowel.
- Sonority is a hand-coded scale in `phonology.py`; ʁ counts as a liquid.
- Sonority line plots use the first two syllables of words with at least two
  syllables. The nucleus is at x=0, adjacent glides belong to the core, and
  `make sonority` produces combined and syllable-length matrix figures.

## Cache
Parsed data is stored in `.cache/`, keyed on input files, filter settings and parser
code. Changing plot code or plot options reuses it.

## Web dashboard

Run `python3 -m sylviz.export_web --sample --out docs/data` to export the
sample data and compile `docs/index.html`, including the interactive sonority
combined and length-matrix plots, for GitHub Pages.

## Interactive notebook

Run `marimo edit sylviz/interactive_notebook.py` from the repository root.
The notebook uses Polars for aggregation and Plotly for interactive charts,
including adjacency, syllable-dependency, and word-presence heatmaps, with UI
controls for the source, measure, selection, and plot parameters.

## Credits
Lexique 4: New et al. (2026), CC BY-SA. Rhapsodie: Lacheret et al. (2014), CC BY-NC-SA.
