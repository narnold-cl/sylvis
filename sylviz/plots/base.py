"""Shared style, data selection, bar drawing and output handling."""
from dataclasses import dataclass
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from ..model import SyllableSet, totals

FONT, TITLE_FONT, LEGEND_FONT = 16, 18, 14
sns.set_theme(style="whitegrid", rc={
    "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
    "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": LEGEND_FONT})

MEASURE_TEXT = {"types": "Types (jede Silbe einmal)", "tokens": "Tokens (ungewichtet)",
                "form": "gewichtet: Wortformfrequenz", "lemma": "gewichtet: Lemmafrequenz"}
MARGIN_LABEL = {"onset": "Anlaut", "coda": "Auslaut"}
REF_TEXT = {"types": "Types", "tokens": "Tokens", "form": "Wortformfrequenz",
            "lemma": "Lemmafrequenz"}
SORT_TEXT = {"onset": "Anlaut", "coda": "Auslaut", "diff": "Differenz"}
SOURCE_TEXT = {"lexique": "Lexique", "wikipron": "WikiPron", "rhapsodie": "Rhapsodie"}
# onset = green, coda = blue; darker = more strongly weighted
SHADES = {"onset": {"lemma": "#00441b", "form": "#238b45", "tokens": "#74c476",
                    "types": "#c7e9c0"},
          "coda": {"lemma": "#08306b", "form": "#2171b5", "tokens": "#6baed6",
                   "types": "#c6dbef"}}
CMAP = {"onset": "Greens", "coda": "Blues"}


@dataclass
class Selection:
    """A source plus the selection and abstraction shared by all plots."""
    data: SyllableSet
    band: int = 0               # frequency decile, 0 = all words
    max_syl: int = 2            # drop longer words, 0 = no limit
    glides: str = "keep"        # keep | exclude
    semivowel: str = "own"      # own | consonant | nucleus
    symbol: str = "C"

    def items(self, measure, max_syl=None):
        return self.data.items(measure, self.band,
                               self.max_syl if max_syl is None else max_syl, self.glides)

    def classes(self, syllable):
        return syllable.classes(self.semivowel, self.symbol)

    def title(self, text):
        extra = [f"Frequenzdezil {self.band}"] if self.band else []
        extra += ["ohne Gleitlaute"] if self.glides == "exclude" else []
        extra += [f"Wörter ≤ {self.max_syl} Silben"] if self.max_syl else ["alle Wörter"]
        return f"{text} — Quelle: {SOURCE_TEXT.get(self.data.source, self.data.source)} ({', '.join(extra)})"


@dataclass
class Output:
    fig: object
    title: str
    description: str
    add_title: Callable | None = None


def percent(counter):
    total = sum(counter.values())
    return {k: v / total * 100 for k, v in counter.items()} if total else {}


def shares(items, key, measure):
    return percent(totals(items, key, measure))


def bar_figure(rows, series, panels):
    height = max(4.5, rows * (.22 + .17 * series) + 2)
    fig, axes = plt.subplots(1, panels, squeeze=False, figsize=(8.5 * panels, height),
                             layout="constrained")
    return fig, list(axes[0])


def barh(ax, table, colors, fmt="%.1f", legend=True):
    """Grouped horizontal bars: one group per row, one colour per column."""
    long = table.rename_axis("row").reset_index().melt("row", var_name="series")
    sns.barplot(long, x="value", y="row", hue="series", order=list(table.index),
                hue_order=list(table.columns), palette=list(colors), saturation=1,
                ax=ax, legend=legend)
    if fmt:
        for bars in ax.containers:
            ax.bar_label(bars, fmt=fmt, fontsize=10, padding=2)
    ax.set_ylabel("")
    ax.margins(x=.1)
    if legend:
        ax.legend(loc="lower right", title=None)


def label_only(axes, index, keep_left=True):
    """Synchronised rows: labels on panel `index`, optionally also on the far left."""
    shown = {min(index, len(axes) - 1)} | ({0} if keep_left else set())
    for i, ax in enumerate(axes):
        if i not in shown:
            ax.set_yticklabels([])


def figure_output(fig, title, description, axes, subtitles):
    def add():
        fig.suptitle(title, fontsize=TITLE_FONT)
        for ax, text in zip(axes, subtitles):
            ax.set_title(text)
    return Output(fig, title, description, add)


def save(output, folder, stem, formats, meta):
    folder.mkdir(parents=True, exist_ok=True)
    bare = f"{stem}__notitle"
    for ext in formats:
        output.fig.savefig(folder / f"{bare}.{ext}", dpi=150, bbox_inches="tight")
    lines = [f"title: {output.title}", f"description: {output.description}",
             *(f"{k}: {v}" for k, v in meta.items())]
    (folder / f"{bare}.meta").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if output.add_title:
        output.add_title()
        for ext in formats:
            output.fig.savefig(folder / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(output.fig)
