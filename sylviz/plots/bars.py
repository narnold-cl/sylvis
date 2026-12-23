"""Bar chart plots: margins, positions, nasals, compare.

Every plot: (Selection, measures, ref, **params) -> Output, or None if empty.
Sorting and filtering never depend on which measures are shown.
"""
import numpy as np
import pandas as pd

from .. import phonology as ph
from ..model import MEASURES, totals
from . import base


def _common_rows(table, min_share):
    """Rows reaching min_share percent in at least one column."""
    return table[table.max(axis=1) >= max(min_share, 1e-9)]


def _measure_total(items, measure):
    """Denominator used by shares(), including distinct types."""
    return totals(items, lambda _: "all", measure)["all"]


def _format_total(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def margins(sel, measures, ref, sort="onset", by_length=True, mirrormerge=False,
            mirror=False, empty=True, min_share=0.1, left_labels=True):
    """Onset and coda structures (e.g. C, Cv); one bar per weighting."""
    reverse = lambda k: k[::-1]

    def key(side):
        def f(s):
            k = sel.classes(s)[0 if side == "onset" else 2]
            if mirrormerge:
                return min(k, reverse(k))
            return reverse(k) if mirror and side == "coda" else k
        return f

    available = [m for m in MEASURES if m in sel.data.available]
    table = pd.DataFrame({(side, m): base.shares(sel.items(m), key(side), m)
                          for side in ("onset", "coda") for m in available}).fillna(0)
    if table.empty:
        return None
    candidates = len(table)
    table = table[table.xs(ref, axis=1, level=1).max(axis=1) >= max(min_share, 1e-9)]
    hidden = candidates - len(table)
    if not empty:
        table = table[table.index != ""]
    if table.empty:
        return None
    on, co = table["onset", ref], table["coda", ref]
    score = {"onset": on, "coda": co, "diff": (on - co).abs()}[sort]
    order = pd.DataFrame({"score": score, "length": [len(k) for k in table.index]})
    order = order.sort_values(["length", "score"] if by_length else ["score"],
                              ascending=[True, False] if by_length else False,
                              kind="stable")
    table = table.loc[order.index]

    def label(k):
        if not k:
            return "∅"
        if reverse(k) == k or not (mirror or mirrormerge):
            return k
        return f"{k}/{reverse(k)}" if mirrormerge else f"{k} | {reverse(k)}"

    table.index = [label(k) for k in table.index]
    # tokens (unweighted) first, then form (weighted by word form) as a pair
    shown = [m for m in ("tokens", "form", "lemma", "types") if m in measures]
    fig, axes = base.bar_figure(len(table), len(shown), 2)
    # total syllable count for the x-axis label
    total_syl = _measure_total(sel.items(ref), ref)
    for ax, side in zip(axes, ("onset", "coda")):
        frame = table[side][shown].rename(columns=base.MEASURE_TEXT)
        base.barh(ax, frame, [base.SHADES[side][m] for m in shown])
        side_name = "Anlaut" if side == "onset" else "Auslaut"
        ax.set_xlabel(f"{side_name}: % aller Silben (n={_format_total(total_syl)})")
        if by_length:
            _length_strips(ax, order.length.tolist(), strip=side == "coda")
    base.label_only(axes, 1, left_labels)
    title = sel.title(f"Anlaut und Auslaut, sortiert nach {base.SORT_TEXT[sort]} "
                      f"({base.REF_TEXT[ref]})")
    return base.figure_output(
        fig, title, "Jeder Balken ist der Anteil an der Summe seiner eigenen Gewichtung. "
        f"{hidden} Strukturen unter {min_share} % ({base.REF_TEXT[ref]}) ausgeblendet.", axes, ["Anlaut", "Auslaut"])


def _length_strips(ax, lengths, strip):
    start = 0
    for end in range(1, len(lengths) + 1):
        if end < len(lengths) and lengths[end] == lengths[start]:
            continue
        if strip:
            t = ax.get_yaxis_transform()
            ax.add_patch(base.plt.Rectangle((1.01, start - .46), .06, end - start - .08,
                                            transform=t, fc="#d9d9d9", clip_on=False))
            ax.text(1.04, (start + end - 1) / 2, f"{lengths[start]} Seg.", transform=t,
                    rotation=90, ha="center", va="center", fontsize=10)
        if end < len(lengths):
            ax.axhline(end - .5, color="black", lw=1.5)
        start = end


SCHEMES = {
    "disyllable": {
        "Einsilber": (lambda s: s.n_syl == 1, "#4a1486"),
        "1. Silbe (Zweisilber)": (lambda s: s.n_syl == 2 and s.index == 1, "#9e9ac8"),
        "2. Silbe (Zweisilber)": (lambda s: s.n_syl == 2 and s.index == 2, "#d94801")},
    "word": {
        "erste Silbe": (lambda s: s.n_syl > 1 and s.index == 1, "#4a1486"),
        "mittlere Silbe": (lambda s: 1 < s.index < s.n_syl, "#9e9ac8"),
        "letzte Silbe": (lambda s: s.n_syl > 1 and s.index == s.n_syl, "#d94801")},
    "overall": {"alle Silben": (lambda s: True, "#4a1486")},
}


def positions(sel, measures, ref, scheme="disyllable", nasal_merge=True,
              glide_merge=True, by_length=True, min_share=0.1, left_labels=True,
              total_share=False):
    """Syllable structures by position in the word (or independent of it).

    measures: one entry per panel; "types+tokens" subdivides a panel. Two
    panels are mirrored (butterfly) with the structures named in the middle.
    total_share: show % of all syllables instead of % within each group.
    """
    groups = SCHEMES[scheme]
    if glide_merge:  # glides next to the vowel count as part of it (vV, Vv -> V)
        sel = type(sel)(**{**sel.__dict__, "semivowel": "nucleus"})
    max_syl = None if scheme == "disyllable" else 0
    panels = [m.split("+") for m in measures]

    def key(test):
        def f(s):
            if not test(s):
                return None
            o, n, c = sel.classes(s)
            if nasal_merge:
                return f"{o}V{c}/{o}V{ph.NASAL_MARK}{c}"
            return o + n + c
        return f

    totals_by_measure = {}

    def table_for(m):
        items = sel.items(m, max_syl)
        totals_by_measure[m] = _measure_total(items, m)
        out = {}
        for name, (test, _) in groups.items():
            chosen = [(s, w) for s, w in items if test(s)]
            if total_share:
                counts = totals(chosen, key(test), m)
                total = totals_by_measure[m]
                out[name] = {k: v / total * 100 if total else 0 for k, v in counts.items()}
            else:
                out[name] = base.shares(chosen, key(test), m)
        return pd.DataFrame(out, columns=list(groups))

    wanted = {ref, *(m for panel in panels for m in panel)}
    tables = {m: table_for(m) for m in wanted}
    union = pd.concat(tables, axis=1).fillna(0)
    if union.empty:
        return None
    # rare = below min_share in every group of the reference measure
    keep = union[ref].max(axis=1) >= max(min_share, 1e-9)
    hidden, union = int((~keep).sum()), union[keep]
    if union.empty:
        return None
    length = lambda k: len(ph.segment(ph.nfd(k.split("/")[0])))
    order = union.sort_values([(ref, g) for g in groups], ascending=False,
                              kind="stable").index.tolist()
    if by_length:  # stable: the reference order is kept inside each length
        order.sort(key=length)

    series = len(groups) * max(map(len, panels))
    fig, axes = base.bar_figure(len(order), series, len(panels))
    # compact rows, wider panels: many structures pass a low threshold
    fig.set_size_inches(10 * len(panels), max(6, len(order) * (.2 + .055 * series) + 2))
    mirrored = len(panels) == 2
    height = .84 / series

    def total_label(panel):
        if len(panel) == 1:
            return f"n={_format_total(totals_by_measure[panel[0]])}"
        return "; ".join(f"n={_format_total(totals_by_measure[m])} {m}" for m in panel)

    for i, (ax, panel) in enumerate(zip(axes, panels)):
        n = len(groups) * len(panel)
        slot = .84 / n
        bars = [(g, color, m) for g, (_, color) in groups.items() for m in panel]
        for j, (group, color, m) in enumerate(bars):
            y = [r - .42 + slot * (j + .5) for r in range(len(order))]
            hatched = m == "types" and len(panel) > 1
            ax.barh(y, tables[m][group].reindex(order).fillna(0), slot,
                    color=color, hatch="////" if hatched else None,
                    edgecolor="white", linewidth=0,
                    label=f"{group}, {base.REF_TEXT[m]}" if len(panel) > 1 else group)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - .5, -.5)
        ax.grid(False, axis="y")
        ax.margins(x=.08)
        ax.set_xlim(left=0)
        ax.set_xlabel(f"% aller Silben ({total_label(panel)})" if total_share else "% innerhalb der Gruppe")
        left = mirrored and i == 0
        if left:
            ax.invert_xaxis()
        ax.legend(loc="lower left" if left else "lower right")
        if by_length:
            _length_strips(ax, [length(k) for k in order], strip=i == len(panels) - 1)
    base.label_only(axes, 1, left_labels)
    forced = sel if scheme == "disyllable" else type(sel)(**{**sel.__dict__, "max_syl": 0})
    merged = [t for on, t in ((nasal_merge, "V/Ṽ zusammengefasst"),
                              (sel.semivowel == "nucleus", "Gleitlaute zum Vokal")) if on]
    title = forced.title("Silbenstruktur " + ("unabhängig von der Position"
                                              if scheme == "overall" else "nach Position")
                         + f", sortiert nach {base.REF_TEXT[ref]}")
    if merged:
        title += "\n" + ", ".join(merged)
    subtitles = [
        " und ".join(base.MEASURE_TEXT[m] for m in panel)
        + (f" — % aller Silben ({total_label(panel)})" if total_share else "")
        for panel in panels
    ]
    return base.figure_output(
        fig, title, f"Sortiert nach {base.REF_TEXT[ref]}" + (" innerhalb der Segmentlänge" if by_length
        else "") + f". {hidden} Strukturen unter {min_share} % ({base.REF_TEXT[ref]}) ausgeblendet. "
        + ("Anteile an allen Silben." if total_share else "Anteile innerhalb jeder Gruppe.")
        + " Die x-Achsen sind je Seite eigen skaliert. Schraffiert = Types.",
        axes, subtitles)


def nasals(sel, measures, ref, metric="pp", min_share=1.0, left_labels=True):
    """Oral vs. nasal nucleus for the same skeleton (CVC vs. CṼC)."""
    def table_for(m):
        items = sel.items(m)
        out = {}
        for name, nasal in (("oral", False), ("nasal", True)):
            chosen = [(s, w) for s, w in items if (ph.NASAL_MARK in s.nucleus) == nasal]
            out[name] = base.shares(
                chosen, lambda s: "{0}V{2}".format(*sel.classes(s)), m)
        t = pd.DataFrame(out, columns=["oral", "nasal"]).fillna(0)
        if metric == "pp":
            t["diff"] = t.nasal - t.oral
        else:
            t["diff"] = (t.nasal - t.oral) / (t.nasal + t.oral).replace(0, 1) * 100
        return t

    tables = {m: table_for(m) for m in sel.data.available}
    union = pd.concat({m: t[["oral", "nasal"]] for m, t in tables.items()}, axis=1).fillna(0)
    if union.empty or not tables[ref].nasal.sum():
        return None
    union = _common_rows(union, min_share)
    if union.empty:
        return None
    order = tables[ref].reindex(union.index).fillna(0)["diff"].abs()
    order = order.sort_values(kind="stable").index
    labels = [f"{k} / {k.replace('V', 'V' + ph.NASAL_MARK)}" for k in order]
    fig, axes = base.bar_figure(len(order), 2, 2 * len(measures))
    subtitles = []
    limit = max(tables[m].reindex(order)["diff"].abs().max() for m in measures) * 1.2 or 1
    for i, m in enumerate(measures):
        t = tables[m].reindex(order).fillna(0).set_axis(labels)
        light = m == "types"
        left, right = axes[2 * i], axes[2 * i + 1]
        base.barh(left, t[["oral", "nasal"]],
                  ["#bdbdbd", "#fdbe85"] if light else ["#525252", "#d94801"], fmt=None)
        left.set_xlabel("% innerhalb oral bzw. nasal")
        positive, negative = ("#f4a582", "#92c5de") if light else ("#d6604d", "#2166ac")
        right.barh(np.arange(len(t)), t["diff"],
                   color=[positive if v > 0 else negative for v in t["diff"]])
        right.set_yticks(np.arange(len(t)), labels)
        right.set_ylim(left.get_ylim())
        right.set_xlim(-limit, limit)
        right.axvline(0, color="black", lw=1)
        for y, v in enumerate(t["diff"]):
            right.annotate(f"{v:+.1f}", (v, y), xytext=(3 if v >= 0 else -3, 0),
                           textcoords="offset points", va="center", fontsize=10,
                           ha="left" if v >= 0 else "right")
        right.set_xlabel("nasal − oral (Prozentpunkte)" if metric == "pp"
                         else "(nasal − oral) / (nasal + oral) in %")
        subtitles += [base.MEASURE_TEXT[m], "Differenz (> 0: nasal häufiger)"]
    base.label_only(axes, 1, left_labels)
    return base.figure_output(
        fig, sel.title("Orale vs. nasale Vokale: oben ähnlich, unten verschieden"),
        f"Anteile je Gruppe, Reihenfolge nach |Differenz| ({base.REF_TEXT[ref]}). Metrik: {metric}. "
        f"Strukturen unter {min_share} % ausgeblendet.", axes, subtitles)


def compare(sel, measures, ref, series=(), unit="syllable", min_share=2.0):
    """One structure distribution across sources, weightings and frequency bands.

    series: [(label, Selection, measure)], built by the command line.
    """
    index = {"onset": 0, "coda": 2}
    key = lambda s: ("".join(sel.classes(s)) if unit == "syllable"
                     else sel.classes(s)[index[unit]] or "∅")
    table = pd.DataFrame({label: base.shares(other.items(m), key, m)
                          for label, other, m in series}).fillna(0)
    if table.empty:
        return None
    table = _common_rows(table, min_share)
    if table.empty:
        return None
    table = table.sort_values(table.columns[0], ascending=False, kind="stable")
    colors = base.sns.color_palette("colorblind", len(table.columns))
    fig, axes = base.bar_figure(len(table), len(table.columns), 1)
    fig.set_size_inches(14, max(5, len(table) * (.2 + .09 * len(table.columns)) + 2))
    base.barh(axes[0], table, colors, fmt=None)
    axes[0].set_xlabel("% der jeweiligen Verteilung")
    name = {"syllable": "Silbenstruktur", "onset": "Anlaut", "coda": "Auslaut"}[unit]
    title = f"Quellenvergleich: {name} (Wörter ≤ {sel.max_syl or '∞'} Silben)"
    return base.figure_output(fig, title, "Reihen: Quelle, Gewichtung, ggf. Frequenzdezil. "
                              f"Strukturen unter {min_share} % ausgeblendet.", axes, [""])
