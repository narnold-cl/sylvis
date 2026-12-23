"""Heatmaps with square cells: phoneme adjacency and syllable dependency."""
from collections import Counter

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize, PowerNorm
from matplotlib.patches import Patch, Rectangle

from .. import phonology as ph
from ..model import totals
from . import base

plt, sns = base.plt, base.sns
SON_COLORS = ["#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#dddddd"]
SON_NAMES = ["Plosive", "Frikative", "Nasale", "Liquide", "Gleitlaute", "sonstige"]


SCALE = {"permille": 1000, "percent": 100}
UNIT_TEXT = {"permille": "‰ aller Bigramme (1 = 1 von 1000)",
             "percent": "% aller Bigramme", "count": "Anzahl"}


SMALL_TEXT = {"color": "Werte unter 1 sind gefärbt, aber nicht beschriftet.",
              "label": "Werte unter 1 sind mit <1 beschriftet.",
              "hide": "Werte unter 1 sind ausgeblendet."}
PRUNE_TEXT = {"none": "Alle Zeilen und Spalten gezeigt.",
              "empty": "Leere Zeilen und Spalten ausgeblendet.",
              "sparse": "Fast leere Zeilen und Spalten ausgeblendet."}


def _format_count(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _canvas(nrows, ncols, panels, cell):
    left, top, bottom, right = 2.2, 2.2, 1.0, 2.0
    w, h = max(ncols * cell, 5), max(nrows * cell, 3)
    width, height = left + w + right, bottom + h + top
    fig = plt.figure(figsize=(width * panels, height))
    out = []
    for i in range(panels):
        x = i * width + left
        ax = fig.add_axes([x / (width * panels), (bottom + h - nrows * cell) / height,
                           ncols * cell / (width * panels), nrows * cell / height])
        bar = min(5, max(nrows * cell, 3))
        cax = fig.add_axes([(x + ncols * cell + .2) / (width * panels),
                            (bottom + h - bar) / height, .25 / (width * panels),
                            bar / height])
        out.append((ax, cax))
    return fig, out


def _font(texts, cell):
    longest = max((len(str(t)) for t in texts), default=1) or 1
    return min(cell * 72 * .52, cell * 72 * .86 / (.6 * longest))


def _draw(ax, cax, colors, text, cmap, norm, label, cell, background=None, peak=1, base_cmap=None):
    nrows, ncols = colors.shape
    ax.grid(False)
    ax.set_facecolor("white")
    sns.heatmap(colors, ax=ax, cbar_ax=cax, cmap=cmap, norm=norm, mask=colors.isna(),
                annot=text.values, fmt="", annot_kws={"size": _font(text.values.ravel(), cell)},
                cbar_kws={"label": label})
    if background is not None and base_cmap is not None:  # tint empty cells with their class-pair share
        for (r, c), v in np.ndenumerate(background):
            if np.isnan(colors.iat[r, c]) and v > 0:
                # use the base colormap directly, not the ListedColormap+PowerNorm combo
                color = base_cmap(0.3 + 0.7 * v)  # skip the lightest shades
                ax.add_patch(Rectangle((c, r), 1, 1, color=color, alpha=.35, lw=0))
    ax.hlines(range(nrows + 1), 0, ncols, color="#dddddd", lw=.6)
    ax.vlines(range(ncols + 1), 0, nrows, color="#dddddd", lw=.6)
    ax.set(xlim=(0, ncols), ylim=(nrows, 0), xlabel="", ylabel="", xticks=[], yticks=[])
    if isinstance(norm, PowerNorm):  # ticks in the same unit as the cells
        cax.yaxis.set_major_formatter(lambda v, _: f"{v * peak:.0f}")
    cax.tick_params(labelsize=base.LEGEND_FONT)
    cax.yaxis.label.set_size(base.LEGEND_FONT)


def _cells(ax, rows, cols, row_fill, col_fill, cell):
    size = _font([*rows, *cols], cell)
    cells = [((-1, i), t, f) for i, (t, f) in enumerate(zip(rows, row_fill))]
    cells += [((i, -1), t, f) for i, (t, f) in enumerate(zip(cols, col_fill))]
    for (x, y), label, fill in cells:
        ax.add_patch(Rectangle((x, y), 1, 1, fc=fill, ec="white", clip_on=False))
        ax.text(x + .5, y + .5, label, ha="center", va="center", fontsize=size)


def _blocks(ax, rows, cols, text, fill, cell):
    """Header strips and separator lines for runs of equal keys."""
    for keys, horizontal in ((cols, True), (rows, False)):
        start = 0
        for end in range(1, len(keys) + 1):
            if end < len(keys) and keys[end] == keys[start]:
                continue
            width, label = end - start, text(keys[start], end - start)
            size = min(base.LEGEND_FONT, width * cell * 72 * .9 / (.6 * len(label)))
            xy, w, h = ((start, -2), width, 1) if horizontal else ((-2, start), 1, width)
            ax.add_patch(Rectangle(xy, w, h, fc=fill(keys[start]), ec="white", lw=2,
                                   clip_on=False))
            ax.text(xy[0] + w / 2, xy[1] + h / 2, label, ha="center", va="center",
                    fontsize=size, rotation=0 if horizontal else 90)
            if end < len(keys):
                (ax.axvline if horizontal else ax.axhline)(end, color="black", lw=1.5)
            start = end


def _names(ax, nrows, ncols, row_name, col_name, offset):
    ax.text(-1.25 - offset, nrows / 2, row_name, rotation=90, ha="right", va="center")
    ax.text(ncols / 2, -1.25 - offset, col_name, ha="center", va="bottom")


def _prune(matrix, mode, min_line):
    """Rows/columns to keep: all | non-empty | share >= min_line percent."""
    total = matrix.to_numpy().sum() or 1
    keep = lambda sums: [k for k, v in sums.items()
                         if mode == "none" or (v > 0 and (mode == "empty" or
                                                          v / total * 100 >= min_line))]
    return keep(matrix.sum(axis=1)), keep(matrix.sum(axis=0))


def _cell_text(v, small):
    """Cells below 1 keep their colour; they are labelled only with small="label"."""
    if v == 0 or (v < 1 and small != "label"):
        return ""
    return "<1" if v < 1 else f"{v:.0f}"


def _heat_output(fig, axes, offset, cell, title, description, subtitles):
    def add():
        above = (2.3 + offset) * cell * 72  # points above the matrix
        top = 0
        for (ax, _), text in zip(axes, subtitles):
            ax.annotate(text, (.5, 1), (0, above), xycoords="axes fraction",
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=base.FONT)
            top = max(top, ax.get_position().y1)
        height = fig.get_figheight()
        fig.suptitle(title, fontsize=base.TITLE_FONT, va="bottom",
                     y=top + (above / 72 + .5) / height)
    return base.Output(fig, title, description, add)


def adjacency(sel, measures, ref, margin="onset", order="sonority", values="permille",
              merge=False, class_bg=False, prune="none", min_line=0.5,
              bigrams="sliding", small="color"):
    """First x second phoneme inside onset or coda clusters."""
    side = 0 if margin == "onset" else 2

    def key(s):
        cluster = s.form[side]
        if bigrams == "exact" and len(cluster) != 2:
            return None
        return list(zip(cluster, cluster[1:]))

    rank = lambda seg: ph.sonority(seg)[0]
    pairs = {m: base.totals(sel.items(m), key, m) for m in {ref, *measures}}
    if not pairs[ref]:
        return None
    # one inventory for onset and coda, so that both plots have the same layout
    inventory = sorted({x for s, _ in sel.items(ref) for c in (s.onset, s.coda)
                        if len(c) > 1 for x in c}, key=lambda x: (ph.sonority(x), x))
    members = {}
    for seg in inventory:
        members.setdefault(rank(seg), []).append(seg)
    if merge:
        pairs = {m: _merge(p, rank) for m, p in pairs.items()}
        inventory = sorted(members)
    first, second = Counter(), Counter()
    for (a, b), v in pairs[ref].items():
        first[a] += v
        second[b] += v
    if order != "sonority":
        primary, other = (first, second) if order == "first" else (second, first)
        inventory = sorted(inventory, key=lambda x: (-primary[x], -other[x]))

    def matrix(m):
        t = pd.DataFrame(0.0, index=inventory, columns=inventory)
        for (a, b), v in pairs[m].items():
            if a in t.index and b in t.columns:
                t.loc[a, b] = v
        return t

    reference = matrix(ref)
    if small == "hide":  # rows left empty by hiding can then be pruned too
        unit = 1 if values == "count" else reference.to_numpy().sum() / SCALE[values]
        reference = reference.where(reference >= unit, 0)
    rows, cols = _prune(reference, prune, min_line)
    if not rows or not cols:
        return None
    cell = 1.2 if merge else .6
    offset = 1 if order == "sonority" and not merge else 0
    fig, axes = _canvas(len(rows), len(cols), len(measures), cell)
    name = base.MARGIN_LABEL[margin]
    cmap = ListedColormap(plt.get_cmap(base.CMAP[margin])(np.linspace(.2, 1, 256)))
    norm = PowerNorm(.5, vmin=0, vmax=1)
    cls = (lambda x: x) if merge else rank
    subtitles = []
    for (ax, cax), m in zip(axes, measures):
        full = matrix(m)
        total = full.to_numpy().sum()
        shown = full if values == "count" else full / max(total, 1) * SCALE[values]
        shown = shown.loc[rows, cols]
        if small == "hide":
            shown = shown.where(shown >= 1, 0)
        relative = shown.where(shown > 0) / max(shown.to_numpy().max(), 1e-9)
        text = shown.map(lambda v: _cell_text(v, small))
        background = None
        if class_bg and order == "sonority" and not merge:
            block = Counter()
            for (a, b), v in pairs[m].items():
                block[rank(a), rank(b)] += v
            top = max(block.values(), default=1)
            background = np.array([[block[rank(a), rank(b)] / top for b in cols]
                                   for a in rows])
        unit = {"permille": "‰ aller Bigramme", "percent": "% aller Bigramme",
                "count": "Anzahl"}[values]
        base_cmap_obj = plt.get_cmap(base.CMAP[margin])
        _draw(ax, cax, relative, text, cmap, norm, f"{unit} (Wurzelskala)",
              cell, background, peak=shown.to_numpy().max(), base_cmap=base_cmap_obj)
        label = (lambda x: SON_NAMES[x]) if merge else (lambda x: x)
        _cells(ax, [label(x) for x in rows], [label(x) for x in cols],
               [SON_COLORS[cls(x)] for x in rows], [SON_COLORS[cls(x)] for x in cols], cell)
        if order == "sonority":
            if offset:
                _blocks(ax, [rank(x) for x in rows], [rank(x) for x in cols],
                        lambda k, w: SON_NAMES[k], lambda k: SON_COLORS[k], cell)
            if rows == cols:
                ax.plot([0, len(cols)], [0, len(rows)], color="grey", lw=1, ls="--")
        _names(ax, len(rows), len(cols), f"{name}: 1. Phonem", f"{name}: 2. Phonem", offset)
        syllable_total = totals(sel.items(m), lambda _: "all", m)["all"]
        subtitles.append(
            f"{name}-Bigramme ({bigrams}): {base.MEASURE_TEXT[m]} — "
            f"n={_format_count(syllable_total)} Silben, n={_format_count(total)} Bigramme")
    fig.legend(handles=[Patch(color=SON_COLORS[i], label=SON_NAMES[i])
                        for i in sorted(members)], loc="lower center", frameon=False,
               ncols=len(members), title="Sonorität (niedrig → hoch)")
    how = {"sonority": "nach Sonorität",
           "first": "nach Häufigkeit als 1. Phonem, dann als 2.",
           "second": "nach Häufigkeit als 2. Phonem, dann als 1."}[order]
    description = (
        f"Zeile = 1. Phonem, Spalte = 2. Phonem. Sortierung {how} (Referenz {base.REF_TEXT[ref]}). "
        f"Zahl: {UNIT_TEXT[values]}. "
        f"{PRUNE_TEXT[prune]} {SMALL_TEXT[small]}")
    if merge:
        description += " Klassen: " + "; ".join(
            f"{SON_NAMES[k]} = {' '.join(v)}" for k, v in sorted(members.items()))
    if class_bg:
        description += " Leere Zellen sind nach dem Anteil ihres Klassenpaars getönt."
    return _heat_output(fig, axes, offset, cell, sel.title(f"{name}-Bigramme, {how}"),
                        description, subtitles)


def _merge(pairs, rank):
    out = Counter()
    for (a, b), v in pairs.items():
        out[rank(a), rank(b)] += v
    return out


def dependency(sel, measures, ref, by_length=True, prune="empty", min_share=1.0,
               min_line=0.5, min_count=5, small="color"):
    """Two-syllable words: structure of syllable 1 x structure of syllable 2."""
    def pairs(m):
        out, seen = Counter(), set()
        for (a, b), w in sel.data.pairs["tokens" if m == "types" else m].items():
            if w <= 0 or (sel.band and a.band != sel.band):
                continue
            if sel.glides == "exclude":
                a, b = a.without_glides(), b.without_glides()
            if m == "types":
                if (a.form, b.form) in seen:
                    continue
                seen.add((a.form, b.form))
                w = 1
            out["".join(sel.classes(a)), "".join(sel.classes(b))] += w
        return out

    counts = {m: pairs(m) for m in {ref, *measures}}
    if not counts[ref]:
        return None
    marginal = Counter()
    for (a, b), v in counts[ref].items():
        marginal[a] += v
        marginal[b] += v
    total = sum(marginal.values())
    labels = [k for k, v in marginal.most_common() if v / total * 100 >= min_share]
    length = lambda k: len(ph.segment(ph.nfd(k)))
    if by_length:
        labels.sort(key=length)

    def matrix(source):
        t = pd.DataFrame(0.0, index=labels, columns=labels)
        for (a, b), v in source.items():
            if a in t.index and b in t.columns:
                t.loc[a, b] = v
        return t

    rows, cols = _prune(matrix(counts[ref]), prune, min_line)
    if not rows or not cols:
        return None
    cell, offset = .7, 1 if by_length else 0
    fig, axes = _canvas(len(rows), len(cols), len(measures), cell)
    subtitles = []
    for (ax, cax), m in zip(axes, measures):
        full = pd.Series(counts[m]).unstack(fill_value=0)
        n = full.to_numpy().sum()
        expected = pd.DataFrame(np.outer(full.sum(1), full.sum(0)) / n,
                                index=full.index, columns=full.columns)
        # effect size, independent of corpus size; hidden below min_count
        with np.errstate(divide="ignore"):
            lift = np.log2(full / expected).where(full >= min_count)
        shown = matrix(counts[m]).loc[rows, cols] / n * 1000
        visible = shown >= 1 if small == "hide" else shown > 0
        colors = lift.reindex(index=rows, columns=cols).where(visible)
        text = shown.where(visible, 0).map(lambda v: _cell_text(v, small))
        _draw(ax, cax, colors, text, plt.get_cmap("PuOr_r"), Normalize(-2, 2),
              "log₂(beobachtet / erwartet)", cell)
        _cells(ax, rows, cols, ["#f0f0f0"] * len(rows), ["#f0f0f0"] * len(cols), cell)
        if by_length:
            _blocks(ax, [length(x) for x in rows], [length(x) for x in cols],
                    lambda k, w: f"{k} Seg." if w > 1 else str(k),
                    lambda k: "#d9d9d9", cell)
        _names(ax, len(rows), len(cols), "1. Silbe", "2. Silbe", offset)
        subtitles.append(f"{base.MEASURE_TEXT[m]}")
    omitted = 100 - sum(marginal[k] for k in labels) / total * 100
    return _heat_output(
        fig, axes, offset, cell, sel.title("Zweisilber: Struktur der 1. × 2. Silbe"),
        "Zahl: ‰ aller Zweisilber (1 = 1 von 1000). Farbe: log2(beobachtet/erwartet), weiß bei Gewicht unter "
        f"{min_count}. "
        f"Strukturen unter {min_share} % fehlen ({omitted:.1f} % der Silben). {SMALL_TEXT[small]}",
        subtitles)
