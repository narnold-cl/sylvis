"""Sonority profiles for the first two syllables of each word."""
import numpy as np

from .. import phonology as ph
from . import base

POSITIONS = (1, 2)
Y_LABELS = ["Plosiv", "Frikativ", "Nasale", "Liquide", "Gleitlaute", "Vokal"]


def _segments(syllable):
    return [*syllable.onset, syllable.nucleus, *syllable.coda]


def sonority_records(sel, measure):
    """Return aligned sonority points for the first two syllables of each word.

    Words with more than two syllables are included; only their first two
    syllables are used. The nucleus is at x=0, and adjacent glides belong to
    the core span. ``max_syl`` deliberately does not limit word length here.
    """
    records = []
    seen = set()
    for word_index, (syllables, weights) in enumerate(sel.data.words):
        if len(syllables) < 2:
            continue
        if sel.band and syllables[0].band != sel.band:
            continue
        base_weight = 1.0 if measure == "types" else float(weights.get(measure, 0.0))
        if base_weight <= 0:
            continue
        for position, syllable in enumerate(syllables[:2], 1):
            if measure == "types":
                key = (syllable.form, position)
                if key in seen:
                    continue
                seen.add(key)
                weight = 1.0
            else:
                weight = base_weight
            if sel.glides == "exclude":
                syllable = syllable.without_glides()
            segments = _segments(syllable)
            if not segments:
                continue
            nucleus_index = len(syllable.onset)
            core_start = nucleus_index
            while core_start > 0 and ph.is_glide(segments[core_start - 1]):
                core_start -= 1
            core_end = nucleus_index + 1
            while core_end < len(segments) and ph.is_glide(segments[core_end]):
                core_end += 1
            points = [
                {
                    "segment": segment,
                    "x": index - nucleus_index,
                    "y": ph.sonority(segment)[0],
                    "core": core_start <= index < core_end,
                }
                for index, segment in enumerate(segments)
            ]
            records.append({
                "word": word_index,
                "position": position,
                "weight": weight,
                "length": len(segments),
                "ipa": syllable.ipa,
                "points": points,
            })
    return records


def with_jitter(records, amount):
    """Add deterministic x jitter while retaining exact x values for means."""
    rng = np.random.default_rng(202603)
    for record in records:
        count = len(record["points"])
        noise = rng.normal(0, amount, count) if amount else np.zeros(count)
        for point, delta in zip(record["points"], noise):
            point["plot_x"] = point["x"] + float(delta)
    return records


def _mean_curve(records):
    values = {}
    for record in records:
        for point in record["points"]:
            values.setdefault(point["x"], []).append(point["y"])
    return [(x, float(np.mean(values[x]))) for x in sorted(values)]


def _draw_panel(ax, records, color, alpha):
    if not records:
        ax.text(.5, .5, "keine Daten", ha="center", va="center", transform=ax.transAxes)
        return
    for record in records:
        points = record["points"]
        ax.plot([point["plot_x"] for point in points], [point["y"] for point in points],
                color=color, alpha=alpha, lw=1)
        core = [point for point in points if point["core"]]
        if core:
            ax.scatter([point["plot_x"] for point in core], [point["y"] for point in core],
                       s=10, color=color, alpha=min(1, alpha * 2), linewidths=0)
    curve = _mean_curve(records)
    if curve:
        ax.plot([point[0] for point in curve], [point[1] for point in curve],
                color="black", lw=2, marker="o", ms=3)
    ax.axvline(0, color="grey", lw=.8, ls="--")


def _style_axis(ax):
    ax.set_ylim(-.2, 5.2)
    ax.set_yticks(range(len(Y_LABELS)), Y_LABELS)
    ax.set_xlabel("Segmentposition (Kern = 0)")
    ax.set_ylabel("Sonorität")
    ax.grid(alpha=.2)


def sonority(sel, measures, ref, matrix=False, alpha=.25, jitter=.035):
    """Plot sonority lines for the first two syllables of words.

    Combined figures have one row per measure and columns for syllable
    positions. ``matrix=True`` additionally divides rows by syllable length.
    Faint lines are individual syllables; the dark line is their mean profile.
    """
    if isinstance(measures, str):
        measures = [measures]
    measures = list(measures)
    if not measures:
        return None
    alpha = max(.05, min(1, alpha))
    jitter = max(0, jitter)
    records = {measure: with_jitter(sonority_records(sel, measure), jitter)
               for measure in measures}
    if not any(records.values()):
        return None
    lengths = sorted({record["length"] for values in records.values() for record in values})
    rows = [(measure, length) for measure in measures for length in lengths] if matrix \
        else [(measure, None) for measure in measures]
    fig, axes = base.plt.subplots(
        len(rows), 2, squeeze=False, figsize=(12, max(4, 2.8 * len(rows))),
        layout="constrained",
    )
    flat = list(axes.flat)
    subtitles = []
    for row_index, (measure, length) in enumerate(rows):
        for column, position in enumerate(POSITIONS):
            ax = flat[row_index * 2 + column]
            chosen = [
                record for record in records[measure]
                if record["position"] == position
                and (length is None or record["length"] == length)
            ]
            color = "#238b45" if position == 1 else "#2171b5"
            _draw_panel(ax, chosen, color, alpha)
            _style_axis(ax)
            subtitle = f"{base.REF_TEXT.get(measure, measure)} · {position}. Silbe"
            if length is not None:
                subtitle += f" · {length} Seg."
            subtitles.append(subtitle)
            ax.set_title(subtitle, fontsize=base.LEGEND_FONT)
    title = sel.title("Sonoritätsverläufe" + (" nach Segmentlänge" if matrix else ""))
    description = (
        "Erste und zweite Silbe aller Wörter mit mindestens zwei Silben; längere Wörter "
        "werden nur an diesen beiden Positionen berücksichtigt. Der Vokal Kern liegt bei x=0; "
        "angrenzende Gleitlaute gehören zum Kern. Punktierte vertikale Linie: Kern; "
        "dicke schwarze Linie: mittlere Sonorität. Referenz: "
        f"{base.REF_TEXT.get(ref, ref)}."
    )
    return base.figure_output(fig, title, description, flat, subtitles)
