"""Interactive Polars/Marimo notebook for syllable statistics.

Run from the repository root with:
    marimo edit sylviz/interactive_notebook.py
"""
import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import sys
    import tomllib
    from pathlib import Path

    import marimo as mo
    import polars as pl
    import plotly.express as px

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from sylviz import cache
    from sylviz import phonology as ph
    from sylviz.plots.base import Selection

    return Path, Selection, cache, mo, ph, pl, px, tomllib, ROOT


@app.cell
def _(Path, Selection, cache, ph, pl, px, tomllib, ROOT):
    def load_source(source, sample):
        with open(ROOT / "config" / "pipeline.toml", "rb") as handle:
            config = tomllib.load(handle)
        table = config["sample" if sample else "sources"]
        path = Path(table[source])
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        filters = dict(config.get("filters", {}))
        options = dict(config.get("options", {}))
        data, _, _ = cache.load(
            source,
            path,
            filters,
            options,
            ROOT / config.get("cache_dir", ".cache"),
            False,
        )
        return data

    def position_group(syllable, scheme):
        if scheme == "overall":
            return "alle Silben"
        if scheme == "word":
            if syllable.n_syl <= 1:
                return "Einsilber"
            if syllable.index == 1:
                return "erste Silbe"
            if syllable.index == syllable.n_syl:
                return "letzte Silbe"
            return "mittlere Silbe"
        if syllable.n_syl == 1:
            return "Einsilber"
        if syllable.n_syl == 2 and syllable.index == 1:
            return "1. Silbe (Zweisilber)"
        if syllable.n_syl == 2 and syllable.index == 2:
            return "2. Silbe (Zweisilber)"
        return "andere"

    def structure_key(selection, syllable, nasal_merge):
        onset, nucleus, coda = selection.classes(syllable)
        if nasal_merge:
            nucleus = nucleus.replace(ph.NASAL_MARK, "")
        return "".join((onset, nucleus, coda))

    def make_frame(selection, measure, scheme, nasal_merge):
        rows = []
        seen = set()
        for syllable, weight in selection.items(measure):
            if measure == "types":
                if syllable.form in seen:
                    continue
                seen.add(syllable.form)
                weight = 1.0
            onset, nucleus, coda = selection.classes(syllable)
            rows.append({
                "onset": onset or "∅",
                "coda": coda or "∅",
                "structure": structure_key(selection, syllable, nasal_merge),
                "position": position_group(syllable, scheme),
                "weight": float(weight),
                "onset_length": len(syllable.onset),
                "coda_length": len(syllable.coda),
                "n_syl": syllable.n_syl,
                "index": syllable.index,
                "ipa": syllable.ipa,
            })
        schema = {
            "onset": pl.String,
            "coda": pl.String,
            "structure": pl.String,
            "position": pl.String,
            "weight": pl.Float64,
            "onset_length": pl.Int64,
            "coda_length": pl.Int64,
            "n_syl": pl.Int64,
            "index": pl.Int64,
            "ipa": pl.String,
        }
        return pl.DataFrame(rows, schema=schema)

    def margin_table(frame, side, min_share, by_length):
        if frame.is_empty():
            return frame.clear()
        length = f"{side}_length"
        keys = [side, length] if by_length else [side]
        out = frame.group_by(keys).agg(pl.col("weight").sum())
        total = frame["weight"].sum() or 1
        out = out.with_columns((pl.col("weight") / total * 100).alias("percent"))
        out = out.filter(pl.col("percent") >= min_share)
        if by_length:
            return out.sort([length, "percent"], descending=[False, True])
        return out.sort("percent", descending=True)

    def position_table(frame, min_share, all_syllables):
        if frame.is_empty():
            return frame.clear()
        out = frame.group_by(["position", "structure"]).agg(pl.col("weight").sum())
        if all_syllables:
            total = frame["weight"].sum() or 1
            out = out.with_columns((pl.col("weight") / total * 100).alias("percent"))
            out = out.sort("percent", descending=True)
        else:
            out = out.with_columns(
                (pl.col("weight") / pl.col("weight").sum().over("position") * 100).alias("percent")
            )
            out = out.sort(["position", "percent"], descending=[False, True])
        return out.filter(pl.col("percent") >= min_share)

    def bar_figure(table, x, title, color=None):
        if table.is_empty():
            return None
        fig = px.bar(
            table.to_dicts(),
            x=x,
            y="percent",
            color=color,
            hover_data={"weight": ":.2f", "percent": ":.2f"},
            title=title,
            template="plotly_white",
        )
        fig.update_layout(xaxis_title=x, yaxis_title="Percent", showlegend=color is not None)
        fig.update_xaxes(type="category")
        return fig

    def adjacency_counts(selection, measure, margin, bigrams):
        side = 0 if margin == "onset" else 2
        rows = []
        seen = set()
        for syllable, weight in selection.items(measure):
            if measure == "types":
                if syllable.form in seen:
                    continue
                seen.add(syllable.form)
                weight = 1.0
            cluster = syllable.form[side]
            if bigrams == "exact" and len(cluster) != 2:
                continue
            for first, second in zip(cluster, cluster[1:]):
                rows.append({"first": first, "second": second, "weight": float(weight)})
        schema = {"first": pl.String, "second": pl.String, "weight": pl.Float64}
        counts = pl.DataFrame(rows, schema=schema)
        if counts.is_empty():
            return counts
        return counts.group_by(["first", "second"]).agg(pl.col("weight").sum())

    def dependency_counts(selection, measure, nasal_merge):
        schema = {"first": pl.String, "second": pl.String, "weight": pl.Float64}
        if selection.max_syl and selection.max_syl < 2:
            return pl.DataFrame(schema=schema)
        pair_counts = selection.data.pairs["tokens" if measure == "types" else measure]
        rows = []
        seen = set()
        for (first, second), weight in pair_counts.items():
            if weight <= 0 or (selection.band and first.band != selection.band):
                continue
            if selection.glides == "exclude":
                first, second = first.without_glides(), second.without_glides()
            if measure == "types":
                if (first.form, second.form) in seen:
                    continue
                seen.add((first.form, second.form))
                weight = 1.0
            rows.append({
                "first": structure_key(selection, first, nasal_merge),
                "second": structure_key(selection, second, nasal_merge),
                "weight": float(weight),
            })
        counts = pl.DataFrame(rows, schema=schema)
        if counts.is_empty():
            return counts
        return counts.group_by(["first", "second"]).agg(pl.col("weight").sum())

    def word_presence_matrix(selection, measure, weighted, nasal_merge, order):
        word_rows = []
        presence_rows = []
        weight_measure = measure if weighted and measure != "types" else "tokens"
        for word_index, (syllables, weights) in enumerate(selection.data.words):
            if not syllables:
                continue
            weight = float(weights.get(weight_measure, 0.0))
            if weight <= 0:
                continue
            length = len(syllables)
            word_rows.append({"length": length, "weight": weight})
            structures = {structure_key(selection, syllable, nasal_merge) for syllable in syllables}
            for structure in structures:
                presence_rows.append({
                    "structure": structure,
                    "length": length,
                    "weight": weight,
                    "word": word_index,
                })
        words = pl.DataFrame(word_rows, schema={"length": pl.Int64, "weight": pl.Float64})
        presence = pl.DataFrame(
            presence_rows,
            schema={
                "structure": pl.String,
                "length": pl.Int64,
                "weight": pl.Float64,
                "word": pl.Int64,
            },
        )
        if words.is_empty() or presence.is_empty():
            return None, [], [], 0, 0.0, {}
        totals = words.group_by("length").agg(pl.col("weight").sum().alias("total"))
        counts = presence.group_by(["structure", "length"]).agg(pl.col("weight").sum())
        counts = counts.join(totals, on="length", how="left")
        counts = counts.with_columns((pl.col("weight") / pl.col("total") * 100).alias("percent"))
        all_counts = presence.group_by("structure").agg(pl.col("weight").sum())
        total_weight = words["weight"].sum()
        all_counts = all_counts.with_columns((pl.col("weight") / total_weight * 100).alias("percent"))
        values = {
            (row["structure"], str(row["length"])): row["percent"]
            for row in counts.to_dicts()
        }
        values.update({
            (row["structure"], "alle"): row["percent"]
            for row in all_counts.to_dicts()
        })
        structures = list({key[0] for key in values})
        accumulated = {row["structure"]: row["weight"] for row in all_counts.to_dicts()}
        lengths = {structure: len(ph.segment(ph.nfd(structure))) for structure in structures}
        if order == "segment_length":
            structures.sort(key=lambda structure: (lengths[structure], structure))
        else:
            structures.sort(key=lambda structure: (-accumulated[structure], structure))
        row_meta = {
            structure: {"length": lengths[structure], "count": accumulated[structure]}
            for structure in structures
        }
        max_length = words["length"].max()
        columns = [str(index) for index in range(1, max_length + 1)] + ["alle"]
        matrix = pl.DataFrame({
            "structure": structures,
            **{
                column: [values.get((structure, column), 0.0) for structure in structures]
                for column in columns
            },
        })
        return matrix, structures, columns, words.height, total_weight, row_meta

    def word_heatmap_figure(matrix, structures, columns, title, unit, row_meta=None, group_by_length=False):
        if matrix is None:
            return None
        fig = px.imshow(
            matrix.select(columns).to_numpy(),
            x=columns,
            y=structures,
            title=title,
            color_continuous_scale="Viridis",
            labels={"color": unit},
        )
        fig.update_xaxes(title="Wortlänge (Silben)", side="bottom")
        fig.update_yaxes(title="Silbenstruktur", autorange="reversed")
        fig.update_layout(template="plotly_white")
        fig.update_traces(
            hovertemplate="Struktur: %{y}<br>Wortlänge: %{x}<br>Anteil: %{z:.2f}<extra></extra>"
        )
        if group_by_length and row_meta:
            for index in range(1, len(structures)):
                if row_meta[structures[index]]["length"] != row_meta[structures[index - 1]]["length"]:
                    fig.add_shape(
                        type="line",
                        x0=-0.5,
                        x1=len(columns) - 0.5,
                        y0=index - 0.5,
                        y1=index - 0.5,
                        line={"color": "black", "width": 1},
                    )
        return fig

    def heatmap_matrix(counts, scale):
        if counts.is_empty():
            return None, []
        labels = sorted(set(counts["first"].to_list()) | set(counts["second"].to_list()))
        total = counts["weight"].sum() or 1
        values = {
            (row["first"], row["second"]): row["weight"] / total * scale
            for row in counts.to_dicts()
        }
        matrix = pl.DataFrame({
            "first": labels,
            **{
                label: [values.get((first, label), 0.0) for first in labels]
                for label in labels
            },
        })
        return matrix, labels

    def heatmap_figure(matrix, labels, title, colorscale, unit, diagonal=False):
        if matrix is None:
            return None
        fig = px.imshow(
            matrix.select(labels).to_numpy(),
            x=labels,
            y=labels,
            title=title,
            color_continuous_scale=colorscale,
            labels={"color": unit},
        )
        fig.update_xaxes(title="2nd", side="bottom")
        fig.update_yaxes(title="1st", autorange="reversed")
        fig.update_layout(template="plotly_white")
        if diagonal and labels:
            fig.add_shape(
                type="line",
                x0=-0.5,
                y0=-0.5,
                x1=len(labels) - 0.5,
                y1=len(labels) - 0.5,
                line={"color": "grey", "dash": "dash"},
            )
        return fig

    def format_count(value):
        return f"{value:,.2f}".rstrip("0").rstrip(".")

    return (
        adjacency_counts,
        bar_figure,
        dependency_counts,
        format_count,
        heatmap_figure,
        heatmap_matrix,
        load_source,
        make_frame,
        margin_table,
        position_group,
        position_table,
        structure_key,
        word_heatmap_figure,
        word_presence_matrix,
    )


@app.cell
def _(mo):
    source_ui = mo.ui.dropdown(["lexique", "wikipron"], value="lexique", label="Source")
    sample_ui = mo.ui.checkbox(value=True, label="Use bundled sample data")
    measure_ui = mo.ui.dropdown(["tokens", "types", "form", "lemma"], value="tokens", label="Measure")
    scheme_ui = mo.ui.dropdown(["disyllable", "word", "overall"], value="disyllable", label="Position scheme")
    max_syl_ui = mo.ui.slider(1, 5, 1, value=2, label="Maximum syllables per word")
    band_ui = mo.ui.slider(0, 10, 1, value=0, label="Frequency decile (0 = all)")
    glides_ui = mo.ui.dropdown(["keep", "exclude"], value="keep", label="Glides")
    semivowel_ui = mo.ui.dropdown(["own", "consonant", "nucleus"], value="own", label="Semivowels")
    min_share_ui = mo.ui.slider(0, 10, 0.1, value=0.1, label="Minimum share (%)")
    by_length_ui = mo.ui.checkbox(value=True, label="Group margins by segment length")
    margin_ui = mo.ui.dropdown(["onset", "coda"], value="onset", label="Heatmap margin")
    bigrams_ui = mo.ui.dropdown(["sliding", "exact"], value="sliding", label="Bigram mode")
    values_ui = mo.ui.dropdown(["permille", "count"], value="permille", label="Heatmap values")
    word_weight_ui = mo.ui.checkbox(value=False, label="Weight word heatmap by selected measure")
    word_order_ui = mo.ui.dropdown(["segment_length", "accumulated"], value="segment_length", label="Word heatmap rows")
    nasal_merge_ui = mo.ui.checkbox(value=True, label="Nasal merge (V/Ṽ)")
    mo.vstack([
        mo.md("## Sylviz interactive notebook"),
        mo.hstack([source_ui, sample_ui, measure_ui]),
        mo.hstack([scheme_ui, max_syl_ui, band_ui]),
        mo.hstack([glides_ui, semivowel_ui, min_share_ui, by_length_ui]),
        mo.hstack([margin_ui, bigrams_ui, values_ui, word_weight_ui]),
    ])
    return (
        band_ui,
        bigrams_ui,
        by_length_ui,
        glides_ui,
        margin_ui,
        max_syl_ui,
        measure_ui,
        min_share_ui,
        scheme_ui,
        semivowel_ui,
        source_ui,
        sample_ui,
        values_ui,
        word_weight_ui,
        word_order_ui,
        nasal_merge_ui,
    )


@app.cell
def _(load_source, sample_ui, source_ui):
    try:
        data = load_source(source_ui.value, sample_ui.value)
        data_error = None
    except Exception as exc:
        data = None
        data_error = str(exc)
    return data, data_error


@app.cell
def _(Selection, data, data_error, glides_ui, make_frame, measure_ui, max_syl_ui, band_ui, scheme_ui, semivowel_ui, nasal_merge_ui):
    if data is None:
        frame = None
        selection = None
        frame_error = data_error or "No data loaded"
    elif measure_ui.value not in data.available:
        frame = None
        selection = None
        frame_error = f"Measure '{measure_ui.value}' is not available for {data.source}"
    else:
        selection = Selection(
            data,
            band=band_ui.value,
            max_syl=max_syl_ui.value,
            glides=glides_ui.value,
            semivowel=semivowel_ui.value,
        )
        frame = make_frame(selection, measure_ui.value, scheme_ui.value, nasal_merge_ui.value)
        frame_error = None
    return frame, frame_error, selection


@app.cell
def _(bar_figure, by_length_ui, frame, format_count, margin_table, min_share_ui, position_table):
    if frame is None:
        margin_onset_fig = None
        margin_coda_fig = None
        position_within_fig = None
        position_all_fig = None
        summary = None
    else:
        onset = margin_table(frame, "onset", min_share_ui.value, by_length_ui.value)
        coda = margin_table(frame, "coda", min_share_ui.value, by_length_ui.value)
        within = position_table(frame, min_share_ui.value, False)
        all_syllables = position_table(frame, min_share_ui.value, True)
        total = frame["weight"].sum()
        margin_onset_fig = bar_figure(onset, "onset", "Anlaut")
        margin_coda_fig = bar_figure(coda, "coda", "Auslaut")
        position_within_fig = bar_figure(
            within, "structure", "% innerhalb der Gruppe", color="position"
        )
        position_all_fig = bar_figure(
            all_syllables,
            "structure",
            f"% aller Silben (n={format_count(total)})",
            color="position",
        )
        summary = f"{frame.height} rows; total weight n={format_count(total)}"
    return (
        margin_coda_fig,
        margin_onset_fig,
        position_all_fig,
        position_within_fig,
        summary,
    )


@app.cell
def _(frame, selection, measure_ui, margin_ui, bigrams_ui, values_ui, word_weight_ui, word_order_ui, nasal_merge_ui, adjacency_counts, dependency_counts, format_count, heatmap_figure, heatmap_matrix, word_presence_matrix, word_heatmap_figure):
    if frame is None:
        adjacency_fig = None
        dependency_fig = None
        word_fig = None
    else:
        scale = 1000 if values_ui.value == "permille" else 1
        unit = "‰" if values_ui.value == "permille" else "Anzahl"
        adj_counts = adjacency_counts(selection, measure_ui.value, margin_ui.value, bigrams_ui.value)
        adj_matrix, adj_labels = heatmap_matrix(adj_counts, scale)
        adj_total = adj_counts["weight"].sum() or 0
        side_name = "Anlaut" if margin_ui.value == "onset" else "Auslaut"
        adjacency_fig = heatmap_figure(
            adj_matrix,
            adj_labels,
            f"{side_name}-Bigramme ({bigrams_ui.value}): {measure_ui.value} — "
            f"n={format_count(frame['weight'].sum())} Silben, n={format_count(adj_total)} Bigramme",
            "Greens" if margin_ui.value == "onset" else "Blues",
            unit,
            diagonal=True,
        )
        dep_counts = dependency_counts(selection, measure_ui.value, nasal_merge_ui.value)
        dep_matrix, dep_labels = heatmap_matrix(dep_counts, scale)
        dep_total = dep_counts["weight"].sum() or 0
        dependency_fig = heatmap_figure(
            dep_matrix,
            dep_labels,
            f"Zweisilber ({measure_ui.value}) — n={format_count(dep_total)} Silbenpaare",
            "PuOr_r",
            unit,
        )
        word_selection = type(selection)(**{**selection.__dict__, "band": 0, "max_syl": 0})
        word_matrix, word_structures, word_columns, word_count, word_weight, row_meta = word_presence_matrix(
            word_selection,
            measure_ui.value,
            word_weight_ui.value,
            nasal_merge_ui.value,
            word_order_ui.value,
        )
        word_measure = "tokens" if measure_ui.value == "types" else measure_ui.value
        if word_weight_ui.value:
            word_title = f"Wortvorkommen ({word_measure} gewichtet) — n={format_count(word_weight)} Gewicht, alle Längen"
            word_unit = f"% des Gewichts ({word_measure})"
        else:
            word_title = f"Wortvorkommen — n={word_count} Wort-Einträge, alle Längen"
            word_unit = "% der Wörter"
        order_title = (
            "gruppiert nach Segmentlänge"
            if word_order_ui.value == "segment_length"
            else "sortiert nach akkumulierten Anzahlen"
        )
        word_fig = word_heatmap_figure(
            word_matrix,
            word_structures,
            word_columns,
            f"{word_title} — {order_title}",
            word_unit,
            row_meta=row_meta,
            group_by_length=word_order_ui.value == "segment_length",
        )
    return adjacency_fig, dependency_fig, word_fig


@app.cell
def _(mo, adjacency_fig, data_error, dependency_fig, frame_error, margin_coda_fig, margin_onset_fig, position_all_fig, position_within_fig, summary, word_fig, word_order_ui, nasal_merge_ui):
    if data_error or frame_error:
        output = mo.md(f"**Error:** {data_error or frame_error}")
    elif summary is None:
        output = mo.md("No data for this selection.")
    else:
        output = mo.vstack([
            mo.md(f"### {summary}"),
            mo.md("#### Anlaut"),
            mo.ui.plotly(margin_onset_fig) if margin_onset_fig else mo.md("No data"),
            mo.md("#### Auslaut"),
            mo.ui.plotly(margin_coda_fig) if margin_coda_fig else mo.md("No data"),
            mo.md("#### Position — within each group"),
            mo.ui.plotly(position_within_fig) if position_within_fig else mo.md("No data"),
            mo.md("#### Position — all syllables"),
            mo.ui.plotly(position_all_fig) if position_all_fig else mo.md("No data"),
            mo.md("#### Adjazenz (Heatmap)"),
            mo.ui.plotly(adjacency_fig) if adjacency_fig else mo.md("No data"),
            mo.md("#### Silben-Abhängigkeit (Heatmap)"),
            mo.ui.plotly(dependency_fig) if dependency_fig else mo.md("No data"),
            mo.md("#### Wortvorkommen (Heatmap)"),
            mo.ui.plotly(word_fig) if word_fig else mo.md("No data"),
            mo.hstack([word_order_ui, nasal_merge_ui]),
        ])
    output
    return


if __name__ == "__main__":
    app.run()
