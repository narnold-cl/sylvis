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
    from sylviz.plots.base import Selection

    return Path, Selection, cache, mo, pl, px, tomllib, ROOT


@app.cell
def _(Path, Selection, cache, pl, px, tomllib, ROOT):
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

    def make_frame(selection, measure, scheme):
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
                "structure": "".join((onset, nucleus, coda)),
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

    def format_count(value):
        return f"{value:,.2f}".rstrip("0").rstrip(".")

    return (
        bar_figure,
        format_count,
        load_source,
        make_frame,
        margin_table,
        position_group,
        position_table,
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
    mo.vstack([
        mo.md("## Sylviz interactive notebook"),
        mo.hstack([source_ui, sample_ui, measure_ui]),
        mo.hstack([scheme_ui, max_syl_ui, band_ui]),
        mo.hstack([glides_ui, semivowel_ui, min_share_ui, by_length_ui]),
    ])
    return (
        band_ui,
        by_length_ui,
        glides_ui,
        max_syl_ui,
        measure_ui,
        min_share_ui,
        scheme_ui,
        semivowel_ui,
        source_ui,
        sample_ui,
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
def _(Selection, data, data_error, glides_ui, make_frame, measure_ui, max_syl_ui, band_ui, scheme_ui, semivowel_ui):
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
        frame = make_frame(selection, measure_ui.value, scheme_ui.value)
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
def _(mo, data_error, frame_error, margin_coda_fig, margin_onset_fig, position_all_fig, position_within_fig, summary):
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
        ])
    output
    return


if __name__ == "__main__":
    app.run()
