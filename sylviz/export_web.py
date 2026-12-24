#!/usr/bin/env python3
"""Export plot data and compile the interactive GitHub Pages dashboard.

Usage: python3 -m sylviz.export_web --source lexique --sample --out docs/data
The dashboard is written to docs/index.html with the sample data embedded.
"""
import argparse
import json
import sys
from pathlib import Path

import tomllib

from . import cache
from .filters import RULES
from .model import MEASURES
from .plots.base import Selection
from .sources import SOURCES

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def export_margins(sel, source):
    """Export margin data (onset/coda structures by measure)."""
    from .model import totals
    from .plots import bars

    reverse = lambda k: k[::-1]
    
    def key(side):
        def f(s):
            return sel.classes(s)[0 if side == "onset" else 2]
        return f
    
    available = [m for m in MEASURES if m in sel.data.available]
    data = {}
    for side in ("onset", "coda"):
        side_data = {}
        for m in available:
            items = sel.items(m)
            counts = totals(items, key(side), m)
            total = sum(counts.values()) or 1
            side_data[m] = {k: {"count": v, "share": v / total * 100} 
                           for k, v in counts.items() if v > 0}
        data[side] = side_data
    
    # total syllable count
    total_syl = sum(w for _, w in sel.items("tokens"))
    
    return {
        "source": source,
        "total_syllables": total_syl,
        "measures": available,
        "data": data
    }


def export_positions(sel, source):
    """Export position data (syllable structures by position)."""
    from .model import totals
    from .plots.bars import SCHEMES
    
    groups = SCHEMES["disyllable"]
    available = [m for m in MEASURES if m in sel.data.available]
    
    data = {}
    for m in available:
        items = sel.items(m)
        m_data = {}
        for name, (test, _) in groups.items():
            chosen = [(s, w) for s, w in items if test(s)]
            counts = totals(chosen, lambda s: "".join(sel.classes(s)), m)
            total = sum(counts.values()) or 1
            m_data[name] = {k: {"count": v, "share": v / total * 100} 
                           for k, v in counts.items() if v > 0}
        data[m] = m_data
    
    total_syl = sum(w for _, w in sel.items("tokens"))
    
    return {
        "source": source,
        "total_syllables": total_syl,
        "measures": available,
        "groups": list(groups.keys()),
        "data": data
    }


def export_adjacency(sel, source):
    """Export adjacency (phoneme bigram) data."""
    from .model import totals
    
    def key(s):
        cluster = s.form[0]  # onset
        return list(zip(cluster, cluster[1:]))
    
    available = [m for m in MEASURES if m in sel.data.available]
    data = {}
    for m in available:
        items = sel.items(m)
        counts = totals(items, key, m)
        total = sum(counts.values()) or 1
        data[m] = {f"{a}->{b}": {"count": v, "permille": v / total * 1000} 
                   for (a, b), v in counts.items() if v > 0}
    
    # inventory of phonemes
    inventory = sorted({x for s, _ in sel.items("tokens") for c in (s.onset, s.coda) 
                        if len(c) > 1 for x in c})
    
    return {
        "source": source,
        "measures": available,
        "inventory": inventory,
        "data": data
    }


def export_dependency(sel, source):
    """Export dependency (syllable pair) data."""
    available = [m for m in MEASURES if m in sel.data.available]
    data = {}
    for m in available:
        pair_counts = sel.data.pairs["tokens" if m == "types" else m]
        m_data = {}
        total = sum(pair_counts.values()) or 1
        for (a, b), w in pair_counts.items():
            if w <= 0:
                continue
            key = f"{''.join(sel.classes(a))}->{''.join(sel.classes(b))}"
            m_data[key] = {"count": w, "permille": w / total * 1000}
        data[m] = m_data
    
    return {
        "source": source,
        "measures": available,
        "data": data
    }


def export_sonority(sel, source):
    """Export aligned sonority profiles for interactive line plots."""
    from .plots.sonority import sonority_records, with_jitter

    available = [m for m in MEASURES if m in sel.data.available]
    data = {}
    word_ids = set()
    for measure in available:
        records = with_jitter(sonority_records(sel, measure), .035)
        word_ids.update(record["word"] for record in records)
        data[measure] = [
            {
                "word": record["word"],
                "position": record["position"],
                "length": record["length"],
                "weight": record["weight"],
                "ipa": record["ipa"],
                "points": [
                    {
                        "segment": point["segment"],
                        "x": point["x"],
                        "plot_x": point["plot_x"],
                        "y": point["y"],
                        "core": point["core"],
                    }
                    for point in record["points"]
                ],
            }
            for record in records
        ]
    return {
        "source": source,
        "measures": available,
        "word_count": len(word_ids),
        "jitter": .035,
        "alpha": .25,
        "data": data,
    }


def build_html(exports, source, template_path, html_path):
    """Compile the selected source's plots into a self-contained dashboard."""
    payload = json.dumps({source: exports}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = template_path.read_text(encoding="utf-8")
    marker = "/*__SYLVIZ_COMPILED_DATA__*/"
    if marker not in template:
        raise SystemExit(f"{template}: compiled-data marker not found")
    html_path.write_text(
        template.replace(marker, f"window.SYLVIZ_DATA = {payload};"),
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(prog="sylviz.export_web")
    ap.add_argument("--config", default=str(ROOT / "config" / "pipeline.toml"))
    ap.add_argument("--source", choices=list(SOURCES), default="lexique")
    ap.add_argument("--sample", action="store_true", help="use the small sample data")
    ap.add_argument("--out", default="docs/data", help="output directory for JSON files")
    ap.add_argument("--template", default=str(ROOT / "docs" / "index.template.html"),
                    help="HTML template for the compiled dashboard")
    ap.add_argument("--html", default=str(ROOT / "docs" / "index.html"),
                    help="output path for the compiled dashboard")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache")
    args = ap.parse_args()
    
    config = load_config(args.config)
    table = config["sample" if args.sample else "sources"]
    path = Path(table[args.source])
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    
    if not path.exists():
        print(f"Input not found: {path}", file=sys.stderr)
        sys.exit(1)
    
    filters = dict(config.get("filters", {}))
    options = dict(config.get("options", {}))
    
    data, log, cached = cache.load(args.source, path, filters, options,
                                     config.get("cache_dir", ".cache"), args.refresh)
    
    sel = Selection(data, band=0, max_syl=2, glides="keep", semivowel="own", symbol="C")
    
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    exports = {
        "margins": export_margins(sel, args.source),
        "positions": export_positions(sel, args.source),
        "adjacency": export_adjacency(sel, args.source),
        "dependency": export_dependency(sel, args.source),
        "sonority": export_sonority(sel, args.source),
    }
    
    for name, export_data in exports.items():
        output = out_dir / f"{name}_{args.source}.json"
        with open(output, "w", encoding="utf-8") as f:
            if name == "sonority":
                json.dump(export_data, f, ensure_ascii=False, separators=(",", ":"))
            else:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
        print(f"Exported {name}: {output}")

    template = Path(args.template)
    html = Path(args.html)
    if template.is_file():
        build_html(exports, args.source, template, html)
        print(f"Compiled interactive dashboard: {html}")
    else:
        print(f"HTML template not found; skipped dashboard: {template}", file=sys.stderr)

    print(f"\nDone! {len(exports)} JSON files exported to {out_dir}/")


if __name__ == "__main__":
    main()
