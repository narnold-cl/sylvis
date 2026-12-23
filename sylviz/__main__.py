"""Command line. See `make help`."""
import argparse
import hashlib
import inspect
import itertools
import sys
import tomllib
from pathlib import Path

from . import cache
from .filters import RULES
from .model import MEASURES
from .plots import PLOTS
from .plots.base import REF_TEXT, SOURCE_TEXT, Selection, save
from .sources import SOURCES

ROOT = Path(__file__).resolve().parent.parent
SELECTION = {"band": [0], "max_syl": [2], "glides": ["keep"], "semivowel": ["own"]}
CHOICES = {
    "glides": ["keep", "exclude"], "semivowel": ["own", "consonant", "nucleus"],
    "sort": ["onset", "coda", "diff"], "scheme": ["disyllable", "word", "overall"],
    "metric": ["pp", "relative"], "margin": ["onset", "coda"],
    "order": ["sonority", "first", "second"], "values": ["permille", "percent", "count"],
    "prune": ["none", "empty", "sparse"], "bigrams": ["sliding", "exact"],
    "unit": ["syllable", "onset", "coda"],
    "small": ["color", "label", "hide"],
}
SHORT = {"max_syl": "maxsyl", "semivowel": "sv", "by_length": "bylen", "min_share": "min",
         "mirrormerge": "mmerge", "nasal_merge": "nmerge", "class_bg": "classbg",
         "min_line": "minline", "min_count": "mincount",
         "glide_merge": "gmerge", "left_labels": "leftlabels"}


def plot_defaults(name):
    sig = inspect.signature(PLOTS[name])
    return {k: p.default for k, p in sig.parameters.items()
            if k not in ("sel", "measures", "ref", "series")}


def yesno(text):
    if text.lower() in ("yes", "true", "1"):
        return True
    if text.lower() in ("no", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("use yes or no")


def parser():
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--config", default=str(ROOT / "config" / "pipeline.toml"))
    data.add_argument("--source", choices=list(SOURCES))
    data.add_argument("--input", help="file (or TextGrid folder) instead of the configured one")
    data.add_argument("--sample", action="store_true", help="use the small sample data")
    data.add_argument("--filter", action="append", default=[], choices=list(RULES))
    data.add_argument("--no-filter", action="append", default=[], choices=list(RULES))
    data.add_argument("--lemma-mode", choices=["lemma-rows", "repeat"])
    data.add_argument("--refresh", action="store_true", help="ignore the cache")

    common = argparse.ArgumentParser(add_help=False, parents=[data])
    for key, default in SELECTION.items():
        common.add_argument("--" + key.replace("_", "-"), nargs="+", type=type(default[0]),
                            choices=CHOICES.get(key))
    common.add_argument("--symbol", help="consonant symbol (C or K)")
    common.add_argument("--measures", help="panels, e.g. types,form or types+tokens,form (default: auto)")
    common.add_argument("--ref", nargs="+", choices=MEASURES,
                        help="sorting reference(s); one set of figures each")
    common.add_argument("--out", default="plots")
    common.add_argument("--png", action="store_true", help="only PNG")
    common.add_argument("--svg", action="store_true", help="only SVG")
    common.add_argument("--no-standalone", action="store_true",
                        help="no single-panel copies of combined figures")

    ap = argparse.ArgumentParser(prog="sylviz")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("load", parents=[data], help="parse, cache and report filters")
    sub.add_parser("options", help="list all plots and parameters")
    for name, func in PLOTS.items():
        p = sub.add_parser(name, parents=[common], help=func.__doc__)
        for key, default in plot_defaults(name).items():
            p.add_argument("--" + key.replace("_", "-"), nargs="+",
                           type=yesno if isinstance(default, bool) else type(default),
                           choices=CHOICES.get(key))
        if name == "compare":
            p.add_argument("--series", nargs="+", help="source:measure[:dN] ...")
    return ap


def print_options():
    print("Selection (all plots):")
    for key, default in SELECTION.items():
        print(f"  --{key.replace('_', '-'):12} default {default[0]!s:6} "
              f"{'|'.join(CHOICES.get(key, ['number']))}")
    print(f"  --measures     default auto   list from {','.join(MEASURES)}")
    print(f"  --ref          default per plot, see config [ref]; "
          f"{'|'.join(MEASURES)}")
    for name in PLOTS:
        print(f"\n{name}: {PLOTS[name].__doc__.splitlines()[0]}")
        for key, default in plot_defaults(name).items():
            values = "|".join(CHOICES.get(key, ["yes|no" if isinstance(default, bool)
                                                else "number"]))
            print(f"  --{key.replace('_', '-'):12} default {default!s:11} {values}")
    print("\nFilters (--filter NAME / --no-filter NAME, or config [filters]):")
    for name, (on, can, text) in RULES.items():
        print(f"  {name:24} {'on ' if on else 'off'}{'' if can else ' (fixed)'}  {text}")


class Loader:
    """Loads (and caches) sources once per run."""

    def __init__(self, args, config):
        self.args, self.config, self.done = args, config, {}
        self.filters = dict(config.get("filters", {}))
        self.filters |= {n: True for n in args.filter} | {n: False for n in args.no_filter}
        unknown = set(self.filters) - set(RULES)
        if unknown:
            sys.exit(f"unknown filter(s) in config: {unknown}")
        self.options = dict(config.get("options", {}))
        if args.lemma_mode:
            self.options["lemma_mode"] = args.lemma_mode

    def path(self, source):
        table = self.config["sample" if self.args.sample else "sources"]
        chosen = self.args.input if source == self.main and self.args.input else table[source]
        path = Path(chosen)
        return path if path.is_absolute() or path.exists() else ROOT / path

    @property
    def main(self):
        return self.args.source or self.config.get("source", "lexique")

    def get(self, source):
        if source not in self.done:
            path = self.path(source)
            if not path.exists():
                return None
            data, log, cached = cache.load(source, path, self.filters, self.options,
                                           self.config.get("cache_dir", ".cache"),
                                           self.args.refresh)
            self.done[source] = data
            print(f"source={source} path={path} cache={'hit' if cached else 'built'} "
                  f"options={self.options}")
            if self.args.command == "load" or not cached:
                print(log.report())
            else:
                active = ", ".join(n for n, on in log.active.items() if on)
                dropped = sum(1 for r in log.rows if r[1] == "dropped")
                print(f"active filters: {active}; dropped entries: {dropped:,}")
            log.write(Path(self.config.get("log_dir", "logs")) / f"rejected_{source}.tsv")
        return self.done[source]


def filename(name, source, params):
    def text(v):
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, (list, tuple)):
            joined = "+".join(x.replace(":", "-") for x in v)
            return joined if len(joined) <= 60 else hashlib.sha1(joined.encode()).hexdigest()[:8]
        return str(v)
    return f"{name}__{source}__" + "_".join(f"{SHORT.get(k, k)}-{text(v)}"
                                            for k, v in params.items())


def resolve_measures(name, wanted, data, config):
    """One entry per panel; positions also accepts "a+b" to subdivide a panel."""
    if wanted in (None, "auto"):
        if name == "margins":
            wanted = "lemma,form,tokens,types"
        else:
            by_plot = config.get("panels", {}).get(name, {})
            wanted = by_plot.get(data.source) or \
                config.get("measures", {}).get(data.source, "types,tokens")
    panels = []
    for panel in wanted.split(","):
        parts = [m for m in panel.split("+") if m in data.available]
        if name == "positions" and parts:
            panels.append("+".join(parts))
        else:
            panels += parts
    return panels


def series_for(args, loader, selection):
    specs = args.series or loader.config.get("compare", {}).get("series", [])
    series = []
    for spec in specs:
        source, measure, *band = spec.split(":")
        data = loader.get(source)
        if data is None or measure not in data.available:
            print(f"compare: skipped series {spec} (no data for it)")
            continue
        sel = Selection(data, **{**selection, "band": int(band[0][1:]) if band else 0})
        label = [SOURCE_TEXT.get(source, source), REF_TEXT[measure]]
        label += [f"Dezil {band[0][1:]}"] if band else []
        series.append((", ".join(label), sel, measure))
    return series


def main():
    args = parser().parse_args()
    if args.command == "options":
        return print_options()
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    loader = Loader(args, config)
    data = loader.get(loader.main)
    if data is None:
        sys.exit(f"input not found: {loader.path(loader.main)} (try --sample)")
    if args.command == "load":
        return

    name, defaults = args.command, plot_defaults(args.command)
    configured = config.get("defaults", {})
    grid = {k: getattr(args, k) or [configured.get(k, v[0])] for k, v in SELECTION.items()}
    grid |= {k: getattr(args, k) or [configured.get(k, v)] for k, v in defaults.items()}
    refs = args.ref or config.get("ref", {}).get(name, configured.get("ref", "types"))
    refs = [refs] if isinstance(refs, str) else refs
    measures = resolve_measures(name, args.measures, data, config)
    refs = [r for r in refs if r in data.available]
    if not refs or not measures:
        print(f"skipped {name}: source {data.source} has no requested measure")
        return
    formats = [f for f in ("png", "svg") if getattr(args, f)] or ["png", "svg"]
    made = skipped = 0
    for ref, *combo in itertools.product(refs, *grid.values()):
        params = dict(zip(grid, combo))
        selection = {k: params[k] for k in SELECTION}
        selection["symbol"] = args.symbol or configured.get("symbol", "C")
        sel = Selection(data, **selection)
        own = {k: params[k] for k in defaults}
        extra = {}
        if name == "compare":
            extra["series"] = series_for(args, loader, selection)
            if not extra["series"]:
                sys.exit("compare: no series available")
        meta = {"source": data.source, **selection, **own, "ref": ref,
                "measures": measures}
        if name == "compare":
            meta["series"] = args.series or config.get("compare", {}).get("series", [])
        named = {k: v for k, v in meta.items() if k != "source"}
        named["measures"] = "-vs-".join(measures)
        stem = filename(name, data.source, named)
        panels = [measures]
        if len(measures) > 1 and name not in ("nasals", "compare") and not args.no_standalone:
            panels += [[m] for m in measures]
        for shown in panels:
            output = PLOTS[name](sel, shown, ref, **own, **extra)
            if output is None:
                skipped += 1
                print(f"skipped (no data left): {stem}")
                break
            alone = shown is not measures
            if alone:
                output.add_title = None
            save(output, Path(args.out) / data.source / name,
                 stem + (f"__panel-{shown[0]}" if alone else ""), formats, meta)
            made += 1
    print(f"{name}: {made} figure(s), {skipped} skipped -> {args.out}/{data.source}/{name}/")


main()
