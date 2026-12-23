"""Cache of parsed data. Plot code and plot parameters do not invalidate it."""
import hashlib
import json
import pickle
from pathlib import Path

from .filters import FilterLog
from .sources import SOURCES

PACKAGE = Path(__file__).parent


def _key(source, path, filters, options):
    files = sorted(Path(path).rglob("*.TextGrid")) if Path(path).is_dir() else [Path(path)]
    code = [PACKAGE / n for n in ("phonology.py", "model.py", "filters.py",
                                  f"sources/{source}.py")]
    h = hashlib.sha256(json.dumps([source, filters, options], sort_keys=True).encode())
    for f in files:
        st = f.stat()
        h.update(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    for f in code:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def load(source, path, filters, options, cache_dir=".cache", refresh=False):
    """Returns (SyllableSet, FilterLog, came_from_cache)."""
    target = Path(cache_dir) / f"{source}-{_key(source, path, filters, options)}.pkl"
    if target.is_file() and not refresh:
        with open(target, "rb") as f:
            return (*pickle.load(f), True)
    log = FilterLog(filters)
    data = SOURCES[source].load(path, log, options)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as f:
        pickle.dump((data, log), f)
    return data, log, False
