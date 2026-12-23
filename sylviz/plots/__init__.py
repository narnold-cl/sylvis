"""Plot registry."""
from .bars import compare, margins, nasals, positions
from .heatmaps import adjacency, dependency

PLOTS = {"margins": margins, "positions": positions, "nasals": nasals,
         "adjacency": adjacency, "dependency": dependency, "compare": compare}
