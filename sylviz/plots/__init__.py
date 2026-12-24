"""Plot registry."""
from .bars import compare, margins, nasals, positions
from .heatmaps import adjacency, dependency
from .sonority import sonority

PLOTS = {"margins": margins, "positions": positions, "nasals": nasals,
         "adjacency": adjacency, "dependency": dependency, "compare": compare,
         "sonority": sonority}
