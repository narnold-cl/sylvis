"""Backends. load(path, FilterLog, options) -> SyllableSet."""
from . import lexique, rhapsodie, wikipron

SOURCES = {"lexique": lexique, "wikipron": wikipron, "rhapsodie": rhapsodie}
