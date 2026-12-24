"""Locate the optional vendor extension without starting a server."""

import sys
from importlib.util import find_spec
from pathlib import Path


def locate():
    spec = find_spec("fermion")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("Install fermion-research 0.3.19 in this Python environment.")
    root = Path(next(iter(spec.submodule_search_locations))) / "_neutrino2"
    if not (root / "_gpu").is_dir():
        raise SystemExit("Missing the Linux _neutrino2/_gpu extension.")
    sys.path.insert(0, str(root))
