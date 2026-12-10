"""Load the DishBrain pandas pickles without trusting them.

Python pickles can run arbitrary code when loaded. The DishBrain files only
need pandas and numpy classes, so this unpickler refuses everything else.
It also goes through pandas' compatibility unpickler, because the files were
written by an old pandas version (they reference Int64Index, removed in 2.0).
"""
from __future__ import annotations

import pickle
from pathlib import Path

from pandas.compat import pickle_compat

_ALLOWED_MODULE_PREFIXES = ("pandas.", "numpy.")
_ALLOWED_EXACT = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "complex"),
    ("pathlib", "PosixPath"),
}


class SafeUnpickler(pickle_compat.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED_EXACT or module.startswith(_ALLOWED_MODULE_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from pickle")


def load(path: str | Path):
    with open(path, "rb") as fh:
        return SafeUnpickler(fh).load()
