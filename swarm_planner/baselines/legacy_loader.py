"""Import the original ``Optimizer Integrated.py`` without a display.

The thesis optimizer is a Tkinter application; its algorithmic methods only
need plain attributes, so we stub ``tkinter`` (when it is missing or when no
display is wanted) and build the object without running ``__init__``.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_FILE = REPO_ROOT / "legacy" / "Optimizer Integrated.py"


def _install_tk_stub():
    if "tkinter" in sys.modules and not getattr(sys.modules["tkinter"], "_is_stub", False):
        return
    try:
        import tkinter  # noqa: F401
        return
    except Exception:
        pass
    tk = types.ModuleType("tkinter")
    tk._is_stub = True
    ttk = types.ModuleType("tkinter.ttk")
    fd = types.ModuleType("tkinter.filedialog")
    tk.ttk, tk.filedialog = ttk, fd
    sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk, "tkinter.filedialog": fd})
    agg = types.ModuleType("matplotlib.backends.backend_tkagg")
    agg.FigureCanvasTkAgg = object
    sys.modules["matplotlib.backends.backend_tkagg"] = agg


_MODULE = None


def load_legacy():
    global _MODULE
    if _MODULE is None:
        import matplotlib
        matplotlib.use("Agg")
        _install_tk_stub()
        spec = importlib.util.spec_from_file_location("legacy_optimizer", LEGACY_FILE)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        _MODULE = mod
    return _MODULE


@contextlib.contextmanager
def quiet(enabled: bool = True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield
