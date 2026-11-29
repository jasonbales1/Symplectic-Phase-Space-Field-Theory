"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.diagrammatic_selection_rules`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.diagrammatic_selection_rules import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.diagrammatic_selection_rules", run_name="__main__")
