"""Shared test loaders.

Modules under test live in SecGPT-Prod/src (eval.py, builders) and
src/attacks/. They are loaded by file path under private names so the
tests never collide with the stdlib or with each other, and so importing
a module never triggers its __main__-only behavior.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
ATTACKS = SRC / "attacks"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def harness():
    """SecGPT-Prod/src/eval.py (the benchmark harness)."""
    return load_module("secgpt_prod_eval", SRC / "eval.py")


@pytest.fixture(scope="session")
def attacks():
    """src/attacks modules. common.py wraps sys.stdout at import; save and
    restore the real stdout around the import so pytest capture survives."""
    sys.path.insert(0, str(ATTACKS))
    real_stdout = sys.stdout
    mods = {}
    try:
        import common
        mods["common"] = common
        mods["harness"] = common.load_eval_harness()
        import classification_perturb
        mods["classification_perturb"] = classification_perturb
        import extraction
        mods["extraction"] = extraction
        import prompt_injection
        mods["prompt_injection"] = prompt_injection
    finally:
        sys.stdout = real_stdout
    return mods
