"""finance_eval: evaluation and hypothesis-testing harness for the Mantis finance vertical."""

from .core import *  # noqa: F401,F403
from .core import __all__ as _core_all
from .core import _clean_dates  # noqa: F401  (used by verify_v3.py)

__all__ = list(_core_all)
