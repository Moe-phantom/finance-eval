"""finance_eval: evaluation and hypothesis-testing harness for the Mantis finance vertical."""

from .core import *  # noqa: F401,F403
from .core import __all__ as _core_all
from .core import _clean_dates  # noqa: F401  (used by verify_v3.py)
from .walkforward import *  # noqa: F401,F403
from .walkforward import __all__ as _wf_all
from .hypotheses import *  # noqa: F401,F403
from .hypotheses import __all__ as _hyp_all
from .data_checks import *  # noqa: F401,F403
from .data_checks import __all__ as _dc_all

__all__ = list(_core_all) + list(_wf_all) + list(_hyp_all) + list(_dc_all)
