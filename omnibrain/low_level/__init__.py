"""Low-level policy stack (body-specific controller).

Module map (per spec §3.2):
- controller.py    — MLP / transformer policy
- train_bc.py      — BC pretraining from Open X-Embodiment demos
- train_sac.py     — SAC fine-tuning
- terminator.py    — sub-goal termination logic (REAL, in this package)
"""

from omnibrain.low_level.terminator import (
    TerminationReason,
    TerminationResult,
    is_terminated,
)

__all__ = ["TerminationReason", "TerminationResult", "is_terminated"]
