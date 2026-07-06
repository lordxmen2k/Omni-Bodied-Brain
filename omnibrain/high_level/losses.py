"""Composite high-level training loss (spec §3.1).

Components when implemented:
    - cross-entropy on `primitive`
    - MSE on continuous `params` (per-primitive head)
    - cross-entropy on object class (or L1 on pixel coords)
    - BCE on `done_signal`
    - auxiliary MSE on `sub_goal_embedding`
"""
