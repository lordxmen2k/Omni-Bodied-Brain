"""Low-level controller MLP (spec §3.2).

Per-body policy. Input: proprioception + flattened sub-goal predicate.
Output: joint torques or position targets.

Phase 2 implementation. Stub for now.
"""


class LowLevelController:
    def __init__(self, proprio_dim: int, subgoal_dim: int, action_dim: int):
        self.proprio_dim = proprio_dim
        self.subgoal_dim = subgoal_dim
        self.action_dim = action_dim

    def forward(self, proprioception, sub_goal_flat):
        raise NotImplementedError("Phase 2; see spec §3.2")
