# Changelog

All notable changes to omnibrain.

## [0.0.2] - 2026-07-06

### Convergence proof
- **BC controller achieves 100% success on Franka reach** (vs 100% oracle IK, mean distance 1.2cm).
  Validates the architecture: structured sub-goal predicate → MLP controller → IK-like joint targets → kinematic env.
- Kinematic fallback env: action directly drives qpos (bypasses MuJoCo PD-controller overshoot).
  Real Franka (Menagerie FR3, 7-DOF) uses full physics; fallback is kinematic for any-machine smoke tests.

### Domain randomization
- Visual DR (`omnibrain/domain_rand/visuals.py`): camera pose, material RGB, lighting jitter.
- DR curriculum (`omnibrain/domain_rand/curriculum.py`): widens DR ranges when success plateaus.

### Safety
- 15 new penetration tests (`tests/test_safety_penetration.py`) covering NaN/Inf actions,
  extreme torques, simultaneous breaches, heartbeat starvation, event log overflow.
- check_joint_states now rejects NaN/Inf joint states explicitly.
- clamp_torques zero-output on non-finite inputs.

### Menagerie
- 3/5 body envs now use real Menagerie MJCF (Fr3, H1, Go1).
- Fetch and TurtleBot fall back to built-in models (not in Menagerie).

### Dashboard
- 3D viewer (Three.js) embedded in episodes page.
- Plotly.js live loss chart wired to /api/metrics/stream SSE.
- /api/scene/&lt;body&gt; SSE endpoint pushes joint positions for the 3D viewer.

### Tests
- 89 → 104 tests passing.

## [0.0.1] - 2026-07-06

Initial scaffold + Phase 1/2 implementation:
- Sub-goal predicate (structured, frozen in ADR-001).
- VLM backbone (Tiny + Qwen2VL stub) + LoRA + decoder head + composite loss.
- Low-level MLP controller + BC/SAC training entry points.
- 5 body envs (Franka + 4 fallback bodies).
- Cross-embodiment evaluator + binned transfer test.
- FastAPI + HTMX dashboard.
- 89 tests across 14 test files.

[0.0.1]: https://github.com/user/omnibrain (initial commit)