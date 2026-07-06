# Omni-Bodied Brain

A transplantable robotic brain architecture, trainable in simulation, designed to be body-agnostic at the reasoning layer and body-specific at the control layer.

> Status: **v0.0 implementation in progress (Month 1, Foundation phase)**
>
> See [`omnibrain_spec_v2.md`](../omnibrain_spec_v2.md) for the full technical spec and [`ADR-001-language-boundaries.md`](../ADR-001-language-boundaries.md) / [`ADR-002-htmx-visualization.md`](../ADR-002-htmx-visualization.md) for the locked architecture decisions.

---

## What's built (so far in this scaffold)

| Module | State | Notes |
|---|---|---|
| `omnibrain/high_level/sub_goal_decoder.py` | **Real** | Structured predicate dataclass + decoder spec |
| `omnibrain/low_level/terminator.py` | **Real** | Precedence-ordered termination logic |
| `omnibrain/safety/torque_clamps.py` | **Real** | Per-joint actuator clamps (config-driven) |
| `omnibrain/safety/action_clipping.py` | **Real** | Gymnasium action wrapper |
| `omnibrain/safety/watchdog.py` | **Real** | Command-bus arbiter with bypass-detection |
| `omnibrain/environments/base_env.py` | **Real** | MuJoCo Gymnasium base |
| `omnibrain/environments/arm_env.py` | **Real** | Franka Panda reach task (Bin 1) |
| `omnibrain/utils/reproducibility.py` | **Real** | `seed_everything()` + determinism helpers |
| `omnibrain/evaluation/metrics.py` | **Real** | Per-task success predicates (spec §7.1) |
| `omnibrain/high_level/vlm_backbone.py` | Stub | Interface only — implementation gated on Phase 1 |
| `omnibrain/high_level/lora_adapter.py` | Stub | Interface only — gated on Phase 1 |
| `omnibrain/high_level/policy.py` | Stub | Composition only |
| `omnibrain/low_level/controller.py` | Stub | MLP forward signature |
| `omnibrain/low_level/train_bc.py` | Stub | Will be filled in Month 2 |
| `omnibrain/low_level/train_sac.py` | Stub | Will be filled in Month 2 |
| `omnibrain/data/open_x_embodiment.py` | Stub | Will be filled in Month 1 |
| `omnibrain/domain_rand/*` | Partial | Physics randomization done; visuals/curriculum stubbed |
| `configs/*.yaml` | **Real** | All 5 bodies with joint-limit tables |
| `scripts/demo.py` | **Real** | Runs MuJoCo Franka env + safety gate |
| `tests/test_safety.py` | **Real** | Verifies bypass attempts are caught |
| `tests/test_envs.py` | **Real** | Verifies env resets and steps |
| `tests/test_high_level.py` | **Real** | Verifies sub-goal predicate shape |
| `tests/test_low_level.py` | **Real** | Verifies controller I/O contracts |

---

## Quick start

```bash
# 1. Create venv (use python 3.10+)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install minimum deps needed for smoke test
pip install mujoco gymnasium numpy

# 3. (Optional) Install full deps for training
pip install -r requirements.txt

# 4. Run smoke test (loads Franka, runs 50 random reach steps)
python scripts\demo.py

# 5. Run test suite (no ML deps needed for safety/predicate/env tests)
pytest tests\ -v
```

The smoke test does **not** download Qwen2-VL or any large model. It exercises the foundation: MuJoCo simulation, Gymnasium env, sub-goal predicate dataclass, safety gate. Training is gated on Phase 1 (Month 1, see spec §4).

---

## Roadmap (per spec §8)

- **Month 1** (now): Foundation — repo scaffold, env, safety layer, smoke test
- **Month 2**: Multi-body rollout — 5 bodies across 5 topological bins
- **Month 3**: Cross-embodiment validation — binned transfer tests
- **Month 4**: Hardening — safety penetration tests, ablations
- **Month 5-6**: Stretch goals — Isaac Lab, shared low-level, multi-step

---

## Architecture snapshot

Per [`ADR-001`](../ADR-001-language-boundaries.md):

- **Python (vast majority):** ML training, data, eval, dashboard
- **Rust (focused, post-v1):** safety/watchdog, real-time control loop, rollout worker
- **Bridge:** PyO3 bindings (post-v1)

Per [`ADR-002`](../ADR-002-htmx-visualization.md):

- **Dashboard:** FastAPI + Jinja2 + HTMX (server-rendered HTML, no React)
- **3D viewer:** Three.js embedded in HTMX pages (post-Month-1)
- **Live plots:** Plotly.js or uPlot via CDN, SSE updates

---

## Directory layout

See [`omnibrain_spec_v2.md` §6.2](../omnibrain_spec_v2.md). The inner `omnibrain/omnibrain/` directory is the Python package; outer `omnibrain/` is the project root.

```
omnibrain/
├── README.md              ← you are here
├── requirements.txt
├── .gitignore
├── configs/               ← per-body YAML
├── omnibrain/             ← Python package (import omnibrain.*)
│   ├── high_level/
│   ├── low_level/
│   ├── safety/            ← safety-critical, post-v1 ports to Rust
│   ├── environments/      ← MuJoCo Gymnasium wrappers
│   ├── data/
│   ├── domain_rand/
│   ├── evaluation/
│   └── utils/
├── scripts/               ← entry points (train_*, evaluate, demo)
├── tests/                 ← pytest suite
└── notebooks/             ← exploration + analysis
```

---

## License

Apache 2.0 — see spec header for rationale.
