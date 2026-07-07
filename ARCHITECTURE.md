# Architecture

High-level architecture diagram and rationale. Source-of-truth: `omnibrain_spec_v2.md`. Decisions-of-record: `ADR-001-language-boundaries.md`, `ADR-002-htmx-visualization.md`.

## System diagram

```
                ┌──────────────────────────────────────────┐
                │            Instruction (text)            │
                └─────────────────┬────────────────────────┘
                                  │
                ┌─────────────────▼────────────────────────┐
                │      High-Level Policy (body-agnostic)    │
                │  ┌─────────────────────────────────────┐  │
                │  │  Frozen VLM (Qwen2-VL-2B / Tiny)     │  │
                │  │       + LoRA adapter (50M params)    │  │
                │  │       + Structured sub-goal decoder  │  │
                │  └─────────────────────────────────────┘  │
                │  Output: SubGoal predicate (target,       │
                │  primitive, params, termination)          │
                └─────────────────┬────────────────────────┘
                                  │ 1-10 Hz
                ┌─────────────────▼────────────────────────┐
                │      Low-Level Controller (body-specific) │
                │  MLP / small transformer (~5M params)       │
                │  Input: proprioception + SubGoal           │
                │  Output: joint torques (or position cmds)  │
                └─────────────────┬────────────────────────┘
                                  │ 100-1000 Hz
                ┌─────────────────▼────────────────────────┐
                │  Safety Layer (hard-wired, no bypass)      │
                │  - Joint torque clamps (per-actuator)      │
                │  - Action-space clipping (training-time)    │
                │  - Watchdog (collision / limit / heartbeat)│
                └─────────────────┬────────────────────────┘
                                  │ safe commands
                ┌─────────────────▼────────────────────────┐
                │  MuJoCo Simulation (any of 5 bodies)       │
                │  - Franka FR3, H1, Go1: real Menagerie      │
                │  - Fetch, TurtleBot: built-in fallback     │
                └──────────────────────────────────────────┘
```

## Module map

| Package | Role | Key files |
|---|---|---|
| `omnibrain.high_level` | Frozen VLM + LoRA + structured decoder | `policy.py`, `decoder_head.py`, `vlm_backbone.py`, `lora_adapter.py`, `losses.py` |
| `omnibrain.low_level` | Body-specific controller + training | `controller.py`, `train_bc.py`, `train_sac.py`, `terminator.py`, `eval_bc_convergence.py` |
| `omnibrain.safety` | Hard-wired safety (post-v1: Rust) | `torque_clamps.py`, `action_clipping.py`, `watchdog.py` |
| `omnibrain.environments` | 5 MuJoCo Gymnasium envs | `arm_env.py`, `humanoid_env.py`, `quadruped_env.py`, `mobile_manipulator_env.py`, `wheeled_env.py` |
| `omnibrain.data` | Open X-Embodiment loader + synthetic demos | `open_x_embodiment.py`, `collect_demos.py`, `preprocessing.py` |
| `omnibrain.domain_rand` | Physics + visual DR + curriculum | `physics.py`, `visuals.py`, `curriculum.py` |
| `omnibrain.evaluation` | Metrics + cross-embodiment eval | `metrics.py`, `cross_embodiment.py` |
| `omnibrain.dashboard` | FastAPI + HTMX (per ADR-002) | `app.py` + Jinja2 templates |
| `omnibrain.utils` | Repro, logging, URDF/MJCF | `reproducibility.py`, `logging.py`, `urdf_to_mjcf.py` |

## Data flow per episode

1. User / scripted policy emits an instruction (e.g. "reach the red cube").
2. High-level policy encodes (image, instruction) → SubGoal predicate.
3. Low-level controller reads (proprioception, SubGoal) → joint action.
4. Watchdog gates the action: torque clamps, joint-state check, collision check.
5. MuJoCo steps physics. New proprioception computed.
6. Repeat steps 3-5 at 100-1000 Hz until sub-goal terminates (done signal, time budget, or safety shutdown).
7. High-level re-evaluates at 1-10 Hz tick (or earlier if sub-goal terminates).

## Key invariants

- **Body-agnostic interface**: same SubGoal shape produced regardless of body type. The high-level never sees joint angles.
- **Safety never bypassed**: All motor commands flow through the watchdog. No policy module can write directly to actuators.
- **Frequencies preserved**: High-level at 1-10 Hz, low-level at 100-1000 Hz (controlled by ctrl_repeat in eval/training).
- **Reproducibility**: `seed_everything()` + config SHA + git SHA recorded per run.

## Known limitations

- **Real Menagerie models for Fetch and TurtleBot** — not in Menagerie, currently using built-in fallback bodies.
- **Qwen2-VL-2B training** — works in code, requires 4GB download + GPU for actual training.
- **Open X-Embodiment full data** — synthetic fallback works; full loader requires HF dataset download.
- **Sim-to-real** — explicitly out of v1 scope per spec.

## See also

- `../omnibrain_spec_v2.md` — full technical spec.
- `../ADR-001-language-boundaries.md` — why Rust is locked for safety/realtime only.
- `../ADR-002-htmx-visualization.md` — why the dashboard is server-rendered HTML.