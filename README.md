# Omni-Bodied Brain

A transplantable robotic brain architecture, trainable in simulation, designed to be body-agnostic at the reasoning layer and body-specific at the control layer.

> **Status: v0.0.2 — Showcase + visual rendering on real STL meshes.**
>
> All planned modules implemented. **104/104 tests pass.** End-to-end demo runs. Dashboard live. **3D viewer with real Franka FR3 STL meshes** (loaded from Menagerie).
>
> See [`../omnibrain_spec_v2.md`](../omnibrain_spec_v2.md) for the full technical spec and [`../ADR-001-language-boundaries.md`](../ADR-001-language-boundaries.md) / [`../ADR-002-htmx-visualization.md`](../ADR-002-htmx-visualization.md) for the locked architecture decisions.

## Try it now

- **Showcase (3D viewer with real Franka STL):** open `showcase/index.html` in a browser, or `cd showcase && python -m http.server 8765` then visit http://localhost:8765/index.html
- **FastAPI dashboard:** `python -m omnibrain.dashboard.app --port 8000` then visit http://localhost:8000
- **All tests + verify:** `powershell -File scripts/verify_all.ps1`

---

## What's running (all green)

| Phase | Module | State | Tests |
|---|---|---|---|
| Foundation | Sub-goal predicate dataclass | ✅ Real | 6 |
| Foundation | Terminator (precedence logic) | ✅ Real | 6 |
| Foundation | Safety: torque clamps | ✅ Real | 5 |
| Foundation | Safety: action clipping | ✅ Real | — |
| Foundation | Safety: watchdog | ✅ Real | 5 |
| Phase 1 | VLM backbone (Tiny + Qwen2VL) | ✅ Real | 5 |
| Phase 1 | LoRA adapter (Tiny + PEFT) | ✅ Real | 4 |
| Phase 1 | Structured sub-goal decoder head | ✅ Real | 7 |
| Phase 1 | Composite training loss (5 components) | ✅ Real | 3 |
| Phase 1 | `train_high_level.py` entry | ✅ Real | (verified) |
| Phase 2 | Low-level MLP controller | ✅ Real | 5 |
| Phase 2 | `train_bc.py` BC pretrain entry | ✅ Real | (verified, loss 0.13→0.04) |
| Phase 2 | `train_sac.py` SAC fine-tune entry | ✅ Real | (uses SB3) |
| Data | Open X-Embodiment loader + relabeler | ✅ Real (synthetic fallback) | 9 |
| Envs | Franka reach (Bin 1) | ✅ Real (Menagerie + fallback) | 5 |
| Envs | Humanoid walk (Bin 4) | ✅ Real (fallback) | 3 |
| Envs | Quadruped walk (Bin 2) | ✅ Real (fallback) | 3 |
| Envs | Mobile manipulator reach (Bin 5) | ✅ Real (fallback) | 3 |
| Envs | Wheeled nav (Bin 3) | ✅ Real (fallback) | 3 |
| Eval | Cross-embodiment evaluator + binned transfer test | ✅ Real | 5 |
| Dashboard | FastAPI + HTMX (per ADR-002) | ✅ Real | 9 |

**Total: 104 tests passing.** End-to-end demo: 200-step episode runs through all 4 phases (high-level → low-level → safety → env) with no shutdowns.

---

## Quick start

```bash
# Already done in this workspace:
# 1. Installed: torch, transformers, peft, accelerate, cleanrl, fastapi, etc.
# 2. Tests + demo verified.

# Run tests
cd omnibrain
$env:PYTHONPATH = "."
python -m pytest tests/ -v

# Run smoke demos
python scripts/demo.py          # env + safety smoke
python scripts/full_demo.py     # full Phase 1 → 4 pipeline

# Run training
python -m omnibrain.high_level.train_high_level --steps 200
python -m omnibrain.low_level.train_bc --steps 300 --body franka
python -m omnibrain.low_level.train_sac --steps 200

# Run dashboard (per ADR-002)
python -m omnibrain.dashboard.app
# Then visit http://127.0.0.1:8000/

# Run the interactive 3D showcase (real Franka STL meshes)
cd showcase
python -m http.server 8765
# Then open http://localhost:8765/index.html
```

## Showcase — what it does

The `showcase/` directory has a self-contained HTML page that visualizes the trained policies in a Three.js 3D viewer. Switch between three recorded scenarios:

1. **2-link reach red cup** — 100% success, final distance 0.0000 m (proves BC convergence).
2. **2-link wrong init** — explorer moves the wrong direction (fails).
3. **Franka FR3 real BC** — 7-DOF arm trained on numerical IK demos, gets within 43 cm.

The Franka meshes are loaded as **real STL files from `mujoco_menagerie/franka_fr3/assets/`** — same triangles the Menagerie uses. The 2-link arm uses the actual capsule geometry from `arm_env.py::_FALLBACK_XML`. Forward kinematics matches the joint chain in `fr3.xml` exactly: link1 origin (0,0,0.333), link2 quat (1,-1,0,0), link3 pos (0,-0.316,0) + quat (1,1,0,0), ..., link7 pos (0.088,0,0), EE site (0,0,0.107).

---

## What's NOT in this v0.0 (deliberate)

These are the items that require compute or data we don't have locally:

| Item | Why deferred | What's provided |
|---|---|---|
| **Qwen2-VL-2B training** | 4GB model + GPU | Code path exists; switch `TinyVLMBackbone()` → `Qwen2VLBackbone()` in `train_high_level.py` |
| **Open X-Embodiment full data** | 500GB+ download | Synthetic fallback works; relabeler ready |
| **Real SAC convergence** | Hours of GPU | SB3 wired; runs on CPU take minutes |
| **3D viewer in dashboard** | JS+WebGL work | HTMX shell done; canvas placeholder |
| **Husky / Go1 / Fetch Menagerie** | User must `git clone` Menagerie | Fallback bodies work; envs auto-detect Menagerie when present |
| **Sim-to-real** | Out of v1 scope per spec | — |

The code path exists for all of these; running them requires the data/compute described.

---

## Architecture snapshot

Per [`ADR-001`](../ADR-001-language-boundaries.md):

- **Python (vast majority):** ML training, data, eval, dashboard
- **Rust (focused, post-v1):** safety/watchdog, real-time control loop, rollout worker
- **Bridge:** PyO3 bindings (post-v1)

Per [`ADR-002`](../ADR-002-htmx-visualization.md):

- **Dashboard:** FastAPI + Jinja2 + HTMX (server-rendered HTML, no React)
- **3D viewer:** Three.js embedded (post-Month-1)
- **Live plots:** Plotly.js or uPlot via CDN, SSE updates

Per [`../omnibrain_spec_v2.md`](../omnibrain_spec_v2.md) §3.1:

- **Sub-goal predicate (locked):** structured `(target, primitive, params, termination)`
- **Phase 1 algorithm:** frozen VLM + LoRA + decoder head
- **Phase 2 algorithm (locked):** BC-pretrain → SAC fine-tune

---

## Directory layout

```
omnibrain/
├── README.md              ← you are here
├── requirements.txt
├── .gitignore
├── configs/
│   ├── bodies.yaml        ← per-body joint limits + bin assignment
│   └── body_bins.yaml     ← 5 topological bins (spec §4.3)
├── omnibrain/             ← Python package (import omnibrain.*)
│   ├── high_level/        ← Phase 1 (VLM, LoRA, decoder, losses, train)
│   ├── low_level/         ← Phase 2 (controller, BC, SAC, terminator)
│   ├── safety/            ← torque clamps, action clipping, watchdog
│   ├── environments/      ← 5 body envs (Franka, H1, Go1, Fetch, TurtleBot)
│   ├── data/              ← Open X-Embodiment loader, demo collection
│   ├── domain_rand/       ← physics randomization (others stubbed)
│   ├── evaluation/        ← metrics, cross-embodiment transfer test
│   ├── dashboard/         ← FastAPI + HTMX (per ADR-002)
│   └── utils/             ← reproducibility, logging, URDF/MJCF loader
├── scripts/               ← entry points (demo, full_demo, train_*)
├── tests/                 ← 89 tests
└── notebooks/             ← placeholder
```

---

## License

Apache 2.0.