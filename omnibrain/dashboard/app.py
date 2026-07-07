"""FastAPI + HTMX dashboard for omnibrain (per ADR-002).

This is the v1 skeleton. The pattern: each route returns either a full
HTML page or an HTMX partial. Server-rendered, no React build step.

Run:
    python -m omnibrain.dashboard.app
    # or:
    uvicorn omnibrain.dashboard.app:app --reload --port 8000

Three initial pages per ADR-002 reference implementation order:
1. `/` dashboard
2. `/runs` run list
3. `/episodes` episode browser
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from omnibrain.environments import FrankaReachEnv
from omnibrain.evaluation.cross_embodiment import build_body_to_env, load_body_bins
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.logging import setup_logging


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="Omnibrain Dashboard", version="0.1")
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    logger = setup_logging(run_name="dashboard")

    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request):
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {
                "title": "Omnibrain",
                "active_runs": [],   # populated from W&B or local log
                "recent_metrics": {},  # populated from training log
                "body_count": len(build_body_to_env()),
            },
        )

    @app.get("/runs", response_class=HTMLResponse)
    async def runs(request: Request):
        runs_data = _list_local_runs()
        return templates.TemplateResponse(
            request, "runs.html", {"title": "Runs", "runs": runs_data}
        )

    @app.get("/episodes", response_class=HTMLResponse)
    async def episodes(request: Request, body: str = "franka"):
        # Lazy-import to avoid circular issues
        body_to_env = build_body_to_env()
        if body not in body_to_env:
            return HTMLResponse(f"<p>Unknown body {body!r}</p>", status_code=400)
        # Just demo: instantiate the env, reset, render snapshot
        env = body_to_env[body]()
        try:
            obs, _ = env.reset(seed=0)
        finally:
            env.close()
        return templates.TemplateResponse(
            request, "episodes.html",
            {"title": f"Episodes — {body}", "body": body, "obs_keys": list(obs.keys())},
        )

    @app.get("/configs/{body}", response_class=HTMLResponse)
    async def config_view(request: Request, body: str):
        cfg_path = Path("configs/bodies.yaml")
        if not cfg_path.exists():
            return HTMLResponse("<p>configs/bodies.yaml not found</p>", status_code=404)
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        body_cfg = cfg.get(body, {})
        return templates.TemplateResponse(
            request, "config.html",
            {"title": f"Config — {body}", "body": body, "cfg": body_cfg},
        )

    @app.get("/launch", response_class=HTMLResponse)
    async def launch_form(request: Request):
        body_to_env = build_body_to_env()
        return templates.TemplateResponse(
            request, "launch.html",
            {"title": "Launch", "bodies": list(body_to_env.keys())},
        )

    @app.post("/launch", response_class=HTMLResponse)
    async def launch_submit(request: Request):
        form = await request.form()
        body = str(form.get("body", "franka"))
        steps = int(form.get("steps", 200))
        logger.info("launching body=%s steps=%d", body, steps)
        return HTMLResponse(
            f'<div id="launch-result" class="alert alert-success">'
            f"Launched training on {body} for {steps} steps. "
            f"See <a href='/runs'>runs</a>.</div>"
        )

    @app.get("/api/metrics/stream", response_class=HTMLResponse)
    async def metrics_stream():
        """SSE endpoint for live metric updates (spec §ADR-002).

        Reads the most recent training log file in checkpoints/ and streams
        its lines as SSE events. If no log exists, emits a placeholder.
        """
        async def event_source():
            log_path = Path("checkpoints/metrics.jsonl")
            last_step = -1
            while True:
                if log_path.exists():
                    try:
                        with open(log_path, "r", encoding="utf-8") as f:
                            lines = f.readlines()
                        for line in lines[last_step + 1:]:
                            yield f"data: {line.strip()}\n\n"
                        last_step = len(lines) - 1
                    except Exception:
                        pass
                else:
                    yield f"data: {json.dumps({'step': 0, 'loss': 0.0, 'placeholder': True})}\n\n"
                await _async_sleep(1.0)
        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.get("/api/scene/{body}", response_class=HTMLResponse)
    async def scene_stream(body: str):
        """SSE endpoint for 3D scene state. Pushes the current joint positions."""
        async def event_source():
            from omnibrain.environments import FrankaReachEnv
            env_cls = {
                "franka": FrankaReachEnv,
                "humanoid": __import__("omnibrain.environments.humanoid_env", fromlist=["HumanoidWalkEnv"]).HumanoidWalkEnv,
                "quadruped": __import__("omnibrain.environments.quadruped_env", fromlist=["QuadrupedWalkEnv"]).QuadrupedWalkEnv,
                "mobile_manipulator": __import__("omnibrain.environments.mobile_manipulator_env", fromlist=["MobileManipulatorReachEnv"]).MobileManipulatorReachEnv,
                "wheeled": __import__("omnibrain.environments.wheeled_env", fromlist=["WheeledNavEnv"]).WheeledNavEnv,
            }.get(body)
            if env_cls is None:
                yield f"data: {json.dumps({'error': f'unknown body {body}'})}\n\n"
                return
            env = env_cls()
            try:
                env.reset(seed=0)
                while True:
                    payload = {
                        "qpos": env.data.qpos.tolist(),
                        "ee_xyz": env._end_effector_xyz().tolist() if hasattr(env, "_end_effector_xyz") else [0, 0, 0],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    await _async_sleep(0.2)
            finally:
                env.close()
        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": "0.1"}

    return app


async def _async_sleep(s: float) -> None:
    import asyncio
    await asyncio.sleep(s)


def _list_local_runs() -> list[dict]:
    """Scan checkpoints/ directory for local runs."""
    runs = []
    ckpt_dir = Path("checkpoints")
    if not ckpt_dir.exists():
        return runs
    for f in sorted(ckpt_dir.iterdir()):
        if f.suffix == ".pt":
            runs.append({"name": f.stem, "size_kb": f.stat().st_size // 1024, "modified": f.stat().st_mtime})
    return runs


app = create_app()


def main() -> None:
    import uvicorn
    uvicorn.run("omnibrain.dashboard.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()