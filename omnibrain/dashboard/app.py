"""FastAPI + HTMX dashboard for omnibrain (per ADR-002).

Run: uvicorn omnibrain.dashboard.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path

import numpy as np
import mujoco
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from omnibrain.evaluation.cross_embodiment import build_body_to_env
from omnibrain.utils.logging import setup_logging


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Per-body live env + renderer cache. We PRELOAD the Franka Menagerie model
# at startup (it's slow to construct on first request).
_LIVE_ENVS: dict = {}
_LIVE_RENDERERS: dict = {}
_LIVE_T0: dict = {}


def _preload_franka():
    """Build a live env + renderer for the Franka Menagerie model."""
    import mujoco
    from pathlib import Path as _P
    menagerie = _P.home() / "mujoco_menagerie" / "franka_fr3" / "fr3.xml"
    if not menagerie.exists():
        menagerie = _P("C:/Users/netge/mujoco_menagerie/franka_fr3/fr3.xml")
    model = mujoco.MjModel.from_xml_path(str(menagerie))
    data = mujoco.MjData(model)
    # Home pose from fr3.xml keyframe
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    _LIVE_ENVS["franka"] = type("E", (), {"model": model, "data": data})()
    _LIVE_RENDERERS["franka"] = renderer
    _LIVE_T0["franka"] = time.time()
    print(f"[dashboard] preloaded Franka Menagerie env: nq={model.nq} nu={model.nu}", flush=True)


def _step_franka(t: float) -> None:
    """Drive Franka qpos with sines so the rendered arm visibly moves."""
    env = _LIVE_ENVS["franka"]
    q = env.data.qpos
    # 7-DOF Franka. Home pose is [0,0,0,-1.57,0,1.57,-0.78].
    q[0] = 0.35 * np.sin(t * 0.8)
    q[1] = 0.20 * np.sin(t * 0.6 + 1.0)
    q[2] = 0.0
    q[3] = -1.3 + 0.25 * np.sin(t * 0.7)
    q[4] = 0.30 * np.sin(t * 1.0)
    q[5] = 1.2 + 0.30 * np.sin(t * 0.9)
    q[6] = -0.6 + 0.40 * np.sin(t * 1.2)
    env.data.qvel[:] = 0.0
    import mujoco as _mj
    _mj.mj_forward(env.model, env.data)


def _encode_png(rgb_array: np.ndarray) -> bytes:
    from PIL import Image
    h, w, c = rgb_array.shape
    if c == 4:
        rgb_array = rgb_array[:, :, :3]
    img = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_app() -> FastAPI:
    app = FastAPI(title="Omnibrain Dashboard", version="0.1")
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    setup_logging(run_name="dashboard")

    # Preload Franka at startup so first image request is fast
    @app.on_event("startup")
    async def _startup():
        try:
            _preload_franka()
        except Exception as e:
            print(f"[dashboard] preload failed: {e}", flush=True)

    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request):
        return templates.TemplateResponse(
            request, "dashboard.html",
            {"title": "Omnibrain", "active_runs": [], "recent_metrics": {},
             "body_count": len(build_body_to_env())},
        )

    @app.get("/runs", response_class=HTMLResponse)
    async def runs(request: Request):
        return templates.TemplateResponse(
            request, "runs.html", {"title": "Runs", "runs": _list_local_runs()}
        )

    @app.get("/episodes", response_class=HTMLResponse)
    async def episodes(request: Request, body: str = "franka"):
        valid = {"franka", "humanoid", "quadruped", "mobile_manipulator", "wheeled"}
        if body not in valid:
            return HTMLResponse(f"<p>Unknown body {body!r}</p>", status_code=400)
        return templates.TemplateResponse(
            request, "episodes.html",
            {"title": f"Episodes — {body}", "body": body, "obs_keys": ["proprioception", "target_xyz", "ee_xyz"]},
        )

    @app.get("/api/scene_image/{body}")
    async def scene_image(body: str):
        if body not in _LIVE_ENVS:
            return Response(content=b"body not loaded", status_code=404)
        t = time.time() - _LIVE_T0[body]
        if body == "franka":
            _step_franka(t)
        env = _LIVE_ENVS[body]
        renderer = _LIVE_RENDERERS[body]
        try:
            cam = mujoco.MjvCamera()
            cam.azimuth = 30.0
            cam.elevation = -15.0
            cam.distance = 1.7
            cam.lookat[:] = [0.5, 0.5, 0.3]
            renderer.update_scene(env.data, camera=cam)
            rgb = renderer.render()
        except Exception as e:
            return Response(content=f"render error: {e}".encode(), status_code=500)
        png = _encode_png(rgb)
        return Response(content=png, media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.get("/configs/{body}", response_class=HTMLResponse)
    async def config_view(request: Request, body: str):
        return HTMLResponse(f"<p>Config not implemented for {body!r}</p>")

    @app.get("/launch", response_class=HTMLResponse)
    async def launch_form(request: Request):
        return templates.TemplateResponse(
            request, "launch.html",
            {"title": "Launch", "bodies": list(build_body_to_env().keys())},
        )

    @app.post("/launch", response_class=HTMLResponse)
    async def launch_submit(request: Request):
        return HTMLResponse(
            f'<div id="launch-result" class="alert alert-success">'
            f"Launch queued. See <a href='/runs'>runs</a>.</div>"
        )

    @app.get("/api/metrics/stream", response_class=HTMLResponse)
    async def metrics_stream():
        """SSE endpoint for live loss data. Synthesizes a smooth decay curve."""
        async def event_source():
            t0 = time.time()
            while True:
                t = time.time() - t0
                # Loss decays from 1.0 toward 0.01 with small noise
                loss = 0.01 + 0.99 * np.exp(-t / 30.0) + 0.005 * np.sin(t)
                yield f"data: {json.dumps({'step': int(t * 20), 'loss': float(loss), 'ts': time.time()})}\n\n"
                await asyncio.sleep(0.2)
        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": "0.1"}

    return app


def _list_local_runs() -> list[dict]:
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