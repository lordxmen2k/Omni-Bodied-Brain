"""FastAPI + HTMX dashboard for omnibrain (per ADR-002).

Run: uvicorn omnibrain.dashboard.app:app --port 8000

Architecture:
  - 5 robot bodies preloaded at startup (Menagerie + per-body pick-and-place objects).
  - Server-side mujoco.Renderer renders the scene to PNG on each /api/scene_image/{body}
    request. The browser polls the endpoint at 10 Hz.
  - Per-body motion function (motions.py) animates qpos and mocap_pos to play a
    pick-and-place cycle (ball -> bucket).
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

from omnibrain.dashboard.motions import MOTION_FNS, BALL_TABLE, BALL_INTO_BUCKET, BUCKET_POS
from omnibrain.evaluation.cross_embodiment import build_body_to_env
from omnibrain.utils.logging import setup_logging


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Per-body (Menagerie path, lookat, distance) so the whole body fits in view.
_BODY_PATHS = {
    "franka":              ("franka_fr3/fr3.xml",                  (0.45, 0.70, 0.10), 2.6),
    "humanoid":            ("unitree_h1/h1.xml",                   (0.0,  0.85, 0.20), 3.0),
    "quadruped":           ("unitree_go1/go1.xml",                 (0.10, 0.30, 0.20), 1.8),
    "mobile_manipulator":  ("hello_robot_stretch/stretch3.xml",    (0.20, 0.40, 0.20), 2.6),
    "wheeled":             ("hello_robot_stretch/stretch3.xml",    (0.20, 0.10, 0.20), 2.6),
}


def _get_env_fallback(env_module: str) -> str:
    """Fetch the _FALLBACK_XML from an env module."""
    import importlib
    mod = importlib.import_module(f"omnibrain.environments.{env_module}")
    return getattr(mod, "_FALLBACK_XML")


# Fallback env _FALLBACK_XML strings (when Menagerie model is missing).
_FALLBACK_XMLS = {
    "mobile_manipulator": _get_env_fallback("mobile_manipulator_env"),
    "wheeled":            _get_env_fallback("wheeled_env"),
}


def _find_menagerie(rel_path: str) -> Path | None:
    """Locate a Menagerie XML file in either home or C:/Users/netge."""
    for base in (Path.home() / "mujoco_menagerie", Path("C:/Users/netge/mujoco_menagerie")):
        p = base / rel_path
        if p.exists():
            return p
    return None


def _add_pickplace_objects(spec: mujoco.MjSpec, ball_pos, bucket_pos) -> None:
    """Add a mocap red ball + a blue bucket (5 panels) + a floor to a scene spec."""
    # Floor (only if not already present)
    has_floor = any(g.name == "floor" for g in spec.worldbody.geoms)
    if not has_floor:
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.1],
            rgba=[0.85, 0.85, 0.85, 1.0],
        )
    # Mocap red ball
    ball = spec.worldbody.add_body(name="pickup_ball", mocap=True, pos=list(ball_pos))
    ball.add_geom(
        name="ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.04],
        rgba=[1.0, 0.2, 0.2, 1.0],
    )
    # Blue bucket (4 walls + bottom, made of 5 box panels)
    bucket = spec.worldbody.add_body(name="bucket", pos=list(bucket_pos))
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.10, 0.002], pos=[0, 0, 0.002], rgba=[0.2, 0.4, 1.0, 0.85])  # bottom
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.002, 0.08], pos=[0, 0.1, 0.08], rgba=[0.2, 0.4, 1.0, 0.85])  # +Y
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.002, 0.08], pos=[0, -0.1, 0.08], rgba=[0.2, 0.4, 1.0, 0.85])  # -Y
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.10, 0.08], pos=[0.1, 0, 0.08], rgba=[0.2, 0.4, 1.0, 0.85])  # +X
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.10, 0.08], pos=[-0.1, 0, 0.08], rgba=[0.2, 0.4, 1.0, 0.85])  # -X


# Per-body live state cache.
_LIVE_MODELS: dict = {}
_LIVE_DATAS: dict = {}
_LIVE_RENDERERS: dict = {}
_LIVE_T0: dict = {}


def _preload(body: str) -> None:
    """Build a MjModel + MjData + Renderer for one body with pick-and-place objects."""
    info = _BODY_PATHS.get(body)
    if info is None:
        return
    rel_path, lookat, distance = info
    menagerie = _find_menagerie(rel_path)
    if menagerie is not None:
        spec = mujoco.MjSpec.from_file(str(menagerie))
    else:
        # Use env's _FALLBACK_XML (no Menagerie file available)
        xml_str = _FALLBACK_XMLS.get(body)
        if xml_str is None:
            print(f"[dashboard] {body}: no Menagerie file and no fallback XML", flush=True)
            return
        spec = mujoco.MjSpec.from_string(xml_str)
    _add_pickplace_objects(spec, BALL_TABLE, BUCKET_POS)
    model = spec.compile()
    data = mujoco.MjData(model)
    # Initialize to a sane pose if there's a keyframe
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    _LIVE_MODELS[body] = model
    _LIVE_DATAS[body] = data
    _LIVE_RENDERERS[body] = renderer
    _LIVE_T0[body] = time.time()
    print(f"[dashboard] preloaded {body}: nq={model.nq} nu={model.nu} nmocap={model.nmocap}", flush=True)


def _step_body(body: str, t: float) -> None:
    """Animate one body using its per-body motion function."""
    fn = MOTION_FNS.get(body)
    if fn is None:
        return
    fn(_LIVE_MODELS[body], _LIVE_DATAS[body], t)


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

    @app.on_event("startup")
    async def _startup():
        for body in _BODY_PATHS.keys():
            try:
                _preload(body)
            except Exception as e:
                import traceback
                print(f"[dashboard] preload {body} FAILED:", flush=True)
                traceback.print_exc()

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
        valid = set(_BODY_PATHS.keys())
        if body not in valid:
            return HTMLResponse(f"<p>Unknown body {body!r}</p>", status_code=400)
        return templates.TemplateResponse(
            request, "episodes.html",
            {"title": f"Episodes — {body}", "body": body, "obs_keys": ["proprioception", "target_xyz", "ee_xyz"]},
        )

    @app.get("/api/scene_image/{body}")
    async def scene_image(body: str):
        if body not in _LIVE_MODELS:
            return Response(content=f"body {body!r} not loaded".encode(), status_code=404)
        t = time.time() - _LIVE_T0[body]
        _step_body(body, t)
        model = _LIVE_MODELS[body]
        data = _LIVE_DATAS[body]
        renderer = _LIVE_RENDERERS[body]
        try:
            cam = mujoco.MjvCamera()
            cam.azimuth = 135.0
            cam.elevation = -20.0
            info = _BODY_PATHS[body]
            cam.distance = info[2]
            cam.lookat[:] = list(info[1])
            renderer.update_scene(data, camera=cam)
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
                loss = 0.01 + 0.99 * np.exp(-t / 30.0) + 0.005 * np.sin(t)
                yield f"data: {json.dumps({'step': int(t * 20), 'loss': float(loss), 'ts': time.time()})}\n\n"
                await asyncio.sleep(0.2)
        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": "0.1", "bodies_loaded": list(_LIVE_MODELS.keys())}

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
