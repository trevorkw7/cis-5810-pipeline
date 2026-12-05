"""Mac backend for the web app (frontend/API.md). Training runs on Modal (modal_app.py, deployed).

  .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000

The Modal token stays in ~/.modal.toml and is only used here. Scenes live in ~/scenes/<name>/.
"""
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tracker import Tracker

SCENES = Path(os.environ.get("SCENES_DIR", "~/scenes")).expanduser()
UPLOADS = SCENES / "_uploads"
MAX_VIDEO = 1 << 30          # 1 GiB
MAX_ZIP = 1 << 30
VIDEO_EXT = {".mov", ".mp4", ".m4v"}
APP_NAME = "cis5810-scan"

# Modal stage -> frontend stage (API.md) and its share of overall progress
STAGE_MAP = {"tail": "frames", "frames": "sharpest", "colmap": "colmap", "train": "splatfacto",
             "calib": "splatfacto", "detect": "yoloe", "vote": "voting", "done": "done"}
WEIGHTS = [("tail", .02), ("frames", .03), ("colmap", .12), ("train", .55), ("calib", .08),
           ("detect", .05), ("vote", .15)]

app = FastAPI()
ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])

job = {"stage": "idle", "progress": 0.0, "error": None, "objects": [], "warnings": [], "scene": None,
       "call_id": None, "started": None, "timings": {}}
lock = asyncio.Lock()

DEFAULT_POSES_JSON = Path(
    r"C:\Users\jason\Desktop\MyThings\College\CIS4810\cis-5810-pipeline"
    r"\pythonviewer\scene\tracking\run_0-90s\poses.json"
)

DEFAULT_SCENE_DIR = Path(
    r"C:\Users\jason\Desktop\MyThings\College\CIS4810\cis-5810-pipeline"
    r"\pythonviewer\scene"
)

def resolve_scene_dir() -> Path:
    z = current_zip()
    if z and z.parent.exists():
        return z.parent
    return DEFAULT_SCENE_DIR

VISER_PORT = int(os.environ.get("VISER_PORT", "8080"))
viser_proc: subprocess.Popen | None = None
viser_viewer = None

def ensure_viser_started(scene_dir: Path | None = None, poses_path: Path = DEFAULT_POSES_JSON):
    global viser_proc
    if viser_proc is not None and viser_proc.poll() is None:
        return

    target_scene = scene_dir or resolve_scene_dir()
    script_path = Path(__file__).resolve().with_name("test_viser_replay.py")
    if not script_path.exists():
        print(f"[live] test_viser_replay.py not found at {script_path}")
        return

    cmd = [
        sys.executable,
        str(script_path),
        "--backend",
        "http://127.0.0.1:8000",
        "--port",
        str(VISER_PORT),
        "--scene",
        str(target_scene),
        "--poses",
        str(poses_path),
    ]
    try:
        viser_proc = subprocess.Popen(cmd)
    except Exception as exc:
        print(f"[live] failed to start Viser subprocess: {exc}")


def build_tracker_scene(scene_dir: Path | None) -> dict:
    if not scene_dir or not scene_dir.exists():
        return {"objects": [], "calib": None}
    objs_file = scene_dir / "objects" / "objects.json"
    calib_file = scene_dir / "live" / "camera_calib.json"
    objs_data = json.loads(objs_file.read_text()) if objs_file.exists() else {"objects": []}
    calib_data = json.loads(calib_file.read_text()) if calib_file.exists() else None
    return {
        "objects": objs_data.get("objects", []),
        "calib": calib_data,
    }


def poses_4x4_to_wire(poses_4x4: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {
        obj_id: [float(x) for x in np.asarray(T, dtype=np.float64).reshape(16)]
        for obj_id, T in poses_4x4.items()
    }

def safe_name(s, default="scene"):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s or "").strip("_")[:64]
    return s or default


def overall(stage, pct):
    done, total = 0.0, 0.0
    for k, w in WEIGHTS:
        if k == stage:
            return done + w * pct / 100
        done += w
    return 1.0 if stage == "done" else done


def safe_extract(zpath: Path, dest: Path):
    """Unzip with no path traversal, links or absurd sizes. Returns member names."""
    with zipfile.ZipFile(zpath) as z:
        names, total = [], 0
        for i in z.infolist():
            p = Path(i.filename)
            if i.filename.startswith(("/", "\\")) or ".." in p.parts or ":" in i.filename:
                raise HTTPException(400, f"bad path in zip: {i.filename}")
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise HTTPException(400, "symlinks not allowed in zip")
            total += i.file_size
            names.append(i.filename)
        if total > 4 * MAX_ZIP:
            raise HTTPException(400, "zip expands too large")
        missing = [f for f in ("background.ply", "objects/objects.json") if f not in names]
        if missing:
            raise HTTPException(400, f"zip is missing {', '.join(missing)}")
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for i in z.infolist():
            out = (tmp / i.filename).resolve()
            if not str(out).startswith(str(tmp.resolve()) + os.sep):
                raise HTTPException(400, f"bad path in zip: {i.filename}")
            if i.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.copy(zpath, tmp / "scene.zip")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return names


# the scene Tracker gets: {"dir", "objects": objects.json["objects"], "calib": camera_calib.json or None}
current = None


def set_current(name):
    global current
    (SCENES / "current.txt").write_text(name)
    d = SCENES / safe_name(name)
    calib = d / "live" / "camera_calib.json"
    try:
        current = {"dir": d, "objects": json.loads((d / "objects" / "objects.json").read_text())["objects"],
                   "calib": json.loads(calib.read_text()) if calib.exists() else None}
    except (OSError, KeyError, ValueError):
        current = None   # incomplete scene: still downloadable, live tracking off


def current_zip():
    f = SCENES / "current.txt"
    if f.exists():
        z = SCENES / safe_name(f.read_text()) / "scene.zip"
        if z.exists():
            return z
    return None


if (SCENES / "current.txt").exists():
    set_current((SCENES / "current.txt").read_text())


async def save_upload(up: UploadFile, dest: Path, cap: int):
    n = 0
    h = hashlib.sha1()
    with open(dest, "wb") as f:
        while chunk := await up.read(1 << 20):
            n += len(chunk)
            if n > cap:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file larger than {cap >> 20} MB")
            h.update(chunk)
            f.write(chunk)
    return n, h.hexdigest()


@app.post("/api/train")
async def post_train(video: UploadFile = File(...), prompts: str = Form(...), steps: int = Form(7000)):
    if lock.locked() or job["stage"] not in ("idle", "done") and not job["error"]:
        raise HTTPException(409, "a training job is already running")
    ext = Path(video.filename or "").suffix.lower()
    if ext not in VIDEO_EXT or not (video.content_type or "video/").startswith(("video/", "application/octet")):
        raise HTTPException(415, "upload a .mov, .mp4 or .m4v video")
    try:
        plist = json.loads(prompts)
        assert isinstance(plist, list) and plist and all(isinstance(p, str) and 0 < len(p) <= 100 for p in plist)
        plist = plist[:10]
    except Exception:
        raise HTTPException(400, "prompts must be a JSON array of 1-10 short strings")
    if not 500 <= steps <= 30000:
        raise HTTPException(400, "steps out of range")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    tmp = UPLOADS / f"upload_{int(time.time())}{ext}"
    size, sha = await save_upload(video, tmp, MAX_VIDEO)
    head = open(tmp, "rb").read(12)
    if head[4:8] != b"ftyp":  # MP4/MOV container
        tmp.unlink()
        raise HTTPException(415, "not an MP4/MOV video")
    name = safe_name(Path(video.filename).stem) + "_" + sha[:6]
    job.update(stage="frames", progress=0.0, error=None, objects=[], warnings=[], scene=name,
               call_id=None, started=time.time(), timings={})
    asyncio.create_task(run_job(tmp, plist, name, steps))
    return {"ok": True, "scene": name, "bytes": size}


async def run_job(path: Path, prompts, name, steps):
    if modal is None:
        job.update(error="RuntimeError: modal is not installed; training is disabled until modal is installed")
        path.unlink(missing_ok=True)
        return
    async with lock:
        try:
            fn = modal.Function.from_name(APP_NAME, "train")
            prog = modal.Dict.from_name("cis5810-progress", create_if_missing=True)
            data = path.read_bytes()
            call = await fn.spawn.aio(data, prompts, steps, name)
            del data
            job["call_id"] = call.object_id
            while True:
                try:
                    r = await call.get.aio(timeout=0)
                    break
                except TimeoutError:
                    pass
                p = await prog.get.aio(call.object_id)
                if p:
                    job["stage"] = STAGE_MAP.get(p["stage"], job["stage"]) if p["stage"] != "done" else job["stage"]
                    job["progress"] = round(overall(p["stage"], p.get("pct", 0)), 3)
                    job["detail"] = p.get("msg", "")
                await asyncio.sleep(2)
            dest = SCENES / name
            zpath = UPLOADS / f"{name}.zip"
            zpath.write_bytes(r["zip"])
            await asyncio.to_thread(safe_extract, zpath, dest)
            zpath.unlink(missing_ok=True)
            (dest / "report.json").write_text(json.dumps(r["report"], indent=2))
            set_current(name)
            meta = json.loads((dest / "objects" / "objects.json").read_text())
            job.update(stage="done", progress=1.0, objects=[o["id"] for o in meta["objects"]],
                       warnings=r["warnings"], timings=r["timings"])
        except Exception as e:
            job.update(error=f"{type(e).__name__}: {e}"[:2000])
        finally:
            path.unlink(missing_ok=True)


@app.get("/api/train")
def get_train():
    keys = ("stage", "progress", "error", "objects", "warnings", "scene", "detail", "timings")
    return {k: job.get(k) for k in keys} | {"elapsed_s": round(time.time() - job["started"]) if job["started"] else 0}


@app.post("/api/scene")
async def post_scene(scene: UploadFile = File(...)):
    """Optional fallback: install a scene.zip made elsewhere as the current scene."""
    if Path(scene.filename or "").suffix.lower() != ".zip":
        raise HTTPException(415, "upload a .zip")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    tmp = UPLOADS / f"scene_{int(time.time())}.zip"
    try:
        await save_upload(scene, tmp, MAX_ZIP)
        if not zipfile.is_zipfile(tmp):
            raise HTTPException(400, "not a zip file")
        name = safe_name(Path(scene.filename).stem)
        names = await asyncio.to_thread(safe_extract, tmp, SCENES / name)
        set_current(name)
    finally:
        tmp.unlink(missing_ok=True)
    plys = [n for n in names if re.fullmatch(r"objects/[^/]+\.ply", n)]
    warn = [] if plys else ["no objects/*.ply"]
    warn += [f"no objects/recentered/{Path(p).name}" for p in plys if f"objects/recentered/{Path(p).name}" not in names]
    if "live/camera_calib.json" not in names:
        warn.append("no live/camera_calib.json (live tracking needs it)")
    return {"ok": True, "scene": name, "objects": [Path(p).stem for p in plys], "warnings": warn}


@app.delete("/api/scene")
def delete_scene():
    """Unset the current scene so the app starts empty. Scene folders stay on disk."""
    if job["stage"] not in ("idle", "done") and not job["error"]:
        raise HTTPException(409, "training is running")
    global current
    (SCENES / "current.txt").unlink(missing_ok=True)
    current = None
    job.update(stage="idle", progress=0.0, error=None, objects=[], warnings=[], scene=None, started=None, timings={})
    return {"ok": True}


@app.get("/api/scene.zip")
def get_scene():
    z = current_zip()
    if not z:
        raise HTTPException(404, "no scene yet")
    return FileResponse(z, media_type="application/zip", filename="scene.zip")


@app.websocket("/api/live")
async def live(ws: WebSocket):
    await ws.accept()
    scene_dir = resolve_scene_dir()
    tracker: Tracker | None = None

    k, t0 = 0, time.time()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    data = {}
                if data.get("type") == "start":
                    scene_dir = resolve_scene_dir()
                    ensure_viser_started(scene_dir, DEFAULT_POSES_JSON)
                    tracker = Tracker(build_tracker_scene(scene_dir), DEFAULT_POSES_JSON)
                continue

            if msg.get("bytes") is None:
                continue

            if tracker is None:
                scene_dir = resolve_scene_dir()
                tracker = Tracker(build_tracker_scene(scene_dir), DEFAULT_POSES_JSON)

            k += 1
            poses_4x4 = tracker.step(msg["bytes"])

            if viser_viewer is not None:
                viser_viewer.update_poses(poses_4x4)

            await ws.send_json({
                "frame": k,
                "poses": poses_4x4_to_wire(poses_4x4),
                "fps": round(k / max(time.time() - t0, 1e-6), 1),
            })
    except WebSocketDisconnect:
        pass