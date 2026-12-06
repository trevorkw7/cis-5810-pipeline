"""Mac backend for the web app (frontend/API.md). Training runs on Modal (modal_app.py, deployed).

  .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000

The Modal token stays in ~/.modal.toml and is only used here. Scenes live in ~/scenes/<name>/.
"""
import asyncio
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from pathlib import Path

import modal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from cutout import split_by_height
from tracker import Tracker

TRACK = ThreadPoolExecutor(1)   # the detector runs on the GPU (MPS), which hangs when calls hop between threads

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
            try:
                await asyncio.to_thread(split_by_height, dest)
            except (OSError, KeyError, ValueError):
                pass                                                   # keep the vote's cut-out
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
        try:
            await asyncio.to_thread(split_by_height, SCENES / name)
        except (OSError, KeyError, ValueError):
            pass                                                       # no calibration yet: keep the vote's cut-out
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


@app.get("/api/runs/{name}.zip")
def get_run(name: str):
    """One Live run's debug bundle: frames.mp4, frames.jsonl, meta.json, plus the scene's objects.json and calibration."""
    if current is None or not re.fullmatch(r"[0-9-]+", name) or not (current["dir"] / "runs" / name).is_dir():
        raise HTTPException(404, "no such run")
    d = current["dir"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((d / "runs" / name).iterdir()):
            z.write(f, f"run_{name}/{f.name}")
        for f in ("objects/objects.json", "live/camera_calib.json"):
            if (d / f).is_file():
                z.write(d / f, f"run_{name}/scene/{f}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="run_{name}.zip"'})


@app.websocket("/api/live")
async def live(ws: WebSocket):
    """Protocol in frontend/API.md. Tracking is in tracker.py."""
    await ws.accept()
    if current is None:
        await ws.close(1011, "no scene")
        return
    loop = asyncio.get_running_loop()
    kind = ws.query_params.get("tracker", "outline")                  # trial trackers, to compare live
    if kind == "mask":
        from mask_tracker import MaskTracker
        make = lambda: MaskTracker(current, os.environ.get("YOLOE_WEIGHTS", "yoloe-11s-seg.pt"))
    elif kind == "render":
        from rc_tracker import RCTracker
        def make():
            from ultralytics import YOLOE
            det = YOLOE(os.environ.get("YOLOE_WEIGHTS", "yoloe-11s-seg.pt"))
            names = [o["class"].replace("_", " ") for o in current["objects"]] + ["hand"]
            det.set_classes(names, det.get_text_pe(names))
            rc = RCTracker(current, det)
            rc.hold = float(ws.query_params.get("hold", rc.hold))
            return rc
    elif kind == "keypoint":
        from kp_live import KPLive
        make = lambda: KPLive(current, "6dof" if ws.query_params.get("dof") == "6" else "table")
    else:
        kind, make = "outline", lambda: Tracker(current, ws.query_params.get("refine", "1") != "0")
    tracker = await loop.run_in_executor(TRACK, make)
    log = (current["dir"] / "poses.json").open("a", buffering=1)
    # one folder per run, for debugging afterwards: frames as sent, per-frame tracker decisions, settings
    run = current["dir"] / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    dbg, video = (run / "frames.jsonl").open("w", buffering=1), None
    meta = {"scene": current["dir"].name, "tracker": kind, "refine": getattr(tracker, "refine", None), "mode": getattr(tracker, "mode", None), "hold": getattr(tracker, "hold", None), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    k, t0 = 0, time.time()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is None:
                continue
            k += 1
            ts = time.time()
            try:
                poses = await loop.run_in_executor(TRACK, tracker.step, msg["bytes"])
            except Exception:
                (run / "error.txt").write_text(traceback.format_exc())
                raise
            reply = {"frame": k, "poses": {i: [x for row in m for x in row] for i, m in poses.items()},
                     "fps": round(k / max(time.time() - t0, 1e-6), 1), "run": str(run)}
            log.write(json.dumps(reply | {"t": round(time.time(), 3)}) + "\n")
            dbg.write(json.dumps({"frame": k, "t": round(ts - t0, 3), "step_ms": round(1000 * (time.time() - ts)),
                                  **getattr(tracker, "dbg", {}), "poses": reply["poses"]}) + "\n")
            im = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                if video is None:
                    video = cv2.VideoWriter(str(run / "frames.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, im.shape[1::-1])
                video.write(im)
            await ws.send_json(reply)
    except WebSocketDisconnect:
        pass
    finally:
        log.close(); dbg.close()
        if video is not None:                                          # mp4v plays green in QuickTime: re-encode as H.264
            video.release()
            mp4 = run / "frames.mp4"
            await asyncio.to_thread(subprocess.run, ["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-c:v", "libx264",
                                                     "-pix_fmt", "yuv420p", str(run / "frames_h264.mp4")])
            if (run / "frames_h264.mp4").exists():
                (run / "frames_h264.mp4").replace(mp4)
        meta |= {"frames": k, "seconds": round(time.time() - t0, 1), "fps": round(k / max(time.time() - t0, 1e-6), 1)}
        (run / "meta.json").write_text(json.dumps(meta, indent=2))
