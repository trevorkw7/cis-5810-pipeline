#!/usr/bin/env python3
"""Local Viser viewer for tracked object poses.

Needs only: pip install viser numpy scipy plyfile opencv-python
No GPU, no torch, no SAM 2, no tunnel. Download your scene bundle (and the tracking run) from Drive, then:

command is: 
python view_poses.py --scene C:/Users/jason/Desktop/MyThings/College/CIS4810/cis-5810-pipeline/pythonviewer/scene   

    python view_poses.py --scene C:/Users/jason/Desktop/MyThings/College/CIS4810/cis-5810-pipeline/pythonviewer/scene --run C:/Users/jason/Desktop/MyThings/College/CIS4810/cis-5810-pipeline/pythonviewer/scene/tracking/run_0-90s

    Then open http://localhost:8080 (or http://<server-ip>:8080 with --host 0.0.0.0).
"""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

C0 = 0.28209479177387814


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


def wxyz_from_R(R):
    q = Rot.from_matrix(R).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def quat_to_R(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
    return R.reshape(-1, 3, 3)


def read_vertex(path):
    return PlyData.read(str(path))["vertex"].data


def load_gaussians(path):
    d = read_vertex(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32)
    rgb = np.clip(0.5 + C0 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1), 0, 1).astype(np.float32)
    op = sigmoid(d["opacity"]).astype(np.float32)[:, None]
    sc = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1)).astype(np.float64)
    R = quat_to_R(np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1).astype(np.float64))
    cov = np.einsum("nij,nj,nkj->nik", R, sc ** 2, R).astype(np.float32)
    return xyz, cov, rgb, op


def find_run(scene, run_arg):
    if run_arg:
        p = Path(run_arg)
        return p if p.suffix == ".json" else p / "poses.json"
    runs = sorted((scene / "tracking").glob("run_*/poses.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f"No tracking runs found under {scene / 'tracking'}. Pass --run.")
    print(f"Using the most recent run: {runs[-1].parent.name}")
    return runs[-1]


def load_thumbs(video_path, frame_ids, width=320):
    """Grab the video frames used by the tracker (sequential read, no seeking). Returns a list or None."""
    try:
        import cv2
    except ImportError:
        print("opencv-python not installed: skipping video frames in the viewer.")
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video {video_path}: skipping video frames in the viewer.")
        return None
    want = {fid: i for i, fid in enumerate(frame_ids)}
    thumbs = [None] * len(frame_ids)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_ids))
    for fi in range(min(frame_ids), max(frame_ids) + 1):
        if not cap.grab():
            break
        if fi in want:
            ok, fr = cap.retrieve()
            if ok:
                h, w = fr.shape[:2]
                fr = cv2.resize(fr, (width, round(width * h / w)), interpolation=cv2.INTER_AREA)
                thumbs[want[fi]] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    cap.release()
    last = next((t for t in thumbs if t is not None), None)
    if last is None:
        print("No video frames could be read: skipping video frames in the viewer.")
        return None
    return [t if t is not None else last for t in thumbs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene bundle folder")
    ap.add_argument("--run", default="", help="tracking run folder or poses.json (default: most recent run)")
    ap.add_argument("--video", default="C:/Users/jason/Desktop/MyThings/College/CIS4810/cis-5810-pipeline/pythonviewer/scene/testvideo.mov", help="local copy of the test video (default: path stored in poses.json)")
    ap.add_argument("--calib", default="live/camera_calib.json")
    ap.add_argument("--objects-dir", default="objects")
    ap.add_argument("--splat", default="splat.ply")
    ap.add_argument("--host", default="localhost", help="use 0.0.0.0 to serve other machines")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-bg", type=int, default=600000, help="max background Gaussians (lower if the browser is slow)")
    ap.add_argument("--up", default="+z", choices=["+x", "+y", "+z", "-x", "-y", "-z"])
    ap.add_argument("--raw", action="store_true", help="show unsmoothed poses")
    ap.add_argument("--no-video", action="store_true", help="do not load video frames")
    ap.add_argument("--check", action="store_true", help="load everything, print a summary, and exit")
    args = ap.parse_args()

    import viser

    scene = Path(args.scene)
    need = {"camera calibration": scene / args.calib, "objects.json": scene / args.objects_dir / "objects.json"}
    for what, p in need.items():
        if not p.exists():
            sys.exit(f"Missing {what}: {p}\nCheck --scene (and --calib / --objects-dir).")
    calib = json.load(open(scene / args.calib))
    poses_path = find_run(scene, args.run)
    if not poses_path.exists():
        sys.exit(f"poses.json not found: {poses_path}")
    run = json.load(open(poses_path))
    meta, frames = run["meta"], run["frames"]
    objects_meta = {m["id"]: m for m in json.load(open(scene / args.objects_dir / "objects.json"))["objects"]}

    ids = list(frames[0]["objects"].keys())
    missing = [i for i in ids if i not in objects_meta]
    if missing:
        sys.exit(f"poses.json mentions objects not in objects.json: {missing}")
    nf = len(frames)
    key = "pose_raw" if args.raw else "pose"
    poses = {i: np.array([f["objects"][i][key] for f in frames]).reshape(nf, 4, 4) for i in ids}
    tracking = {i: [f["objects"][i]["tracking"] for f in frames] for i in ids}
    times = np.array([f["t"] for f in frames])
    rest = {i: np.array(meta["rest_poses"][i]).reshape(4, 4) for i in ids}
    mpu = meta.get("meters_per_unit")
    fps = meta.get("fps_effective") or 10.0
    print(f"{nf} frames, {times[0]:.2f}s to {times[-1]:.2f}s, objects: {ids}")

    # camera
    W, H = calib["image_size_registered"]
    it = calib["intrinsics_registered"]
    c2w = np.array(calib["c2w_opencv"])
    cam_pos, cam_wxyz = c2w[:3, 3], wxyz_from_R(c2w[:3, :3])
    fov_y = 2 * math.atan(H / (2 * it["fy"]))

    # video frames for the frustum
    thumbs = None
    if not args.no_video:
        vpath = args.video or meta.get("video", "")
        if vpath and Path(vpath).exists():
            print("Reading video frames...")
            thumbs = load_thumbs(vpath, [f["video_frame"] for f in frames])
        else:
            print(f"Video not found at '{vpath}'. Pass --video to show footage in the viewer.")

    # Gaussians
    print("Loading splats...")
    splat_path = scene / args.splat
    if not splat_path.exists():
        sys.exit(f"Splat not found: {splat_path}")
    bx, bc, br, bo = load_gaussians(splat_path)
    obj_orig = []
    for i in ids:
        d = read_vertex(scene / objects_meta[i]["ply"])
        obj_orig.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32))
    obj_orig = np.concatenate(obj_orig)
    near = cKDTree(obj_orig).query(bx)[0] < 1e-6
    print(f"Removed {int(near.sum())} object Gaussians from the background (objects have {len(obj_orig)})")
    if near.sum() == 0:
        print("WARNING: no overlap found; objects may appear twice (object PLYs not copied from splat.ply?)")
    keep = np.flatnonzero(~near)
    if len(keep) > args.max_bg:
        keep = np.sort(np.random.default_rng(3).choice(keep, args.max_bg, replace=False))
    obj_g = {i: load_gaussians(scene / objects_meta[i]["ply_recentered"]) for i in ids}

    if args.check:
        print(f"CHECK OK: background {len(keep)} Gaussians, objects {[len(obj_g[i][0]) for i in ids]}, "
              f"video frames {'yes' if thumbs else 'no'}, run file {poses_path}")
        return

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.set_up_direction(args.up)
    server.scene.add_gaussian_splats("/background", centers=bx[keep], covariances=bc[keep],
                                     rgbs=br[keep], opacities=bo[keep])
    handles = {}
    for i in ids:
        x, c, r, op = obj_g[i]
        handles[i] = server.scene.add_gaussian_splats(f"/objects/{i}", centers=x, covariances=c, rgbs=r, opacities=op)
    frustum = server.scene.add_camera_frustum("/video_camera", fov=fov_y, aspect=W / H, scale=0.15,
                                              wxyz=cam_wxyz, position=cam_pos,
                                              image=thumbs[0] if thumbs else None)

    with server.gui.add_folder("Playback"):
        slider = server.gui.add_slider("Frame", min=0, max=max(nf - 1, 1), step=1, initial_value=0)
        play = server.gui.add_checkbox("Play", False)
        loop = server.gui.add_checkbox("Loop", True)
        speed = server.gui.add_slider("Speed", min=0.1, max=3.0, step=0.1, initial_value=1.0)
        show_cam = server.gui.add_checkbox("Show video camera", True)
        info = server.gui.add_markdown("")

    def apply_frame(k):
        k = int(min(max(k, 0), nf - 1))
        lines = [f"**t = {times[k]:.2f} s**"]
        with server.atomic():
            for i in ids:
                T = poses[i][k]
                handles[i].position = T[:3, 3]
                handles[i].wxyz = wxyz_from_R(T[:3, :3])
                d = np.linalg.norm(T[:3, 3] - rest[i][:3, 3]) * (mpu or 1.0)
                lines.append(f"{i}: moved {d:.3f} {'m' if mpu else 'units'}, {'OK' if tracking[i][k] else 'lost/held'}")
            if thumbs:
                frustum.image = thumbs[k]
        info.content = "  \n".join(lines)

    @slider.on_update
    def _(_):
        apply_frame(slider.value)

    @show_cam.on_update
    def _(_):
        frustum.visible = show_cam.value

    @server.on_client_connect
    def _(client):
        client.camera.position = tuple(cam_pos)
        client.camera.wxyz = tuple(cam_wxyz)
        client.camera.fov = fov_y

    def player():
        while True:
            if play.value and nf > 1:
                nxt = int(slider.value) + 1
                if nxt >= nf:
                    if loop.value:
                        nxt = 0
                    else:
                        play.value = False
                        continue
                apply_frame(nxt)
                slider.value = nxt
            time.sleep(1.0 / (fps * max(speed.value, 0.05)))

    threading.Thread(target=player, daemon=True).start()
    apply_frame(0)

    shown = "localhost" if args.host in ("localhost", "127.0.0.1", "0.0.0.0") else args.host
    print(f"\nViewer running: http://{shown}:{args.port}   (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
