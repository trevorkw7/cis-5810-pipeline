#!/usr/bin/env python3
"""Live Viser scene syncer: pulls scene.zip from backend (or local path) and tracks newest poses.json."""
"""RUN by:

"""
import argparse
import io
import json
import math
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import viser

C0 = 0.28209479177387814


DEFAULT_SCENE_PATH = (
    r"C:\Users\jason\Desktop\MyThings\College\CIS4810\cis-5810-pipeline"
    r"\pythonviewer\scene"
)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def wxyz_from_R(R):
    q = Rot.from_matrix(R).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_to_R(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    )
    return R.reshape(-1, 3, 3)


def read_vertex(path):
    return PlyData.read(str(path))["vertex"].data


def load_gaussians(path):
    d = read_vertex(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float32)
    rgb = np.clip(
        0.5 + C0 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1),
        0.0,
        1.0,
    ).astype(np.float32)
    op = sigmoid(d["opacity"]).astype(np.float32)[:, None]
    sc = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).astype(
        np.float64
    )
    R = quat_to_R(
        np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], axis=1).astype(
            np.float64
        )
    )
    cov = np.einsum("nij,nj,nkj->nik", R, sc**2, R).astype(np.float32)
    return xyz, cov, rgb, op


def fetch_and_extract_scene(backend_url: str, extract_dir: Path) -> Path:
    url = backend_url.rstrip("/") + "/api/scene.zip"
    with urllib.request.urlopen(url, timeout=15) as resp:
        zip_bytes = resp.read()
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            p = Path(member.filename)
            if member.filename.startswith(("/", "\\")) or ".." in p.parts or ":" in member.filename:
                raise ValueError(f"Unsafe path in scene.zip: {member.filename}")
        zf.extractall(extract_dir)
    return extract_dir


def find_newest_poses_json(scene_dir: Path, explicit_poses: str) -> Path | None:
    if explicit_poses:
        p = Path(explicit_poses)
        return p if p.exists() else None
    candidates = []
    direct = scene_dir / "poses.json"
    if direct.exists():
        candidates.append(direct)
    candidates.extend(scene_dir.glob("**/poses.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def parse_latest_object_poses(data: dict, use_raw: bool = False) -> dict[str, np.ndarray]:
    """Extract {object_id: (4, 4) float64} from either top-level `objects` or latest frame's `objects`."""
    raw_objs = None
    if isinstance(data.get("objects"), dict):
        raw_objs = data["objects"]
    elif isinstance(data.get("frames"), list) and data["frames"]:
        last_frame = data["frames"][-1]
        if isinstance(last_frame, dict) and isinstance(last_frame.get("objects"), dict):
            raw_objs = last_frame["objects"]

    if not raw_objs:
        return {}

    key = "pose_raw" if use_raw else "pose"
    out: dict[str, np.ndarray] = {}
    for obj_id, entry in raw_objs.items():
        mat_data = None
        if isinstance(entry, dict):
            if key in entry:
                mat_data = entry[key]
            elif "pose" in entry:
                mat_data = entry["pose"]
            elif "pose_raw" in entry:
                mat_data = entry["pose_raw"]
        else:
            mat_data = entry

        if mat_data is not None:
            arr = np.asarray(mat_data, dtype=np.float64)
            if arr.size == 16:
                out[obj_id] = arr.reshape(4, 4)
    return out


class LiveViserScene:
    def __init__(
        self,
        scene_dir: Path,
        host: str = "localhost",
        port: int = 8080,
        up: str = "+z",
        max_bg: int = 600_000,
        calib_rel: str = "live/camera_calib.json",
        objects_dir_rel: str = "objects",
        splat_rel: str = "splat.ply",
    ):
        self.scene = Path(scene_dir)
        calib = json.loads((self.scene / calib_rel).read_text())
        objects_json = json.loads((self.scene / objects_dir_rel / "objects.json").read_text())
        self.objects_meta = {m["id"]: m for m in objects_json["objects"]}
        self.ids = list(self.objects_meta.keys())

        W, H = calib["image_size_registered"]
        it = calib["intrinsics_registered"]
        c2w = np.array(calib["c2w_opencv"], dtype=np.float64)
        self.cam_pos = c2w[:3, 3]
        self.cam_wxyz = wxyz_from_R(c2w[:3, :3])
        self.fov_y = 2.0 * math.atan(H / (2.0 * it["fy"]))

        splat_path = self.scene / splat_rel
        if not splat_path.exists():
            raise FileNotFoundError(f"Splat not found: {splat_path}")
        bx, bc, br, bo = load_gaussians(splat_path)

        # Read strictly from objects/ (no fallback to recentered)
        obj_orig = []
        for obj_id in self.ids:
            m = self.objects_meta[obj_id]
            rel_ply = m.get("ply") or f"{objects_dir_rel}/{obj_id}.ply"
            ply_path = self.scene / rel_ply
            if not ply_path.exists():
                raise FileNotFoundError(f"Missing object PLY in objects/: {ply_path}")
            d = read_vertex(ply_path)
            obj_orig.append(np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float32))

        if obj_orig:
            all_orig = np.concatenate(obj_orig, axis=0)
            near = cKDTree(all_orig).query(bx)[0] < 1e-6
            keep = np.flatnonzero(~near)
        else:
            keep = np.arange(len(bx))

        if len(keep) > max_bg:
            keep = np.sort(np.random.default_rng(3).choice(keep, max_bg, replace=False))

        self.obj_g = {}
        for obj_id in self.ids:
            m = self.objects_meta[obj_id]
            rel_ply = m.get("ply") or f"{objects_dir_rel}/{obj_id}.ply"
            ply_path = self.scene / rel_ply
            if not ply_path.exists():
                raise FileNotFoundError(f"Missing object PLY in objects/: {ply_path}")
            self.obj_g[obj_id] = load_gaussians(ply_path)

        self.server = viser.ViserServer(host=host, port=port)
        self.server.scene.set_up_direction(up)
        self.server.scene.add_gaussian_splats(
            "/background",
            centers=bx[keep],
            covariances=bc[keep],
            rgbs=br[keep],
            opacities=bo[keep],
        )

        self.handles = {}
        for obj_id in self.ids:
            x, c, r, op = self.obj_g[obj_id]
            self.handles[obj_id] = self.server.scene.add_gaussian_splats(
                f"/objects/{obj_id}",
                centers=x,
                covariances=c,
                rgbs=r,
                opacities=op,
            )

        @self.server.on_client_connect
        def _(client):
            client.camera.position = tuple(self.cam_pos)
            client.camera.wxyz = tuple(self.cam_wxyz)
            client.camera.fov = self.fov_y

    def update_poses(self, poses_4x4: dict[str, np.ndarray]):
        with self.server.atomic():
            for obj_id, T in poses_4x4.items():
                handle = self.handles.get(obj_id)
                if handle is None:
                    continue
                T = np.asarray(T, dtype=np.float64).reshape(4, 4)
                handle.position = T[:3, 3]
                handle.wxyz = wxyz_from_R(T[:3, :3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="http://localhost:8000", help="FastAPI backend URL")
    ap.add_argument("--scene", default="DEFAULT_SCENE_PATH", help="Optional local scene folder fallback if backend has no zip")
    ap.add_argument("--poses", default="", help="Optional explicit path to poses.json")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--poll-interval", type=float, default=0.1, help="Seconds between poses.json checks")
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()

    tmp_dir = Path(tempfile.mkdtemp(prefix="viser_scene_"))
    try:
        try:
            print(f"Fetching scene.zip from {args.backend}...")
            scene_dir = fetch_and_extract_scene(args.backend, tmp_dir / "bundle")
        except (urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
            if not args.scene:
                raise RuntimeError(f"Could not fetch scene.zip from {args.backend}: {exc}") from exc
            print(f"Backend zip unavailable ({exc}); using local --scene {args.scene}")
            scene_dir = Path(args.scene)

        viewer = LiveViserScene(scene_dir, host=args.host, port=args.port)
        print(f"Viser live scene running at http://{args.host}:{args.port} (watching newest poses.json)")

        last_signature = None
        while True:
            poses_file = find_newest_poses_json(scene_dir, args.poses)
            if poses_file and poses_file.exists():
                stat = poses_file.stat()
                sig = (str(poses_file), stat.st_mtime_ns, stat.st_size)
                if sig != last_signature:
                    try:
                        payload = json.loads(poses_file.read_text())
                        obj_poses = parse_latest_object_poses(payload, use_raw=args.raw)
                        if obj_poses:
                            viewer.update_poses(obj_poses)
                        last_signature = sig
                    except json.JSONDecodeError:
                        # File may still be mid-write; retry on next poll tick
                        pass
            time.sleep(max(args.poll_interval, 0.02))
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()