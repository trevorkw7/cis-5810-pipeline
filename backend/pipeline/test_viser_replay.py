#!/usr/bin/env python3
"""Standalone test script: loads background + recentered objects into Viser and replays poses.json."""
import argparse
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import viser

C0 = 0.28209479177387814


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

        # Load object Gaussians directly from objects/ (no fallback to recentered)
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
        """Update object handles from {obj_id: (4, 4) matrix}."""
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
    ap.add_argument("--scene", required=True)
    ap.add_argument("--poses", required=True, help="Path to poses.json")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()

    run_data = json.loads(Path(args.poses).read_text())
    meta = run_data.get("meta", {})
    frames = run_data.get("frames", [])
    fps = meta.get("fps_effective") or 10.0
    key = "pose_raw" if args.raw else "pose"

    viewer = LiveViserScene(Path(args.scene), host=args.host, port=args.port)
    print(f"Viser test server running at http://{args.host}:{args.port}")

    idx = 0
    try:
        while True:
            if frames:
                f = frames[idx % len(frames)]
                poses_mats = {
                    obj_id: np.asarray(obj_info[key], dtype=np.float64).reshape(4, 4)
                    for obj_id, obj_info in f.get("objects", {}).items()
                }
                viewer.update_poses(poses_mats)
                idx += 1
            time.sleep(1.0 / max(fps, 1.0))
    except KeyboardInterrupt:
        viewer.server.stop()


if __name__ == "__main__":
    main()