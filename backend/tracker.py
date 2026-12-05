"""Live tracker: track_object_poses.py's optical-flow + PnP tracker (track_one_pnp), one frame at a time.

Same assumptions as offline: the camera is the calibrated tripod camera, the first frame shows the objects at
their rest poses, and the stream has the registered aspect ratio (frames are resized to TRACK_SCALE x registered).
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from track_object_poses import object_reference  # noqa: E402

NUM_POINTS = 3000
TRACK_SCALE = 0.5
SMOOTH_MIN_CUTOFF = 1.5
SMOOTH_BETA = 1.0


# ---- copied from track_object_poses.track (nested there, so not importable) ----
def project(Xw, c2w_cv, K, k1=0.0):
    w2c = np.linalg.inv(c2w_cv)
    Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]; zs = np.maximum(z, 1e-6)
    x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
    d = 1 + k1 * (x * x + y * y)
    return np.stack([K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]], 1), z


def visible_np(uv, z, h, w, ext, cell=6):
    ix = np.clip((uv[:, 0] / cell).astype(int), 0, (w - 1) // cell)
    iy = np.clip((uv[:, 1] / cell).astype(int), 0, (h - 1) // cell)
    nx = (w - 1) // cell + 1; ny = (h - 1) // cell + 1
    idx = iy * nx + ix
    zb = np.full(nx * ny, np.inf); np.minimum.at(zb, idx, z)
    return (z > 0) & (z <= zb[idx] + 0.12 * ext)


class OneEuro:
    def __init__(self, mincutoff, beta, dcutoff=1.0):
        self.mc, self.beta, self.dc = mincutoff, beta, dcutoff; self.x = None
    @staticmethod
    def _a(dt, c): return 1.0 / (1.0 + (1.0 / (2 * np.pi * c)) / dt)
    def __call__(self, x, t):
        if self.x is None: self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t; return x
        dt = max(t - self.t, 1e-6)
        self.dx = self._a(dt, self.dc) * ((x - self.x) / dt) + (1 - self._a(dt, self.dc)) * self.dx
        a = self._a(dt, self.mc + self.beta * np.linalg.norm(self.dx))
        self.x = a * x + (1 - a) * self.x; self.t = t
        return self.x


def _projected_mask(uv, h, w, pad=10):
    mask = np.zeros((h, w), dtype=np.uint8)
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if np.sum(valid) < 6:
        return mask
    hull = cv2.convexHull(uv[valid].astype(np.float32).reshape(-1, 1, 2))
    cv2.fillConvexPoly(mask, np.int32(hull), 255)
    if pad > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        mask = cv2.dilate(mask, k)
    return mask


class Tracker:
    """One per live session. scene: server.current (objects.json entries + camera_calib.json)."""

    def __init__(self, scene):
        calib = scene["calib"]
        if calib is None:
            raise ValueError("scene has no live/camera_calib.json")
        W, H = calib["image_size_registered"]
        it = calib["intrinsics_registered"]
        self.TW, self.TH = round(W * TRACK_SCALE), round(H * TRACK_SCALE)
        KT = np.array([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1.]])
        KT[0] *= self.TW / W; KT[1] *= self.TH / H
        self.KT, self.K1 = KT, float(it["k1"])
        self.C2W = np.array(calib["c2w_opencv"]); self.W2C = np.linalg.inv(self.C2W)
        self.dist = np.array([self.K1, 0.0, 0.0, 0.0])

        rng = np.random.default_rng(0)
        self.objs = []
        for o in scene["objects"]:
            v = PlyData.read(str(scene["dir"] / o["ply_recentered"]))["vertex"].data
            xyz = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(float)
            opaque = v["opacity"] > np.log(0.3 / 0.7)
            _, ext = object_reference(xyz, opaque)
            pool = np.flatnonzero(opaque) if opaque.sum() > 200 else np.arange(len(xyz))
            idx = rng.choice(pool, min(NUM_POINTS, len(pool)), replace=False)
            rest = np.array(o["rest_pose"], float)
            self.objs.append(dict(id=o["id"], P=xyz[idx], ext=ext, R=rest[:3, :3].copy(), t=rest[:3, 3].copy(),
                                  ft=OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA), fq=OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA),
                                  q=None))
        self.prev_gray = None

    def track_one_pnp(self, P_local, ext, prev_gray, curr_gray, R_prev, t_prev):
        """track_object_poses.track_one_pnp, unchanged apart from self.* for the camera constants."""
        h, w = prev_gray.shape
        P_world_prev = (P_local @ R_prev.T) + t_prev
        uv_prev_all, z_prev = project(P_world_prev, self.C2W, self.KT, self.K1)
        vis = visible_np(uv_prev_all, z_prev, h, w, ext)
        if np.sum(vis) < 10:
            return R_prev, t_prev, False, 0.0
        P_local_vis = P_local[vis]
        uv_prev_vis = uv_prev_all[vis]
        proj_mask = _projected_mask(uv_prev_vis, h, w, pad=8)
        pts_2d_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=180, qualityLevel=0.01, minDistance=4, mask=proj_mask)
        if pts_2d_prev is None or len(pts_2d_prev) < 6:
            return R_prev, t_prev, False, 0.0
        pts_2d_prev = pts_2d_prev.reshape(-1, 2)
        dists, nn_idx = cKDTree(uv_prev_vis).query(pts_2d_prev)
        valid = dists < 5.0
        pts_2d_prev = pts_2d_prev[valid]
        pts_3d_matched = P_local_vis[nn_idx[valid]]
        if len(pts_2d_prev) < 6:
            return R_prev, t_prev, False, 0.0
        pts_2d_curr, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_2d_prev.astype(np.float32), None,
                                                          winSize=(21, 21), maxLevel=3)
        if status is None or pts_2d_curr is None:
            return R_prev, t_prev, False, 0.0
        good = status.ravel() == 1
        pts_2d_curr = pts_2d_curr[good].astype(np.float64)
        pts_3d_matched = pts_3d_matched[good].astype(np.float64)
        if len(pts_2d_curr) < 6:
            return R_prev, t_prev, False, 0.0
        T_w_prev = np.eye(4)
        T_w_prev[:3, :3], T_w_prev[:3, 3] = R_prev, t_prev
        T_c_prev = self.W2C @ T_w_prev
        rvec_init, _ = cv2.Rodrigues(T_c_prev[:3, :3])
        tvec_init = T_c_prev[:3, 3].reshape(3, 1)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts_3d_matched, imagePoints=pts_2d_curr, cameraMatrix=self.KT, distCoeffs=self.dist,
            rvec=rvec_init, tvec=tvec_init, useExtrinsicGuess=True, iterationsCount=100, reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers) < 6:
            return R_prev, t_prev, False, 0.0
        R_cam, _ = cv2.Rodrigues(rvec)
        T_obj2cam = np.eye(4)
        T_obj2cam[:3, :3] = R_cam
        T_obj2cam[:3, 3] = tvec.ravel()
        T_obj2world = self.C2W @ T_obj2cam
        return T_obj2world[:3, :3], T_obj2world[:3, 3], True, float(len(inliers)) / len(pts_2d_curr)

    def step(self, jpeg: bytes) -> dict:
        """JPEG in, {id: 4x4 recentered ply -> splat frame} out."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {o["id"]: self._pose(o, time.time()) for o in self.objs}
        gray = cv2.cvtColor(cv2.resize(img, (self.TW, self.TH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        now = time.time()
        out = {}
        for o in self.objs:
            if self.prev_gray is not None:
                R, t, ok, _ = self.track_one_pnp(o["P"], o["ext"], self.prev_gray, gray, o["R"], o["t"])
                if ok:
                    o["R"], o["t"] = R, t
            out[o["id"]] = self._pose(o, now)
        self.prev_gray = gray
        return out

    def _pose(self, o, now):
        """Streaming version of smooth_sequence (One Euro on translation/extent and quaternion)."""
        q = Rot.from_matrix(o["R"]).as_quat()
        if o["q"] is not None and q @ o["q"] < 0:
            q = -q
        o["q"] = q
        tf = o["ft"](o["t"] / o["ext"], now) * o["ext"]
        qf = o["fq"](q, now); qf = qf / np.linalg.norm(qf)
        M = np.eye(4); M[:3, :3] = Rot.from_quat(qf).as_matrix(); M[:3, 3] = tf
        return M.tolist()
