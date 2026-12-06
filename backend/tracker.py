"""Live tracker: detect, then fit the splat (no frame-to-frame drift).

Every frame YOLOE (the scene's own class names as prompts, as in training) finds each object. Its box's bottom
centre, dropped onto the table plane, says roughly where the object stands; then a small search scores the object's
splat colours against the pixels (splat colours mapped to this camera's colours at start) to settle position and
heading on the table: the pose is (dx, dy, yaw) on the table plane from its rest pose. An object nobody sees (a hand
over it) holds its last pose. LIVE_REFINE=0 skips the splat fit (smoothed detections only), as a fallback.

The live view is matched to the calibrated still at the first frame (zoom, shift, a slightly moved phone). Frames
are resized to TRACK_SCALE x the registered size, so the stream must have the registered aspect ratio (16:9).
"""
import os
import time
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

TRACK_SCALE = 0.5        # tracking resolution vs image_size_registered (1920x1080 -> 960x540)
NUM_POINTS = 1500        # Gaussians per object used for scoring
COARSE_POINTS = 500
SIGMA_C = 0.12           # colour tolerance (RGB in 0..1) of the robust score
CELL = 4
MCELL = 8               # silhouette-vs-mask comparison grid, pixels of the tracking image                 # occlusion grid cell, tracking pixels
SMOOTH_MIN_CUTOFF, SMOOTH_BETA = 1.5, 1.0
RELIGHT_EVERY = 5        # frames between exposure / white balance refits
REFINE = os.environ.get("LIVE_REFINE", "1") != "0"   # 0: smoothed detections only, no splat fit
HAND = "hand"
FIT = os.environ.get("LIVE_FIT", "mask")   # mask: outline vs the detector's mask; color: the splat colour fit
DET_CONF = 0.1           # the same detector threshold as the training's detect stage
C0 = 0.28209479177387814  # SH degree-0 constant


def project(Xw, w2c, K, k1=0.0):
    """Xw (..., 3) -> pixels (..., 2), depth (...)."""
    Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[..., 2]; zs = np.maximum(z, 1e-6)
    x, y = Xc[..., 0] / zs, Xc[..., 1] / zs
    d = 1 + k1 * (x * x + y * y)
    return np.stack([K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]], -1), z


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


def rot_about(n, angles):
    """(K,) angles -> (K, 3, 3) rotations about unit axis n."""
    return Rot.from_rotvec(np.outer(angles, n)).as_matrix()


def table_normal(bg_xyz, centers, ext, cam_pos):
    """RANSAC plane through the background near the objects (the table); normal points toward the camera."""
    rng = np.random.default_rng(0)
    near = bg_xyz[np.linalg.norm(bg_xyz - centers.mean(0), axis=1) < 3 * ext]
    if len(near) < 100:
        near = bg_xyz
    thr = 0.03 * ext
    best, best_n = None, 0
    for _ in range(400):
        a, b, c = near[rng.choice(len(near), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        # the table is below the objects: every object centre must be on the same (camera) side, above it
        h = (centers - a) @ n
        if not (np.all(h > 0) or np.all(h < 0)):
            continue
        cnt = int((np.abs((near - a) @ n) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, a), cnt
    if best is None:                                                  # no plane under every object: fall back to the
        a = near.mean(0)                                               # flattest direction of the neighbourhood
        n = np.linalg.svd(near - a, full_matrices=False)[2][2]
    else:
        n, a = best
    on = np.abs((bg_xyz - a) @ n) < thr                                # the table's own Gaussians (any distance)
    return (n if (cam_pos - a) @ n > 0 else -n), bg_xyz[on]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Detector:
    """YOLOE with the scene's own class names as text prompts (the training's detect stage, on live frames)."""

    def __init__(self, classes):
        import torch
        from ultralytics import YOLOE
        self.names = sorted(set(classes) | {HAND})              # hands: the occluder in every tabletop demo
        self.m = YOLOE(os.environ.get("YOLOE_WEIGHTS", "yoloe-11s-seg.pt"))
        prompts = [c.replace("_", " ") for c in self.names]
        self.m.set_classes(prompts, self.m.get_text_pe(prompts))
        self.dev = os.environ.get("DET_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")

    _cache = {}

    @classmethod
    def get(cls, classes):
        k = tuple(sorted(set(classes)))
        if k not in cls._cache:
            cls._cache[k] = cls(k)
        return cls._cache[k]

    def __call__(self, bgr):
        """-> {class: [(x0, y0, x1, y1, conf), ...] most confident first}, mask of hand pixels"""
        r = self.m.predict(bgr, conf=DET_CONF, device=self.dev, verbose=False)[0]
        out, hand = {}, np.zeros(bgr.shape[:2], np.uint8)
        for i, (k, b, c) in enumerate(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), r.boxes.cls.tolist())):
            if self.names[int(c)] == HAND and r.masks is not None:
                cv2.fillPoly(hand, [r.masks.xy[i].astype(np.int32)], 1)
            else:
                out.setdefault(self.names[int(c)], []).append(b + [k, r.masks.xy[i] if r.masks is not None else None])
        return {c: sorted(v, key=lambda b: -b[4]) for c, v in out.items()}, hand.astype(bool)


class Tracker:
    """One per live session. scene: server.current (objects.json entries + camera_calib.json)."""

    def __init__(self, scene, refine=REFINE):
        self.refine = refine
        calib = scene["calib"]
        if calib is None:
            raise ValueError("scene has no live/camera_calib.json")
        self.still = Path(scene["dir"]) / "live/calib_overlay.jpg"          # the calibrated view, to match the live framing
        self.framing, self.H = None, None
        W, H = calib["image_size_registered"]
        it = calib["intrinsics_registered"]
        self.TW, self.TH = round(W * TRACK_SCALE), round(H * TRACK_SCALE)
        K = np.array([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1.]])
        K[0] *= self.TW / W; K[1] *= self.TH / H
        self.K, self.K1 = K, float(it["k1"])
        self.C2W = np.array(calib["c2w_opencv"]); self.W2C = np.linalg.inv(self.C2W)
        cam = self.C2W[:3, 3]

        rng = np.random.default_rng(0)
        self.objs = []
        for o in scene["objects"]:
            v = PlyData.read(str(scene["dir"] / o["ply_recentered"]))["vertex"].data
            xyz = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(float)
            rgb = np.clip(0.5 + C0 * np.column_stack([v[f"f_dc_{i}"] for i in range(3)]), 0, 1).astype(np.float32)
            keep = v["opacity"] > np.log(0.5 / 0.5)                    # opacity > 0.5: the visible surface
            if keep.sum() < 100:
                keep = np.ones(len(xyz), bool)
            idx = rng.choice(np.flatnonzero(keep), min(NUM_POINTS, int(keep.sum())), replace=False)
            P, rgb = xyz[idx], rgb[idx]
            dist = np.linalg.norm(P - np.median(P, 0), axis=1)          # drop floaters (a clear cup's mask catches far
            core = dist <= 3 * np.median(dist)                           # splats), or its size covers the whole table
            P, rgb = P[core], rgb[core]
            lo, hi = np.percentile(P, [2, 98], axis=0)
            rest = np.array(o["rest_pose"], float)
            self.objs.append(dict(id=o["id"], cls=o.get("class", o["id"].rsplit("_", 1)[0]), P=P, rgb=rgb, ext=float(np.linalg.norm(hi - lo)), c0=rest[:3, 3].copy(),
                                  R0=rest[:3, :3].copy(), d=np.zeros(2), th=0.0, seen=False,
                                  ft=OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA), fq=OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA), q=None))

        centers = np.array([o["c0"] for o in self.objs])
        ext = float(np.mean([o["ext"] for o in self.objs]))
        bg = PlyData.read(str(scene["dir"] / "background.ply"))["vertex"].data
        bg_xyz = np.column_stack([bg[k] for k in ("x", "y", "z")]).astype(float)
        n, table = table_normal(bg_xyz, centers, ext, cam)
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
        self.n, self.U = n, np.stack([u, np.cross(n, u)])              # plane axes (2, 3)
        self.table = cKDTree(table @ self.U.T)                         # table surface, in plane coordinates
        for o in self.objs:
            P = o["P"] @ o["R0"].T
            h = P @ n
            radial = P - np.outer(h, n)
            r = np.linalg.norm(radial, axis=1, keepdims=True)
            nrm = np.where(r > 1e-9, radial / np.maximum(r, 1e-9), 0)
            top = h > np.percentile(h, 85)
            nrm[top] = n                                               # cylinder-ish normals: sides radial, top up
            o["r"] = float(np.percentile(r, 90))                         # footprint radius on the table
            o["P"], o["nrm"] = P, nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        for o in self.objs:                                            # where the rest pose's box bottom lands on the table
            o["h_bot"] = float(np.percentile(o["P"] @ n, 2) + o["c0"] @ n)
            uv, _ = project(o["P"] + o["c0"], self.W2C, self.K, self.K1)
            (u0, v0), (u1, v1) = np.percentile(uv, [2, 98], 0)             # stray Gaussians would stretch a min/max box
            o["foot0"] = self._foot(o, (u0 + u1) / 2, v1)
        self.detect = Detector.get([o["cls"] for o in self.objs])
        self.color = None                                              # splat colour -> camera colour (4x3 affine)
        self.f0 = None                                                 # the first live frame

    # ---- scoring ----
    def _score(self, o, img, Rs, ds, npts=None, raw=False):
        """Rs (K,3,3) yaw rotations, ds (G,2) plane offsets -> colour agreement, colour correlation, each (K, G).
        Points hidden by another object
        (self.zbuf, its depth on a CELL grid of the tracking image) don't count as visible."""
        P, nrm, rgb = o["P"], o["nrm"], o["cam_rgb"]
        if npts and npts < len(P):
            P, nrm, rgb = P[:npts], nrm[:npts], rgb[:npts]
        h, w = img.shape[:2]
        Pr = np.einsum("kij,mj->kmi", Rs, P)                           # (K, M, 3)
        Nr = np.einsum("kij,mj->kmi", Rs, nrm)
        T = o["c0"] + ds @ self.U                                      # (G, 3)
        Xw = Pr[:, None] + T[None, :, None]                            # (K, G, M, 3)
        uv, z = project(Xw, self.W2C, self.K, self.K1)
        to_cam = self.C2W[:3, 3] - Xw
        front = np.einsum("kmi,kgmi->kgm", Nr, to_cam) > -0.1 * np.linalg.norm(to_cam, axis=-1)
        uv = np.clip(uv, -1e4, 1e4)                                    # points near the camera plane project to inf
        ui, vi = np.rint(uv[..., 0]).astype(int), np.rint(uv[..., 1]).astype(int)
        inside = (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & front
        sc = self.TW / w                                               # this image's pixels -> tracking pixels
        cy, cx = np.clip((vi * sc / CELL).astype(int), 0, self.zbuf.shape[0] - 1), np.clip((ui * sc / CELL).astype(int), 0, self.zbuf.shape[1] - 1)
        inside &= z < self.zbuf[cy, cx]
        nfront = front.sum(-1)
        pix = img[np.clip(vi, 0, h - 1), np.clip(ui, 0, w - 1)]        # (K, G, M, 3)
        if raw:                                                        # mean of the image under the visible points
            return ((pix[..., 0] * inside).sum(-1) / np.maximum(inside.sum(-1), 1),)
        d2 = ((pix - rgb) ** 2).sum(-1)
        wt = inside.astype(np.float32)
        cnt = wt.sum(-1)
        k = (np.exp(-d2 / (2 * SIGMA_C ** 2)) * wt).sum(-1) / np.maximum(cnt, 1)
        # colour pattern: zero-mean correlation between the splat's colours and the pixels under them. Plain colour
        # agreement alone also rewards look-alike patches (white paper for the mug, skin for BB-8's orange base).
        w3, c = wt[..., None], np.maximum(cnt, 1)[..., None]
        dx = pix - (pix * w3).sum(-2, keepdims=True) / c[..., None]
        dy = rgb - (rgb * w3).sum(-2, keepdims=True) / c[..., None]
        ncc = (dx * dy * w3).sum((-1, -2)) / np.sqrt((dx * dx * w3).sum((-1, -2)) * (dy * dy * w3).sum((-1, -2)) + 1e-9)
        ok = (cnt > 30) & (cnt >= 0.6 * nfront)                       # mostly in the frame and not behind another object
        return np.where(ok, k, 0.0), np.where(ok, ncc, -1.0)

    def _search(self, o, img, img2, th0, d0, span, step, aspan, astep, npts=COARSE_POINTS):
        """Coarse grid on the half-size image, then a fine pass on the full tracking image."""
        ths = th0 + np.arange(-aspan, aspan + 1e-9, astep)
        g = np.arange(-span, span + 1e-9, step) * o["ext"]
        ds = d0 + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        # two objects can't stand in the same place, and an object stands on the table (the splat has a hole where it stood)
        ds = self._feasible(o, ds)
        if not len(ds):
            return th0, d0, 0.0, -1.0
        K = self.K; self.K = np.diag([0.5, 0.5, 1.0]) @ K
        try:
            s = self._score(o, img2, rot_about(self.n, ths), ds, npts)[0]
        finally:
            self.K = K
        i, j = np.unravel_index(np.argmax(s), s.shape)
        th, d = ths[i], ds[j]
        f = step * o["ext"] / 2
        ths = th + np.array([-astep / 2, 0, astep / 2])
        ds = d + np.stack(np.meshgrid([-f, 0, f], [-f, 0, f], indexing="ij"), -1).reshape(-1, 2)
        s, c = self._score(o, img, rot_about(self.n, ths), ds)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        return wrap(ths[i]), ds[j], float(s[i, j]), float(c[i, j])

    def _foot(self, o, u, v):
        """Pixel -> plane offset where the object's bottom would stand under it (relative to the rest pose)."""
        ray = self.C2W[:3, :3] @ np.linalg.solve(self.K, [u, v, 1.0])
        C = self.C2W[:3, 3]
        X = C + ray * (o["h_bot"] - C @ self.n) / (ray @ self.n)
        return (X - o["c0"]) @ self.U.T

    def _refine(self, o, img, img2, d_det, wide):
        """Settle position and heading near a detection with the splat fit. Close to the current pose: a small search
        around it (the object stays put, the box jitters); otherwise (moved, or first seen): around the detection, all
        headings. The fit never strays further than its search window from the detection."""
        if not wide:
            return self._search(o, img, img2, o["th"], o["d"], 0.1, 0.03, np.radians(20), np.radians(10))  # a hand turns it up to ~180°/s: 20° a frame
        r = self._search(o, img, img2, 0.0, d_det, 0.3, 0.06, np.pi, np.radians(30))
        for _ in range(3):                                             # position and heading trade off: climb a few times
            r2 = self._search(o, img, img2, r[0], r[1], 0.1, 0.03, np.radians(15), np.radians(5))
            if r2[2] <= r[2] + 1e-4:
                break
            r = r2
        return r

    def _mask_search(self, o, M, hand, th0, d0, span, step, aspan, astep):
        """Fit heading and position so the splat's outline matches the detector's mask of the object (F1 of the two on
        a MCELL grid; cells under a hand count for neither). Shape, not colour: no colour model to go wrong."""
        gh, gw = M.shape
        valid = ~hand
        ths = th0 + np.arange(-aspan, aspan + 1e-9, astep)
        g = np.arange(-span, span + 1e-9, step) * o["ext"]
        ds = self._feasible(o, d0 + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2))
        if not len(ds):
            return th0, d0, 0.0
        m = M & valid
        nm = max(m.sum(), 1)
        best = (0.0, th0, d0)
        for th in ths:
            P = o["P"] @ rot_about(self.n, [th])[0].T + o["c0"]
            Xw = P[None] + (ds @ self.U)[:, None]                      # (G, N, 3)
            uv, z = project(Xw, self.W2C, self.K, self.K1)
            ui, vi = (uv[..., 0] / MCELL).astype(int), (uv[..., 1] / MCELL).astype(int)
            inb = (z > 0) & (ui >= 0) & (ui < gw) & (vi >= 0) & (vi < gh)
            cell = np.where(inb, vi * gw + ui, 0)
            ok = inb & valid.ravel()[cell]
            idx = (np.arange(len(ds))[:, None] * (gh * gw) + cell)[ok]
            cov = np.bincount(idx, minlength=len(ds) * gh * gw).reshape(len(ds), -1) > 0
            tp = (cov & m.ravel()).sum(1)
            prec, rec = tp / np.maximum(cov.sum(1), 1), tp / nm
            f = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
            j = int(np.argmax(f))
            if f[j] > best[0]:
                best = (float(f[j]), float(th), ds[j])
        return wrap(best[1]), best[2], best[0]

    def _mask_fit(self, o, poly, hand, d_det, near, img):
        """Tracking: a small search around the last pose. Acquiring (first seen, or jumped): all headings near the
        detection, then a finer pass."""
        gh, gw = self.TH // MCELL + 1, self.TW // MCELL + 1
        M = np.zeros((gh, gw), np.uint8)
        cv2.fillPoly(M, [np.round(np.asarray(poly) / MCELL).astype(np.int32)], 1)
        M = M.astype(bool)
        if near:
            th, d, f = self._mask_search(o, M, hand, o["th"], o["d"], 0.1, 0.033, np.radians(20), np.radians(5))
        else:
            th, d, f = self._mask_search(o, M, hand, 0.0, d_det, 0.3, 0.06, np.pi, np.radians(15))
            # a box-like outline fits as well turned half way round: the splat's colour pattern tells which way
            # (correlation, so no colour calibration needed)
            o.setdefault("cam_rgb", o["rgb"].astype(np.float32))
            self.zbuf = self._zbuf(o)
            ncc = self._score(o, img, rot_about(self.n, [th, th + np.pi]), d[None])[1][:, 0]
            if ncc[1] > ncc[0]:
                th2, d2, f2 = self._mask_search(o, M, hand, th + np.pi, d, 0.06, 0.02, np.radians(10), np.radians(5))
                if f2 >= 0.9 * f:                                      # only when the outline fits about as well
                    th, d = th2, d2
        return self._mask_search(o, M, hand, th, d, 0.02, 0.01, np.radians(2.5), np.radians(2.5))

    def _feasible(self, o, ds):
        """Drop plane offsets where the object would overlap another object or stand off the table."""
        me = o["c0"] @ self.U.T
        for p in self.objs:
            if p is not o:
                gap = np.linalg.norm(me + ds - (p["c0"] @ self.U.T + p["d"]), axis=1)
                ds = ds[gap > 0.8 * (o["r"] + p["r"])]
        if len(ds):
            ds = ds[self.table.query(me + ds)[0] < o["r"] + 0.1 * o["ext"]]
        return ds

    def _zbuf(self, skip):
        """Depth of the other objects' front surfaces, per CELL of the tracking image (inf where none)."""
        zb = np.full((self.TH // CELL + 1, self.TW // CELL + 1), np.inf)
        for p in self.objs:
            if p is skip:
                continue
            M = self.raw_pose(p)
            Xw = p["P"] @ rot_about(self.n, [p["th"]])[0].T + M[:3, 3]
            uv, z = project(Xw, self.W2C, self.K, self.K1)
            uv = np.clip(uv, -1e4, 1e4)
            ui, vi = (uv[:, 0] / CELL).astype(int), (uv[:, 1] / CELL).astype(int)
            ok = (z > 0) & (ui >= 0) & (ui < zb.shape[1]) & (vi >= 0) & (vi < zb.shape[0])
            np.minimum.at(zb, (vi[ok], ui[ok]), z[ok])
        if getattr(self, "hand", None) is not None:                   # nothing behind a hand is visible
            zb[self.hand] = 0
        # min filter: close the small gaps between splatted points
        return cv2.erode(np.where(np.isinf(zb), 1e9, zb).astype(np.float32), np.ones((3, 3), np.uint8)).astype(float)

    def _match_framing(self, small):
        """The live stream can be framed differently from the video the camera was calibrated on (the iPhone's
        Continuity feed is zoomed out about 12% and shifted), and the phone may sit a little differently. Match the
        first live frame to the calibrated still with a homography of the table plane (SIFT + RANSAC, plus the
        AprilTag's corners when both show it); every live frame is then warped into the calibrated view."""
        if not self.still.exists():
            return
        still = cv2.resize(cv2.imread(str(self.still)), (self.TW, self.TH))
        g1, g2 = cv2.cvtColor(still, cv2.COLOR_BGR2GRAY), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(4000)
        k1, d1 = sift.detectAndCompute(g1, None)
        k2, d2 = sift.detectAndCompute(g2, None)
        src, dst = [], []                                              # live -> still
        if d1 is not None and d2 is not None and len(k1) > 1 and len(k2) > 1:
            mm = [m[0] for m in cv2.BFMatcher().knnMatch(d2, d1, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            src, dst = [k2[m.queryIdx].pt for m in mm], [k1[m.trainIdx].pt for m in mm]
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
        ta, tb = det.detectMarkers(g2)[0], det.detectMarkers(g1)[0]
        tag = len(ta) == 1 and len(tb) == 1
        if tag:                                                        # exact correspondences: count them heavily
            src += ta[0][0].tolist() * 15; dst += tb[0][0].tolist() * 15
        if len(src) < 20:
            return
        H, inl = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 4.0)
        if H is None or inl.sum() < 20:
            return
        c = np.float32([[0, 0], [self.TW, 0], [self.TW, self.TH], [0, self.TH]])[None]
        area = cv2.contourArea(cv2.perspectiveTransform(c, H)[0]) / (self.TW * self.TH)
        if not 0.5 < area < 2.0:                                       # degenerate fit: keep the calibrated view as is
            return
        self.H = H
        self.framing = dict(area=round(area, 3), tag=tag, inliers=int(inl.sum()))

    def _fit_color(self, img, objs):
        """Least-squares affine map from splat colours to this camera's colours, at the objects' current poses."""
        A, B = [], []
        for o in objs:
            Xw = o["P"] @ rot_about(self.n, [o["th"]])[0].T + o["c0"] + o["d"] @ self.U
            uv, z = project(Xw, self.W2C, self.K, self.K1)
            to_cam = self.C2W[:3, 3] - Xw
            front = (o["nrm"] * to_cam).sum(1) > 0.2 * np.linalg.norm(to_cam, axis=1)
            uv = np.clip(uv, -1e4, 1e4)
            ui, vi = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
            ok = front & (z > 0) & (ui >= 0) & (ui < self.TW) & (vi >= 0) & (vi < self.TH)
            A.append(o["rgb"][ok]); B.append(img[vi[ok], ui[ok]])
        A, B = np.vstack(A), np.vstack(B)
        A1 = np.column_stack([A, np.ones(len(A))])
        M = np.linalg.lstsq(A1, B, rcond=None)[0]
        for _ in range(2):                                             # drop the worst matches, refit
            r = np.linalg.norm(A1 @ M - B, axis=1)
            keep = r < np.percentile(r, 70)
            M = np.linalg.lstsq(A1[keep], B[keep], rcond=None)[0]
        for o in self.objs:
            o["cam_rgb"] = o["cam_rgb0"] = np.clip(np.column_stack([o["rgb"], np.ones(len(o["rgb"]))]) @ M, 0, 1).astype(np.float32)
        self.color = M

    def _relight(self, img):
        """Exposure / white balance drift (auto exposure reacts to a hand coming in): fit an affine map from the first
        frame's colours to this frame's on pixels away from every object (then the static table and room), trimmed so a
        hand doesn't count, and apply it to the objects' expected colours."""
        m = np.ones((self.TH, self.TW), bool)
        for o in self.objs:
            for th, d in ((o["th"], o["d"]), (0.0, np.zeros(2))):
                uv, z = project(o["P"] @ rot_about(self.n, [th])[0].T + o["c0"] + d @ self.U, self.W2C, self.K, self.K1)
                uv = np.clip(uv, -1e4, 1e4); ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < self.TW) & (uv[:, 1] >= 0) & (uv[:, 1] < self.TH)
                mm = np.zeros((self.TH, self.TW), np.uint8); mm[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
                m &= cv2.dilate(mm, np.ones((15, 15), np.uint8)) == 0
        ys, xs = np.nonzero(m)
        if len(ys) < 1000:
            return
        pick = np.random.default_rng(self.nframe).choice(len(ys), 4000)
        A, B = self.f0[ys[pick], xs[pick]], img[ys[pick], xs[pick]]
        ok = (A > 0.08).all(1) & (A < 0.97).all(1) & (B < 0.97).all(1)  # skip near-black and clipped pixels
        if ok.sum() < 500:
            return
        g = np.median(B[ok] / A[ok], axis=0)                          # per-channel gain (exposure + white balance);
        if np.any(g < 0.3) or np.any(g > 3):                           # a plain gain stays well-posed on a uniform table
            return
        L = np.vstack([np.diag(g), np.zeros(3)])
        self.L = L if getattr(self, "L", None) is None else 0.5 * self.L + 0.5 * L
        for o in self.objs:
            o["cam_rgb"] = np.clip(np.column_stack([o["cam_rgb0"], np.ones(len(o["cam_rgb0"]))]) @ self.L, 0, 1).astype(np.float32)

    def step(self, jpeg: bytes) -> dict:
        """JPEG in, {id: 4x4 recentered ply -> splat frame} out."""
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        now = time.time()
        if bgr is None:
            return {o["id"]: self._pose(o, now) for o in self.objs}
        small = cv2.resize(bgr, (self.TW, self.TH), interpolation=cv2.INTER_AREA)
        first = self.f0 is None
        if first:
            self._match_framing(small)
        if self.H is not None:                                         # live view -> the calibrated view
            small = cv2.warpPerspective(small, self.H, (self.TW, self.TH), borderMode=cv2.BORDER_REPLICATE)
        img = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, (5, 5), 1.0)
        img2 = cv2.resize(img, (self.TW // 2, self.TH // 2), interpolation=cv2.INTER_AREA)
        t_det = time.time()
        boxes, hand = self.detect(small)
        self.hand = cv2.resize(hand.astype(np.float32), (self.TW // CELL + 1, self.TH // CELL + 1), interpolation=cv2.INTER_AREA) > 0
        self.dbg = {"framing": self.framing, "det_ms": round(1000 * (time.time() - t_det)), "objects": {}}
        dets = self._assign(boxes)
        if first:                                                      # objects may have moved since the scan:
            for o in self.objs:                                        # take colours where the detector sees them
                if o["id"] in dets:
                    o["d"] = dets[o["id"]][0]
            if FIT != "mask":
                self._fit_color(img, self.objs)
            self.f0, self.nframe = img, 0
        else:
            self.nframe += 1
            if FIT != "mask" and self.nframe % RELIGHT_EVERY == 0:
                self._relight(img)
        out = {}
        for o in self.objs:
            g = self.dbg["objects"][o["id"]] = {"detected": o["id"] in dets}
            if o["id"] in dets:                                        # not detected (a hand over it): hold the last pose
                d_det, box = dets[o["id"]]
                th, d = o["th"], d_det
                g.update(box=[round(x, 3) for x in box[:5]], d_det=d_det.round(4).tolist())
                near = o["seen"] and np.linalg.norm(d_det - o["d"]) < o["r"]
                r = None
                if self.refine and FIT == "mask" and box[5] is not None:
                    hm = cv2.resize(hand.astype(np.float32), (self.TW // MCELL + 1, self.TH // MCELL + 1), interpolation=cv2.INTER_AREA) > 0
                    r = self._mask_fit(o, box[5], hm, d_det, near, img)
                    if r[2] > 0:
                        th, d = r[0], r[1]
                elif self.refine:
                    self.zbuf = self._zbuf(o)
                    r = self._refine(o, img, img2, d_det, wide=not near)
                    if near and self.nframe % RELIGHT_EVERY == 0:      # a fast turn can leave the small search stuck in a
                        rw = self._refine(o, img, img2, d_det, wide=True)  # wrong heading: look all round now and then
                        if rw[2] > r[2] and self._iou(o, rw[0], rw[1], box) >= self._iou(o, r[0], r[1], box):
                            r = rw
                    if r[2] > 0:                                       # the fit must explain the detector's box no worse:
                        if near:                                       # tracking, heading from the fit, position checked
                            th = r[0]
                            d = r[1] if self._iou(o, th, r[1], box) >= self._iou(o, th, d_det, box) else d_det
                        elif self._iou(o, r[0], r[1], box) >= self._iou(o, th, d, box):
                            th, d = r[0], r[1]                         # (re)acquiring: the whole pose checked
                if r is not None:
                    g.update(near=bool(near), fit_th=round(float(r[0]), 4), fit_d=np.round(r[1], 4).tolist(), fit_score=round(r[2], 4))
                o["th"], o["d"], o["seen"] = th, d, True
                g.update(th=round(float(th), 4), d=np.round(d, 4).tolist(), fit_used=bool(r is not None and th == r[0] and np.allclose(d, r[1])))
            out[o["id"]] = self._pose(o, now)
        return out

    def _assign(self, boxes):
        """Detections -> {object id: plane offset}. Several objects of one class: each box goes to the nearest one."""
        out = {}
        for o in self.objs:
            cands = [(self._foot(o, (b[0] + b[2]) / 2, b[3]) - o["foot0"], b) for b in boxes.get(o["cls"], [])]
            cands = [c for c in cands if not any(np.linalg.norm(c[0] - v[0]) < o["r"] for v in out.values())]
            if cands:
                out[o["id"]] = min(cands, key=lambda c: np.linalg.norm(c[0] - o["d"]))
        return out

    def _iou(self, o, th, d, box):
        """Overlap of the pose's projected box (2-98 percentile, so stray Gaussians don't count) with a detection box."""
        uv, _ = project(o["P"] @ rot_about(self.n, [th])[0].T + o["c0"] + d @ self.U, self.W2C, self.K, self.K1)
        (a0, b0), (a1, b1) = np.percentile(uv, [2, 98], 0)
        w = max(0.0, min(a1, box[2]) - max(a0, box[0])) * max(0.0, min(b1, box[3]) - max(b0, box[1]))
        return w / ((a1 - a0) * (b1 - b0) + (box[2] - box[0]) * (box[3] - box[1]) - w)

    def raw_pose(self, o):
        M = np.eye(4)
        M[:3, :3] = rot_about(self.n, [o["th"]])[0] @ o["R0"]
        M[:3, 3] = o["c0"] + o["d"] @ self.U
        return M

    def _pose(self, o, now):
        """One Euro smoothing (translation in object extents, quaternion), as in track_object_poses.smooth_sequence."""
        M = self.raw_pose(o)
        q = Rot.from_matrix(M[:3, :3]).as_quat()
        if o["q"] is not None and q @ o["q"] < 0:
            q = -q
        o["q"] = q
        tf = o["ft"](M[:3, 3] / o["ext"], now) * o["ext"]
        qf = o["fq"](q, now); qf = qf / np.linalg.norm(qf)
        M = np.eye(4); M[:3, :3] = Rot.from_quat(qf).as_matrix(); M[:3, 3] = tf
        return M.tolist()
