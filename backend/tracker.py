"""Live tracker: model-based, absolute (no frame-to-frame drift).

The flow + PnP tracker from track_object_poses.py chains frame-to-frame motion: a hand passing over an object drags
its corners along, and once it drifts it never comes back. Here every frame is scored against the object's own
splat instead: an object slides and turns on the table, so its pose is (dx, dy, yaw) on the table plane from its rest
pose. A candidate pose projects the object's Gaussians into the frame and scores how well their colours (splat
colours, mapped to this camera's colours at start) match the pixels underneath. A local search runs every frame; a
wide search runs while an object is lost. Poses with a poor score are not taken (the last good pose is held).

Assumes the calibrated, fixed camera; the first frame shows every object at rest. Frames are resized to
TRACK_SCALE x the registered size, so the stream must have the registered aspect ratio (16:9).
"""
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
ACCEPT = 0.6             # take a pose only if its score >= ACCEPT x the object's score at rest
STAY = 0.85              # the object is still where it was if its score there is >= STAY x rest score
MOVE_K, MOVE_C = 0.8, 0.7  # a move needs colour agreement and colour correlation this close to the rest values
PATTERN_C = 0.9          # ... or a pattern correlation this close to the rest value (light changed)
CONFIRM = 6              # frames a weakly-correlated candidate must hold still before it is taken
LOST_AFTER = 4
CELL = 4                 # occlusion grid cell, tracking pixels
MOTION_COST = 0.15       # score penalty per object extent moved (prefer staying put when ambiguous)           # frames below ACCEPT before the wide search starts
SMOOTH_MIN_CUTOFF, SMOOTH_BETA = 1.5, 1.0
CHANGE = 0.08           # colour distance (0..1 RGB) from the first frame that counts as changed
RELIGHT_EVERY = 5        # frames between exposure / white balance refits
RING = 0.4               # re-find: how far outside the footprint (in radii) the silhouette check looks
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
    n, a = best
    on = np.abs((bg_xyz - a) @ n) < thr                                # the table's own Gaussians (any distance)
    return (n if (cam_pos - a) @ n > 0 else -n), bg_xyz[on]


class Tracker:
    """One per live session. scene: server.current (objects.json entries + camera_calib.json)."""

    def __init__(self, scene):
        calib = scene["calib"]
        if calib is None:
            raise ValueError("scene has no live/camera_calib.json")
        self.still = Path(scene["dir"]) / "live/calib_overlay.jpg"          # the calibrated view, to match the live framing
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
            self.objs.append(dict(id=o["id"], P=P, rgb=rgb, ext=float(np.linalg.norm(hi - lo)), c0=rest[:3, 3].copy(),
                                  R0=rest[:3, :3].copy(), d=np.zeros(2), th=0.0, lost=0, ref=None,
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
        self.color = None                                              # splat colour -> camera colour (4x3 affine)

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
        half = np.diag([0.5, 0.5, 1.0])
        K = self.K; self.K = half @ K
        s = self._score(o, img2, rot_about(self.n, ths), ds, npts)[0]
        s = s - MOTION_COST * (np.linalg.norm(ds - o["d"], axis=1)[None] / o["ext"] + np.abs(ths - o["th"])[:, None] / np.pi)
        self.K = K
        i, j = np.unravel_index(np.argmax(s), s.shape)
        th, d = ths[i], ds[j]
        f = step * o["ext"] / 2
        ths = th + np.array([-astep / 2, 0, astep / 2])
        ds = d + np.stack(np.meshgrid([-f, 0, f], [-f, 0, f], indexing="ij"), -1).reshape(-1, 2)
        s, c = self._score(o, img, rot_about(self.n, ths), ds)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        return ths[i], ds[j], float(s[i, j]), float(c[i, j])

    def _changed(self, img2):
        """Pixels (half size) that differ from the first frame, after the exposure fit: where things moved to or from,
        and hands. A lost object is only looked for there: plain colour agreement alone also likes look-alike patches
        of the static scene (the orange table for BB-8's base, the white map for the mug)."""
        f0 = cv2.resize(self.f0, (img2.shape[1], img2.shape[0]), interpolation=cv2.INTER_AREA)
        L = getattr(self, "L", None)
        if L is not None:
            f0 = np.clip(f0.reshape(-1, 3) @ L[:3] + L[3], 0, 1).reshape(f0.shape)
        diff = np.linalg.norm(cv2.GaussianBlur(img2 - f0, (0, 0), 1.5), axis=2)
        return cv2.dilate((diff > CHANGE).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)

    def _wide(self, o, img, img2):
        """Lost: coarse search over the table and all headings, restricted to changed pixels, then refine the best few
        candidates locally (a patterned object's score is sharply peaked in yaw)."""
        ths = o["th"] + np.arange(-np.pi, np.pi, np.radians(30))
        g = np.arange(-1.5 * o["ext"], 1.5 * o["ext"] + 1e-9, 0.5 * o["r"])
        ds = o["d"] + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        ds = self._feasible(o, ds)
        if not len(ds):
            return o["th"], o["d"], 0.0, -1.0
        # where it stood at the start counts as changed too: moved a little (or back), it overlaps its own old image
        chg = np.maximum(self._changed(img2), self._footprint(o, img2.shape[:2]))
        K = self.K; self.K = np.diag([0.5, 0.5, 1.0]) @ K
        fg = self._score(o, chg[..., None].repeat(3, 2), rot_about(self.n, ths[:1]), ds, 200, raw=True)[0][0]
        keep = fg > 0.5                                                # most of the object's pixels changed
        if not keep.any():
            self.K = K
            return o["th"], o["d"], 0.0, -1.0
        ds = ds[keep]
        s = self._score(o, img2, rot_about(self.n, ths), ds, 200)[0]
        self.K = K
        best, best_fit = (o["th"], o["d"], 0.0, -1.0), -np.inf
        for _ in range(4):                                             # the best few, at least a footprint apart
            i, j = np.unravel_index(np.argmax(s), s.shape)
            if s[i, j] <= 0:
                break
            r = self._search(o, img, img2, ths[i], ds[j], 0.5 * o["r"] / o["ext"], 0.25 * o["r"] / o["ext"], np.radians(20), np.radians(5))
            for _ in range(3):                                         # position and heading trade off: climb a few times
                r2 = self._search(o, img, img2, r[0], r[1], 0.3 * o["r"] / o["ext"], 0.15 * o["r"] / o["ext"], np.radians(9), np.radians(3))
                if r2[2] <= r[2] + 1e-4:
                    break
                r = r2
            # a pose further along the viewing ray projects smaller, inside the object's real image, and matches as
            # well: the points just outside the silhouette must not look like the object
            ring = self._ring(o, img, r[0], r[1])
            fit = r[2] - ring if ring > 0 else 0.0                     # 0: the outside can't be seen (frame edge), unverified
            if r[2] > 0 and fit > best_fit:
                best, best_fit = r, fit
            s[:, np.linalg.norm(ds - ds[j], axis=1) < 1.5 * o["r"]] = 0
        return best

    def _ring(self, o, img, th, d):
        """Colour agreement of the object's colours with the pixels just outside its silhouette at this pose."""
        P, nrm = o["P"], o["nrm"]
        o["P"] = P + nrm * RING * o["r"]
        try:
            return float(self._score(o, img, rot_about(self.n, [th]), d[None])[0][0, 0])
        finally:
            o["P"] = P

    def _footprint(self, o, shape):
        """The object's image at its rest pose (camera K at this image size), as a 0/1 mask."""
        f = shape[1] / self.TW
        uv, z = project(o["P"] + o["c0"], self.W2C, np.diag([f, f, 1.0]) @ self.K, self.K1)
        uv = np.clip(uv, -1e4, 1e4); ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
        m = np.zeros(shape, np.uint8); m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
        return cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(np.float32)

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
        # min filter: close the small gaps between splatted points
        return cv2.erode(np.where(np.isinf(zb), 1e9, zb).astype(np.float32), np.ones((3, 3), np.uint8)).astype(float)

    def _match_framing(self, small):
        """The live stream can be framed differently from the video the camera was calibrated on (the iPhone's
        Continuity feed is zoomed out about 12% and shifted): match the first live frame to the calibrated still
        (SIFT, similarity + RANSAC) and fold the difference into the intrinsics. The camera itself must not have moved."""
        if not self.still.exists():
            return
        g = lambda x: cv2.cvtColor(cv2.resize(x, (self.TW, self.TH)), cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(4000)
        k1, d1 = sift.detectAndCompute(g(cv2.imread(str(self.still))), None)
        k2, d2 = sift.detectAndCompute(g(small), None)
        if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
            return
        mm = [m[0] for m in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
        if len(mm) < 20:
            return
        M, inl = cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in mm]), np.float32([k2[m.trainIdx].pt for m in mm]),
                                             ransacReprojThreshold=3)
        if M is None or inl.sum() < 20:
            return
        s = float(np.hypot(M[0, 0], M[1, 0]))
        if 0.7 < s < 1.4:
            self.K = np.array([[s, 0, M[0, 2]], [0, s, M[1, 2]], [0, 0, 1]]) @ self.K
        self.framing = dict(scale=round(s, 3), shift=M[:, 2].round(1).tolist(), inliers=int(inl.sum()))

    def _fit_color(self, img):
        """Least-squares affine map from splat colours to this camera's colours, from the objects at rest."""
        A, B = [], []
        for o in self.objs:
            Xw = o["P"] + o["c0"]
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
        img = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, (5, 5), 1.0)
        img2 = cv2.resize(img, (self.TW // 2, self.TH // 2), interpolation=cv2.INTER_AREA)
        first = self.color is None
        if first:
            self._match_framing(small)
            self._fit_color(img)
            self.f0, self.nframe = img, 0
        else:
            self.nframe += 1
            if self.nframe % RELIGHT_EVERY == 0:
                self._relight(img)
        out = {}
        for o in self.objs:
            self.zbuf = self._zbuf(o)
            if first or o["ref"] <= 0:                                 # snap the rest pose to the image, then remember its score
                # (score 0: mostly hidden or out of the frame at the start; it holds its rest pose until it is seen)
                th, d, s, c = self._search(o, img, img2, 0.0, np.zeros(2), 0.15, 0.03, np.radians(10), np.radians(5))
                if s <= 0:
                    th, d = 0.0, np.zeros(2)
                o["th"], o["d"], o["ref"], o["cref"], o["s"], o["c"] = th, d, s, c, s, c
            else:
                kc, cc = (float(v[0, 0]) for v in self._score(o, img, rot_about(self.n, [o["th"]]), o["d"][None]))
                if o["lost"] < LOST_AFTER:                                 # small search first: most frames nothing moves
                    th, d, s, c = self._search(o, img, img2, o["th"], o["d"], 0.06, 0.03, np.radians(4), np.radians(4))
                    if s < 0.95 * o["s"]:
                        th, d, s, c = self._search(o, img, img2, o["th"], o["d"], 0.3, 0.06, np.radians(15), np.radians(5))
                else:                                                  # wide search over the table and all headings
                    th, d, s, c = self._wide(o, img, img2)
                    pc = o.get("cand")
                    if pc is not None:                                 # keep to last frame's candidate unless clearly worse
                        r = self._search(o, img, img2, pc[0], pc[1], 0.1, 0.03, np.radians(9), np.radians(3))
                        if r[2] >= 0.95 * s:
                            th, d, s, c = r
                here = kc >= STAY * o["ref"]                           # it still looks like the object where it was
                small = np.linalg.norm(d - o["d"]) < 0.08 * o["ext"] and abs(th - o["th"]) < np.radians(8)
                # a candidate that keeps showing up in the same place for CONFIRM frames also counts (a plain object
                # like the mug has little colour pattern to correlate; a passing arm doesn't stay put)
                pc = o.get("cand")
                # same place (a lost object's heading is often ambiguous: a bottle looks alike from all sides)
                same = pc is not None and np.linalg.norm(d - pc[1]) < 0.1 * o["ext"] and (abs(th - pc[0]) < np.radians(15) or o["lost"] >= LOST_AFTER)
                o["cand"] = (th, d, pc[2] + 1 if same else 1) if s >= ACCEPT * o["ref"] else None
                strong = s >= MOVE_K * o["ref"] and (c >= MOVE_C * o["cref"] or o["cand"][2] >= CONFIRM)
                # lost for a while: a moved object rarely matches as well as at rest (new lighting, new side showing),
                # so a candidate that holds still in a changed place long enough is taken anyway
                strong |= o["lost"] >= LOST_AFTER and o["cand"] is not None and o["cand"][2] >= CONFIRM
                # a clear colour pattern match also counts when the light changed (agreement drops, correlation doesn't)
                strong |= s >= ACCEPT * o["ref"] and c >= PATTERN_C * o["cref"]
                if (here and small and s >= ACCEPT * o["ref"]) or (strong and (small or not here)):
                    o["th"], o["d"], o["lost"], o["s"], o["c"] = th, d, 0, s, c
                else:                                                  # covered (a hand) or not found: hold the last pose
                    o["lost"] = 0 if here else o["lost"] + 1
                o["dbg"] = (round(kc / o["ref"], 2), round(cc / max(o["cref"], 1e-6), 2), round(s / o["ref"], 2), round(c / max(o["cref"], 1e-6), 2))
            out[o["id"]] = self._pose(o, now)
        return out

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
