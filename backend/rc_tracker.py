"""Render-and-compare tracker: global search every frame, no frame-to-frame chaining.

Each frame: YOLOE (the object's class as the text prompt) gives a mask. The object's splat points are rendered as a
silhouette at every yaw (15 deg steps) and at positions around where the mask sits on the table; the pose whose
silhouette best overlaps the mask (IoU) wins, then a finer local search. A 180 deg turn of a box looks the same in
silhouette, so the splat's colours (z-buffered) pick between the two. No detection: hold the last pose.
"""
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from tracker import project, rot_about, table_normal, C0

WORK = 0.25              # silhouette resolution vs image_size_registered (1920x1080 -> 480x270)
NPTS = 2000              # splat points per object used for silhouettes
YAWS = np.radians(np.arange(0, 360, 15))
CONF = 0.03               # low: the silhouette fit below is the real check


def load_points(ply, n, rng):
    v = PlyData.read(str(ply))["vertex"].data
    xyz = np.column_stack([v[k] for k in "xyz"]).astype(float)
    rgb = np.clip(0.5 + C0 * np.column_stack([v[f"f_dc_{i}"] for i in range(3)]), 0, 1)
    keep = v["opacity"] > 0                                         # opacity > 0.5
    xyz, rgb = xyz[keep], rgb[keep]
    d = np.linalg.norm(xyz - np.median(xyz, 0), axis=1)
    core = d <= 3 * np.median(d)                                    # drop floaters
    xyz, rgb = xyz[core], rgb[core]
    i = rng.choice(len(xyz), min(n, len(xyz)), replace=False)
    return xyz[i], rgb[i]


class RCTracker:
    def __init__(self, scene, detector=None):
        calib = scene["calib"]
        d = Path(scene["dir"])
        W, H = calib["image_size_registered"]
        it = calib["intrinsics_registered"]
        self.w, self.h = round(W * WORK), round(H * WORK)
        self.K = np.array([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1.]]) * [[WORK], [WORK], [1]]
        self.W2C = np.linalg.inv(np.array(calib["c2w_opencv"]))
        self.still = d / "live/calib_overlay.jpg"
        rng = np.random.default_rng(0)
        self.objs = []
        for o in scene["objects"]:
            P, rgb = load_points(d / o["ply_recentered"], NPTS, rng)
            rest = np.array(o["rest_pose"], float)
            self.objs.append(dict(id=o["id"], prompt=o["class"].replace("_", " "), P=P @ rest[:3, :3].T, rgb=rgb,
                                  R0=rest[:3, :3], c0=rest[:3, 3], th=0.0, d=np.zeros(2)))
        bg = PlyData.read(str(d / "background.ply"))["vertex"].data
        bg = np.column_stack([bg[k] for k in "xyz"]).astype(float)
        cen = np.array([o["c0"] for o in self.objs])
        ext = float(np.mean([np.ptp(o["P"], 0).max() for o in self.objs]))
        n, _ = table_normal(bg, cen, ext, np.linalg.inv(self.W2C)[:3, 3])
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
        self.n, self.U = n, np.stack([u, np.cross(n, u)])
        for o in self.objs:
            h = o["P"] @ n
            o["ext"] = float(np.ptp(o["P"] - np.outer(h, n), 0).max())
        if detector is None:
            from ultralytics import YOLOE
            detector = YOLOE("yoloe-11s-seg.pt")
            names = [o["prompt"] for o in self.objs] + ["hand"]        # hands occlude: their pixels don't count
            detector.set_classes(names, detector.get_text_pe(names))
        self.det = detector
        self.ready = False
        self.hold = 0.5                                             # below this best IoU: hold the last pose

    # ---- camera: the live feed is framed differently from the calibrated still (zoom, shift, a little roll) ----
    def _framing(self, bgr):
        g = lambda x: cv2.cvtColor(cv2.resize(x, (2 * self.w, 2 * self.h)), cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(4000)
        k1, d1 = sift.detectAndCompute(g(cv2.imread(str(self.still))), None)
        k2, d2 = sift.detectAndCompute(g(bgr), None)
        mm = [m[0] for m in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
        M, inl = cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in mm]) / 2,
                                             np.float32([k2[m.trainIdx].pt for m in mm]) / 2, ransacReprojThreshold=2)
        if M is None or inl.sum() < 20:
            return
        s, a = np.hypot(M[0, 0], M[1, 0]), np.arctan2(M[1, 0], M[0, 0])
        # zoom s about a new principal point + roll a: p' = s R(a) (p - c) + c'
        c = self.K[:2, 2]
        K = self.K.copy(); K[0, 0] *= s; K[1, 1] *= s; K[:2, 2] = M[:, :2] @ c + M[:, 2]
        Rz = np.eye(4); Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        self.K, self.W2C = K, Rz @ self.W2C

    # ---- rendering ----
    def _pts(self, o, ths, ds, npts=None):
        """(A,) yaws, (G,2) plane offsets -> world points (A, G, M, 3)."""
        Pr = np.einsum("aij,mj->ami", rot_about(self.n, ths), o["P"][:npts])
        return Pr[:, None] + (o["c0"] + ds @ self.U)[None, :, None]

    def _iou(self, o, ths, ds, mask, box, skip=None, npts=None, grow=5):
        """Silhouette IoU with the mask, (A, G). The box may reach past the frame: pixels off the frame or under a hand (skip)
        don't count."""
        x0, y0, x1, y1 = box
        uv, z = project(self._pts(o, ths, ds, npts), self.W2C, self.K)
        ui, vi = np.rint(uv[..., 0]).astype(int) - x0, np.rint(uv[..., 1]).astype(int) - y0
        bw, bh = x1 - x0, y1 - y0
        ok = (z > 0) & (ui >= 0) & (ui < bw) & (vi >= 0) & (vi < bh)
        A, G, Mp = ui.shape
        cand = np.broadcast_to(np.arange(A * G).reshape(A, G, 1), ui.shape)
        R = np.zeros((A * G, bh, bw), bool)
        R[cand[ok], vi[ok], ui[ok]] = True
        R = R.reshape(-1, bw).view(np.uint8)
        R = cv2.erode(cv2.dilate(R, np.ones((grow, grow), np.uint8)), np.ones((3, 3), np.uint8)).reshape(A * G, bh, bw) > 0
        m = np.zeros((bh, bw), bool); on = np.zeros((bh, bw), bool)
        sx, sy = slice(max(x0, 0), min(x1, self.w)), slice(max(y0, 0), min(y1, self.h))
        m[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = mask[sy, sx]
        on[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = True if skip is None else ~skip[sy, sx]
        R &= on
        inter = (R & m).sum((1, 2)); union = (R | m).sum((1, 2))
        iou = np.where(ok.sum(-1).reshape(-1) < 0.9 * Mp, 0, inter / np.maximum(union, 1))   # cut off by the box: no
        return iou.reshape(A, G)

    def _colour(self, o, th, d, img):
        """Zero-mean correlation of the splat's colours with the pixels under its visible points."""
        X = self._pts(o, np.array([th]), d[None])[0, 0]
        uv, z = project(X, self.W2C, self.K)
        ui, vi = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
        ok = (z > 0) & (ui >= 0) & (ui < self.w) & (vi >= 0) & (vi < self.h)
        zb = np.full((self.h, self.w), np.inf)
        np.minimum.at(zb, (vi[ok], ui[ok]), z[ok])
        zb = cv2.erode(zb.astype(np.float32), np.ones((3, 3), np.uint8))
        vis = ok.copy(); vis[ok] = z[ok] <= zb[vi[ok], ui[ok]] * 1.01
        a = img[vi[vis], ui[vis]] - img[vi[vis], ui[vis]].mean(0); b = o["rgb"][vis] - o["rgb"][vis].mean(0)
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

    def _seed(self, o, mask):
        """Plane offset where the mask's centre sits."""
        ys, xs = np.nonzero(mask)
        ray = np.linalg.inv(self.K) @ [xs.mean(), ys.mean(), 1.0]
        R, t = self.W2C[:3, :3], self.W2C[:3, 3]
        C, dw = -R.T @ t, R.T @ ray
        X = C + dw * ((o["c0"] - C) @ self.n) / (dw @ self.n)        # on the plane through the object's centre
        return (X - o["c0"]) @ self.U.T

    def _fit(self, o, mask, img, skip=None):
        if skip is not None:
            skip = skip & ~mask
        ys, xs = np.nonzero(mask)
        pad = 12 + int(0.5 * max(np.ptp(xs), np.ptp(ys)) * (xs.min() == 0 or ys.min() == 0 or xs.max() == self.w - 1 or ys.max() == self.h - 1))
        box = (xs.min() - pad, ys.min() - pad, xs.max() + pad + 1, ys.max() + pad + 1)   # cut by the frame edge: look past it
        d0, e = self._seed(o, mask), o["ext"]
        g = np.arange(-0.25, 0.2501, 0.0833) * e                    # +-1/4 extent, 7 x 7
        ds = d0 + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        s = self._iou(o, YAWS, ds, mask, box, skip, 400, 7)                       # every yaw: a turn can't get stuck
        best = []
        for _ in range(2):                                          # best pose, and the best one 180 deg away
            i, j = np.unravel_index(np.argmax(s), s.shape)
            th, d = YAWS[i], ds[j]
            for step, ang in ((0.03 * e, np.radians(5)), (0.012 * e, np.radians(2))):
                gg = np.arange(-2, 3) * step
                dd = d + np.stack(np.meshgrid(gg, gg, indexing="ij"), -1).reshape(-1, 2)
                aa = th + np.arange(-2, 3) * ang
                ss = self._iou(o, aa, dd, mask, box, skip)
                a, b = np.unravel_index(np.argmax(ss), ss.shape)
                th, d, sc = aa[a], dd[b], ss[a, b]
            best.append((th, d, sc))
            flip = np.abs((YAWS - th + np.pi) % (2 * np.pi) - np.pi) < np.radians(90)
            s[flip] = -1
        # near-equal silhouettes: the colours decide
        (t1, d1, s1), (t2, d2, s2) = best
        if s2 > 0.9 * s1 and self._colour(o, t2, d2, img) > self._colour(o, t1, d1, img):
            t1, d1, s1 = t2, d2, s2
        return t1, d1, s1

    def _detect(self, bgr):
        r = self.det.predict(bgr, conf=CONF, imgsz=640, verbose=False)[0]
        out = {}
        if r.masks is None:
            return out
        for poly, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            k = int(k)
            if len(poly) < 3 or (k < len(self.objs) and k in out and out[k][1] >= c):
                continue
            m = np.zeros((self.h, self.w), np.uint8)
            cv2.fillPoly(m, [np.int32(poly * [self.w / bgr.shape[1], self.h / bgr.shape[0]])], 1)
            if k == len(self.objs) and k in out:                    # hands: all of them
                m |= out[k][0]
            out[k] = (m > 0, c)
        return out

    def step(self, jpeg: bytes) -> dict:
        """JPEG in, {id: 4x4 recentered ply -> splat frame} out."""
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return self.step_bgr(bgr)

    def step_bgr(self, bgr):
        if not self.ready:
            self._framing(bgr); self.ready = True
        img = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) / 255.0
        dets = self._detect(bgr)
        hand = dets.get(len(self.objs), (None,))[0]
        out = {}
        for k, o in enumerate(self.objs):
            if k in dets and dets[k][0].sum() > 30:
                th, d, s = self._fit(o, dets[k][0], img, hand)
                if s > self.hold:                                   # the silhouette must fit, else hold the last pose
                    o["th"], o["d"], o["s"] = th, d, s
            out[o["id"]] = self.pose(o)
        return out

    def pose(self, o):
        M = np.eye(4)
        M[:3, :3] = rot_about(self.n, [o["th"]])[0] @ o["R0"]
        M[:3, 3] = o["c0"] + o["d"] @ self.U
        return M
