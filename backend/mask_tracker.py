"""Live tracker from segmentation masks: same interface as tracker.Tracker (step(jpeg) -> {id: 4x4}).

Per frame: YOLOE text-prompt seg finds each object (and hands, which are cut out of its mask). The mask outline is
back-projected onto a plane at the object's mid height; that footprint gives position (area centroid) and heading
(principal axis, mod 180). Of the two headings, the one nearer the last is kept, unless the object's splat colours
match the frame clearly better the other way round for a few frames (the hand hides the turn, or it was lost a while).
Frames where the footprint is cut off by the frame edge or is the wrong size (a hand over it) hold the last pose.

Camera: the phone stays where it was calibrated, but the Continuity Camera stream is framed differently, so on the
first frame the AprilTag gives the focal length (calibrated pose kept) and then the pose (tag PnP).
"""
import cv2
import numpy as np
from plyfile import PlyData
from ultralytics import YOLOE

C0 = 0.28209479177387814
CONF = 0.1
AREA_OK = (0.6, 1.6)       # footprint area vs the first good one; outside it the object is covered or cut off
FLIP_MARGIN = 0.2          # turn the heading by 180 when the other way correlates this much better ...
FLIP_FRAMES = 3            # ... for this many frames in a row
ALPHA = 0.5                # exponential smoothing of x, y, yaw
BLUR = 8                   # px, flip check looks at coarse structure (piping, end tabs), not the fine pattern

_p = cv2.aruco.DetectorParameters(); _p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
TAG = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), _p)


def rot_about(n, a):
    return cv2.Rodrigues(np.asarray(n, float) * a)[0]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class MaskTracker:
    def __init__(self, scene, weights="yoloe-11s-seg.pt"):
        cal = scene["calib"]
        self.cal, self.mpu = cal, cal["meters_per_unit"]
        self.P_tag = np.array(cal["tag"]["corners_splat"])
        o, n = self.P_tag.mean(0), np.cross(self.P_tag[1] - self.P_tag[0], self.P_tag[3] - self.P_tag[0])
        n /= np.linalg.norm(n)
        if (np.array(cal["c2w_opencv"])[:3, 3] - o) @ n < 0:
            n = -n
        e1 = self.P_tag[1] - self.P_tag[0]; e1 -= (e1 @ n) * n; e1 /= np.linalg.norm(e1)
        self.o, self.n, self.U = o, n, np.stack([e1, np.cross(n, e1)])   # plane origin, up, in-plane axes

        self.objs = []
        for ob in scene["objects"]:
            v = PlyData.read(str(scene["dir"] / ob["ply_recentered"]))["vertex"].data
            xyz = np.column_stack([v[k] for k in "xyz"]).astype(float)
            rgb = np.clip(0.5 + C0 * np.column_stack([v[f"f_dc_{i}"] for i in range(3)]), 0, 1)
            rest = np.array(ob["rest_pose"], float)
            W = xyz @ rest[:3, :3].T + rest[:3, 3]
            h = (W - o) @ n
            hi = np.percentile(h, 95)
            top = (h > 0.6 * hi) & (v["opacity"] > 0)              # upper, opaque (> 0.5): what the camera sees
            uv = (W - o) @ self.U.T
            q = uv - uv.mean(0)
            V = np.linalg.eigh(q.T @ q)[1]
            self.objs.append(dict(
                id=ob["id"], cls=ob["class"].replace("_", " "), R0=rest[:3, :3], c0=rest[:3, 3],
                h_mid=hi / 2, th0=np.arctan2(V[1, 1], V[0, 1]),       # rest heading of the long axis
                Ptop=xyz[top][::max(1, top.sum() // 1500)], rgbtop=rgb[top][::max(1, top.sum() // 1500)],
                xy=uv.mean(0), yaw=0.0, area=None, seen=False, flip=0))
        self.det = YOLOE(weights)
        self.names = [ob["cls"] for ob in self.objs] + ["hand"]
        self.det.set_classes(self.names)
        self.K = None

    def _camera(self, bgr):
        c, ids, _ = TAG.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        if ids is None or 0 not in ids.ravel():
            return False
        px = c[list(ids.ravel()).index(0)][0].astype(float)
        c2w = np.array(self.cal["c2w_opencv"]); R = c2w[:3, :3].T; t = -R @ c2w[:3, 3]
        X = self.P_tag @ R.T + t
        A = np.zeros((8, 3)); A[0::2, 0], A[0::2, 1] = X[:, 0] / X[:, 2], 1; A[1::2, 0], A[1::2, 2] = X[:, 1] / X[:, 2], 1
        f, cx, cy = np.linalg.lstsq(A, px.ravel(), rcond=None)[0]   # focal + centre with the calibrated pose
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
        _, rv, tv = cv2.solvePnP(self.P_tag, px, self.K, None, cv2.Rodrigues(R)[0], t[:, None].copy(), True)
        self.R, self.t = cv2.Rodrigues(rv)[0], tv.ravel()
        self.C = -self.R.T @ self.t
        return True

    def _to_plane(self, pts, h):
        """image points -> plane coords on the plane h above the table"""
        d = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(self.K).T @ self.R   # ray directions, splat frame
        s = (h - (self.C - self.o) @ self.n) / (d @ self.n)
        return (self.C + s[:, None] * d - self.o) @ self.U.T

    def _flip_score(self, ob, img, mask, xy, yaw):
        """best colour correlation of the splat's top with the frame, inside the mask (no hand), +-4 cm around xy"""
        X0 = ob["Ptop"] @ (rot_about(self.n, yaw) @ ob["R0"]).T + self._world(ob, xy)
        H, W = img.shape[:2]
        best = 0.0
        for dx in np.linspace(-0.04, 0.04, 5) / self.mpu:
            for dy in np.linspace(-0.04, 0.04, 5) / self.mpu:
                p = ((X0 + np.array([dx, dy]) @ self.U) @ self.R.T + self.t) @ self.K.T
                p = (p[:, :2] / p[:, 2:]).astype(int)
                ok = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
                ok[ok] = mask[p[ok, 1], p[ok, 0]] > 0
                if ok.sum() < 100:
                    continue
                a, b = img[p[ok, 1], p[ok, 0]], ob["rgbtop"][ok]
                a, b = a - a.mean(0), b - b.mean(0)
                best = max(best, float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)))
        return best

    def _world(self, ob, xy):
        return self.o + xy @ self.U + (ob["c0"] - self.o) @ self.n * self.n

    def step(self, jpeg):
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if isinstance(jpeg, bytes) else jpeg
        if self.K is None and not self._camera(bgr):
            return {ob["id"]: self._pose(ob) for ob in self.objs}
        r = self.det.predict(bgr, imgsz=640, conf=CONF, verbose=False, retina_masks=True)[0]
        H, W = bgr.shape[:2]
        hand = np.zeros((H, W), np.uint8)
        cls = r.boxes.cls.int().tolist() if r.masks is not None else []
        for k, c in enumerate(cls):
            if self.names[c] == "hand":
                cv2.fillPoly(hand, [r.masks.xy[k].astype(np.int32)], 1)
        img = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (0, 0), BLUR) / 255.0
        for i, ob in enumerate(self.objs):
            ks = [k for k, c in enumerate(cls) if c == i]
            if not ks:
                continue
            k = max(ks, key=lambda k: float(r.boxes.conf[k]))
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [r.masks.xy[k].astype(np.int32)], 1)
            m &= 1 - hand
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            cnt = max(cs, key=cv2.contourArea)[:, 0]
            x, y, w, h = cv2.boundingRect(cnt)
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:   # cut off by the frame edge
                continue
            poly = self._to_plane(cnt.astype(float), ob["h_mid"]).astype(np.float32)
            M = cv2.moments(poly)
            if M["m00"] <= 0:
                continue
            area = M["m00"]
            ob["area"] = ob["area"] or area
            if not AREA_OK[0] < area / ob["area"] < AREA_OK[1]:        # hand over it, or two things merged
                continue
            xy = np.array([M["m10"], M["m01"]]) / area
            axis = 0.5 * np.arctan2(2 * M["mu11"], M["mu20"] - M["mu02"])
            near = ob["th0"] + ob["yaw"]                               # keep to the last heading ...
            yaw = wrap(axis - ob["th0"] + np.pi * np.round((near - axis) / np.pi))
            alt = wrap(yaw + np.pi)                                    # ... unless the splat says it is the other way round
            d = self._flip_score(ob, img, m, xy, alt) - self._flip_score(ob, img, m, xy, yaw)
            ob["flip"] = ob["flip"] + 1 if d > FLIP_MARGIN else 0
            if ob["flip"] >= FLIP_FRAMES:                              # the other way round, clearly and for a while
                yaw, ob["flip"] = alt, 0
                ob["yaw"] = yaw
            a = 1.0 if not ob["seen"] else ALPHA
            ob["xy"] = (1 - a) * ob["xy"] + a * xy
            ob["yaw"] = wrap(ob["yaw"] + a * wrap(yaw - ob["yaw"]))
            ob["seen"] = True
        return {ob["id"]: self._pose(ob) for ob in self.objs}

    def _pose(self, ob):
        M = np.eye(4)
        M[:3, :3] = rot_about(self.n, ob["yaw"]) @ ob["R0"]
        M[:3, 3] = self._world(ob, ob["xy"]) if ob["seen"] else ob["c0"]
        return M.tolist()
